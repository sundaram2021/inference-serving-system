import { randomUUID } from 'node:crypto';
import { CircuitBreaker, type Acquisition } from '../breaker/circuitBreaker.js';
import { BackendHttpError, CircuitOpenError } from '../errors.js';
import type { GatewayConfig } from '../config.js';
import { ModelClient } from '../modelClient.js';
import type { GatewayMetrics } from '../metrics/registry.js';
import type { Logger } from '../logger.js';
import type { BackendBatchResponse, InferenceInput, ModelResult } from '../types.js';
import type { Version } from './config.js';

export interface ItemOut {
  result: ModelResult;
  backend: { inference_ms: number; queue_wait_ms: number; model: string; replica: string; attempts: number };
}
function validate(
  resp: BackendBatchResponse,
  inputs: InferenceInput[],
  batchId: string,
  cfg: GatewayConfig,
  replica: string,
  attempts: number,
): ItemOut[] {
  if (
    !resp ||
    resp.batch_id !== batchId ||
    !Array.isArray(resp.outputs) ||
    resp.outputs.length !== inputs.length ||
    resp.batch_size !== inputs.length ||
    typeof resp.model !== 'string' ||
    !resp.model ||
    !Number.isFinite(resp.inference_ms) ||
    resp.inference_ms < 0 ||
    !Number.isFinite(resp.queue_wait_ms) ||
    resp.queue_wait_ms < 0 ||
    (cfg.modelMode === 'stub' && resp.revision !== undefined) ||
    (cfg.modelMode === 'real' && (resp.model !== cfg.modelId || resp.revision !== cfg.modelRevision))
  ) {
    throw new Error('invalid batch response envelope');
  }
  const pending = new Set(inputs.map((i) => i.id));
  const results = new Map<string, ModelResult>();
  for (const output of resp.outputs) {
    const r = output?.result;
    if (
      !r ||
      !pending.delete(output.id) ||
      typeof r.label !== 'string' ||
      !r.label ||
      (cfg.modelMode === 'real' && !['positive', 'negative'].includes(r.label)) ||
      !Number.isFinite(r.score) ||
      r.score < 0 ||
      r.score > 1 ||
      r.model !== resp.model ||
      !Number.isSafeInteger(r.tokens) ||
      r.tokens < 0
    )
      throw new Error('invalid or duplicate model result');
    results.set(output.id, { model: r.model, label: r.label, score: r.score, tokens: r.tokens });
  }
  if (pending.size) throw new Error('missing model result');
  const backend = {
    replica,
    attempts,
    model: resp.model,
    inference_ms: resp.inference_ms,
    queue_wait_ms: resp.queue_wait_ms,
  };
  return inputs.map((i) => ({ result: results.get(i.id)!, backend }));
}

const counters = () => ({ calls: 0, failures: 0, cancelled: 0, probes: 0, failovers: 0, successes: 0 });
class Replica {
  stats = counters();
  inFlight = 0;
  items = 0;
  latency = 0;
  queue = 0;
  constructor(
    readonly id: string,
    readonly client: ModelClient,
    readonly breaker: CircuitBreaker,
  ) {}
  score() {
    // Prefer idle replicas. Estimate work already queued using local depth and observed service time.
    return (this.latency || 1) * (1 + this.inFlight + this.items / 8) + this.queue;
  }
}
interface Selection {
  replica: Replica;
  acq: Acquisition;
}

/** One independent pool per immutable version. Retries reuse the exact sealed batch. */
export class ReplicaPool {
  readonly members: Replica[];
  private cursor = 0;
  private dispatches = 0;
  private sample = 0;
  private maxAttempts: number;
  constructor(
    readonly version: Version,
    private cfg: GatewayConfig,
    private metrics: GatewayMetrics,
    log: Logger,
    attempts: number,
    timeout: () => number,
  ) {
    this.maxAttempts = Math.min(attempts, version.replicas.length);
    this.members = version.replicas.map(
      ({ id, url }) =>
        new Replica(
          id,
          new ModelClient(() => ({
            baseUrl: url,
            timeoutMs:
              this.maxAttempts === 1
                ? timeout()
                : Math.min(timeout(), Math.ceil(cfg.requestTimeoutMs / this.maxAttempts)),
          })),
          new CircuitBreaker(() => cfg.breaker, {
            onTransition: (t) =>
              log.warn(
                { version: version.name, replica: id, from: t.from, to: t.to, reason: t.reason },
                'breaker.transition',
              ),
          }),
        ),
    );
  }
  currentState() {
    const states = this.members.map((r) => r.breaker.currentState());
    return states.includes('closed') ? 'closed' : states.includes('half_open') ? 'half_open' : 'open';
  }
  rejectIfOpen() {
    if (this.currentState() !== 'open') return null;
    return Math.min(...this.members.map((r) => r.breaker.rejectIfOpen() ?? 0));
  }
  probe(mode: true | 'warm' = true): Selection | undefined {
    for (const replica of this.members) {
      if (replica.breaker.currentState() !== 'half_open') continue;
      const acq = replica.breaker.tryAcquire(mode);
      if (acq.allowed) return { replica, acq };
    }
  }
  private choose(tried: Set<Replica>): Selection | undefined {
    const available = this.members.filter((r) => !tried.has(r) && r.breaker.currentState() === 'closed');
    if (!available.length) return;
    const idle = available.filter((r) => !r.inFlight);
    const choices = idle.length ? idle : available;
    // Periodically sample idle peers so a past slowdown cannot starve a recovered replica.
    let replica = choices[this.cursor++ % choices.length]!;
    if (idle.length && ++this.dispatches % 16 === 0) replica = idle[this.sample++ % idle.length]!;
    else {
      for (const other of choices) if (other.score() < replica.score()) replica = other;
    }
    const acq = replica.breaker.tryAcquire(false);
    if (acq.allowed) return { replica, acq };
  }
  async call(
    inputs: InferenceInput[],
    id: string,
    signal: AbortSignal,
    probe?: Selection,
  ): Promise<ItemOut[]> {
    const tried = new Set<Replica>();
    let failure: unknown;
    while (tried.size < this.maxAttempts) {
      const pick = tried.size === 0 && probe ? probe : this.choose(tried);
      if (!pick) break;
      const { replica: r, acq } = pick;
      if (signal.aborted) {
        r.breaker.abandon(acq);
        signal.throwIfAborted();
      }
      tried.add(r);
      const m = this.metrics;
      const start = performance.now();
      m.backendCalls.inc();
      m.backendItems.inc(inputs.length);
      m.batchSizes.record(inputs.length);
      r.stats.calls++;
      r.inFlight++;
      r.items += inputs.length;
      if (acq.probe) r.stats.probes++;
      if (tried.size > 1) r.stats.failovers++;
      let ok = false;
      try {
        const resp = await r.client.inferBatch(inputs, id, signal);
        signal.throwIfAborted();
        const result = validate(resp, inputs, id, this.cfg, r.id, tried.size);
        m.backendInferenceLatency.record(resp.inference_ms);
        r.queue = r.queue * 0.8 + resp.queue_wait_ms * 0.2;
        ok = true;
        return result;
      } catch (err) {
        signal.throwIfAborted();
        if (
          err instanceof BackendHttpError &&
          err.status >= 400 &&
          err.status < 500 &&
          ![408, 429].includes(err.status)
        )
          throw err;
        failure = err;
      } finally {
        const latencyMs = performance.now() - start;
        r.inFlight--;
        r.items -= inputs.length;
        m.modelCallLatency.record(latencyMs);
        if (signal.aborted) {
          m.backendCancelled.inc();
          r.stats.cancelled++;
          r.breaker.abandon(acq);
        } else {
          r.breaker.record(acq, { ok, latencyMs });
          if (ok) {
            r.latency = r.latency ? r.latency * 0.8 + latencyMs * 0.2 : latencyMs;
            r.stats.successes++;
            m.backendSuccesses.inc();
          } else {
            r.stats.failures++;
            m.backendFailures.inc();
          }
        }
      }
    }
    throw failure ?? new CircuitOpenError(this.rejectIfOpen() ?? this.cfg.breaker.cooldownMs);
  }
  async ready() {
    // Half-open pools need a chance to receive recovery traffic.
    const eligible = this.members.filter((r) => r.breaker.currentState() !== 'open');
    return (await Promise.all(eligible.map((r) => r.client.health(this.cfg)))).some(Boolean);
  }
  async warm() {
    const signal = AbortSignal.timeout(this.cfg.requestTimeoutMs);
    // A successful probe alone may leave the whole pool half-open. Only publish
    // after a validated prediction and at least one peer ready for full batches.
    for (let n = 0; n < this.cfg.breaker.halfOpenSuccessesToClose; n++) {
      const id = randomUUID();
      const probe = this.currentState() === 'half_open' ? this.probe('warm') : undefined;
      await this.call([{ id, text: 'A wonderful film.' }], 'warm-' + id, signal, probe);
      if (this.currentState() === 'closed') return;
    }
    throw new Error('no replica ready for batches');
  }
  snapshot() {
    return this.members.map((r) => ({
      id: r.id,
      ...r.stats,
      in_flight: r.inFlight,
      items_in_flight: r.items,
      latency_ewma_ms: Math.round(r.latency),
      queue_ewma_ms: Math.round(r.queue),
      breaker: r.breaker.snapshot(),
    }));
  }
  reset() {
    for (const r of this.members) {
      r.stats = counters();
      r.breaker.resetCounters();
    }
  }
}
