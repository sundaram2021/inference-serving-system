import { randomUUID } from 'node:crypto';
import { DynamicBatcher, type Work } from './batching/batcher.js';
import type { ReplicaPool, ItemOut } from './distributed/pool.js';
import type { SharedStore } from './distributed/store.js';
import type { SemanticCache, CacheHit } from './cache/semanticCache.js';
import type { GatewayConfig } from './config.js';
import {
  BackendHttpError,
  BatchError,
  CircuitOpenError,
  QueueFullError,
  CancelledError,
  DeadlineError,
  TokenBudgetError,
} from './errors.js';
import type { EmbeddingService } from './embedding/embeddingService.js';
import type { Logger } from './logger.js';
import type { GatewayMetrics } from './metrics/registry.js';
import { SingleFlight } from './singleflight.js';
import type { InferenceInput, ModelResult } from './types.js';

interface Prediction {
  result: ModelResult;
  source: 'model' | 'cache' | 'cache_degraded';
  embedMs: number;
  meta: Record<string, unknown>;
}
export interface HandleResult {
  status: number;
  body: Record<string, unknown>;
  headers?: Record<string, string>;
  logFields: Record<string, unknown>;
}
export interface PipelineDeps {
  cfg: GatewayConfig;
  log: Logger;
  embeddings?: EmbeddingService;
  cache: SemanticCache<ModelResult>;
  pool: ReplicaPool;
  store?: SharedStore;
  metrics: GatewayMetrics;
  countTokens: (text: string) => number;
}

export class InferencePipeline {
  readonly batcher: DynamicBatcher<InferenceInput, ItemOut>;
  readonly flights = new SingleFlight<Prediction>(() => {
    this.d.embeddings?.reschedule();
    this.batcher.reschedule();
  });

  constructor(private d: PipelineDeps) {
    this.batcher = new DynamicBatcher(
      (inputs, id, signal) => d.pool.call(inputs, id, signal),
      () => ({ ...d.cfg.batch, maxBatchSize: d.cfg.batch.maxSize }),
      {
        onDispatch: (_id, _size, tokens, padded) => {
          d.metrics.inputTokens.inc(tokens);
          d.metrics.paddedTokens.inc(padded);
        },
        onReject: () => d.metrics.queueRejections.inc(),
      },
    );
  }

  private cached(hit: CacheHit<ModelResult>, degraded: boolean): Prediction {
    return {
      result: hit.response,
      source: degraded ? 'cache_degraded' : 'cache',
      embedMs: 0,
      meta: { cache: { hit: true, similarity: 1, age_ms: hit.ageMs, stale: hit.stale } },
    };
  }

  private unavailable(key: string, retry: number): Prediction {
    const hit = this.d.cache.exact(key, true);
    if (hit) return this.cached(hit, hit.stale);
    throw new CircuitOpenError(retry);
  }

  private async compute(
    key: string,
    scope: string,
    text: string,
    work: Work,
    cost?: number,
  ): Promise<Prediction> {
    const { pool, cache, embeddings, metrics, cfg, countTokens, store } = this.d;
    const signal = work.signal!;
    const epoch = cache.generation;
    const cacheEnabled = cfg.cache.enabled;
    if (cacheEnabled && store) {
      const shared = await store.read(key, cfg);
      signal.throwIfAborted();
      if (shared && cfg.cache.enabled && epoch === cache.generation) {
        cache.insert(key, null, shared.response, scope, shared.ageMs);
        return this.cached(shared, false);
      }
    }
    const retryAfter = pool.rejectIfOpen();
    if (retryAfter !== null) return this.unavailable(key, retryAfter);
    const tokens = cost ?? countTokens(text);
    if (tokens > cfg.batch.maxPaddedTokens) throw new TokenBudgetError();
    let vector: Float32Array | null = null,
      embedMs = 0;
    if (cfg.cache.enabled && cfg.cache.mode === 'shadow' && embeddings) {
      try {
        const embedded = await embeddings.embedOne(text, { ...work, tokens });
        vector = embedded.vector;
        embedMs = embedded.ms;
      } catch (err) {
        signal.throwIfAborted();
        if (err instanceof DeadlineError || err instanceof QueueFullError) throw err;
        metrics.embedFailures.inc();
      }
    }
    signal.throwIfAborted();
    const candidate = vector ? cache.candidate(vector, scope) : null;
    if (work.deadline!() <= Date.now()) throw new DeadlineError();
    const input = { id: randomUUID(), text };
    let out: ItemOut, batch: { id: string; size: number; queue_wait_ms: number };
    const probe = pool.probe();
    try {
      if (probe) {
        batch = { id: 'probe-' + input.id, size: 1, queue_wait_ms: 0 };
        metrics.inputTokens.inc(tokens);
        metrics.paddedTokens.inc(tokens);
        out = (await pool.call([input], batch.id, signal, probe))[0]!;
      } else {
        if (pool.currentState() !== 'closed') return this.unavailable(key, cfg.breaker.cooldownMs);
        const r = await this.batcher.enqueue(input, { ...work, tokens });
        out = r.output;
        batch = { id: r.batchId, size: r.batchSize, queue_wait_ms: r.queueWaitMs };
        metrics.queueWait.record(r.queueWaitMs);
      }
    } catch (err) {
      const cause = err instanceof BatchError ? err.causeErr : err;
      if (cause instanceof CircuitOpenError) return this.unavailable(key, cause.retryAfterMs);
      if (pool.currentState() === 'open' && !signal.aborted) {
        const stale = cache.exact(key, true);
        if (stale) return this.cached(stale, stale.stale);
      }
      throw err;
    }
    signal.throwIfAborted();
    if (work.deadline!() <= Date.now()) throw new DeadlineError();
    const result = out.result;
    const agrees = candidate?.response.label === result.label;
    if (cacheEnabled && epoch === cache.generation && cfg.cache.enabled) {
      if (vector)
        cache.evaluate(candidate, agrees, (candidate?.response.score ?? result.score) - result.score);
      cache.insert(key, vector, result, scope);
      if (store) await store.write(key, result, cfg.cache.ttlMs);
    }
    return {
      result,
      source: 'model',
      embedMs,
      meta: {
        batch,
        backend: out.backend,
        probe: probe ? true : undefined,
        cache: {
          hit: false,
          shadow: candidate ? { similarity: candidate.similarity, label_agrees: agrees } : undefined,
        },
      },
    };
  }

  async handle(
    text: string,
    requestId: string,
    signal?: AbortSignal,
    timeoutMs = this.d.cfg.requestTimeoutMs,
    tenant: string | null = null,
    cost?: number,
  ): Promise<HandleResult> {
    const start = performance.now(),
      deadline = Date.now() + timeoutMs;
    const { metrics, cache, cfg, pool } = this.d;
    metrics.requests.inc();
    metrics.rate.record();
    const log: Record<string, unknown> = { request_id: requestId, version: pool.version.name };
    const finish = (status: number, body: Record<string, unknown>, headers?: Record<string, string>) => {
      const elapsed = performance.now() - start;
      metrics.totalLatency.record(elapsed);
      Object.assign(log, { status, total_ms: Math.round(elapsed), breaker_state: pool.currentState() });
      return { status, body, headers, logFields: log };
    };
    const scope = JSON.stringify([
      tenant,
      pool.version.name,
      cfg.modelMode,
      cfg.modelId,
      cfg.modelRevision,
      'sentiment-v1',
    ]);
    const key = JSON.stringify([scope, text]);
    try {
      if (signal?.aborted) throw new CancelledError();
      if (timeoutMs <= 0) throw new DeadlineError();
      const hit = cache.exact(key);
      let value: Prediction,
        shared = false;
      if (hit) value = this.cached(hit, false);
      else {
        const flight = this.flights.run(cache.generation + ':' + key, deadline, signal, (work) =>
          this.compute(key, scope, text, work, cost),
        );
        shared = flight.shared;
        if (shared) metrics.coalesced.inc();
        value = await flight.promise;
      }
      const { source, result, meta, embedMs } = value;
      if (source === 'cache') metrics.servedByCache.inc();
      else if (source === 'cache_degraded') metrics.servedDegraded.inc();
      else metrics.servedByModel.inc();
      const degraded = source === 'cache_degraded';
      Object.assign(log, {
        source,
        shared,
        embed_ms: embedMs,
        batch: meta.batch,
        backend: meta.backend,
        cache: meta.cache,
      });
      return finish(
        200,
        {
          id: requestId,
          result,
          ...(degraded ? { degraded: true, stale: true } : {}),
          meta: {
            ...meta,
            version: pool.version.name,
            source,
            coalesced: shared,
            breaker_state: pool.currentState(),
            latency: { total_ms: Math.round(performance.now() - start), embed_ms: embedMs },
          },
        },
        degraded ? { 'x-inference-degraded': 'true' } : undefined,
      );
    } catch (error) {
      const err = error instanceof BatchError ? error.causeErr : error;
      if (error instanceof BatchError) log.batch_id = error.batchId;
      const fail = (status: number, code: string, retry?: number) => {
        log.error = code;
        return finish(
          status,
          { request_id: requestId, error: code, retry_after_ms: retry },
          retry === undefined ? undefined : { 'retry-after': String(Math.max(1, Math.ceil(retry / 1000))) },
        );
      };
      if (err instanceof CancelledError) {
        metrics.cancelled.inc();
        return fail(499, 'cancelled');
      }
      if (err instanceof DeadlineError) {
        metrics.deadlineExceeded.inc();
        return fail(504, 'deadline_exceeded');
      }
      if (err instanceof TokenBudgetError) {
        metrics.tooLarge.inc();
        return fail(413, 'token_budget_exceeded');
      }
      if (err instanceof QueueFullError || (err instanceof BackendHttpError && err.status === 429)) {
        metrics.rejected429.inc();
        return fail(429, 'queue_full', 1000);
      }
      if (err instanceof CircuitOpenError) {
        metrics.rejected503.inc();
        return fail(503, 'circuit_open', err.retryAfterMs);
      }
      metrics.errors502.inc();
      log.error_detail = err instanceof Error ? err.message : 'unknown backend failure';
      return fail(502, 'model_backend_error');
    }
  }
}
