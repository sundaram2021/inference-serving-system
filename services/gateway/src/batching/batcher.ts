import { BatchError, DeadlineError, QueueFullError, TokenBudgetError } from '../errors.js';

export interface BatcherOptions {
  windowMs: number;
  maxBatchSize: number;
  maxConcurrentBatches: number;
  maxQueueDepth: number;
  adaptive?: boolean;
  maxPaddedTokens?: number;
}

export interface Work {
  signal?: AbortSignal;
  // May change when another caller shares this work.
  deadline?: () => number;
  tokens?: number;
}

export interface BatchItemResult<T> {
  output: T;
  batchId: string;
  batchSize: number;
  queueWaitMs: number;
}

export interface BatcherHooks {
  onDispatch?: (batchId: string, size: number, tokens: number, padded: number) => void;
  onSettle?: (batchId: string, size: number, ok: boolean, ms: number) => void;
  onReject?: () => void;
}

interface Pending<I, O> extends Work {
  input: I;
  tokens: number;
  at: number;
  resolve: (r: BatchItemResult<O>) => void;
  reject: (err: unknown) => void;
  removeListener: () => void;
}

export type BatchHandler<I, O> = (inputs: I[], batchId: string, signal: AbortSignal) => Promise<O[]>;

/** A slot always takes the oldest ready bucket. Age is anchored at the
 * first arrival, so new traffic cannot keep extending a short batch. */
export class DynamicBatcher<I, O> {
  private buckets = new Map<number, Pending<I, O>[]>();
  private timer?: NodeJS.Timeout;
  private waiting = 0;
  private inFlight = 0;
  private seq = 0;
  private serviceMs = 1;
  private gapMs = Infinity;
  private lastSize = 1;
  private lastArrival?: number;

  constructor(
    private handler: BatchHandler<I, O>,
    private opts: () => BatcherOptions,
    private hooks: BatcherHooks = {},
  ) {}

  stats() {
    const now = Date.now();
    const readyBatches = [...this.buckets.values()].filter((q) => this.plan(q).due <= now).length;
    return {
      queueDepth: this.waiting,
      readyBatches,
      inFlight: this.inFlight,
      lengthBuckets: this.buckets.size,
      windowMs: this.window(),
      estimatedServiceMs: Math.round(this.serviceMs),
    };
  }

  enqueue(input: I, work: Work = {}): Promise<BatchItemResult<O>> {
    const o = this.opts();
    const tokens = work.tokens ?? 1;
    if (work.signal?.aborted) return Promise.reject(work.signal.reason);
    if ((work.deadline?.() ?? Infinity) <= Date.now()) return Promise.reject(new DeadlineError());
    if (tokens > (o.maxPaddedTokens ?? Infinity)) return Promise.reject(new TokenBudgetError());
    if (this.waiting >= o.maxQueueDepth) {
      this.hooks.onReject?.();
      return Promise.reject(new QueueFullError());
    }
    const at = Date.now();
    if (this.lastArrival !== undefined) {
      const gap = at - this.lastArrival;
      this.gapMs =
        !Number.isFinite(this.gapMs) || gap > o.windowMs * 4
          ? gap
          : 0.5 * Math.min(10, this.gapMs) + 0.5 * gap;
    }
    this.lastArrival = at;
    const key = Math.ceil(Math.log2(Math.max(32, tokens)));
    const q = this.buckets.get(key) ?? [];
    this.buckets.set(key, q);
    return new Promise((resolve, reject) => {
      const item: Pending<I, O> = {
        ...work,
        input,
        tokens,
        at,
        resolve,
        reject,
        removeListener: () => work.signal?.removeEventListener('abort', abort),
      };
      const abort = () => {
        const i = q.indexOf(item);
        if (i < 0) return;
        q.splice(i, 1);
        this.waiting--;
        if (!q.length) this.buckets.delete(key);
        reject(work.signal?.reason);
        this.reschedule();
      };
      work.signal?.addEventListener('abort', abort, { once: true });
      q.push(item);
      this.waiting++;
      this.reschedule();
    });
  }

  private window(depth = this.waiting) {
    const o = this.opts();
    if (!o.adaptive) return o.windowMs;
    // Coalesce for one tick on an idle device. Small batches get a short
    // wait. Once half full, give a fast burst time to fill the remainder.
    // All three limits apply to the age of the first item in this bucket.
    if (
      !this.inFlight &&
      depth <= 1 &&
      this.gapMs > 1 &&
      (this.lastSize === 1 || this.gapMs > this.serviceMs * 2)
    )
      return Math.min(1, o.windowMs);
    const burst = depth * 2 >= o.maxBatchSize && this.gapMs <= 2;
    const budget = burst ? o.windowMs : Math.min(5, o.windowMs);
    const serviceLimit = Math.max(2, Math.ceil(this.serviceMs / 4));
    return Math.min(budget, serviceLimit);
  }

  private plan(q: Pending<I, O>[]) {
    const o = this.opts();
    let count = 0,
      longest = 0,
      tokens = 0;
    const first = q[0]!.at;
    let due = first + this.window(q.length);
    // A burst can take several event-loop turns to tokenize. Stop on a
    // short quiet period or at the absolute cap, whichever comes first.
    if (o.adaptive && q.length > 1) {
      const quietMs = Math.min(5, Math.max(2, Math.ceil(this.serviceMs / 4)));
      due = Math.min(first + o.windowMs, Math.max(due, q[q.length - 1]!.at + quietMs));
    }
    const cap = o.maxPaddedTokens ?? Infinity;
    for (const p of q) {
      const next = Math.max(longest, p.tokens);
      if ((count + 1) * next > cap) {
        due = 0;
        break;
      }
      longest = next;
      count++;
      tokens += p.tokens;
      due = Math.min(due, (p.deadline?.() ?? Infinity) - Math.ceil(this.serviceMs));
      if (count >= o.maxBatchSize || (count + 1) * longest > cap) {
        due = 0;
        break;
      }
    }
    return { count, due, tokens, padded: count * longest };
  }

  reschedule() {
    clearTimeout(this.timer);
    if (this.inFlight >= this.opts().maxConcurrentBatches) return;
    const now = Date.now();
    // Caller timers handle expiry even when every slot is occupied. Check
    // again here in case CPU work delayed their delivery.
    for (const [key, q] of this.buckets) {
      for (let i = q.length - 1; i >= 0; i--) {
        const p = q[i]!;
        if ((p.deadline?.() ?? Infinity) > now) continue;
        q.splice(i, 1);
        this.waiting--;
        p.removeListener();
        p.reject(new DeadlineError());
      }
      if (!q.length) this.buckets.delete(key);
    }
    while (this.waiting && this.inFlight < this.opts().maxConcurrentBatches) {
      let next = Infinity;
      let selected:
        { key: number; q: Pending<I, O>[]; count: number; tokens: number; padded: number } | undefined;
      for (const [key, q] of this.buckets) {
        const plan = this.plan(q);
        if (plan.due > now) {
          next = Math.min(next, plan.due);
          continue;
        }
        if (!selected || q[0]!.at < selected.q[0]!.at) selected = { key, q, ...plan };
      }
      if (!selected) {
        this.timer = setTimeout(() => this.reschedule(), Math.max(0, next - now));
        return;
      }
      const { key, q, count, tokens, padded } = selected;
      const batch = q.splice(0, count);
      if (!q.length) this.buckets.delete(key);
      this.waiting -= count;
      this.inFlight++;
      void this.dispatch(batch, tokens, padded).finally(() => {
        this.inFlight--;
        this.reschedule();
      });
    }
  }

  private async dispatch(batch: Pending<I, O>[], tokens: number, padded: number) {
    const t = Date.now(),
      batchId = 'b' + (++this.seq).toString(36) + '-' + t.toString(36);
    const n = batch.length;
    const controller = new AbortController();
    let live = n;
    for (const p of batch) {
      p.removeListener();
      const cancel = () => {
        p.reject(p.signal?.reason);
        if (--live === 0) controller.abort(p.signal?.reason);
      };
      p.signal?.addEventListener('abort', cancel, { once: true });
      p.removeListener = () => p.signal?.removeEventListener('abort', cancel);
    }
    let ok = false;
    try {
      this.hooks.onDispatch?.(batchId, n, tokens, padded);
      const outputs = await this.handler(
        batch.map((p) => p.input),
        batchId,
        controller.signal,
      );
      if (!Array.isArray(outputs) || outputs.length !== n) throw new Error('batch response size mismatch');
      ok = true;
      this.lastSize = n;
      this.serviceMs = this.serviceMs * 0.75 + Math.max(1, Date.now() - t) * 0.25;
      batch.forEach((p, i) =>
        p.resolve({ output: outputs[i]!, batchId, batchSize: n, queueWaitMs: t - p.at }),
      );
    } catch (err) {
      for (const p of batch) p.reject(new BatchError('batch ' + batchId + ' failed', batchId, n, err));
    } finally {
      for (const p of batch) p.removeListener();
      this.hooks.onSettle?.(batchId, n, ok, Date.now() - t);
    }
  }
}
