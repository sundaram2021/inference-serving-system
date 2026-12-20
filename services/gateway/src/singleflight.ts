import type { Work } from './batching/batcher.js';
import { CancelledError, DeadlineError } from './errors.js';

interface Flight<T> {
  controller: AbortController;
  waiters: Map<symbol, { deadline: number; finish: (value?: T, error?: unknown) => void }>;
}

/** Share computation only. Lifetimes, correlation IDs and HTTP responses
 * remain per caller, including when the first caller leaves early. */
export class SingleFlight<T> {
  private active = new Map<string, Flight<T>>();
  constructor(private changed: () => void) {}
  get size() {
    return this.active.size;
  }

  run(key: string, deadline: number, signal: AbortSignal | undefined, compute: (work: Work) => Promise<T>) {
    const current = this.active.get(key);
    const shared = !!current;
    const flight: Flight<T> = current ?? { controller: new AbortController(), waiters: new Map() };
    const id = Symbol();
    const earliest = () => {
      let next = Infinity,
        now = Date.now();
      for (const w of flight.waiters.values()) if (w.deadline > now) next = Math.min(next, w.deadline);
      return next === Infinity ? 0 : next;
    };
    const promise = new Promise<T>((resolve, reject) => {
      const abort = () => finish(undefined, new CancelledError());
      const timer = setTimeout(
        () => finish(undefined, new DeadlineError()),
        Math.max(0, deadline - Date.now()),
      );
      const finish = (value?: T, error?: unknown) => {
        if (!flight.waiters.delete(id)) return;
        clearTimeout(timer);
        signal?.removeEventListener('abort', abort);
        if (!flight.waiters.size && this.active.get(key) === flight) {
          this.active.delete(key);
          flight.controller.abort(error);
        }
        if (Date.now() >= deadline) reject(new DeadlineError());
        else if (error !== undefined) reject(error);
        else resolve(value!);
      };
      flight.waiters.set(id, { deadline, finish });
      if (signal?.aborted) abort();
      else if (Date.now() >= deadline) finish(undefined, new DeadlineError());
      else signal?.addEventListener('abort', abort, { once: true });
    });
    if (!shared && flight.waiters.size) {
      this.active.set(key, flight);
      const settle = (value?: T, error?: unknown) => {
        if (this.active.get(key) === flight) this.active.delete(key);
        for (const w of flight.waiters.values()) w.finish(value, error);
      };
      void compute({ signal: flight.controller.signal, deadline: earliest }).then(
        (value) => settle(value),
        (err) => settle(undefined, err),
      );
    } else if (shared) this.changed();
    return { shared, promise };
  }
}
