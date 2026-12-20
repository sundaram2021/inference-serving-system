export class BackendBusyError extends Error {}

/** Bound the device queue and unlink cancelled waiters before granting a slot. */
export class Semaphore {
  private waiters = new Set<() => void>();
  constructor(
    private free: number,
    private limit = 64,
  ) {}
  get queueDepth() {
    return this.waiters.size;
  }
  async acquire(signal?: AbortSignal): Promise<void> {
    signal?.throwIfAborted();
    if (this.free > 0) {
      this.free--;
      return;
    }
    if (this.waiters.size >= this.limit) throw new BackendBusyError('device queue full');
    await new Promise<void>((resolve, reject) => {
      const grant = () => {
        signal?.removeEventListener('abort', cancel);
        resolve();
      };
      const cancel = () => {
        this.waiters.delete(grant);
        reject(signal?.reason);
      };
      this.waiters.add(grant);
      signal?.addEventListener('abort', cancel, { once: true });
    });
  }
  release() {
    const grant = this.waiters.values().next().value;
    if (grant) {
      this.waiters.delete(grant);
      grant();
    } else this.free++;
  }
}
