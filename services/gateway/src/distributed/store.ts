import { Redis } from 'ioredis';
import type { GatewayConfig } from '../config.js';
import type { ModelResult } from '../types.js';
import { hash, type Cluster } from './config.js';

const stats = () => ({ hits: 0, misses: 0, writes: 0, errors: 0, invalid: 0 });
export class SharedStore {
  readonly client: Redis;
  private stats = stats();
  constructor(readonly config: Cluster) {
    this.client = new Redis(config.redisUrl!, {
      lazyConnect: true,
      enableOfflineQueue: false,
      maxRetriesPerRequest: 0,
      autoResendUnfulfilledCommands: false,
      connectTimeout: Math.max(1000, config.redisTimeout),
      commandTimeout: config.redisTimeout,
      retryStrategy: (attempt) => Math.min(100 * attempt, 2000),
    });
    this.client.on('error', () => {
      /* Never log Redis URLs or credentials. */
    });
  }
  async start() {
    await this.client.connect().catch(() => {});
  }
  get ready() {
    return this.client.status === 'ready';
  }
  close() {
    this.client.disconnect();
  }
  snapshot() {
    return { ready: this.ready, ...this.stats };
  }
  reset() {
    this.stats = stats();
  }
  private key(identity: string) {
    return this.config.prefix + ':prediction:' + hash(identity);
  }
  async read(identity: string, cfg: GatewayConfig) {
    try {
      const raw = await this.client.get(this.key(identity));
      if (!raw) {
        this.stats.misses++;
        return;
      }
      const { at, result: r } = JSON.parse(raw);
      const ageMs = Date.now() - at;
      if (
        !Number.isSafeInteger(at) ||
        ageMs < 0 ||
        ageMs >= cfg.cache.ttlMs ||
        !r ||
        typeof r.label !== 'string' ||
        !r.label ||
        typeof r.model !== 'string' ||
        !r.model ||
        (cfg.modelMode === 'real' &&
          (r.model !== cfg.modelId || !['positive', 'negative'].includes(r.label))) ||
        !Number.isFinite(r.score) ||
        r.score < 0 ||
        r.score > 1 ||
        !Number.isSafeInteger(r.tokens) ||
        r.tokens < 0
      ) {
        this.stats.invalid++;
        return;
      }
      this.stats.hits++;
      const response: ModelResult = { model: r.model, label: r.label, score: r.score, tokens: r.tokens };
      return { response, ageMs, stale: false, similarity: 1 };
    } catch {
      this.stats.errors++;
      return;
    }
  }
  async write(identity: string, result: ModelResult, ttlMs: number) {
    try {
      await this.client.set(
        this.key(identity),
        JSON.stringify({ at: Date.now(), result }),
        'PX',
        Math.floor(ttlMs),
      );
      this.stats.writes++;
    } catch {
      this.stats.errors++;
    }
  }
}
