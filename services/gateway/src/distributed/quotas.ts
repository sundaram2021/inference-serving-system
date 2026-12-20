import { randomUUID } from 'node:crypto';
import { hash, type Tenant } from './config.js';
import type { SharedStore } from './store.js';

// Two continuously refilled token buckets and expiring concurrency leases.
// Use Redis time so gateways with different clocks cannot refill each other.
const reserve = `
local clock = redis.call('TIME')
local now = tonumber(clock[1])*1000 + math.floor(tonumber(clock[2])/1000)
local rps, burst, tpm, maxActive, cost, lease = tonumber(ARGV[1]), tonumber(ARGV[2]), tonumber(ARGV[3]), tonumber(ARGV[4]), tonumber(ARGV[5]), tonumber(ARGV[6])
local prev = redis.call('HMGET', KEYS[1], 'at','requests','tokens')
local elapsed = math.max(0,now-(tonumber(prev[1]) or now))
local requests = math.min(burst,(tonumber(prev[2]) or burst)+elapsed*rps/1000)
local tokens = math.min(tpm,(tonumber(prev[3]) or tpm)+elapsed*tpm/60000)
redis.call('ZREMRANGEBYSCORE',KEYS[2],'-inf',now)
if redis.call('ZCARD',KEYS[2]) >= maxActive then return {'concurrency',1000} end
if requests < 1 then return {'rate',math.ceil((1-requests)*1000/rps)} end
if tokens < cost then return {'tokens',math.ceil((cost-tokens)*60000/tpm)} end
redis.call('HSET',KEYS[1],'at',now,'requests',requests-1,'tokens',tokens-cost)
redis.call('PEXPIRE',KEYS[1],math.max(60000,math.ceil(1000*burst/rps)))
redis.call('ZADD',KEYS[2],now+lease,ARGV[7])
redis.call('PEXPIRE',KEYS[2],lease)
return {'ok',0}
`;

interface Bucket {
  at: number;
  requests: number;
  tokens: number;
  active: number;
}
type Permit = { release: () => Promise<void> } | { status: number; error: string; retryMs?: number };
const counters = () => ({
  admitted: 0,
  unauthorized: 0,
  rate: 0,
  tokens: 0,
  concurrency: 0,
  too_large: 0,
  unavailable: 0,
  release_errors: 0,
});
export class Quotas {
  private credentials = new Map<string, Tenant>();
  private buckets = new Map<string, Bucket>();
  private stats = counters();
  constructor(
    clients: Tenant[],
    private leaseMs: number,
    private store?: SharedStore,
  ) {
    for (const t of clients) this.credentials.set(hash('Bearer ' + t.apiKey), t);
  }
  get enabled() {
    return this.credentials.size > 0;
  }
  snapshot() {
    return { enabled: this.enabled, shared: !!this.store && this.enabled, ...this.stats };
  }
  reset() {
    this.stats = counters();
  }
  identify(header: string | undefined) {
    const tenant = this.credentials.get(hash(header ?? ''));
    if (!tenant) this.stats.unauthorized++;
    return tenant;
  }
  private reject(reason: 'rate' | 'tokens' | 'concurrency', retryMs: number): Permit {
    this.stats[reason]++;
    return { status: 429, error: 'tenant_' + reason, retryMs: Math.ceil(retryMs) };
  }
  async enter(t: Tenant, cost: number): Promise<Permit> {
    if (cost > t.maxTokens) {
      this.stats.too_large++;
      return { status: 413, error: 'tenant_input_too_large' };
    }
    if (this.store) {
      const redis = this.store.client;
      const key = this.store.config.prefix + ':quota:{' + t.id + '}';
      const active = key + ':active',
        id = randomUUID();
      try {
        const [reason, retry] = (await redis.eval(
          reserve,
          2,
          key,
          active,
          t.rps,
          t.burst,
          t.tokensPerMinute,
          t.maxInFlight,
          cost,
          this.leaseMs,
          id,
        )) as ['ok' | 'rate' | 'tokens' | 'concurrency', number];
        if (reason !== 'ok') return this.reject(reason, retry);
        this.stats.admitted++;
        return {
          release: async () => {
            try {
              await redis.zrem(active, id);
            } catch {
              this.stats.release_errors++;
            }
          },
        };
      } catch {
        this.stats.unavailable++;
        return { status: 503, error: 'quota_store_unavailable', retryMs: 1000 };
      }
    }
    const now = Date.now();
    const b = this.buckets.get(t.id) ?? { at: now, requests: t.burst, tokens: t.tokensPerMinute, active: 0 };
    const elapsed = Math.max(0, now - b.at);
    b.requests = Math.min(t.burst, b.requests + (elapsed * t.rps) / 1000);
    b.tokens = Math.min(t.tokensPerMinute, b.tokens + (elapsed * t.tokensPerMinute) / 60000);
    b.at = now;
    this.buckets.set(t.id, b);
    if (b.active >= t.maxInFlight) return this.reject('concurrency', 1000);
    if (b.requests < 1) return this.reject('rate', ((1 - b.requests) * 1000) / t.rps);
    if (b.tokens < cost) return this.reject('tokens', ((cost - b.tokens) * 60000) / t.tokensPerMinute);
    b.requests--;
    b.tokens -= cost;
    b.active++;
    this.stats.admitted++;
    return {
      release: async () => {
        b.active--;
      },
    };
  }
}
