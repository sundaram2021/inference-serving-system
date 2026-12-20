import type { FastifyInstance } from 'fastify';
import { authorized, hash, rollout, validTargets, type Cluster, type Rollout } from './config.js';
import type { ReplicaPool } from './pool.js';
import type { SharedStore } from './store.js';

// Redis serializes updates even if two administrators target different gateways.
const publish = `
local current = redis.call('GET', KEYS[1])
local generation = current and cjson.decode(current).generation or 0
if generation ~= tonumber(ARGV[1]) then return 0 end
redis.call('SET', KEYS[1], ARGV[2])
return 1
`;

export function chooseVersion(route: Rollout, tenant: string, key: string) {
  if (!route.canary || !route.percent) return route.stable;
  const fraction = parseInt(hash(JSON.stringify([tenant, key])).slice(0, 8), 16) / 2 ** 32;
  return fraction * 100 < route.percent ? route.canary : route.stable;
}

export class Router {
  current: Rollout;
  private key: string;
  private timer?: NodeJS.Timeout;
  private refreshing = false;
  private publishing = false;
  constructor(
    private config: Cluster,
    private pools: Map<string, ReplicaPool>,
    private store?: SharedStore,
  ) {
    this.current = config.route;
    const ids = config.models.map((v) => [v.name, v.modelId, v.revision]).sort();
    this.key = config.prefix + ':rollout:' + hash(JSON.stringify(ids));
  }
  private async refresh() {
    if (!this.store || this.refreshing || !this.store.ready) return;
    this.refreshing = true;
    try {
      const raw = await this.store.client.get(this.key);
      if (raw) {
        const state = rollout.parse(JSON.parse(raw));
        if (state.generation > this.current.generation && validTargets(state, [...this.pools.keys()]))
          this.current = state;
      }
    } catch {
      /* Continue with the last validated generation during a Redis outage. */
    } finally {
      this.refreshing = false;
    }
  }
  async register(app: FastifyInstance) {
    if (!this.config.token) return;
    if (this.store) {
      await this.refresh();
      this.timer = setInterval(() => void this.refresh(), 250);
      this.timer.unref();
      app.addHook('onClose', async () => {
        clearInterval(this.timer);
      });
    }
    app.route({
      method: ['GET', 'PUT'],
      url: '/admin/rollout',
      handler: async (req, reply) => {
        if (!authorized(req.headers.authorization, this.config.token!))
          return reply.code(401).send({ error: 'unauthorized' });
        await this.refresh();
        if (req.method === 'GET') return this.current;
        const parsed = rollout.safeParse(req.body);
        if (!parsed.success || !validTargets(parsed.data, [...this.pools.keys()]))
          return reply.code(400).send({ error: 'invalid_rollout' });
        const prior = parsed.data.generation;
        if (this.publishing || this.current.generation !== prior)
          return reply.code(409).send({ error: 'generation_conflict' });
        this.publishing = true;
        try {
          const next = { ...parsed.data, generation: prior + 1 };
          const targets = [next.stable];
          if (next.canary && next.percent > 0) targets.push(next.canary);
          // Verify model identity and an actual prediction before the switch. Never cache warmups.
          const checks = await Promise.allSettled(targets.map((name) => this.pools.get(name)!.warm()));
          if (checks.some((c) => c.status === 'rejected'))
            return reply.code(503).send({ error: 'model_not_ready' });
          if (this.store) {
            const ok = await this.store.client.eval(publish, 1, this.key, prior, JSON.stringify(next));
            if (!ok) return reply.code(409).send({ error: 'generation_conflict' });
          }
          if (next.generation > this.current.generation) this.current = next;
          return next;
        } catch {
          return reply.code(503).send({ error: 'rollout_store_unavailable' });
        } finally {
          this.publishing = false;
        }
      },
    });
  }
}
