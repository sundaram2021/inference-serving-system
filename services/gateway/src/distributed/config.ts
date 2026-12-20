import { createHash, timingSafeEqual } from 'node:crypto';
import { z } from 'zod';
import type { GatewayConfig } from '../config.js';

export const hash = (s: string) => createHash('sha256').update(s).digest('hex');
export function authorized(header: string | undefined, token: string) {
  return timingSafeEqual(Buffer.from(hash(header ?? '')), Buffer.from(hash('Bearer ' + token)));
}

const name = z.string().regex(/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,62}$/);
const secret = z.string().regex(/^[!-~]{16,512}$/);
const replica = z.strictObject({
  id: name,
  url: z
    .url({ protocol: /^https?$/ })
    .refine((value) => {
      const u = new URL(value);
      return !u.username && !u.password && !u.search && !u.hash;
    })
    .transform((value) => new URL(value).href.replace(/\/+$/, '')),
});
const unique = (values: string[]) => new Set(values).size === values.length;
const version = z.strictObject({
  name,
  modelId: z.string().min(1).optional(),
  revision: z.string().min(1).optional(),
  replicas: z
    .array(replica)
    .min(1)
    .max(64)
    .refine((rs) => unique(rs.map((r) => r.id)) && unique(rs.map((r) => r.url))),
});
const policy = {
  stable: name,
  canary: name.nullable().default(null),
  percent: z.int().min(0).max(100).default(0),
};
export const rollout = z.strictObject({ ...policy, generation: z.int().nonnegative() });
export type Rollout = z.infer<typeof rollout>;
export function validTargets(route: Rollout, names: string[]) {
  return (
    names.includes(route.stable) &&
    (route.canary === null
      ? route.percent === 0
      : names.includes(route.canary) && route.canary !== route.stable)
  );
}
const registry = z.strictObject({
  ...policy,
  versions: z
    .array(version)
    .min(1)
    .max(32)
    .refine((vs) => unique(vs.map((v) => v.name))),
});
const limit = z.int().min(1).max(1000000000);
const tenant = z
  .strictObject({
    id: name,
    apiKey: secret,
    rps: limit,
    burst: limit,
    maxInFlight: limit,
    maxTokens: limit,
    tokensPerMinute: limit,
  })
  .refine((t) => t.maxTokens <= t.tokensPerMinute);
export type Tenant = z.infer<typeof tenant>;
const tenants = z
  .array(tenant)
  .min(1)
  .max(10000)
  .refine((ts) => unique(ts.map((t) => t.id)) && unique(ts.map((t) => t.apiKey)));

function parse<T>(schema: z.ZodType<T>, value: unknown, key: string, json = false): T {
  // Never include an API key, Redis URL or unparsed JSON in a startup error.
  try {
    return schema.parse(json ? JSON.parse(value as string) : value);
  } catch {
    throw new Error('Invalid ' + key);
  }
}
export function loadCluster(cfg: GatewayConfig, env: NodeJS.ProcessEnv = process.env) {
  const spec =
    env.MODEL_REGISTRY === undefined
      ? parse(
          registry,
          {
            stable: 'default',
            versions: [{ name: 'default', replicas: [{ id: 'primary', url: cfg.modelBackendUrl }] }],
          },
          'MODEL_BACKEND_URL',
        )
      : parse(registry, env.MODEL_REGISTRY, 'MODEL_REGISTRY', true);
  const { versions, ...initial } = spec;
  const route = { ...initial, generation: 0 };
  if (
    !validTargets(
      route,
      versions.map((v) => v.name),
    )
  )
    throw new Error('Invalid MODEL_REGISTRY targets');
  const models = versions.map((v) => {
    const modelId = v.modelId ?? cfg.modelId;
    const revision = v.revision ?? cfg.modelRevision;
    if (
      cfg.modelMode === 'real' &&
      (env.MODEL_REGISTRY || env.REDIS_URL) &&
      (!/^[a-f0-9]{40}$/.test(revision) || (modelId !== cfg.modelId && !v.revision))
    )
      throw new Error('Distributed models require a pinned revision');
    return { ...v, modelId, revision };
  });
  const token =
    env.ROLLOUT_TOKEN === undefined ? undefined : parse(secret, env.ROLLOUT_TOKEN, 'ROLLOUT_TOKEN');
  const clients =
    env.TENANTS_JSON === undefined ? [] : parse(tenants, env.TENANTS_JSON, 'TENANTS_JSON', true);
  if (token && clients.some((t) => t.apiKey === token))
    throw new Error('Rollout and tenant credentials must differ');
  return {
    models,
    route,
    token,
    clients,
    redisUrl:
      env.REDIS_URL === undefined
        ? undefined
        : parse(z.url({ protocol: /^rediss?$/ }), env.REDIS_URL, 'REDIS_URL'),
    prefix: parse(name, env.REDIS_PREFIX ?? 'inference', 'REDIS_PREFIX'),
    redisTimeout: parse(
      z.coerce.number().int().min(10).max(5000),
      env.REDIS_TIMEOUT_MS ?? 150,
      'REDIS_TIMEOUT_MS',
    ),
    attempts: parse(
      z.coerce.number().int().min(1).max(8),
      env.MAX_REPLICA_ATTEMPTS ?? 2,
      'MAX_REPLICA_ATTEMPTS',
    ),
  };
}
export type Cluster = ReturnType<typeof loadCluster>;
export type Version = Cluster['models'][number];
