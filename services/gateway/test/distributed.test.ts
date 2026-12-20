import { afterEach, describe, expect, it, vi } from 'vitest';
import { loadConfig } from '../src/config.js';
import { loadCluster, type Tenant } from '../src/distributed/config.js';
import { Quotas } from '../src/distributed/quotas.js';
import { chooseVersion } from '../src/distributed/rollout.js';
import { buildGateway } from '../src/server.js';

const peers = [
  { id: 'a', url: 'http://a' },
  { id: 'b', url: 'http://b' },
  { id: 'c', url: 'http://c' },
];
const clusterEnv = {
  MODEL_REGISTRY: JSON.stringify({ stable: 'one', versions: [{ name: 'one', replicas: peers }] }),
};
const key = 'test-only-tenant-key';
const token = 'test-only-admin-token';
const client: Tenant = {
  id: 'demo',
  apiKey: key,
  rps: 1,
  burst: 2,
  maxTokens: 5,
  maxInFlight: 1,
  tokensPerMinute: 6,
};

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});
describe('registry and control plane', () => {
  it.each([
    { stable: 'missing' },
    { stable: 'one', percent: 10 },
    { stable: 'one', canary: 'one' },
    { stable: 'one', versions: [] },
    { stable: 'one', versions: [{ name: 'one', replicas: [peers[0], { id: 'b', url: 'http://a/' }] }] },
    { stable: 'one', versions: [{ name: 'one', replicas: [{ id: 'a', url: 'https://key:password@host' }] }] },
    { stable: 'one', versions: [{ name: 'one', replicas: [{ id: 'a', url: 'file:///foo' }] }] },
  ])('rejects invalid routing configurations %#', (patch) => {
    const spec = { ...JSON.parse(clusterEnv.MODEL_REGISTRY), ...patch };
    expect(() => loadCluster(loadConfig(), { MODEL_REGISTRY: JSON.stringify(spec) })).toThrow(
      'Invalid MODEL_REGISTRY',
    );
  });
  it('requires immutable real model revisions when sharing state', () => {
    expect(() =>
      loadCluster({ ...loadConfig(), modelMode: 'real', modelRevision: 'main' }, clusterEnv),
    ).toThrow('pinned revision');
  });
  it('redacts malformed credentials and forbids duplicate keys or admin key reuse', () => {
    for (const value of ['[]', key, JSON.stringify([client, { ...client, id: 'other' }])]) {
      expect(() => loadCluster(loadConfig(), { TENANTS_JSON: value })).toThrow(/^Invalid TENANTS_JSON$/);
    }
    expect(() =>
      loadCluster(loadConfig(), { TENANTS_JSON: JSON.stringify([client]), ROLLOUT_TOKEN: key }),
    ).toThrow('must differ');
  });
  it('grows a stable canary cohort monotonically, including the 0 and 100 percent endpoints', () => {
    const route = (percent: number) => ({ stable: 'v1', canary: 'v2', percent, generation: percent });
    let count = 0;
    for (let i = 0; i < 2000; i++) {
      const select = (p: number) => chooseVersion(route(p), 'tenant', String(i));
      expect(select(0)).toBe('v1');
      expect(select(100)).toBe('v2');
      if (select(10) === 'v2') {
        count++;
        expect(select(20)).toBe('v2');
      }
    }
    expect(count).toBeGreaterThan(145);
    expect(count).toBeLessThan(255);
  });
  it('keeps secrets and replica URLs out of metrics and demo configuration', async () => {
    const g = await buildGateway(
      { logLevel: 'silent', adminEnabled: true },
      { clusterEnv: { ...clusterEnv, ROLLOUT_TOKEN: token, TENANTS_JSON: JSON.stringify([client]) } },
    );
    try {
      for (const url of ['/metrics', '/admin/config', '/healthz']) {
        const r = await g.app.inject(url);
        expect(r.statusCode).toBe(200);
        for (const secret of [key, token, 'http://a']) expect(r.body).not.toContain(secret);
      }
      expect((await g.app.inject('/admin/rollout')).statusCode).toBe(401);
    } finally {
      await g.app.close();
    }
  });
});

describe('per-tenant admission', () => {
  it('rejects without charging, releases concurrency and refills request and token budgets independently', async () => {
    const clock = vi.spyOn(Date, 'now').mockReturnValue(0);
    const quotas = new Quotas([client], 1000);
    expect(quotas.identify('Bearer ' + key)).toEqual(client);
    expect(quotas.identify(key)).toBeUndefined();
    expect(await quotas.enter(client, 7)).toMatchObject({ status: 413 });
    const first = await quotas.enter(client, 4);
    expect(await quotas.enter(client, 1)).toMatchObject({ error: 'tenant_concurrency' });
    if ('error' in first) throw new Error(first.error);
    await first.release();
    expect(await quotas.enter(client, 4)).toMatchObject({ error: 'tenant_tokens', retryMs: 20000 });
    const second = await quotas.enter(client, 2);
    if ('error' in second) throw new Error(second.error);
    await second.release();
    expect(await quotas.enter(client, 1)).toMatchObject({ error: 'tenant_rate' });
    clock.mockReturnValue(1000);
    expect(await quotas.enter(client, 1)).toMatchObject({ error: 'tenant_tokens' });
    clock.mockReturnValue(10001);
    expect(await quotas.enter(client, 1)).toHaveProperty('release');
  });
});

describe('bounded retries', () => {
  async function run(status: number) {
    const calls: string[] = [];
    vi.stubGlobal('fetch', async (url: string, options: RequestInit) => {
      calls.push(url);
      const batch = JSON.parse(String(options.body));
      if (calls.length === 1) return new Response('{}', { status });
      return Response.json({
        batch_id: batch.batch_id,
        batch_size: 1,
        model: 'stub',
        queue_wait_ms: 0,
        inference_ms: 5,
        outputs: [{ id: batch.inputs[0].id, result: { label: 'ok', tokens: 1, model: 'stub', score: 1 } }],
      });
    });
    const g = await buildGateway(
      { logLevel: 'silent', exposeMeta: true, modelMode: 'stub', batch: { windowMs: 0 } },
      { clusterEnv },
    );
    try {
      const r = await g.app.inject({ method: 'POST', url: '/infer', payload: { text: 'good' } });
      return {
        calls,
        status: r.statusCode,
        body: r.json(),
        metrics: (await g.app.inject('/metrics')).json(),
      };
    } finally {
      await g.app.close();
    }
  }
  it.each([200, 429, 503])(
    'retries invalid or transient responses (%i) on a different replica',
    async (status) => {
      const outcome = await run(status);
      expect(outcome.status).toBe(200);
      expect(new Set(outcome.calls).size).toBe(2);
      expect(outcome.body.meta.backend.attempts).toBe(2);
      expect(outcome.metrics.model_backend).toMatchObject({ calls: 2, failures: 1, successes: 1 });
    },
  );
  it('does not retry non-transient client errors', async () => {
    expect((await run(400)).calls).toHaveLength(1);
  });
  it('caps retries when every peer fails', async () => {
    const fetch = vi.fn(async () => new Response('{}', { status: 500 }));
    vi.stubGlobal('fetch', fetch);
    const g = await buildGateway({ logLevel: 'silent', modelMode: 'stub' }, { clusterEnv });
    try {
      const res = await g.pipeline.handle('x', 'id');
      expect(res.status).toBe(502);
      expect(fetch).toHaveBeenCalledTimes(2);
      expect(g.cache.size).toBe(0);
    } finally {
      await g.app.close();
    }
  });
});
