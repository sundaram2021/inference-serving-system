import { describe, expect, it, vi, afterEach } from 'vitest';
import { buildGateway } from '../src/server.js';
import { LatencyTracker } from '../src/metrics/registry.js';

afterEach(() => vi.unstubAllGlobals());
describe('operational endpoints', () => {
  it('keeps true cumulative buckets beyond reservoir rollover and resets atomically', () => {
    const tracker = new LatencyTracker(2);
    for (const ms of [1, 5, 250, 251, 160000]) tracker.record(ms);
    const hist = tracker.histogram();
    expect(hist.count).toBe(5);
    expect(hist.seconds).toBeCloseTo(160.507);
    expect(hist.buckets.find((b) => b.le === '0.25')?.count).toBe(3);
    expect(hist.buckets.at(-1)).toEqual({ le: '+Inf', count: 5 });
    tracker.reset();
    expect(tracker.histogram().buckets.every((b) => b.count === 0)).toBe(true);
  });
  it('keeps liveness independent from readiness and checks active versions only', async () => {
    const gateway = await buildGateway(
      { modelMode: 'stub', logLevel: 'silent' },
      {
        clusterEnv: {
          MODEL_REGISTRY: JSON.stringify({
            stable: 'v1',
            versions: [
              {
                name: 'v1',
                replicas: [
                  { id: 'a', url: 'http://a' },
                  { id: 'b', url: 'http://b' },
                ],
              },
              { name: 'v2', replicas: [{ id: 'c', url: 'http://unused' }] },
            ],
          }),
        },
      },
    );
    const fetch = vi.fn(async (url: string) =>
      Response.json({ status: 'ok', mode: url === 'http://b/healthz' ? 'stub' : 'real' }),
    );
    vi.stubGlobal('fetch', fetch);
    try {
      expect((await gateway.app.inject('/readyz')).statusCode).toBe(200);
      expect(fetch).toHaveBeenCalledTimes(2);
      fetch.mockRejectedValue(new Error('unreachable'));
      expect((await gateway.app.inject('/readyz')).statusCode).toBe(503);
      expect((await gateway.app.inject('/healthz')).statusCode).toBe(200);
      expect(gateway.metrics.backendCalls.value).toBe(0);
    } finally {
      await gateway.app.close();
    }
  });
  it('exports bounded labels without exposing request text or credentials and preserves JSON', async () => {
    const key = 'private-tenant-credential';
    const gateway = await buildGateway(
      { modelMode: 'stub', logLevel: 'silent' },
      {
        clusterEnv: {
          TENANTS_JSON: JSON.stringify([
            {
              id: 'private-user',
              apiKey: key,
              burst: 2,
              rps: 1,
              maxInFlight: 1,
              maxTokens: 8,
              tokensPerMinute: 10,
            },
          ]),
        },
      },
    );
    try {
      const r = await gateway.app.inject({
        method: 'POST',
        url: '/infer',
        payload: { text: 'sensitive text' },
        headers: { 'x-request-id': 'private-trace' },
      });
      expect(r.statusCode).toBe(401);
      const scrape = await gateway.app.inject('/metrics/prometheus');
      expect(scrape.headers['content-type']).toContain('text/plain');
      expect(scrape.body).toContain('inference_http_responses_total{status="401"} 1');
      expect(scrape.body).toContain('inference_http_request_duration_seconds_count 1');
      expect(scrape.body).toContain('inference_queue_duration_seconds_bucket{le="+Inf"} 0');
      for (const value of [key, 'sensitive text', 'private-user', 'private-trace'])
        expect(scrape.body).not.toContain(value);
      expect((await gateway.app.inject('/metrics')).json().quotas.unauthorized).toBe(1);
    } finally {
      await gateway.app.close();
    }
  });
});
