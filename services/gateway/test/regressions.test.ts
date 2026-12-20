import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import Fastify from 'fastify';
import { buildGateway, type BuiltGateway } from '../src/server.js';
import type { InferenceInput } from '../src/types.js';

let gateway: BuiltGateway;
let fake: ReturnType<typeof Fastify>;
let calls: InferenceInput[][];
let mode: 'ok' | 'missing' | 'invalid' | 'duplicate' | 'wrong-batch' | 'unknown';
let delay: number;
const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));
const send = async (text: string, id = 'trace') =>
  (
    await gateway.app.inject({
      method: 'POST',
      url: '/infer',
      headers: { 'x-request-id': id },
      payload: { text },
    })
  ).json();
beforeEach(async () => {
  calls = [];
  mode = 'ok';
  delay = 0;
  fake = Fastify();
  fake.post('/infer', async (req) => {
    const { inputs, batch_id } = req.body as { inputs: InferenceInput[]; batch_id: string };
    calls.push(inputs);
    await wait(delay);
    const outputs = inputs
      .map((i) => ({ id: i.id, result: { model: 'test', label: i.text, score: 0.8, tokens: 1 } }))
      .reverse();
    if (mode === 'missing') outputs.pop();
    if (mode === 'invalid') outputs[0]!.result.score = 3;
    if (mode === 'duplicate') outputs[0]!.id = outputs[1]!.id;
    if (mode === 'unknown') outputs[0]!.id = 'unknown-id';
    return {
      outputs,
      batch_id: mode === 'wrong-batch' ? 'wrong' : batch_id,
      batch_size: inputs.length,
      model: 'test',
      inference_ms: 1,
      queue_wait_ms: 0,
    };
  });
  gateway = await buildGateway({
    logLevel: 'silent',
    modelMode: 'stub',
    modelBackendUrl: await fake.listen({ host: '127.0.0.1', port: 0 }),
    cache: { mode: 'exact' },
    batch: { windowMs: 20, adaptive: false },
    exposeMeta: true,
    adminEnabled: false,
    breaker: { halfOpenRatio: 1, halfOpenSuccessesToClose: 1, cooldownMs: 1000 },
  });
});
afterEach(async () => {
  await gateway.app.close();
  await fake.close();
});

describe('HTTP isolation and validation', () => {
  it('maps reversed outputs by unique internal IDs even when client IDs collide', async () => {
    const pair = await Promise.all([send('positive'), send('negative')]);
    expect(calls).toHaveLength(1);
    expect(new Set(calls[0]!.map((i) => i.id)).size).toBe(2);
    expect(pair.map((r) => r.id)).toEqual(['trace', 'trace']);
    expect(pair.map((r) => r.result.label)).toEqual(['positive', 'negative']);
    expect((await send('positive')).result.label).toBe('positive');
    expect((await send('negative')).result.label).toBe('negative');
    expect(calls.length).toBe(1);
  });
  it.each(['missing', 'invalid', 'duplicate', 'wrong-batch', 'unknown'] as const)(
    'isolates %s outputs',
    async (malformed) => {
      mode = malformed;
      const rs = await Promise.all([send('first'), send('second')]);
      expect(rs.map((r) => r.error)).toEqual(['model_backend_error', 'model_backend_error']);
      expect(gateway.cache.size).toBe(0);
      expect(gateway.breaker.snapshot().counters).toMatchObject({ successes: 0, failures: 1 });
    },
  );
  it('trips after three malformed responses and rejects a malformed recovery probe', async () => {
    mode = 'missing';
    for (let i = 0; i < 3; i++) expect((await send('invalid')).error).toBe('model_backend_error');
    expect(gateway.breaker.currentState()).toBe('open');
    expect(gateway.breaker.snapshot().counters).toMatchObject({ successes: 0, failures: 3 });
    expect(gateway.metrics.backendCalls.value).toBe(3);
    gateway.cfg.breaker.cooldownMs = 10;
    await wait(15);
    expect((await send('probe')).error).toBe('model_backend_error');
    expect(gateway.breaker.snapshot().trip_count).toBe(2);
    expect(gateway.breaker.snapshot().counters).toMatchObject({
      successes: 0,
      failures: 4,
      probeFailures: 1,
    });
  });
  it('coalesces concurrent cold inputs, preserving per-caller response IDs', async () => {
    const rs = await Promise.all(Array.from({ length: 32 }, (_, i) => send('hello', 'trace' + i)));
    expect(new Set(rs.map((r) => r.id)).size).toBe(32);
    expect(calls.flat()).toHaveLength(1);
    expect(gateway.metrics.coalesced.value).toBe(31);
    expect(gateway.pipeline.flights.size).toBe(0);
  });
  it('cleans failed flights and accepts retries', async () => {
    mode = 'missing';
    expect((await Promise.all([send('a'), send('a')])).every((r) => r.error)).toBe(true);
    mode = 'ok';
    expect((await send('a')).result.label).toBe('a');
    expect(calls.flat()).toHaveLength(2);
  });
  it('keeps work alive for followers after leader expiry or abort', async () => {
    delay = 70;
    const leader = gateway.pipeline.handle('budget', 'short', undefined, 20);
    const follower = gateway.pipeline.handle('budget', 'long', undefined, 1000);
    expect((await leader).status).toBe(504);
    expect((await follower).status).toBe(200);
    const abort = new AbortController();
    const first = gateway.pipeline.handle('abort', 'first', abort.signal);
    const second = gateway.pipeline.handle('abort', 'second');
    abort.abort();
    expect((await first).status).toBe(499);
    expect((await second).status).toBe(200);
    expect(calls.flat()).toHaveLength(2);
  });
  it('isolates cancellation across different items sharing a dispatched batch', async () => {
    delay = 120;
    const abort = new AbortController();
    const first = gateway.pipeline.handle('first', 'a', abort.signal);
    const second = gateway.pipeline.handle('second', 'b');
    await vi.waitFor(() => expect(calls.length).toBe(1), { interval: 5 });
    abort.abort();
    expect((await first).status).toBe(499);
    expect((await second).status).toBe(200);
    expect(gateway.cache.size).toBe(1);
    expect(gateway.metrics.backendSuccesses.value).toBe(1);
  });
  it('does not let results from a cleared generation repopulate the cache', async () => {
    const pending = gateway.pipeline.handle('a', 'x');
    gateway.cache.clear();
    await pending;
    expect(gateway.cache.size).toBe(0);
  });
  it('has no default administrative routes and validates timeout headers', async () => {
    expect((await gateway.app.inject('/admin/config')).statusCode).toBe(404);
    expect(
      (
        await gateway.app.inject({
          method: 'POST',
          url: '/infer',
          headers: { 'x-request-timeout-ms': '0' },
          payload: { text: 'a' },
        })
      ).statusCode,
    ).toBe(400);
  });
});
