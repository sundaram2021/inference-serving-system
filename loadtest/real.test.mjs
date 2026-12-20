// Run after make build. Only loopback ports are opened. Faults affect this fixture alone.
import assert from 'node:assert/strict';
import { after, before, test } from 'node:test';
import { setTimeout as sleep } from 'node:timers/promises';
import { buildBackend } from '../services/model-backend/dist/server.js';
import { buildGateway } from '../services/gateway/dist/server.js';

let backend, gw, backendUrl, url;
const listen = (app) => app.listen({ host: '127.0.0.1', port: 0 });
const get = async (path) => (await fetch(url + path)).json();
const health = async () => (await fetch(backendUrl + '/healthz')).json();
const metrics = () => get('/metrics');
async function eventually(check) {
  for (let i = 0; i < 200; i++) {
    if (await check()) return;
    await sleep(10);
  }
  assert.fail('condition did not become true');
}
async function post(path, body, base = url, headers = {}, signal) {
  const res = await fetch(base + path, {
    method: 'POST',
    signal,
    headers: { 'content-type': 'application/json', ...headers },
    body: JSON.stringify(body),
  });
  return { status: res.status, body: await res.json(), headers: res.headers };
}
async function ok(path, body, base = url) {
  const r = await post(path, body, base);
  assert.equal(r.status, 200, JSON.stringify(r.body));
  return r.body;
}
const infer = (text, headers, signal) => post('/infer', { text }, url, headers, signal);
const fault = (mode, extra = 0) =>
  ok('/admin/fault', { mode, duration_ms: 10000, extra_latency_ms: extra }, backendUrl);
const clear = () => ok('/admin/cache/clear', {});
before(async () => {
  backend = await buildBackend({ mode: 'real', logLevel: 'silent', faultEnabled: true });
  backendUrl = await listen(backend.app);
  gw = await buildGateway({
    modelMode: 'real',
    modelBackendUrl: backendUrl,
    logLevel: 'silent',
    exposeMeta: true,
    adminEnabled: true,
    cache: {
      enabled: true,
      mode: 'shadow',
      serveStaleWhenOpen: true,
      similarityThreshold: 0.9,
      ttlMs: 300000,
    },
    embedding: { provider: 'transformers', allowFallback: false, windowMs: 8 },
    batch: {
      adaptive: true,
      maxPaddedTokens: 1024,
      maxSize: 32,
      windowMs: 5,
      maxConcurrentBatches: 4,
      maxQueueDepth: 500,
    },
    breaker: {
      failureThreshold: 3,
      halfOpenRatio: 1,
      halfOpenSuccessesToClose: 2,
      cooldownMs: 500,
      latencyThresholdMs: 5000,
    },
  });
  url = await listen(gw.app);
});
after(async () => {
  await gw?.app.close();
  await backend?.app.close();
});

test('real ONNX labels survive repeated correlation IDs and cache replay', async () => {
  assert.equal((await health()).mode, 'real');
  assert.match((await metrics()).embedder.name, /MiniLM/);
  await ok('/admin/config', { batch_adaptive: false, batch_window_ms: 80 });
  const pair = ['I love the app', 'I hate the app'];
  const results = await Promise.all(pair.map((text) => infer(text, { 'x-request-id': 'trace' })));
  assert.equal(results[0].body.meta.batch.id, results[1].body.meta.batch.id);
  assert.deepEqual(
    results.map((r) => r.body.result.label),
    ['positive', 'negative'],
  );
  assert.deepEqual(
    results.map((r) => r.body.id),
    ['trace', 'trace'],
  );
  for (const [i, text] of pair.entries()) {
    const { body } = await infer(text);
    assert.equal(body.meta.source, 'cache');
    assert.deepEqual(body.result, results[i].body.result);
    assert.equal('matched_key' in body.meta.cache, false);
  }
  await ok('/admin/config', { batch_adaptive: true, batch_window_ms: 5 });
});

test('real MiniLM near hits are evaluated against fresh labels including negation and polarity flips', async () => {
  const before = (await metrics()).semantic_cache.shadow.disagreements;
  for (const [a, b] of [
    [
      'Overall, I am satisfied with the quality of this product.',
      'Overall, I am not satisfied with the quality of this product.',
    ],
    [
      'I had a good experience using the app to track my order last week.',
      'I had a bad experience using the app to track my order last week.',
    ],
  ]) {
    await clear();
    assert.equal((await infer(a)).body.result.label, 'positive');
    const { body } = await infer(b);
    assert.equal(body.meta.source, 'model');
    assert.equal(body.result.label, 'negative');
    assert.ok(body.meta.cache.shadow.similarity > 0.9);
    assert.equal(body.meta.cache.shadow.label_agrees, false);
    const direct = await ok('/infer', { inputs: [{ id: 'direct', text: b }] }, backendUrl);
    assert.deepEqual(body.result, direct.outputs[0].result);
  }
  assert.equal((await metrics()).semantic_cache.shadow.disagreements - before, 2);
});

test('32 cold duplicates compute one item, then 100 warm requests bypass both models', async () => {
  await clear();
  await ok('/admin/metrics/reset', {});
  const text = 'This is fantastic!';
  const initial = (await health()).stats.items;
  const burst = await Promise.all(Array.from({ length: 32 }, () => infer(text)));
  assert.equal(new Set(burst.map((r) => r.body.id)).size, 32);
  assert.ok(burst.every((r) => r.status === 200 && r.body.result.label === 'positive'));
  const warm = [];
  for (let i = 0; i < 100; i++) {
    const start = performance.now();
    const r = await infer(text);
    warm.push(performance.now() - start);
    assert.equal(r.body.meta.source, 'cache');
    assert.equal(r.body.meta.latency.embed_ms, 0);
  }
  const m = await metrics();
  assert.equal(m.model_backend.items, 1);
  assert.equal(m.latency_ms.embedding.count, 1);
  assert.equal((await health()).stats.items - initial, 1);
  assert.ok(m.requests.coalesced > 0);
  warm.sort((a, b) => a - b);
  console.log({
    coalesced: m.requests.coalesced,
    items: m.model_backend.items,
    embeddings: m.latency_ms.embedding.count,
    warm_p50_ms: warm[49].toFixed(2),
    warm_p95_ms: warm[94].toFixed(2),
  });
});

test('real tokenizer separates lengths and bounds padded tokens including truncated inputs', async () => {
  await ok('/admin/config', { cache_enabled: false, batch_adaptive: false, batch_window_ms: 80 });
  const texts = [
    'short',
    'another short input',
    'good '.repeat(600),
    'bad '.repeat(550),
    'ordinary '.repeat(520),
  ];
  const rs = await Promise.all(texts.map((t) => infer(t)));
  for (const r of rs) {
    assert.equal(r.status, 200);
    assert.ok(r.body.result.tokens * r.body.meta.batch.size <= 1024);
  }
  assert.equal(rs[0].body.result.tokens, 3);
  assert.equal(rs[2].body.result.tokens, 512);
  assert.notEqual(rs[0].body.meta.batch.id, rs[2].body.meta.batch.id);
  assert.notEqual(rs[2].body.meta.batch.id, rs[4].body.meta.batch.id);
  assert.equal(rs[2].body.meta.batch.size, 2);
  gw.cfg.batch.maxPaddedTokens = 10;
  assert.equal((await infer('too many words '.repeat(5))).status, 413);
  gw.cfg.batch.maxPaddedTokens = 1024;
  await ok('/admin/config', { cache_enabled: true, batch_adaptive: true, batch_window_ms: 5 });
});

test('independent subscriber deadlines and aborts do not cancel the surviving caller', async () => {
  await fault('slow', 250);
  try {
    const initial = (await health()).stats.items;
    const text = 'I like the service today.';
    const short = infer(text, { 'x-request-timeout-ms': '80' });
    const survivor = infer(text);
    const c = new AbortController();
    const aborted = assert.rejects(infer(text, {}, c.signal), { name: 'AbortError' });
    await sleep(20);
    c.abort();
    await aborted;
    assert.equal((await short).status, 504);
    assert.equal((await survivor).status, 200);
    assert.equal((await health()).stats.items - initial, 1);
    await eventually(async () => (await metrics()).requests.errors['499_cancelled'] >= 1);
  } finally {
    await fault('none');
  }
});

test('queued deadline, overload, disconnect and device wait cancellation leave no orphan work', async () => {
  await ok('/admin/config', {
    cache_enabled: false,
    batch_max_concurrent: 1,
    batch_max_size: 1,
    batch_max_queue: 1,
  });
  await fault('slow', 600);
  try {
    const initial = (await health()).stats.items;
    const first = infer('occupied device');
    await eventually(async () => (await metrics()).batching.live.inFlight === 1);
    const pending = infer('pending short request', { 'x-request-timeout-ms': '160' });
    await eventually(async () => (await metrics()).batching.live.queueDepth === 1);
    assert.equal((await infer('overloaded request')).status, 429);
    assert.equal((await pending).status, 504);
    const c = new AbortController();
    const aborted = assert.rejects(infer('no one waiting', {}, c.signal), { name: 'AbortError' });
    await eventually(async () => (await metrics()).batching.live.queueDepth === 1);
    c.abort();
    await aborted;
    await eventually(async () => (await metrics()).batching.live.queueDepth === 0);
    await ok('/admin/config', { batch_max_concurrent: 2 });
    const expiring = infer('queued on the device', { 'x-request-timeout-ms': '140' });
    await eventually(async () => (await health()).queue_depth === 1);
    assert.equal((await expiring).status, 504);
    await eventually(async () => (await health()).queue_depth === 0);
    assert.equal((await first).status, 200);
    assert.equal((await health()).stats.items - initial, 1);
    assert.equal((await metrics()).circuit_breaker.consecutive_failures, 0);
  } finally {
    await fault('none');
    await ok('/admin/config', {
      batch_max_concurrent: 4,
      batch_max_size: 32,
      batch_max_queue: 500,
      cache_enabled: true,
    });
  }
});

test('outage uses bounded exact stale fallback only after opening, then probes recover and counters reconcile', async () => {
  await clear();
  await ok('/admin/metrics/reset', {});
  await ok('/admin/config', { cache_ttl_ms: 1000 });
  const text = 'An excellent product with very helpful support.';
  await infer(text);
  await sleep(1050);
  await fault('error');
  try {
    for (const t of [text, 'unavailable A', 'unavailable B']) assert.equal((await infer(t)).status, 502);
    assert.equal((await metrics()).circuit_breaker.state, 'open');
    gw.cfg.exposeMeta = false;
    const stale = await infer(text);
    assert.equal(stale.status, 200);
    assert.equal(stale.body.stale, true);
    assert.equal(stale.headers.get('x-inference-degraded'), 'true');
    assert.equal(stale.body.meta, undefined);
    assert.equal((await infer(text + '!')).status, 503);
  } finally {
    gw.cfg.exposeMeta = true;
    await fault('none');
  }
  await sleep(525);
  for (const t of ['recovery one', 'recovery two']) {
    const probe = await infer(t);
    assert.equal(probe.status, 200);
    assert.equal(probe.body.meta.probe, true);
  }
  const m = await metrics();
  assert.equal(m.circuit_breaker.state, 'closed');
  assert.equal(m.requests.served_by.cache_degraded, 1);
  assert.equal(m.requests.served_by.cache, 0);
  assert.equal(
    m.requests.total,
    Object.values({ ...m.requests.errors, ...m.requests.served_by }).reduce((x, y) => x + y, 0),
  );
  assert.equal(
    m.model_backend.calls,
    m.model_backend.successes + m.model_backend.failures + m.model_backend.cancelled,
  );
  assert.equal(m.latency_ms.embedding.count, 6);
  console.log({ outcomes: m.requests, backend: m.model_backend });
});

test('exact-only deployment bypasses MiniLM and omits debug data and admin routes', async () => {
  const production = await buildGateway({
    logLevel: 'silent',
    modelMode: 'real',
    modelBackendUrl: backendUrl,
    cache: { enabled: true, mode: 'exact' },
    exposeMeta: false,
    adminEnabled: false,
  });
  const local = await listen(production.app);
  try {
    const input = { text: 'Overall, I am not satisfied with the quality of this product.' };
    const first = await ok('/infer', input, local);
    const repeated = await ok('/infer', input, local);
    assert.equal(first.result.label, 'negative');
    assert.deepEqual(repeated.result, first.result);
    assert.notEqual(first.id, repeated.id);
    assert.deepEqual(Object.keys(first).sort(), ['id', 'result']);
    assert.equal((await fetch(local + '/admin/config')).status, 404);
    const m = await (await fetch(local + '/metrics')).json();
    assert.equal(m.embedder.name, 'disabled');
    assert.equal(m.requests.served_by.cache, 1);
    assert.equal(m.model_backend.items, 1);
  } finally {
    await production.app.close();
  }
});
