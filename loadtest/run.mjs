// Run only against a dedicated demo environment. Resetting metrics and cache is destructive.
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { setTimeout as sleep } from 'node:timers/promises';
import { parseArgs } from 'node:util';
import { PARAPHRASE_PAIRS, TRAP_PAIRS, uniqueText } from './scenarios.mjs';

const gateway = process.env.GATEWAY_URL ?? 'http://localhost:8080';
const backend = process.env.BACKEND_URL ?? 'http://localhost:8081';
const { values } = parseArgs({
  options: {
    phase: { type: 'string', default: 'all' },
    requests: { type: 'string', default: '320' },
    concurrency: { type: 'string', default: '32' },
    rounds: { type: 'string', default: '1' },
    rate: { type: 'string', default: '60' },
    target: { type: 'string', default: '250' },
  },
});
const phase = values.phase;
const count = Number(values.requests),
  concurrency = Number(values.concurrency),
  rounds = Number(values.rounds);
const rate = Number(values.rate),
  target = Number(values.target);
assert.ok(
  [count, concurrency, rounds, rate, target].every((n) => Number.isSafeInteger(n) && n > 0),
  'Use positive integers',
);
const round = (n) => Number(n.toFixed(1));
async function request(path, body, base = gateway) {
  const res = await fetch(base + path, {
    method: body ? 'POST' : 'GET',
    headers: body ? { 'content-type': 'application/json' } : {},
    body: body ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(150000),
  });
  const data = await res.json();
  if (path !== '/infer') {
    assert.ok(res.ok, 'Demo control unavailable: ' + path + ' (' + res.status + ')');
    assert.deepEqual(data.rejected ?? {}, {});
  }
  return { status: res.status, data };
}
const control = async (path, body, base) => (await request(path, body, base)).data;
const admin = (patch) => control('/admin/config', patch);
const reset = () => control('/admin/metrics/reset', {});
const clear = () => control('/admin/cache/clear', {});
const metrics = () => control('/metrics');
const fault = (mode, duration_ms = 0) =>
  control('/admin/fault', { mode, duration_ms, error_rate: 1 }, backend);
async function infer(text, expected = 200) {
  const { status, data } = await request('/infer', { text });
  assert.equal(status, expected, JSON.stringify(data));
  if (expected === 200) assert.ok(data.result?.label);
  return data;
}

function restoreConfig(c) {
  return {
    batch_window_ms: c.batch.windowMs,
    batch_max_size: c.batch.maxSize,
    batch_max_queue: c.batch.maxQueueDepth,
    batch_max_concurrent: c.batch.maxConcurrentBatches,
    batch_adaptive: c.batch.adaptive,
    cache_enabled: c.cache.enabled,
    cache_ttl_ms: c.cache.ttlMs,
    breaker_latency_threshold_ms: c.breaker.latencyThresholdMs,
    breaker_failure_threshold: c.breaker.failureThreshold,
    breaker_cooldown_ms: c.breaker.cooldownMs,
    model_timeout_ms: c.modelTimeoutMs,
  };
}

async function load(n, clients, arrivalRate = 0) {
  let i = 0;
  const lat = [],
    statuses = {};
  const start = performance.now();
  async function one(index, scheduled) {
    const text =
      arrivalRate && index % 10 === 0
        ? uniqueText(index) + ' This is a detailed review.'.repeat(24)
        : uniqueText(index);
    const began = scheduled ?? performance.now();
    let code = 0;
    try {
      const { data, status } = await request('/infer', { text });
      code = status;
      if (status === 200 && data.result?.label) lat.push(performance.now() - began);
    } catch {
      /* count transport failures under status 0 */
    }
    statuses[code] = (statuses[code] ?? 0) + 1;
  }
  if (arrivalRate) {
    const pending = [];
    for (; i < n; i++) {
      // Bursts of four, independently of outstanding work. Include any generator lag.
      const scheduled = start + (Math.floor(i / 4) * 4000) / arrivalRate;
      if (scheduled > performance.now()) await sleep(scheduled - performance.now());
      pending.push(one(i, scheduled));
    }
    await Promise.all(pending);
  } else {
    await Promise.all(
      Array.from({ length: clients }, async () => {
        while (i < n) await one(i++);
      }),
    );
  }
  const seconds = (performance.now() - start) / 1000;
  lat.sort((a, b) => a - b);
  const p = (q) => (lat.length ? round(lat[Math.ceil(q * lat.length) - 1]) : null);
  const m = await metrics();
  return {
    n,
    ok: lat.length,
    statuses,
    attempted_rps: round(n / seconds),
    success_rps: round(lat.length / seconds),
    target_ms: target,
    on_time_rps: round(lat.filter((t) => t <= target).length / seconds),
    p50: p(0.5),
    p95: p(0.95),
    p99: p(0.99),
    backend_calls: m.model_backend.calls,
    items: m.model_backend.items,
    avg_batch: m.batching.avg_batch_size,
    input_tokens: m.batching.input_tokens,
    padded_tokens: m.batching.padded_tokens,
  };
}
const modes = [
  { name: 'off', batch_adaptive: false, batch_max_size: 1, batch_window_ms: 0 },
  { name: 'fixed50', batch_adaptive: false, batch_max_size: 32, batch_window_ms: 50 },
  { name: 'fixed5', batch_adaptive: false, batch_max_size: 32, batch_window_ms: 5 },
  { name: 'adaptive', batch_adaptive: true, batch_max_size: 32, batch_window_ms: 20 },
];
async function benchmark(matrix = false) {
  await admin({
    cache_enabled: false,
    batch_max_concurrent: 4,
    breaker_latency_threshold_ms: 120000,
    model_timeout_ms: 120000,
  });
  const runs = [];
  const workloads = matrix
    ? [
        [1, 30],
        [8, 96],
        [32, 320],
      ]
    : [[concurrency, count]];
  for (let repeat = 0; repeat < rounds; repeat++) {
    for (const [clients, n] of workloads) {
      for (let j = 0; j < modes.length; j++) {
        const { name, ...config } = modes[(j + repeat) % modes.length];
        await admin(config);
        await reset();
        const sample = { clients, round: repeat + 1, mode: name, ...(await load(n, clients)) };
        console.log(JSON.stringify(sample));
        runs.push(sample);
        assert.equal(sample.ok, n, 'An error invalidated the comparison');
        assert.equal(sample.items, n, 'Unexpected reuse in batching benchmark');
      }
    }
  }
  return runs;
}
async function mixed() {
  await admin({ cache_enabled: false, batch_max_size: 32, batch_window_ms: 20, batch_adaptive: true });
  await reset();
  const sample = await load(count, 0, rate);
  console.log('Mixed-length burst traffic', sample);
  assert.equal(sample.ok, count, 'Mixed workload had unsuccessful requests');
  return sample;
}
async function cache() {
  await admin({ cache_enabled: true });
  await clear();
  await reset();
  const examples = [...PARAPHRASE_PAIRS, ...TRAP_PAIRS];
  for (const [seed, query] of examples) {
    await clear();
    const first = await infer(seed);
    assert.equal(first.meta.source, 'model');
    const repeat = await infer(seed);
    assert.equal(repeat.meta.source, 'cache');
    assert.deepEqual(repeat.result, first.result);
    const second = await infer(query);
    assert.equal(second.meta.source, 'model');
    const fresh = await control('/infer', { inputs: [{ id: 'reference', text: query }] }, backend);
    assert.equal(second.result.label, fresh.outputs[0].result.label);
  }
  const m = await metrics();
  assert.equal(m.requests.served_by.cache, examples.length);
  assert.equal(m.model_backend.items, 2 * examples.length);
  console.log('Exact repeats and shadow evaluation', m.semantic_cache);
  return m.semantic_cache;
}
async function breaker(config) {
  assert.equal(
    (await control('/admin/fault', undefined, backend)).active,
    false,
    'Existing fault must expire first',
  );
  await admin({
    cache_enabled: true,
    cache_ttl_ms: 1000,
    breaker_failure_threshold: 3,
    breaker_cooldown_ms: 800,
  });
  await clear();
  await reset();
  const seed = 'This product is excellent.';
  await infer(seed);
  await sleep(1050);
  const timeline = [];
  const capture = async () => {
    const state = (await metrics()).circuit_breaker.state;
    if (state !== timeline.at(-1)) timeline.push(state);
    return state;
  };
  await capture();
  try {
    await fault('error', 10000);
    for (let i = 0; i < 3; i++) await infer('failure ' + i, 502);
    assert.equal(await capture(), 'open');
    assert.equal((await request('/infer', { text: seed + '!' })).status, 503);
    const stale = await infer(seed, config.cache.serveStaleWhenOpen ? 200 : 503);
    if (config.cache.serveStaleWhenOpen) assert.equal(stale.stale, true);
    await sleep(830);
    assert.equal(await capture(), 'half_open');
    for (let i = 0; i < 100; i++) {
      const { status } = await request('/infer', { text: 'probe ' + i });
      assert.ok([502, 503].includes(status));
      if (status === 502) break;
    }
    assert.equal(await capture(), 'open');
  } finally {
    await fault('none');
  }
  await sleep(830);
  assert.equal(await capture(), 'half_open');
  for (let i = 0; i < 200; i++) {
    const { status } = await request('/infer', { text: 'healed ' + i });
    assert.ok([200, 503].includes(status));
    if ((await capture()) === 'closed') break;
  }
  assert.equal(await capture(), 'closed');
  const m = await metrics();
  assert.equal(m.circuit_breaker.trip_count, 2);
  assert.equal(
    m.requests.total,
    [...Object.values(m.requests.served_by), ...Object.values(m.requests.errors)].reduce((a, b) => a + b, 0),
  );
  console.log('Recovery', timeline, m.requests);
  return { timeline, requests: m.requests, breaker: m.circuit_breaker };
}

const phases = { batching: () => benchmark(), matrix: () => benchmark(true), mixed, cache, breaker };
assert.ok(phase === 'all' || Object.hasOwn(phases, phase), 'Unknown phase');
const config = await control('/admin/config');
assert.ok(config.exposeMeta, 'Enable EXPOSE_META for the demo');
const restore = restoreConfig(config);
const results = {
  started_at: new Date().toISOString(),
  node: process.version,
  model: (await control('/healthz', undefined, backend)).model,
  revision: config.modelMode === 'real' ? config.modelRevision : undefined,
  parameters: values,
  modes,
};
try {
  await admin({ cache_enabled: false });
  const warm = await load(32, 8);
  assert.equal(warm.ok, 32, 'Warm-up failed');
} finally {
  await admin(restore);
}
for (const name of phase === 'all' ? ['batching', 'cache', 'breaker', 'mixed'] : [phase]) {
  try {
    results[name] = await phases[name](config);
  } finally {
    await admin(restore);
  }
}
assert.deepEqual(restoreConfig(await control('/admin/config')), restore);
const dir = new URL('./results/', import.meta.url);
await mkdir(dir, { recursive: true });
const path = new URL('run-' + new Date().toISOString().replace(/[:.]/g, '-') + '.json', dir);
await writeFile(path, JSON.stringify(results, null, 2) + '\n');
console.log('Report', path.pathname);
