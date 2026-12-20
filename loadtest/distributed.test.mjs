import { report } from './incident.mjs';
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { before, after, test } from 'node:test';
import { setTimeout as sleep } from 'node:timers/promises';
import { ClusterFixture, eventually } from './cluster.mjs';

const stable = 'Xenova/distilbert-base-uncased-finetuned-sst-2-english';
const candidate = 'onnx-community/distilbert-base-uncased-finetuned-sst-2-english-ONNX';
const revision = 'fd49941c1b822846cb14970cdf430a7cfbe0f5b9';
const fixture = new ClusterFixture();
const rolloutKey = randomUUID();
const tenants = ['main', 'other', 'limited', 'metered'].map((id) => ({
  id,
  apiKey: randomUUID(),
  rps: 1000,
  burst: 1000,
  maxInFlight: 100,
  maxTokens: 512,
  tokensPerMinute: 100000,
}));
Object.assign(tenants[1], { maxInFlight: 1 });
Object.assign(tenants[2], { rps: 1, burst: 1, maxTokens: 6 });
Object.assign(tenants[3], { maxTokens: 5, tokensPerMinute: 5 });
const models = {};
let redis, a, b, green, settings;
const startModel = (env = {}, port) =>
  fixture.service('model-backend', { ONNX_THREADS: '2', FAULT_INJECTION_ENABLED: 'true', ...env }, port);
const startGateway = (overrides = {}) => fixture.service('gateway', { ...settings, ...overrides });
async function http(service, path, body, headers = {}, method = body ? 'POST' : 'GET') {
  const r = await fetch(service.url + path, {
    method,
    headers: { ...(body ? { 'content-type': 'application/json' } : {}), ...headers },
    body: body ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(10000),
  });
  return { status: r.status, body: await r.json(), headers: r.headers };
}
const auth = (token) => ({ authorization: 'Bearer ' + token });
const infer = (service, text, idx = 0, headers = {}) =>
  http(service, '/infer', { text }, { ...(idx === null ? {} : auth(tenants[idx].apiKey)), ...headers });
const metrics = async (service) => (await http(service, '/metrics')).body;
const replicas = async (service) => (await metrics(service)).versions[0].replicas;
const health = async (service) => (await http(service, '/healthz')).body;
const fault = async (service, mode = 'none', delay = 0) =>
  assert.equal(
    (await http(service, '/admin/fault', { mode, duration_ms: 15000, extra_latency_ms: delay })).status,
    200,
  );
const allFaults = (...args) => Promise.all(Object.values(models).map((m) => fault(m, ...args)));
const current = async (g) => (await http(g, '/admin/rollout', undefined, auth(rolloutKey))).body;
const update = (g, body) => http(g, '/admin/rollout', body, auth(rolloutKey), 'PUT');
const synchronized = async (g, generation) =>
  eventually(async () => (await metrics(g)).rollout.generation === generation);
const versionOf = (r) => r.headers.get('x-model-version');
function valid(r, version = 'v1') {
  assert.equal(r.status, 200, JSON.stringify(r.body));
  assert.equal(versionOf(r), version);
  assert.equal(r.body.meta.version, version);
  assert.equal(r.body.result.model, version === 'v1' ? stable : candidate);
  assert.ok(r.body.result.score >= 0.5 && r.body.result.score <= 1);
  return r.body.meta;
}

before(async () => {
  redis = await fixture.redis();
  models.east = await startModel();
  models.west = await startModel();
  green = await startModel({ REAL_MODEL_ID: candidate, REAL_MODEL_REVISION: revision });
  const registry = {
    stable: 'v1',
    versions: [
      { name: 'v1', replicas: Object.entries(models).map(([id, m]) => ({ id, url: m.url })) },
      { name: 'v2', modelId: candidate, revision, replicas: [{ id: 'green', url: green.url }] },
      // A real server returning a different model than the registered revision.
      { name: 'mismatch', modelId: candidate, revision, replicas: [{ id: 'wrong', url: models.east.url }] },
    ],
  };
  settings = {
    MODEL_REGISTRY: JSON.stringify(registry),
    TENANTS_JSON: JSON.stringify(tenants),
    ROLLOUT_TOKEN: rolloutKey,
    REDIS_URL: 'redis://127.0.0.1:' + redis.port,
    REDIS_TIMEOUT_MS: '400',
    CACHE_TTL_MS: '60000',
    BATCH_ADAPTIVE: 'false',
    BATCH_MAX_SIZE: '8',
    BATCH_WINDOW_MS: '25',
    BREAKER_FAILURE_THRESHOLD: '1',
    BREAKER_LATENCY_THRESHOLD_MS: '3000',
    BREAKER_COOLDOWN_MS: '650',
    BREAKER_HALF_OPEN_RATIO: '1',
    BREAKER_HALF_OPEN_SUCCESSES_TO_CLOSE: '2',
    EXPOSE_META: 'true',
    REQUEST_TIMEOUT_MS: '6000',
    MODEL_TIMEOUT_MS: '2500',
  };
  a = await startGateway();
  b = await startGateway();
});
after(() => fixture.close());

test('both real replicas handle simultaneous batches with no dropped or duplicated items', async () => {
  for (const m of [...Object.values(models), green]) assert.equal((await health(m)).mode, 'real');
  assert.equal((await health(green)).revision, revision);
  assert.equal((await http(a, '/readyz')).status, 200);
  const results = await Promise.all(
    Array.from({ length: 32 }, (_, i) => infer(a, 'I ' + (i % 2 ? 'hate' : 'love') + ' this movie ' + i)),
  );
  const serving = new Set();
  for (const [i, r] of results.entries()) {
    serving.add(valid(r).backend.replica);
    assert.equal(r.body.result.label, i % 2 ? 'negative' : 'positive');
  }
  assert.equal(serving.size, 2);
  assert.equal((await metrics(a)).model_backend.items, 32);
  console.log(
    'Stable replicas',
    (await replicas(a)).map((r) => [r.id, r.successes]),
  );
});

test('Redis shares exact predictions while tenant caches, authentication and budgets remain isolated', async () => {
  const text = 'This is a brilliant film.';
  assert.equal((await infer(a, text, null, { 'x-tenant-id': 'main' })).status, 401);
  assert.equal(valid(await infer(a, text)).source, 'model');
  assert.equal(valid(await infer(b, text)).source, 'cache');
  assert.equal((await metrics(b)).model_backend.calls, 0);
  assert.equal((await metrics(b)).shared_cache.hits, 1);
  assert.equal(valid(await infer(b, text, 1)).source, 'model');
  assert.equal((await infer(a, 'my large input exceeds a six token allowance', 2)).status, 413);
  valid(await infer(a, 'great', 2));
  const rate = await infer(b, 'great', 2);
  assert.equal(rate.status, 429);
  assert.equal(rate.body.error, 'tenant_rate');
  assert.ok(rate.headers.has('retry-after'));
  valid(await infer(a, 'good', 3));
  assert.equal((await infer(b, 'bad', 3)).body.error, 'tenant_tokens');
  await allFaults('slow', 350);
  try {
    const pending = infer(a, 'I love this story.', 1);
    await eventually(async () => (await replicas(a)).some((r) => r.in_flight));
    assert.equal((await infer(b, text, 1)).body.error, 'tenant_concurrency');
    valid(await pending);
    valid(await infer(b, text, 1));
  } finally {
    await allFaults();
  }
});

test('kill a worker mid-batch, replay once on its peer and rejoin only after two real probes', async () => {
  await allFaults('slow', 1200);
  const pending = Promise.all(
    Array.from({ length: 8 }, (_, i) => infer(a, 'What a wonderful film number ' + i)),
  );
  const victim = await eventually(async () => {
    for (const [id, m] of Object.entries(models)) if ((await health(m)).stats.active) return id;
  });
  const survivor = victim === 'east' ? 'west' : 'east';
  const old = models[victim];
  await fault(models[survivor]);
  await old.stop('SIGKILL');
  const results = await pending;
  const retried = results.filter((r) => valid(r).backend.attempts === 2);
  assert.ok(retried.length > 0);
  assert.ok(
    results.every((r) => r.body.meta.backend.replica === survivor && r.body.result.label === 'positive'),
  );
  const status = async () => (await replicas(a)).find((r) => r.id === victim);
  assert.equal((await status()).breaker.state, 'open');
  assert.equal(valid(await infer(a, 'I really loved the survivor.')).backend.replica, survivor);
  models[victim] = await startModel({}, old.port);
  await eventually(async () => (await status()).breaker.state === 'half_open');
  for (let i = 1; i <= 2; i++) {
    const p = valid(await infer(a, 'I liked recovery episode ' + i));
    assert.equal(p.probe, true);
    assert.equal(p.backend.replica, victim);
    assert.equal((await status()).breaker.state, i === 1 ? 'half_open' : 'closed');
  }
  console.log(
    'Killed',
    victim,
    'retried',
    retried.length,
    'items on',
    survivor,
    'recovered after',
    (await status()).probes,
    'probes',
  );
});

test('total pool outage fails fast on new work and recovers without a gateway restart', async () => {
  await allFaults('error');
  try {
    assert.equal((await infer(a, 'All workers are down.')).status, 502);
    const before = (await metrics(a)).model_backend.calls;
    const denied = await infer(a, 'No peer can help.');
    assert.equal(denied.status, 503);
    assert.equal((await http(a, '/readyz')).status, 503);
    assert.equal((await metrics(a)).model_backend.calls, before);
    assert.equal(valid(await infer(a, 'This is a brilliant film.')).source, 'cache');
  } finally {
    await allFaults();
  }
  await eventually(async () => (await replicas(a)).every((r) => r.breaker.state === 'half_open'));
  for (let i = 0; i < 4; i++)
    assert.equal(valid(await infer(a, 'Excellent recovery scene ' + i)).probe, true);
  assert.ok((await replicas(a)).every((r) => r.breaker.state === 'closed'));
});

test('a slow replica times out, reopens on a failed recovery probe, then safely rejoins', async () => {
  const g = await startGateway({
    CACHE_ENABLED: 'false',
    MODEL_TIMEOUT_MS: '350',
    BATCH_MAX_SIZE: '4',
    BATCH_WINDOW_MS: '10',
    BREAKER_HALF_OPEN_MAX_PROBES: '1',
    BREAKER_COOLDOWN_MS: '1500',
  });
  const east = async () => (await replicas(g)).find((r) => r.id === 'east');
  const phases = [];
  let seq = 0;
  async function wave() {
    return Promise.all(
      Array.from({ length: 8 }, async () => {
        const n = seq++;
        const start = performance.now();
        const r = await infer(g, 'I ' + (n % 2 ? 'love' : 'hate') + ' this movie ' + n);
        const elapsed = performance.now() - start;
        const meta = valid(r);
        return {
          ms: Math.round(elapsed * 100) / 100,
          replica: meta.backend.replica,
          attempts: meta.backend.attempts,
          correct: r.body.result.label === (n % 2 ? 'positive' : 'negative'),
        };
      }),
    );
  }
  async function stage(name, checkBusy = false) {
    const first = wave();
    if (checkBusy) await eventually(async () => (await health(models.east)).stats.active);
    const rest = [];
    if (!checkBusy) await first;
    for (let i = 0; i < 3; i++) rest.push(...(await wave()));
    const observations = [...(await first), ...rest];
    assert.ok(observations.every((o) => o.correct));
    const state = (await east()).breaker.state;
    phases.push({ name, state, observations });
    return observations;
  }
  try {
    await stage('Both healthy');
    await fault(models.east, 'slow', 1500);
    const slow = await stage('Delay begins', true);
    assert.ok(slow.some((o) => o.attempts === 2));
    assert.ok(slow.some((o) => o.replica === 'west' && o.attempts === 1));
    assert.equal((await east()).breaker.state, 'open');
    const isolated = await stage('East isolated');
    assert.ok(isolated.every((o) => o.replica === 'west' && o.attempts === 1));
    await eventually(async () => (await east()).breaker.state === 'half_open');
    const failed = await stage('Failed probe');
    assert.ok(failed.some((o) => o.attempts === 2));
    assert.equal((await east()).breaker.counters.probeFailures, 1);
    await fault(models.east);
    await eventually(async () => (await east()).breaker.state === 'half_open');
    await stage('Recovery probes');
    assert.equal((await east()).breaker.state, 'closed');
    assert.equal((await east()).probes, 3);
    await stage('Restored');
    await report(phases, 250);
  } finally {
    await fault(models.east);
    await g.stop();
  }
});

test('a short caller deadline cancels work without retrying or tripping a healthy replica', async () => {
  await allFaults('slow', 500);
  const before = (await metrics(a)).model_backend;
  try {
    const r = await infer(a, 'Cancel this request safely.', 0, { 'x-request-timeout-ms': '130' });
    assert.equal(r.status, 504);
    await eventually(async () => (await metrics(a)).model_backend.cancelled > before.cancelled);
    assert.equal((await metrics(a)).model_backend.calls, before.calls + 1);
    assert.ok((await replicas(a)).every((r) => r.breaker.state === 'closed'));
  } finally {
    await allFaults();
  }
});

test('unauthorized, mismatched and unhealthy promotions leave routing unchanged', async () => {
  assert.equal((await http(a, '/admin/rollout', undefined, auth(tenants[0].apiKey))).status, 401);
  assert.equal((await update(a, { generation: 0, stable: 'bogus' })).status, 400);
  assert.equal((await update(a, { generation: 0, stable: 'mismatch' })).status, 503);
  await fault(green, 'error');
  try {
    assert.equal((await update(a, { generation: 0, stable: 'v2' })).status, 503);
  } finally {
    await fault(green);
  }
  assert.equal((await current(a)).generation, 0);
  await sleep(700);
});

test('sticky 25% canary across both gateways, isolated cache keys and stale generation rejection', async () => {
  const change = { generation: 0, stable: 'v1', canary: 'v2', percent: 25 };
  const updates = await Promise.all([update(a, change), update(b, change)]);
  assert.deepEqual(updates.map((r) => r.status).sort(), [200, 409]);
  await Promise.all([synchronized(a, 1), synchronized(b, 1)]);
  const versions = new Set();
  let canaryKey;
  let count = 0;
  for (let i = 0; i < 100; i++) {
    const [left, right] = await Promise.all(
      [a, b].map((g) => infer(g, 'This is a brilliant film.', 0, { 'x-routing-key': 'user-' + i })),
    );
    const v = versionOf(left);
    valid(left, v);
    valid(right, v);
    versions.add(v);
    if (v === 'v2') {
      count++;
      canaryKey = 'user-' + i;
    }
  }
  assert.equal(versions.size, 2);
  assert.ok(count > 10 && count < 40);
  console.log('Canary sticky keys', count, 'of 100');
  assert.equal((await update(b, change)).status, 409);
  await fault(green, 'error');
  try {
    const before = (await replicas(b)).map((r) => r.calls);
    const failed = await infer(b, 'A new canary miss during an outage.', 0, { 'x-routing-key': canaryKey });
    assert.equal(failed.status, 502);
    assert.equal(versionOf(failed), 'v2');
    assert.deepEqual(
      (await replicas(b)).map((r) => r.calls),
      before,
    );
  } finally {
    await fault(green);
  }
});

test('hot swap drains a delayed stable request, restart reads the shared policy and rollback works', async () => {
  await allFaults('slow', 900);
  const old = infer(a, 'I love this old version.', 0, { 'x-routing-key': await stableKey() });
  try {
    await eventually(async () => (await replicas(a)).some((r) => r.in_flight));
    assert.equal((await update(a, { generation: 1, stable: 'v2' })).status, 200);
    valid(await infer(a, 'The new model is great!'), 'v2');
    assert.ok((await replicas(a)).some((r) => r.in_flight));
    await synchronized(b, 2);
    valid(await old);
  } finally {
    await allFaults();
  }
  await b.stop();
  b = await startGateway();
  assert.equal((await current(b)).generation, 2);
  assert.equal((await health(green)).mode, 'real');
  valid(await infer(b, 'The latest deployment looks great.'), 'v2');
  assert.equal((await update(b, { generation: 2, stable: 'v1' })).status, 200);
  await synchronized(a, 3);
  valid(await infer(a, 'I love this old version.'));
});
async function stableKey() {
  for (let i = 0; i < 100; i++) {
    const key = 'user-' + i;
    if (versionOf(await infer(a, 'This is a brilliant film.', 0, { 'x-routing-key': key })) === 'v1')
      return key;
  }
  assert.fail('expected stable traffic');
}

test('Redis outage fails closed for distributed quotas, cache-only mode keeps serving and reconnects', async () => {
  const plainSettings = { ...settings };
  delete plainSettings.TENANTS_JSON;
  const plain = await fixture.service('gateway', plainSettings);
  const initial = await current(b);
  await redis.stop();
  try {
    await eventually(async () => !(await metrics(plain)).shared_cache.ready);
    assert.equal((await infer(a, 'Redis is down.')).body.error, 'quota_store_unavailable');
    assert.equal((await http(a, '/readyz')).status, 503);
    assert.equal((await http(plain, '/readyz')).status, 200);
    assert.equal((await update(b, { generation: initial.generation, stable: 'v2' })).status, 503);
    valid(await infer(plain, 'Cache offline prediction', null));
  } finally {
    redis = await fixture.redis(redis.port);
  }
  await eventually(
    async () => (await metrics(a)).shared_cache.ready && (await metrics(b)).shared_cache.ready,
  );
  valid(await infer(a, 'Redis is back!'));
  assert.equal(valid(await infer(b, 'Redis is back!')).source, 'cache');
  assert.deepEqual(await current(b), initial);
  for (const g of [a, b]) {
    const m = await metrics(g);
    assert.equal(
      m.model_backend.calls,
      m.model_backend.successes + m.model_backend.failures + m.model_backend.cancelled,
    );
    assert.equal(m.requests.in_flight, 0);
    assert.equal(m.requests.active_keys, 0);
    assert.equal((await http(g, '/readyz')).status, 200);
    const scrape = await (await fetch(g.url + '/metrics/prometheus')).text();
    assert.ok(scrape.includes('inference_backend_duration_seconds_count ' + m.model_backend.calls + '\n'));
    assert.ok(scrape.includes('inference_model_duration_seconds_count ' + m.model_backend.successes + '\n'));
    assert.ok(!scrape.includes(tenants[0].apiKey));
    assert.ok(m.versions.every((v) => v.replicas.every((r) => r.in_flight === 0)));
  }
});
