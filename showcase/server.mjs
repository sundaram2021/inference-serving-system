import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { ClusterFixture } from '../loadtest/cluster.mjs';
import { TRAP_PAIRS, uniqueText } from '../loadtest/scenarios.mjs';
import { runIncident } from '../loadtest/recovery.mjs';

const fixture = new ClusterFixture();
const models = {};
const state = {
  running: true,
  step: 'Loading DistilBERT',
  generation: 0,
  phases: [],
  bench: [],
  pairs: [],
  replicas: [],
};
let g,
  closing = false,
  interactive = 0;
const json = async (service, path, body) => {
  const res = await fetch(service.url + path, {
    method: body ? 'POST' : 'GET',
    headers: body ? { 'content-type': 'application/json' } : {},
    body: body ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(15000),
  });
  const data = await res.json();
  if (!res.ok || (data.rejected && Object.keys(data.rejected).length))
    throw new Error(path + ' returned ' + res.status + ' ' + (data.error ?? ''));
  return data;
};
const infer = (service, text) => json(service, '/infer', { text });
const config = (patch) => json(g, '/admin/config', patch);
const health = (service) => json(service, '/healthz');
const replicas = async () => (await json(g, '/metrics')).versions[0].replicas;
const fault = (service, mode = 'none', delay = 0) =>
  json(service, '/admin/fault', { mode, duration_ms: 15000, extra_latency_ms: delay });

async function benchmark() {
  await config({ cache_enabled: false, model_timeout_ms: 10000 });
  const jobs = Array.from({ length: 96 }, (_, i) => uniqueText(i));
  await Promise.all(jobs.slice(0, 8).map((text) => infer(g, text)));
  for (const [name, window, size, adaptive] of [
    ['Immediate', 0, 1, false],
    ['Fixed 50 ms', 50, 32, false],
    ['Fixed 5 ms', 5, 32, false],
    ['Adaptive', 20, 32, true],
  ]) {
    state.step = 'Comparing batches · ' + name;
    await config({ batch_max_size: size, batch_window_ms: window, batch_adaptive: adaptive });
    const latencies = [];
    const start = performance.now();
    let next = 0;
    await Promise.all(
      Array.from({ length: 16 }, async () => {
        while (next < jobs.length) {
          const now = performance.now();
          const r = await infer(g, jobs[next++]);
          assert.equal(r.meta.source, 'model');
          latencies.push(performance.now() - now);
        }
      }),
    );
    state.bench.push({
      name,
      rps: Math.round((1000 * jobs.length) / (performance.now() - start)),
      p95: Math.ceil(latencies.sort((a, b) => a - b)[Math.ceil(jobs.length * 0.95) - 1]),
    });
  }
}
async function evaluateCache() {
  state.step = 'Evaluating MiniLM matches';
  await config({ cache_enabled: true });
  for (const [text, change, kind] of TRAP_PAIRS.slice(0, 2)) {
    await json(g, '/admin/cache/clear', {});
    const first = await infer(g, text);
    const repeat = await infer(g, text);
    assert.equal(repeat.meta.source, 'cache');
    const other = await infer(g, change);
    assert.equal(other.meta.source, 'model');
    assert.equal(other.meta.cache.shadow?.label_agrees, false);
    state.pairs.push({
      text,
      change,
      kind,
      first: first.result.label,
      other: other.result.label,
      similarity: other.meta.cache.shadow.similarity,
    });
  }
}
async function replay() {
  Object.assign(state, {
    running: true,
    error: null,
    phases: [],
    bench: [],
    pairs: [],
    replicas: [],
    generation: state.generation + 1,
  });
  try {
    await benchmark();
    await evaluateCache();
    state.step = 'Measuring baseline';
    await config({
      cache_enabled: false,
      batch_adaptive: false,
      batch_window_ms: 10,
      batch_max_size: 4,
      model_timeout_ms: 350,
    });
    await json(g, '/admin/metrics/reset', {});
    const steps = [
      'Slowing east',
      'Routing to west',
      'Waiting for a probe',
      'Restoring east',
      'Checking recovery',
      'Finalizing',
    ];
    await runIncident({
      g,
      models,
      infer: async (m, text) => ({ body: await infer(m, text) }),
      health,
      replicas,
      fault,
      valid: (r) => r.body.meta,
      onStage: (phases) => {
        state.phases = phases;
        state.step = steps[phases.length - 1];
      },
    });
    state.replicas = await replicas();
    state.step = 'Run complete';
    console.log('Replay complete. 192 predictions across six stages.');
  } catch (err) {
    state.error = 'The replay stopped. Check service logs and retry after the workers recover.';
    state.step = 'Replay interrupted';
    console.error(err);
  } finally {
    await fault(models.east).catch(() => {});
    await config({
      cache_enabled: true,
      batch_adaptive: true,
      batch_window_ms: 20,
      batch_max_size: 32,
      model_timeout_ms: 10000,
    }).catch(() => {});
    state.running = false;
  }
}

const assets = new Map([
  ['/', ['index.html', 'text/html']],
  ['/app.js', ['app.js', 'text/javascript']],
  ['/style.css', ['style.css', 'text/css']],
]);
const server = createServer(async (req, res) => {
  res.setHeader('Cache-Control', 'no-store');
  res.setHeader(
    'Content-Security-Policy',
    "default-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'",
  );
  res.setHeader('X-Content-Type-Options', 'nosniff');
  const send = (status, data) => {
    res.writeHead(status, { 'content-type': 'application/json' });
    res.end(JSON.stringify(data));
  };
  try {
    const host = '127.0.0.1:' + server.address().port;
    if (req.headers.host !== host) return send(403, { error: 'Use the loopback URL printed at startup.' });
    const asset = assets.get(req.url);
    if (req.method === 'GET' && asset) {
      const data = await readFile(new URL(asset[0], import.meta.url));
      res.writeHead(200, { 'content-type': asset[1] + '; charset=utf-8' });
      return res.end(data);
    }
    if (req.method === 'GET' && req.url === '/api/state') return send(200, state);
    if (
      req.method !== 'POST' ||
      req.headers.origin !== 'http://' + host ||
      req.headers['content-type'] !== 'application/json'
    )
      return send(403, { error: 'Local dashboard only' });
    if (state.running || !g || interactive)
      return send(409, { error: 'Wait for the current run to finish.' });
    if (req.url === '/api/replay') {
      void replay();
      return send(202, { started: true });
    }
    if (req.url !== '/api/infer') return send(404, { error: 'Unknown route' });
    interactive++;
    try {
      let raw = '';
      req.setEncoding('utf8');
      for await (const chunk of req) {
        raw += chunk;
        if (raw.length > 16384) return send(413, { error: 'Review too long' });
      }
      let text;
      try {
        text = JSON.parse(raw).text;
      } catch {}
      if (typeof text !== 'string' || !text.trim() || text.length > 2048)
        return send(400, { error: 'Enter a review of up to 2,048 characters.' });
      const result = await infer(g, text);
      return send(200, {
        result: result.result,
        source: result.meta.source,
        replica: result.meta.backend?.replica,
        ms: result.meta.latency.total_ms,
        shadow: result.meta.cache?.shadow,
      });
    } finally {
      interactive--;
    }
  } catch {
    send(502, { error: 'The local inference service is unavailable.' });
  }
});
async function shutdown() {
  if (closing) return;
  closing = true;
  server.close();
  await fixture.close();
}
for (const signal of ['SIGTERM', 'SIGINT'])
  process.once(signal, async () => {
    await shutdown();
    process.exit(0);
  });
async function start() {
  server.listen(Number(process.env.SHOWCASE_PORT ?? 4173), '127.0.0.1');
  await new Promise((resolve, reject) => {
    server.once('error', reject);
    server.once('listening', resolve);
  });
  console.log('Inference Lab  http://127.0.0.1:' + server.address().port);
  for (const id of ['east', 'west']) {
    state.step = 'Loading DistilBERT · ' + id;
    models[id] = await fixture.service('model-backend', {
      FAULT_INJECTION_ENABLED: 'true',
      ONNX_THREADS: '2',
    });
  }
  state.step = 'Loading MiniLM';
  const registry = {
    stable: 'v1',
    versions: [{ name: 'v1', replicas: Object.entries(models).map(([id, m]) => ({ id, url: m.url })) }],
  };
  g = await fixture.service('gateway', {
    ADMIN_ENABLED: 'true',
    EXPOSE_META: 'true',
    CACHE_MODE: 'shadow',
    MODEL_REGISTRY: JSON.stringify(registry),
    BREAKER_FAILURE_THRESHOLD: '1',
    BREAKER_COOLDOWN_MS: '1500',
    BREAKER_HALF_OPEN_RATIO: '1',
    BREAKER_HALF_OPEN_MAX_PROBES: '1',
    BREAKER_HALF_OPEN_SUCCESSES_TO_CLOSE: '2',
    BREAKER_LATENCY_THRESHOLD_MS: '10000',
  });
  await replay();
}
start().catch(async (err) => {
  console.error(err);
  await shutdown();
  process.exitCode = 1;
});
