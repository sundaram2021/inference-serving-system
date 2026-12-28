// Run against a disposable local classifier or a loopback vLLM service. No external client traffic.
import { strict as assert } from 'node:assert';
import { randomUUID } from 'node:crypto';
import { spawn, execFileSync } from 'node:child_process';
import { ClusterFixture } from './cluster.mjs';

const mode = process.argv[2];
assert(['classifier', 'chat', 'cpu-check'].includes(mode), 'Expected classifier, chat or cpu-check');
const fixture = new ClusterFixture();
const apiKey = randomUUID();
const tenant = {
  id: 'benchmark',
  apiKey,
  maxTokens: 8192,
  tokensPerMinute: 50000000,
  rps: 10000,
  burst: 10000,
  maxInFlight: 512,
};
const llm = mode === 'chat';
const model = 'qwen';
const headers = { 'content-type': 'application/json', authorization: 'Bearer ' + apiKey };
const topics = ['batching', 'caching', 'request cancellation', 'load balancing', 'model rollouts'];
const gpu = mode !== 'cpu-check';
let telemetry,
  buffer = '';
const samples = [];
const report = { startedAt: new Date().toISOString(), mode, node: process.version, runs: [] };
function beginSampling() {
  if (!gpu) return;
  report.accelerator = execFileSync(
    'nvidia-smi',
    ['--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
    { encoding: 'utf8' },
  ).trim();
  telemetry = spawn('nvidia-smi', [
    '--query-gpu=utilization.gpu,memory.used',
    '--format=csv,noheader,nounits',
    '-lms',
    '250',
  ]);
  telemetry.stdout.on('data', (b) => {
    const lines = (buffer + b).split('\n');
    buffer = lines.pop();
    for (const line of lines) {
      const [util, mem] = line.split(',').map(Number);
      if (Number.isFinite(util) && Number.isFinite(mem)) samples.push({ util, mem });
    }
  });
}
function quantile(arr, p) {
  if (!arr.length) return null;
  const sorted = arr.toSorted((a, b) => a - b);
  return Math.round(10 * sorted[Math.ceil(p * sorted.length) - 1]) / 10;
}

async function request(origin, i, stream) {
  const content = llm
    ? {
        model,
        stream,
        temperature: 0,
        max_tokens: 64,
        messages: [
          { role: 'system', content: 'You are a software engineer explaining a system to a new colleague.' },
          {
            role: 'user',
            content:
              'For example ' +
              i +
              ', explain ' +
              topics[i % topics.length] +
              ' in an inference gateway in 100 words. Include an example and a trade-off.',
          },
        ],
      }
    : { text: 'I ' + (i % 2 ? 'love' : 'hate') + ' this film. Review ' + i };
  const id = 'probe-' + i;
  const response = await fetch(origin + (llm ? '/v1/chat/completions' : '/infer'), {
    method: 'POST',
    headers: { ...headers, 'x-request-id': id },
    body: JSON.stringify(content),
    redirect: 'error',
    signal: AbortSignal.timeout(45000),
  });
  if (response.status !== 200) {
    await response.body?.cancel();
    throw new Error('HTTP ' + response.status);
  }
  if (!llm) {
    const data = await response.json();
    assert.equal(data.id, id);
    assert.equal(data.result.label, i % 2 ? 'positive' : 'negative');
    assert(data.result.score >= 0.5 && data.result.score <= 1);
  } else if (stream) {
    const lines = (await response.text()).trim().split(/\r?\n\r?\n/);
    assert.equal(lines.pop(), 'data: [DONE]');
    const frames = lines.map((s) => JSON.parse(s.slice(6)));
    assert(frames.every((f) => f.model === model));
    assert(frames.at(-1).choices[0].finish_reason);
    assert(frames.some((f) => f.choices[0].delta.content?.trim()));
  } else {
    const data = await response.json();
    assert.equal(data.model, model);
    assert(data.choices[0].message.content.trim());
    assert(data.choices[0].finish_reason);
    return data.usage?.completion_tokens;
  }
}

async function measure(url, clients, total, offset) {
  const lat = [],
    errors = {};
  let streams = 0,
    jsonTokens = 0,
    counted = 0,
    next = 0;
  const before = samples.length;
  const start = performance.now();
  await Promise.all(
    Array.from({ length: clients }, async () => {
      while (next < total) {
        const i = offset + next++,
          stream = llm && i % 2 === 0;
        const begin = performance.now();
        try {
          const tokens = await request(url, i, stream);
          lat.push(performance.now() - begin);
          if (stream) streams++;
          if (Number.isInteger(tokens)) {
            jsonTokens += tokens;
            counted++;
          }
        } catch (err) {
          const reason = /^HTTP \d+$/.test(err.message) ? err.message : err.name;
          errors[reason] = (errors[reason] ?? 0) + 1;
        }
      }
    }),
  );
  const elapsedSeconds = (performance.now() - start) / 1000;
  const targetMs = llm ? 5000 : 250;
  const records = samples.slice(before);
  const run = {
    clients,
    attempted: total,
    ok: lat.length,
    errors,
    elapsedSeconds: +elapsedSeconds.toFixed(3),
    okPerSecond: +(lat.length / elapsedSeconds).toFixed(2),
    targetMs,
    onTime: lat.filter((x) => x <= targetMs).length,
    p50ms: quantile(lat, 0.5),
    p95ms: quantile(lat, 0.95),
    p99ms: quantile(lat, 0.99),
    ...(llm ? { streams, jsonTokens, counted } : {}),
    ...(records.length
      ? {
          gpuSamples: records.length,
          peakUtilPct: Math.max(...records.map((s) => s.util)),
          peakUsedMiB: Math.max(...records.map((s) => s.mem)),
        }
      : {}),
  };
  report.runs.push(run);
  console.log('RUN', JSON.stringify(run));
  if (lat.length !== total) process.exitCode = 1;
}

try {
  const env = { TENANTS_JSON: JSON.stringify([tenant]), CACHE_ENABLED: 'false' };
  if (llm) {
    // No classifier calls in the chat-only benchmark.
    Object.assign(env, {
      MODEL_MODE: 'stub',
      LLM_URL: 'http://127.0.0.1:8000',
      LLM_MODEL: model,
      LLM_API_KEY: process.env.VLLM_API_KEY,
    });
  } else {
    const device = gpu ? 'cuda' : 'cpu';
    const worker = await fixture.service('model-backend', { ONNX_DEVICE: device, ONNX_THREADS: '2' });
    const health = await (await fetch(worker.url + '/healthz')).json();
    assert.equal(health.device, device);
    assert.equal(health.mode, 'real');
    report.worker = { model: health.model, revision: health.revision, device };
    env.MODEL_BACKEND_URL = worker.url;
  }
  const g = await fixture.service('gateway', env);
  const ready = await fetch(g.url + (llm ? '/readyz/chat' : '/readyz'));
  assert.equal(ready.status, 200);
  await ready.text();
  await request(g.url, 1, false);
  await request(g.url, 2, llm);
  beginSampling();
  const cases = llm
    ? [
        [4, 64],
        [16, 160],
      ]
    : gpu
      ? [
          [32, 4096],
          [128, 8192],
          [256, 12288],
        ]
      : [[8, 64]];
  for (const [clients, total] of cases) await measure(g.url, clients, total, 100000 * clients);
  const metrics = await (await fetch(g.url + '/metrics')).json();
  report.counters = llm ? metrics.chat : metrics.requests.served_by;
  if (gpu)
    assert(
      samples.some((s) => s.util > 0 && s.mem > 0),
      'No GPU activity recorded',
    );
  console.log('RESULT', JSON.stringify(report));
} finally {
  telemetry?.kill();
  await fixture.close();
}
