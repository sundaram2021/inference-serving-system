// Closed-loop mixed inference, either on a disposable local stack or an explicitly configured test URL.
import { randomUUID } from 'node:crypto';
import { cpus, availableParallelism } from 'node:os';
import { writeFile, rename, readFile } from 'node:fs/promises';
import { setTimeout as sleep } from 'node:timers/promises';
import { ClusterFixture, freePort } from './cluster.mjs';

function setting(name, fallback, max) {
  const n = Number(process.env[name] ?? fallback);
  if (!Number.isSafeInteger(n) || n < 1 || n > max) throw new Error('Invalid ' + name);
  return n;
}
const seconds = setting('SOAK_SECONDS', 7200, 86400);
const clients = { infer: setting('INFER_CLIENTS', 256, 4096), chat: setting('CHAT_CLIENTS', 12, 512) };
const longChat = process.env.CHAT_SCENARIO === 'write';
if (process.env.CHAT_SCENARIO && !['short', 'write'].includes(process.env.CHAT_SCENARIO))
  throw new Error('CHAT_SCENARIO must be short or write');
const output = process.env.SOAK_OUT ?? 'loadtest/results/run-soak.json';
const fixture = new ClusterFixture();
const external = process.env.SOAK_URL;
const key = external ? process.env.SOAK_KEY : randomUUID();
const model = process.env.SOAK_MODEL ?? 'qwen';
const topics = ['batching', 'caching', 'request cancellation', 'load balancing', 'model rollouts'];
function prompt(i) {
  if (!longChat) return [{ role: 'user', content: 'Reply with YES.' }];
  return [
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
  ];
}
const headers = { 'content-type': 'application/json', authorization: 'Bearer ' + key };
const local = {
  gateways: 2,
  classifiers: 2,
  onnxThreads: 2,
  cache: false,
  redis: 1,
  llama: { threads: 2, slots: 4, context: 4096, gpuLayers: 0 },
};

async function setup() {
  if (external) {
    if (!key || !/^https?:\/\//.test(external)) throw new Error('Set SOAK_URL and SOAK_KEY');
    return [external.replace(/\/$/, '')];
  }
  if (!process.env.GGUF) throw new Error('Set GGUF to an instruct model and add llama-server to PATH');
  const port = await freePort();
  const llama = await fixture.run(
    'llama-server',
    [
      '-m',
      process.env.GGUF,
      '--host',
      '127.0.0.1',
      '--port',
      String(port),
      '--alias',
      model,
      '-ngl',
      '0',
      '-t',
      '2',
      '-tb',
      '2',
      '-c',
      '4096',
      '-np',
      '4',
      '--no-webui',
    ],
    process.env,
    port,
    () =>
      fetch('http://127.0.0.1:' + port + '/health')
        .then(async (r) => {
          await r.text();
          return r.ok;
        })
        .catch(() => false),
  );
  const redis = await fixture.redis();
  const replicas = [];
  for (const id of ['a', 'b']) {
    const backend = await fixture.service('model-backend', { ONNX_THREADS: '2' });
    replicas.push({ id, url: backend.url });
  }
  const urls = [];
  for (let i = 0; i < local.gateways; i++) {
    const g = await fixture.service('gateway', {
      MODEL_REGISTRY: JSON.stringify({ stable: 'v1', versions: [{ name: 'v1', replicas }] }),
      CACHE_ENABLED: 'false',
      LLM_URL: llama.url,
      LLM_MODEL: model,
      REDIS_URL: 'redis://127.0.0.1:' + redis.port,
      REDIS_TIMEOUT_MS: '1000',
      TENANTS_JSON: JSON.stringify([
        {
          id: 'soak',
          apiKey: key,
          maxTokens: 4096,
          maxInFlight: 5000,
          rps: 5000,
          burst: 5000,
          tokensPerMinute: 50000000,
        },
      ]),
      BREAKER_LATENCY_THRESHOLD_MS: '8000',
      BATCH_MAX_CONCURRENT: '2',
    });
    urls.push(g.url);
  }
  return urls;
}

class Counts {
  bins = new Uint32Array(180001);
  outcomes = {};
  attempt = 0;
  ok = 0;
  worst = 0;
  late = 0;
  streamed = 0;
  constructor(target) {
    this.target = target;
  }
  record(result, elapsed, stream) {
    this.attempt++;
    this.outcomes[result] = (this.outcomes[result] ?? 0) + 1;
    if (result !== 'ok') return;
    this.ok++;
    if (elapsed > this.target) this.late++;
    if (stream) this.streamed++;
    this.worst = Math.max(elapsed, this.worst);
    this.bins[Math.min(this.bins.length - 1, elapsed)]++;
  }
  percentile(q) {
    if (!this.ok) return null;
    let rank = Math.ceil(this.ok * q);
    return this.bins.findIndex((n) => (rank -= n) <= 0);
  }
  report(elapsed) {
    return {
      attempted: this.attempt,
      outcomes: { ...this.outcomes },
      targetMs: this.target,
      successfulButLate: this.late,
      streamOK: this.streamed,
      okPerSecond: Number((this.ok / elapsed).toFixed(3)),
      p50ms: this.percentile(0.5),
      p95ms: this.percentile(0.95),
      p99ms: this.percentile(0.99),
      maxMs: this.worst,
    };
  }
}

async function send(url, kind, i, stream) {
  const id = 'run-' + i;
  const body =
    kind === 'infer'
      ? { text: 'I ' + (i % 2 ? 'love' : 'hate') + ' this film. Review ' + i }
      : {
          model,
          messages: prompt(i),
          max_tokens: longChat ? 64 : 4,
          temperature: 0,
          stream,
        };
  const path = kind === 'infer' ? '/infer' : '/v1/chat/completions';
  const res = await fetch(url + path, {
    method: 'POST',
    headers: { ...headers, 'x-request-id': id },
    body: JSON.stringify(body),
    redirect: 'error',
    signal: AbortSignal.timeout(180000),
  });
  const raw = await res.text();
  if (res.status !== 200) return 'http_' + res.status;
  try {
    if (kind === 'infer') {
      const { result, id: got } = JSON.parse(raw);
      return got === id &&
        result.label === (i % 2 ? 'positive' : 'negative') &&
        Number.isFinite(result.score) &&
        result.score >= 0 &&
        result.score <= 1
        ? 'ok'
        : 'invalid';
    }
    if (!stream) {
      const data = JSON.parse(raw);
      return data.model === model && data.choices[0].message.content.trim() ? 'ok' : 'invalid';
    }
    const lines = raw.trim().split(/\r?\n\r?\n/);
    if (lines.pop() !== 'data: [DONE]') return 'incomplete';
    const chunks = lines.map((line) => JSON.parse(line.slice(6)));
    return chunks.every((c) => c.model === model) &&
      chunks.at(-1).choices[0].finish_reason &&
      chunks.some((c) => c.choices[0].delta.content?.trim())
      ? 'ok'
      : 'invalid';
  } catch {
    return 'invalid';
  }
}

async function run(urls) {
  for (const url of urls) {
    for (const [kind, stream] of [
      ['infer', false],
      ['chat', true],
      ['chat', false],
    ]) {
      const outcome = await send(url, kind, 1, stream);
      if (outcome !== 'ok') throw new Error('Warmup failed: ' + kind + '/' + stream + ' ' + outcome);
    }
  }
  const started = performance.now();
  const counts = { infer: new Counts(250), chat: new Counts(5000) };
  const report = {
    startedAt: new Date().toISOString(),
    node: process.version,
    driverCPU: cpus()[0].model,
    logicalCPUs: availableParallelism(),
    topology: external ? 'remote' : local,
    model,
    chatScenario: longChat ? 'write' : 'short',
    maxOutputTokens: longChat ? 64 : 4,
    seconds,
    clients,
    complete: false,
    checkpoints: [],
  };
  const seq = { infer: 0, chat: 0 };
  let nextSample = started + 60000;
  async function checkpoint(final) {
    const elapsed = (performance.now() - started) / 1000;
    report.elapsedSeconds = Number(elapsed.toFixed(3));
    report.complete = final;
    for (const k of Object.keys(clients)) report[k] = counts[k].report(elapsed);
    const sample = { seconds: Math.round(elapsed), inferOK: counts.infer.ok, chatOK: counts.chat.ok };
    if (!external && process.platform === 'linux') {
      // Sum process RSS including shared mappings. This is not unique physical memory.
      const rss = await Promise.all(
        [...fixture.children].map(async (proc) => {
          const status = await readFile('/proc/' + proc.pid + '/status', 'utf8');
          return Number(status.match(/VmRSS:\s+(\d+)/)?.[1]);
        }),
      );
      if (rss.every(Number.isFinite))
        sample.servicesRssMiB = Math.round(rss.reduce((a, b) => a + b, 0) / 1024);
    }
    report.checkpoints.push(sample);
    await writeFile(output + '.tmp', JSON.stringify(report, null, 2) + '\n');
    await rename(output + '.tmp', output);
    console.log(sample, report.infer.outcomes, report.chat.outcomes);
  }
  let failed = false;
  async function worker(kind, idx) {
    let n = 0;
    while (performance.now() - started < seconds * 1000 && !failed) {
      const t = performance.now();
      const stream = kind === 'chat' && (idx + n++) % 2 === 0;
      const result = await send(urls[idx % urls.length], kind, ++seq[kind], stream).catch((e) =>
        e.name === 'TimeoutError' ? 'timeout' : 'transport',
      );
      counts[kind].record(result, Math.ceil(performance.now() - t), stream);
      if (result !== 'ok') await sleep(30);
      if (performance.now() >= nextSample) {
        nextSample += 60000;
        await checkpoint(false).catch((err) => {
          failed = true;
          throw err;
        });
      }
    }
  }
  console.log('Starting', report.startedAt, seconds, clients);
  await Promise.all(
    Object.keys(clients).flatMap((kind) => Array.from({ length: clients[kind] }, (_, i) => worker(kind, i))),
  );
  await checkpoint(true);
  if (Object.values(counts).some((c) => !c.ok || c.attempt !== c.ok)) process.exitCode = 1;
}

try {
  await run(await setup());
} finally {
  await fixture.close();
}
