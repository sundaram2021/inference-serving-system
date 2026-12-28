import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createServer, createConnection } from 'node:net';
import { setTimeout as sleep } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';

const host = '127.0.0.1';
export async function eventually(check, timeout = 6000) {
  const deadline = Date.now() + timeout;
  do {
    const value = await check();
    if (value) return value;
    await sleep(20);
  } while (Date.now() < deadline);
  throw new Error('Timed out waiting for ' + check.toString().slice(0, 150));
}
export async function freePort() {
  const server = createServer().listen(0, host);
  await once(server, 'listening');
  const port = server.address().port;
  await new Promise((resolve) => server.close(resolve));
  return port;
}

// Launch actual service entry points with isolated environment, ports and Redis data.
export class ClusterFixture {
  children = new Set();
  async run(cmd, args, env, port, ready) {
    const child = spawn(cmd, args, {
      env,
      stdio: ['ignore', process.env.TEST_SERVICE_LOGS ? 'inherit' : 'ignore', 'pipe'],
    });
    let stopping = false;
    child.on('exit', (code, signal) => {
      if (!stopping && this.children.has(child))
        console.warn('Unexpected service exit on port', port, code, signal);
    });
    let error = '';
    child.stderr.on('data', (data) => {
      error = (error + data).slice(-1000);
    });
    child.on('error', (err) => {
      error = err.message;
    });
    this.children.add(child);
    const closed = new Promise((resolve) =>
      child.once('close', () => {
        this.children.delete(child);
        resolve();
      }),
    );
    const url = 'http://' + host + ':' + port;
    await eventually(async () => {
      if (!this.children.has(child)) throw new Error('Service startup failed. ' + error);
      return ready
        ? ready()
        : fetch(url + '/healthz', { signal: AbortSignal.timeout(1500) })
            .then((r) => r.ok)
            .catch(() => false);
    }, 180000);
    return {
      url,
      port,
      stop: async (signal = 'SIGTERM') => {
        stopping = true;
        if (this.children.has(child)) child.kill(signal);
        await closed;
      },
    };
  }
  async service(name, settings, port = undefined) {
    port ??= await freePort();
    const env = { ...process.env };
    for (const key of Object.keys(env)) {
      if (
        /^(LLM_|ONNX_|MODEL_|BATCH_|ADMIN_|EXPOSE_|CACHE_|BREAKER_|REAL_|REDIS_|ROLLOUT_|TENANTS_|REQUEST_|MAX_REPLICA_|BACKEND_|FAULT_|MAX_BATCH_|MAX_TEXT_)/.test(
          key,
        )
      )
        delete env[key];
    }
    const entry = fileURLToPath(new URL('../services/' + name + '/dist/index.js', import.meta.url));
    return this.run(
      process.execPath,
      [entry],
      {
        ...env,
        LOG_LEVEL: process.env.TEST_SERVICE_LOGS ? 'info' : 'silent',
        HOST: host,
        PORT: String(port),
        MODEL_MODE: 'real',
        ...settings,
      },
      port,
    );
  }
  async redis(port = undefined) {
    port ??= await freePort();
    this.dir ??= await mkdtemp(join(tmpdir(), 'inference-redis-'));
    return this.run(
      'redis-server',
      ['--port', String(port), '--bind', host, '--dir', this.dir, '--appendonly', 'yes', '--save', ''],
      process.env,
      port,
      () =>
        new Promise((resolve) => {
          const s = createConnection(port, host);
          s.once('error', () => resolve(false));
          s.once('connect', () => {
            s.destroy();
            resolve(true);
          });
        }),
    );
  }
  async close() {
    await Promise.all(
      [...this.children].map(async (child) => {
        const closed = once(child, 'close');
        this.children.delete(child);
        child.kill('SIGKILL');
        await closed;
      }),
    );
    if (this.dir) await rm(this.dir, { force: true, recursive: true });
  }
}
