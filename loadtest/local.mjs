// A self-contained demo with two separate server processes on ephemeral loopback ports.
import { fork } from 'node:child_process';
import { once } from 'node:events';
import { fileURLToPath } from 'node:url';
import { setTimeout as sleep } from 'node:timers/promises';
const role = process.argv[2];
if (process.send && (role === 'backend' || role === 'gateway')) {
  const { app } =
    role === 'backend'
      ? await (await import('../services/model-backend/dist/server.js')).buildBackend()
      : await (await import('../services/gateway/dist/server.js')).buildGateway();
  process.on('disconnect', async () => {
    await app.close();
    process.exit(0);
  });
  process.send(await app.listen({ host: '127.0.0.1', port: 0 }));
} else {
  const workers = [];
  const env = {
    ...process.env,
    MODEL_MODE: process.env.MODEL_MODE ?? 'real',
    LOG_LEVEL: 'silent',
    ADMIN_ENABLED: 'true',
    FAULT_INJECTION_ENABLED: 'true',
    EXPOSE_META: 'true',
    CACHE_MODE: 'shadow',
    CACHE_SERVE_STALE_WHEN_OPEN: 'true',
    EMBEDDER: 'transformers',
    EMBED_ALLOW_FALLBACK: 'false',
  };
  async function start(role) {
    const child = fork(fileURLToPath(import.meta.url), [role], { env });
    workers.push(child);
    return Promise.race([
      once(child, 'message').then(([url]) => url),
      once(child, 'exit').then(() => {
        throw Error(role + ' exited during startup');
      }),
    ]);
  }
  try {
    env.BACKEND_URL = env.MODEL_BACKEND_URL = await start('backend');
    env.GATEWAY_URL = await start('gateway');
    const runner = fork(fileURLToPath(new URL('./run.mjs', import.meta.url)), process.argv.slice(2), { env });
    const [code] = await once(runner, 'exit');
    process.exitCode = code ?? 1;
  } finally {
    for (const child of workers.reverse()) {
      if (!child.connected) continue;
      child.disconnect();
      await Promise.race([
        once(child, 'exit'),
        sleep(3000, undefined, { ref: false }).then(() => child.kill()),
      ]);
    }
  }
}
