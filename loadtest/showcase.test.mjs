import { test } from 'node:test';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { once } from 'node:events';
import assert from 'node:assert/strict';
import { eventually, freePort } from './cluster.mjs';

test('the local showcase runs the full replay and accepts interactive predictions', async (t) => {
  const port = await freePort();
  const url = 'http://127.0.0.1:' + port;
  const app = spawn(process.execPath, [fileURLToPath(new URL('../showcase/server.mjs', import.meta.url))], {
    env: { ...process.env, SHOWCASE_PORT: String(port) },
    stdio: 'inherit',
  });
  t.after(async () => {
    if (app.exitCode !== null || app.signalCode) return;
    const stopped = once(app, 'exit');
    app.kill('SIGTERM');
    await stopped;
  });
  const get = async (path) => (await fetch(url + path)).json();
  const post = async (path, body = {}, origin = url) =>
    fetch(url + path, {
      method: 'POST',
      headers: { origin, 'content-type': 'application/json' },
      body: JSON.stringify(body),
    });
  await eventually(async () => {
    assert.equal(app.exitCode, null, 'showcase exited before serving requests');
    return fetch(url)
      .then((r) => r.ok)
      .catch(() => false);
  }, 10000);
  for (const path of ['/', '/app.js', '/style.css']) assert.ok((await fetch(url + path)).ok);
  assert.equal((await post('/api/replay', {}, 'https://example.com')).status, 403);
  const state = await eventually(async () => {
    const s = await get('/api/state');
    if (!s.running) return s;
  }, 240000);
  assert.equal(state.error, null);
  assert.equal(state.bench.length, 4);
  assert.equal(state.pairs.length, 2);
  assert.equal(state.phases.flatMap((p) => p.observations).length, 192);
  assert.equal(state.phases[2].circuits.east, 'open');
  assert.equal(state.phases[5].circuits.east, 'closed');
  assert.equal((await post('/api/infer', { text: '' })).status, 400);
  const example = { text: 'This was a wonderful movie!' };
  const one = await (await post('/api/infer', example)).json();
  const two = await (await post('/api/infer', example)).json();
  assert.equal(one.result.label, 'positive');
  assert.equal(two.source, 'cache');
  assert.equal(JSON.stringify(await get('/api/state')).includes(example.text), false);
});
