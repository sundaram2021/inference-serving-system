import assert from 'node:assert/strict';
import { test } from 'node:test';
import { execFileSync } from 'node:child_process';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { ClusterFixture, freePort, eventually } from './cluster.mjs';

test('Prometheus scrapes live model traffic and evaluates every dashboard query', async (t) => {
  const fixture = new ClusterFixture();
  t.after(() => fixture.close());
  const config = new URL('../ops/monitoring/', import.meta.url);
  const redis = await fixture.redis();
  const backend = await fixture.service('model-backend', { ONNX_THREADS: '2' });
  const g = await fixture.service('gateway', {
    MODEL_BACKEND_URL: backend.url,
    REDIS_URL: 'redis://127.0.0.1:' + redis.port,
  });
  const metrics = await (await fetch(g.url + '/metrics/prometheus')).text();
  execFileSync('promtool', ['check', 'metrics'], { input: metrics });
  const source = await readFile(new URL('prometheus.yml', config), 'utf8');
  const local = source
    .replace('scrape_interval: 5s', 'scrape_interval: 1s')
    .replace('"gateway-a:8080", "gateway-b:8080"', '"127.0.0.1:' + g.port + '"');
  const file = join(fixture.dir, 'prometheus.yml');
  await writeFile(file, local);
  await writeFile(join(fixture.dir, 'alerts.yml'), await readFile(new URL('alerts.yml', config)));
  execFileSync('promtool', ['check', 'config', file]);
  const port = await freePort();
  const base = 'http://127.0.0.1:' + port;
  const query = async (expr) => {
    const reply = await fetch(base + '/api/v1/query?query=' + encodeURIComponent(expr));
    const data = await reply.json();
    assert.equal(data.status, 'success', JSON.stringify(data));
    return data.data.result;
  };
  await fixture.run(
    'prometheus',
    [
      '--config.file=' + file,
      '--web.listen-address=127.0.0.1:' + port,
      '--storage.tsdb.path=' + join(fixture.dir, 'tsdb'),
    ],
    process.env,
    port,
    () =>
      fetch(base + '/-/ready')
        .then((r) => r.ok)
        .catch(() => false),
  );
  await eventually(async () => (await query('up{job="inference"}'))[0]?.value[1] === '1', 15000);
  for (const text of ['A wonderful day', 'A terrible day', 'A wonderful day']) {
    const r = await fetch(g.url + '/infer', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ text }),
    });
    assert.equal(r.status, 200);
    assert.ok((await r.json()).result.label);
  }
  await eventually(
    async () => (await query('inference_http_request_duration_seconds_count'))[0]?.value[1] === '3',
  );
  assert.equal((await query('inference_model_duration_seconds_count'))[0].value[1], '2');
  const dashboard = JSON.parse(await readFile(new URL('inference.json', config), 'utf8'));
  for (const panel of dashboard.panels) {
    for (const target of panel.targets) {
      const result = await query(target.expr);
      assert.ok(result.length, panel.title + ' has no series');
    }
  }
});
