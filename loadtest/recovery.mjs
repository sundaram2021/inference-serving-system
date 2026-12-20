import assert from 'node:assert/strict';
import { eventually } from './cluster.mjs';

// The distributed suite and the interactive demo exercise the same incident.
export async function runIncident({ g, models, infer, valid, health, fault, replicas, onStage }) {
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
    const peers = await replicas(g);
    const circuits = Object.fromEntries(peers.map((r) => [r.id, r.breaker.state]));
    phases.push({ name, state: circuits.east, circuits, observations });
    onStage?.(phases);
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
    return phases;
  } finally {
    await fault(models.east);
  }
}
