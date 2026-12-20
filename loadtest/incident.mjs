import { writeFile } from 'node:fs/promises';
import { cpus } from 'node:os';

// The SVG is a point-in-time dashboard. Keep the per-request observations alongside it.
export async function report(phases, targetMs) {
  const rows = phases.map(({ name, state, observations }) => {
    const sorted = observations.map((o) => o.ms).sort((a, b) => a - b);
    return {
      name,
      state,
      total: observations.length,
      onTime: observations.filter((o) => o.correct && o.ms <= targetMs).length,
      correct: observations.filter((o) => o.correct).length,
      retries: observations.filter((o) => o.attempts > 1).length,
      p95: Math.ceil(sorted[Math.ceil(sorted.length * 0.95) - 1]),
      observations,
    };
  });
  console.table(rows.map(({ observations, ...r }) => r));
  if (process.env.SAVE_FAILOVER_REPORT !== '1') return;
  const data = { node: process.version, cpu: cpus()[0]?.model, at: new Date().toISOString(), targetMs, rows };
  const base = new URL('results/', import.meta.url);
  await writeFile(new URL('phase2-failover.json', base), JSON.stringify(data, null, 2) + '\n');
  const sum = (k) => rows.reduce((acc, r) => acc + r[k], 0);
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 470" width="960" height="470" role="img" aria-labelledby="title desc">
  <title id="title">Correct predictions delivered within ${targetMs} ms</title>
  <desc id="desc">${sum('onTime')} on time, ${sum('correct')} correct, ${sum('total')} requests. One of two CPU replicas was delayed by 1.5 seconds.</desc>
  <rect width="960" height="470" rx="18" fill="#101d2b"/>
  <g font-family="DejaVu Sans, sans-serif" fill="#ebf3fa">
  <text x="34" y="45" fill="#7fe3c8" font-size="13" font-weight="bold" letter-spacing="2">DISTILBERT  /  TWO CPU REPLICAS</text>
  <text x="34" y="86" font-size="27" font-weight="bold">Correct predictions within ${targetMs} ms</text>
  <text x="34" y="117" fill="#b4c6d8" font-size="16">${sum('onTime')} on time   ·   ${sum('correct')} correct   ·   ${sum('total')} requests   ·   Cache disabled</text>
  <g fill="#b4c6d8" font-size="13" font-weight="bold">
  <text x="34" y="165">TEST STAGE</text><text x="257" y="165">ON TIME</text>
  <text x="630" y="165">RETRIED</text><text x="733" y="165">P95</text><text x="824" y="165">EAST</text>
  </g>
  ${rows
    .map(
      (r, i) => `<g transform="translate(0,${200 + i * 40})" font-size="15">
    <text x="34">${r.name}</text>
    <rect x="257" y="-14" width="265" height="16" rx="4" fill="#34485b"/>
    <rect x="257" y="-14" width="${(265 * r.onTime) / r.total}" height="16" rx="4" fill="#5dd7b6"/>
    <text x="535" font-weight="bold">${r.onTime}/${r.total}</text>
    <text x="644">${r.retries}</text><text x="733">${r.p95} ms</text>
    <text x="824" fill="${r.state === 'closed' ? '#7fe3c8' : '#ffc076'}">${r.state}</text>
  </g>`,
    )
    .join('\n')}
  <text x="34" y="446" font-size="14" fill="#b4c6d8">East had a 1,500 ms delay. Each attempt had a 350 ms timeout. State is sampled after each stage.</text>
  </g>
</svg>\n`;
  await writeFile(new URL('phase2-failover.svg', base), svg);
}
