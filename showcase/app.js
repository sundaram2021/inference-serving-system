'use strict';
const $ = (id) => document.getElementById(id);
const names = ['Baseline', 'Delay', 'Isolated', 'Failed probe', 'Recovery', 'Restored'];
const explain = [
  'Both replicas are healthy. The gateway sends each batch to an available worker.',
  'East takes an extra 1.5 s. Batches that time out are replayed on west.',
  'The circuit for east is open. West handles all new requests.',
  'One recovery probe times out. West serves the retry and the circuit opens again.',
  'East returns two valid probe results and rejoins the serving pool.',
  'Both replicas are available again. The gateway can send normal batches to east.',
];
let index = -1,
  metric = 'rps',
  pair = 0,
  state,
  points = [],
  busy = false;
function node(tag, text, cls) {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}
function plot() {
  const chart = $('chart');
  const width = chart.clientWidth,
    height = chart.clientHeight;
  if (!width || !height) return;
  chart.replaceChildren();
  const left = 37,
    inner = width - left,
    h = height - 26;
  const top = Math.max(400, Math.ceil(Math.max(0, ...points.map((p) => p.ms)) / 100) * 100);
  const y = (value) => height - 10 - (value / top) * h;
  const svg = (tag, attrs, content) => {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    if (content) el.textContent = content;
    chart.append(el);
    return el;
  };
  const x = (i) => left + (inner * (i + 0.5)) / 192;
  for (let i = 0; i < 6; i++) {
    if (i === index)
      svg('rect', { x: x(i * 32 - 0.5), y: 6, width: inner / 6, height: h + 12, fill: '#233743' });
    svg('line', {
      x1: x(i * 32 - 0.5),
      y1: 10,
      x2: x(i * 32 - 0.5),
      y2: y(0),
      stroke: '#273341',
      'stroke-dasharray': '4 5',
    });
  }
  for (let i = 0; i <= 4; i++) {
    const value = (i * top) / 4;
    svg('text', { x: 0, y: y(value) + 4 }, String(value));
    svg('line', { x1: left, y1: y(value), x2: width, y2: y(value), stroke: '#26323d' });
  }
  svg('line', { x1: left, y1: y(250), x2: width, y2: y(250), stroke: '#c38a51', 'stroke-dasharray': '4 5' });
  if (points.length) {
    const line = points.map((p, i) => (i ? 'L' : 'M') + x(i) + ' ' + y(p.ms)).join(' ');
    svg('path', {
      d: line + 'L' + x(points.length - 1) + ' ' + y(0) + 'L' + x(0) + ' ' + y(0) + 'Z',
      fill: '#5ce1bd',
      opacity: 0.09,
    });
    svg('path', {
      d: line,
      stroke: '#61d4bc',
      fill: 'none',
      'stroke-width': 1.5,
      'stroke-linejoin': 'round',
    });
    points.forEach((p, i) =>
      svg('circle', {
        cx: x(i),
        cy: y(p.ms),
        r: p.ms > 250 ? 3.8 : 1.55,
        fill: p.ms > 250 ? '#ffb971' : '#65e3c1',
      }),
    );
  }
  $('waiting').hidden = !!points.length;
  chart.onpointermove = (e) => {
    const i = Math.floor(((e.clientX - chart.getBoundingClientRect().x - left) * 192) / inner);
    const p = points[i];
    $('tip').hidden = !p;
    if (p)
      $('tip').textContent =
        '#' + (i + 1) + ' · ' + p.replica + ' · ' + p.ms + ' ms' + (p.attempts > 1 ? ' · retried' : '');
  };
  chart.onpointerleave = () => {
    $('tip').hidden = true;
  };
}
function measure(id, value, unit) {
  $(id).replaceChildren(value === null ? '—' : String(value));
  if (unit && value !== null) $(id).append(node('small', unit));
}
function bar(fraction, cls) {
  const rail = node('div', undefined, cls);
  const fill = node('i');
  fill.style.width = 100 * fraction + '%';
  rail.append(fill);
  return rail;
}
function drawIncident() {
  points = state.phases.flatMap((p) => p.observations);
  const phase = state.phases[index];
  const data = phase?.observations ?? points;
  const total = data.length;
  const count = (predicate) => (total ? data.filter(predicate).length : null);
  measure(
    'correct',
    count((p) => p.correct),
    '/ ' + total,
  );
  measure(
    'timely',
    count((p) => p.ms <= 250 && p.correct),
    '/ ' + total,
  );
  measure(
    'retries',
    count((p) => p.attempts > 1),
  );
  measure(
    'p95',
    total ? Math.ceil(data.map((p) => p.ms).sort((a, b) => a - b)[Math.ceil(0.95 * total) - 1]) : null,
    'ms',
  );
  plot();
  $('stages').replaceChildren(
    ...names.map((name, i) => {
      const b = node('button', name);
      b.disabled = !state.phases[i];
      b.setAttribute('aria-pressed', i === index);
      b.onclick = () => {
        index = index === i ? -1 : i;
        drawIncident();
        $('stages').children[i].focus();
      };
      return b;
    }),
  );
  $('ordinal').textContent = phase
    ? 'STAGE ' + (index + 1) + ' / 6'
    : 'STAGES ' + state.phases.length + ' / 6';
  const selected = phase ?? state.phases.at(-1);
  $('workers').replaceChildren(
    ...['east', 'west'].map((id) => {
      const worker = node('div', undefined, 'worker');
      const title = node('div', undefined, 'row');
      const circuit = selected?.circuits[id];
      const closed = circuit === 'closed';
      title.append(
        node('strong', id),
        node(
          'span',
          selected ? (closed ? 'Closed' : circuit === 'open' ? 'Open' : 'Probing') : 'Pending',
          !closed && selected ? 'off' : '',
        ),
      );
      const outcomes = data.filter((p) => p.replica === id);
      const caption = node('p');
      caption.append(
        node('b', outcomes.length + ' served'),
        node('small', total ? Math.round((100 * outcomes.length) / total) + '% of results' : '—'),
      );
      worker.append(title, caption, bar(total ? outcomes.length / total : 0, 'rail'));
      return worker;
    }),
  );
  $('all').disabled = !phase;
  $('stageLabel').textContent = phase ? phase.name.toUpperCase() : 'CIRCUIT BREAKERS';
  $('detail').textContent = phase
    ? explain[index]
    : state.running
      ? 'Both models run locally. Each stage appears as its requests finish.'
      : state.error
        ? 'Replay the incident to collect all stages.'
        : 'Closed circuits accept traffic. East reopened after a failed probe, then recovered after two successes. Select a stage to inspect it.';
}
function drawBench() {
  const max = Math.max(1, ...state.bench.map((b) => b[metric]));
  $('bars').replaceChildren(
    ...state.bench.map((b) => {
      const el = node('div', undefined, 'bar');
      el.append(
        node('span', b.name),
        bar(b[metric] / max, 'track'),
        node('b', b[metric] + (metric === 'p95' ? ' ms' : '')),
      );
      return el;
    }),
  );
  if (!state.bench.length) $('bars').textContent = 'Waiting for the first policy…';
}
function drawPair() {
  const p = state.pairs[pair];
  if (!p) {
    $('examples').textContent = 'Waiting for MiniLM…';
    return;
  }
  function example(text, label) {
    const box = node('div', text, 'example');
    box.append(node('b', label));
    return box;
  }
  $('examples').replaceChildren(
    example(p.text, p.first),
    node('div', (p.similarity * 100).toFixed(2) + '% similar', 'similarity'),
    example(p.change, p.other),
  );
}
function select(group, handler) {
  const buttons = document.querySelectorAll('[data-' + group + ']');
  buttons.forEach(
    (b) =>
      (b.onclick = () => {
        buttons.forEach((x) => x.setAttribute('aria-pressed', x === b));
        handler(b.dataset[group]);
      }),
  );
}
select('metric', (value) => {
  metric = value;
  drawBench();
});
select('pair', (value) => {
  pair = Number(value);
  drawPair();
});
$('all').onclick = () => {
  index = -1;
  drawIncident();
};
function lock() {
  $('predict').disabled = $('replay').disabled = busy || !state || state.running;
}
async function api(route, body) {
  const res = await fetch(
    '/api/' + route,
    body
      ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
      : {},
  );
  const data = await res.json();
  if (!res.ok) throw new Error(data.error);
  return data;
}
function error(message) {
  $('error').hidden = !message;
  $('error').textContent = message || '';
}
async function refresh() {
  try {
    const next = await api('state');
    if (
      !state ||
      state.step !== next.step ||
      state.generation !== next.generation ||
      state.running !== next.running
    ) {
      if (state?.generation !== next.generation) {
        index = -1;
        $('output').replaceChildren();
      }
      state = next;
      drawIncident();
      drawBench();
      drawPair();
      $('status').textContent = next.step;
      $('status').className = next.running ? 'busy' : '';
      error(next.error);
    }
  } catch {
    state = null;
    error('Connection lost. Waiting for the local server.');
    $('status').textContent = 'Offline';
  }
  lock();
}
$('replay').onclick = async () => {
  busy = true;
  lock();
  try {
    await api('replay', {});
    await refresh();
  } catch (e) {
    error(e.message);
  } finally {
    busy = false;
    lock();
  }
};
document.querySelector('form').onsubmit = async (e) => {
  e.preventDefault();
  busy = true;
  lock();
  error(null);
  $('output').textContent = 'Classifying…';
  try {
    const r = await api('infer', { text: $('text').value });
    $('output').replaceChildren(
      node('b', r.result.label.toUpperCase() + ' · ' + (r.result.score * 100).toFixed(1) + '%'),
      (r.replica ?? 'Exact cache') + ' · ' + r.ms + ' ms · ' + r.result.tokens + ' tokens',
    );
  } catch (e) {
    $('output').textContent = e.message;
  } finally {
    busy = false;
    lock();
  }
};
new ResizeObserver(plot).observe($('canvas'));
async function poll() {
  await refresh();
  setTimeout(poll, state?.running ? 450 : 3500);
}
poll();
