import { once } from 'node:events';
import { createServer, type Server } from 'node:http';
import { afterEach, describe, expect, it } from 'vitest';
import { buildGateway, type BuiltGateway } from '../src/server.js';
import { chatSettings } from '../src/chat.js';

const apiKey = 'test-only-tenant-key';
const upstream = 'test-only-engine-key';
const tenant = {
  id: 'client',
  apiKey,
  rps: 1000,
  burst: 100,
  maxTokens: 1024,
  maxInFlight: 4,
  tokensPerMinute: 10000,
};
const model = 'qwen';
const payload = { model, messages: [{ role: 'user', content: 'some private prompt' }], max_tokens: 32 };
const headers = { authorization: 'Bearer ' + apiKey, 'content-type': 'application/json' };
const base = { id: 'id', model, created: 123 };
const result = {
  ...base,
  object: 'chat.completion',
  choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content: 'answer' } }],
};
const event = (content: string, finish_reason: string | null = null) =>
  'data: ' +
  JSON.stringify({
    ...base,
    object: 'chat.completion.chunk',
    choices: [{ delta: { content }, index: 0, finish_reason }],
  }) +
  '\r\n\r\n';
let server: Server;
let gateway: BuiltGateway;
let calls: { path: string; auth?: string; data: Record<string, unknown> }[];
type Handle = Parameters<typeof createServer>[1];

async function start(handler: NonNullable<Handle>, env = {}) {
  calls = [];
  server = createServer(async (req, res) => {
    let raw = '';
    for await (const buf of req) raw += buf;
    calls.push({ path: req.url!, auth: req.headers.authorization, data: raw ? JSON.parse(raw) : {} });
    handler(req, res);
  }).listen(0, '127.0.0.1');
  await once(server, 'listening');
  const addr = server.address();
  if (!addr || typeof addr === 'string') throw new Error('missing port');
  gateway = await buildGateway(
    { logLevel: 'silent', modelMode: 'stub' },
    {
      clusterEnv: {
        LLM_URL: 'http://127.0.0.1:' + addr.port,
        LLM_MODEL: model,
        LLM_API_KEY: upstream,
        TENANTS_JSON: JSON.stringify([tenant]),
        ...env,
      },
    },
  );
  return gateway.app.listen({ host: '127.0.0.1', port: 0 });
}
const path = '/v1/chat/completions';
const send = (patch = {}, auth = headers.authorization) =>
  gateway.app.inject({
    url: path,
    method: 'POST',
    headers: { ...headers, authorization: auth },
    payload: { ...payload, ...patch },
  });
afterEach(async () => {
  server?.closeAllConnections();
  server?.close();
  await gateway?.app.close();
});

describe('chat gateway', () => {
  it('stays disabled by default and rejects partial or unsafe configuration without disclosing keys', () => {
    expect(chatSettings({}, [])).toBeUndefined();
    for (const [env, keys] of [
      [{ LLM_URL: 'http://internal', LLM_MODEL: model }, []],
      [{ LLM_MODEL: model }, [apiKey]],
      [{ LLM_URL: 'http://user:secret@host', LLM_MODEL: model }, [apiKey]],
      [{ LLM_URL: 'http://internal', LLM_MODEL: model, LLM_API_KEY: apiKey }, [apiKey]],
    ] as const)
      expect(() => chatSettings(env, [...keys])).toThrow(/^Invalid LLM configuration/);
  });
  it('authenticates, reserves input plus output units and rejects unsupported fields before dispatch', async () => {
    await start((_req, res) => res.end());
    expect((await send({}, 'wrong')).statusCode).toBe(401);
    for (const patch of [
      { model: 'other' },
      { n: 2 },
      { max_tokens: 0 },
      { max_tokens: 513 },
      { stream: 'true' },
      { messages: [] },
      { temperature: 3 },
    ])
      expect((await send(patch)).statusCode).toBe(400);
    expect((await send({ messages: [{ role: 'user', content: 'x'.repeat(980) }] })).statusCode).toBe(413);
    expect(calls).toHaveLength(0);
  });
  it('uses a separate backend key and never caches chat or exposes extra backend fields', async () => {
    await start((req, res) =>
      res.end(
        JSON.stringify(req.url === '/v1/models' ? { data: [{ id: model }] } : { ...result, extra: upstream }),
      ),
    );
    expect((await gateway.app.inject('/readyz/chat')).statusCode).toBe(200);
    for (let i = 0; i < 2; i++) expect((await send()).json()).toEqual(result);
    expect(calls.map((c) => c.path)).toEqual(['/v1/models', path, path]);
    expect(calls.every((c) => c.auth === 'Bearer ' + upstream)).toBe(true);
    expect(calls[1]!.data).toEqual({ ...payload, stream: false });
    const metrics = (await gateway.app.inject('/metrics/prometheus')).body;
    expect(metrics).toContain('inference_chat_events_total{outcome="succeeded"} 2');
    for (const value of [apiKey, upstream, 'private prompt']) expect(metrics).not.toContain(value);
  });
  it('validates the configured model, bounds responses and refuses redirects and upstream errors', async () => {
    await start((req, res) => {
      if (req.url === '/v1/models') return res.end(JSON.stringify({ data: [{ id: 'wrong' }] }));
      switch (calls.length) {
        case 2:
          return res.end(JSON.stringify({ ...result, model: 'other' }));
        case 3:
          return res.end('x'.repeat(1024 * 1024 + 1));
        case 4:
          return res.writeHead(307, { location: '/elsewhere' }).end();
        case 5:
          return res.writeHead(429).end(upstream);
        default:
          return res.writeHead(500).end(upstream);
      }
    });
    expect((await gateway.app.inject('/readyz/chat')).statusCode).toBe(503);
    for (const status of [502, 502, 502, 503, 502]) {
      const response = await send();
      expect(response.statusCode).toBe(status);
      expect(response.body).not.toContain(upstream);
    }
    expect(calls).toHaveLength(6);
  });
  it('preserves split Unicode SSE frames, requires a terminal event and releases the slot', async () => {
    const url = await start((_req, res) => {
      const buf = Buffer.from(event('🎉') + event('', 'stop') + 'data: [DONE]\n\n');
      const i = buf.indexOf('🎉') + 1;
      res.write(buf.subarray(0, i));
      setTimeout(() => res.end(buf.subarray(i)), 15);
    });
    const res = await fetch(url + path, {
      method: 'POST',
      headers,
      body: JSON.stringify({ ...payload, stream: true }),
    });
    expect(res.headers.get('content-type')).toContain('text/event-stream');
    const data = await res.text();
    expect(data).toContain('🎉');
    expect(data.endsWith('data: [DONE]\n\n')).toBe(true);
    expect(gateway.metrics.chatActive).toBe(0);
  });
  it('blocks excess concurrency and aborts the engine on a client disconnect', async () => {
    let closed!: () => void;
    const done = new Promise<void>((resolve) => {
      closed = resolve;
    });
    const url = await start(
      (_req, res) => {
        res.once('close', closed);
        res.write(event('hello'));
      },
      { LLM_MAX_IN_FLIGHT: '1' },
    );
    const controller = new AbortController();
    const res = await fetch(url + path, {
      method: 'POST',
      headers,
      signal: controller.signal,
      body: JSON.stringify({ ...payload, stream: true }),
    });
    expect(res.ok).toBe(true);
    expect((await send()).statusCode).toBe(429);
    controller.abort();
    await done;
    expect(calls).toHaveLength(1);
    expect(gateway.metrics.chatActive).toBe(0);
    expect(gateway.metrics.chatCancelled.value).toBe(1);
  });
  it('closes truncated streams without a success marker or retry', async () => {
    const url = await start((_req, res) => {
      res.write(event('partial'));
      setTimeout(() => res.end(), 50);
    });
    await expect(
      fetch(url + path, { method: 'POST', headers, body: JSON.stringify({ ...payload, stream: true }) }).then(
        (res) => res.text(),
      ),
    ).rejects.toThrow();
    expect(calls).toHaveLength(1);
    expect(gateway.metrics.chatFailed.value).toBe(1);
  });
  it('times out stalled engines and releases admission for the next caller', async () => {
    await start(
      (_req, res) => {
        if (calls.length > 1) res.end(JSON.stringify(result));
      },
      { LLM_TIMEOUT_MS: '300', LLM_MAX_IN_FLIGHT: '1' },
    );
    expect((await send()).statusCode).toBe(504);
    expect((await send()).statusCode).toBe(200);
    expect(gateway.metrics.chatActive).toBe(0);
  });
});
