import { once } from 'node:events';
import type { FastifyInstance, FastifyReply } from 'fastify';
import { z } from 'zod';
import type { Quotas } from './distributed/quotas.js';
import type { GatewayMetrics } from './metrics/registry.js';

const settings = z.object({
  LLM_URL: z.url({ protocol: /^https?$/ }).refine((s) => new URL(s).origin === s.replace(/\/$/, '')),
  LLM_MODEL: z.string().regex(/^[\w.-][\w./-]{0,127}$/),
  LLM_API_KEY: z
    .string()
    .regex(/^[!-~]{16,512}$/)
    .optional(),
  LLM_MAX_IN_FLIGHT: z.coerce.number().int().min(1).max(2048).default(64),
  LLM_MAX_TOKENS: z.coerce.number().int().min(1).max(8192).default(512),
  LLM_TIMEOUT_MS: z.coerce.number().int().min(100).max(300000).default(120000),
});
type Settings = z.infer<typeof settings>;

export function chatSettings(env: NodeJS.ProcessEnv, tenantKeys: string[]) {
  if (!Object.keys(env).some((k) => k.startsWith('LLM_'))) return;
  const result = settings.safeParse(env);
  if (
    !result.success ||
    !tenantKeys.length ||
    (result.data.LLM_API_KEY && tenantKeys.includes(result.data.LLM_API_KEY))
  )
    throw new Error('Invalid LLM configuration. Set LLM_URL, LLM_MODEL and independent tenant credentials.');
  return result.data;
}

const input = z.strictObject({
  model: z.string(),
  messages: z
    .array(
      z.strictObject({
        role: z.enum(['system', 'user', 'assistant']),
        content: z.string().min(1).max(32768),
      }),
    )
    .min(1)
    .max(64),
  max_tokens: z.int().positive().optional(),
  temperature: z.number().min(0).max(2).optional(),
  stream: z.boolean().default(false),
});
const envelope = z.object({
  id: z.string().min(1),
  model: z.string(),
  created: z.int().nonnegative(),
});
const finish = z.enum(['length', 'stop', 'content_filter']);
const completion = envelope.extend({
  object: z.literal('chat.completion'),
  choices: z
    .array(
      z.object({
        index: z.literal(0),
        finish_reason: finish,
        message: z.object({ role: z.literal('assistant'), content: z.string() }),
      }),
    )
    .length(1),
  usage: z
    .object({
      prompt_tokens: z.int().nonnegative(),
      completion_tokens: z.int().nonnegative(),
      total_tokens: z.int().nonnegative(),
    })
    .optional(),
});
const chunk = envelope.extend({
  object: z.literal('chat.completion.chunk'),
  choices: z
    .array(
      z.object({
        index: z.literal(0),
        finish_reason: finish.nullable(),
        delta: z.object({ role: z.literal('assistant').optional(), content: z.string().nullish() }),
      }),
    )
    .length(1),
});

// Bound decoded data even when the backend uses chunked transfer or compression.
async function* read(response: Response, limit: number) {
  if (!response.body) throw new Error('missing body');
  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8', { fatal: true });
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      limit -= value.byteLength;
      if (limit < 0) throw new Error('oversized response');
      yield decoder.decode(value, { stream: true });
    }
    yield decoder.decode();
  } finally {
    await reader.cancel().catch(() => {});
  }
}

async function json(response: Response) {
  let body = '';
  for await (const part of read(response, 1024 * 1024)) body += part;
  return JSON.parse(body);
}

// Both vLLM and llama.cpp use one data line per event. Never replay a partial generation.
async function stream(response: Response, model: string, reply: FastifyReply, signal: AbortSignal) {
  let pending = '',
    id = '',
    finished = false;
  for await (const part of read(response, 8 * 1024 * 1024)) {
    pending += part;
    let end: number;
    while ((end = pending.indexOf('\n')) >= 0) {
      const line = pending.slice(0, end).trim();
      pending = pending.slice(end + 1);
      if (!line || line.startsWith(':')) continue;
      if (!line.startsWith('data:')) throw new Error('invalid SSE');
      const data = line.slice(5).trim();
      if (finished && data === '[DONE]') {
        reply.raw.end('data: [DONE]\n\n');
        return;
      }
      const frame = chunk.parse(JSON.parse(data));
      if (finished || frame.model !== model || (id && frame.id !== id)) throw new Error('invalid chunk');
      if (!id) {
        id = frame.id;
        reply.hijack();
        reply.raw.writeHead(200, {
          'content-type': 'text/event-stream; charset=utf-8',
          'cache-control': 'no-store',
          'x-accel-buffering': 'no',
        });
      }
      finished = frame.choices[0]!.finish_reason !== null;
      if (!reply.raw.write('data: ' + JSON.stringify(frame) + '\n\n'))
        await once(reply.raw, 'drain', { signal });
    }
    if (pending.length > 65536) throw new Error('oversized event');
  }
  throw new Error('truncated stream');
}

export function registerChat(app: FastifyInstance, cfg: Settings, quotas: Quotas, metrics: GatewayMetrics) {
  const origin = new URL(cfg.LLM_URL).origin;
  // A fresh connection gives a Kubernetes Service a chance to select newly ready pods.
  const headers = {
    'content-type': 'application/json',
    connection: 'close',
    ...(cfg.LLM_API_KEY ? { authorization: 'Bearer ' + cfg.LLM_API_KEY } : {}),
  };

  app.get('/readyz/chat', async (_req, reply) => {
    try {
      const res = await fetch(origin + '/v1/models', {
        headers,
        redirect: 'error',
        signal: AbortSignal.timeout(2000),
      });
      if (res.ok) {
        const list = z.object({ data: z.array(z.object({ id: z.string() })) }).parse(await json(res));
        if (list.data.some((m) => m.id === cfg.LLM_MODEL)) return { status: 'ready' };
      } else await res.body?.cancel();
    } catch {
      /* readiness contains no backend details */
    }
    return reply.code(503).send({ status: 'unavailable' });
  });

  app.post('/v1/chat/completions', { bodyLimit: 128 * 1024 }, async (req, reply) => {
    reply.header('cache-control', 'no-store');
    const tenant = quotas.identify(req.headers.authorization);
    if (!tenant) return reply.header('www-authenticate', 'Bearer').code(401).send({ error: 'unauthorized' });
    const parsed = input.safeParse(req.body);
    if (!parsed.success || parsed.data.model !== cfg.LLM_MODEL)
      return reply.code(400).send({ error: 'invalid_chat_request' });
    const body = parsed.data;
    const max = body.max_tokens ?? Math.min(128, cfg.LLM_MAX_TOKENS);
    if (max > cfg.LLM_MAX_TOKENS) return reply.code(400).send({ error: 'max_tokens_exceeded' });
    // Reserve explicit byte-based units, including message framing and the entire output allowance.
    // Never charge a chat prompt using the classifier's truncating tokenizer.
    const cost = body.messages.reduce((n, m) => n + Buffer.byteLength(m.content) + 8, max + 32);
    if (metrics.chatActive >= cfg.LLM_MAX_IN_FLIGHT) {
      metrics.chatOverload.inc();
      return reply.header('retry-after', '1').code(429).send({ error: 'chat_busy' });
    }
    metrics.chatActive++;
    const start = performance.now();
    const controller = new AbortController();
    const disconnect = () => {
      if (!reply.raw.writableEnded) controller.abort();
    };
    reply.raw.once('close', disconnect);
    const deadline = AbortSignal.timeout(cfg.LLM_TIMEOUT_MS);
    const signal = AbortSignal.any([deadline, controller.signal]);
    let release: (() => Promise<void>) | undefined;
    try {
      const permit = await quotas.enter(tenant, cost);
      if ('error' in permit) {
        if (permit.retryMs) reply.header('retry-after', String(Math.ceil(permit.retryMs / 1000)));
        return reply.code(permit.status).send({ error: permit.error });
      }
      release = permit.release;
      signal.throwIfAborted();
      const res = await fetch(origin + '/v1/chat/completions', {
        method: 'POST',
        redirect: 'error',
        headers,
        signal,
        body: JSON.stringify({ ...body, max_tokens: max }),
      });
      if (!res.ok) {
        await res.body?.cancel();
        if (res.status === 400 || res.status === 422)
          return reply.code(400).send({ error: 'chat_input_rejected' });
        if (res.status === 429 || res.status === 503) {
          metrics.chatOverload.inc();
          return reply.header('retry-after', '1').code(503).send({ error: 'chat_busy' });
        }
        throw new Error('upstream error');
      }
      if (body.stream) {
        await stream(res, cfg.LLM_MODEL, reply, signal);
        metrics.chatSuccess.inc();
        return;
      }
      const result = completion.parse(await json(res));
      if (result.model !== cfg.LLM_MODEL || (result.usage && result.usage.completion_tokens > max))
        throw new Error('invalid generation');
      metrics.chatSuccess.inc();
      return result;
    } catch {
      if (controller.signal.aborted) metrics.chatCancelled.inc();
      else metrics.chatFailed.inc();
      if (reply.raw.headersSent || controller.signal.aborted) {
        reply.raw.destroy();
        return;
      }
      return deadline.aborted
        ? reply.code(504).send({ error: 'chat_timeout' })
        : reply.code(502).send({ error: 'chat_backend_failed' });
    } finally {
      reply.raw.off('close', disconnect);
      controller.abort();
      await release?.();
      metrics.chatActive--;
      metrics.chatLatency.record(performance.now() - start);
    }
  });
}
