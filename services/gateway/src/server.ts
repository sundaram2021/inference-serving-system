import { chatSettings, registerChat } from './chat.js';
import { createTokenCounter } from './batching/tokenizer.js';
import type { ModelResult } from './types.js';
import Fastify, { type FastifyInstance } from 'fastify';
import { CircuitBreaker } from './breaker/circuitBreaker.js';
import { SemanticCache } from './cache/semanticCache.js';
import {
  applyRuntimeConfig,
  loadConfig,
  mergeConfig,
  type ConfigOverrides,
  type GatewayConfig,
} from './config.js';
import { createEmbeddingService, EmbeddingService } from './embedding/embeddingService.js';
import { createLogger, type Logger } from './logger.js';
import { prometheus } from './metrics/prometheus.js';
import { GatewayMetrics } from './metrics/registry.js';
import { loadCluster } from './distributed/config.js';
import { ReplicaPool } from './distributed/pool.js';
import { Quotas } from './distributed/quotas.js';
import { Router, chooseVersion } from './distributed/rollout.js';
import { SharedStore } from './distributed/store.js';
import { InferencePipeline } from './pipeline.js';

export interface BuiltGateway {
  app: FastifyInstance;
  cfg: GatewayConfig;
  log: Logger;
  metrics: GatewayMetrics;
  cache: SemanticCache<ModelResult>;
  breaker: CircuitBreaker;
  pipeline: InferencePipeline;
  embeddings?: EmbeddingService;
}

function genRequestId(): string {
  return `req_${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}`;
}

export async function buildGateway(
  overrides: ConfigOverrides = {},
  injected: { embeddings?: EmbeddingService; clusterEnv?: NodeJS.ProcessEnv } = {},
): Promise<BuiltGateway> {
  const cfg = mergeConfig(loadConfig(), overrides);
  const cluster = loadCluster(cfg, injected.clusterEnv);
  const chat = chatSettings(
    injected.clusterEnv ?? process.env,
    cluster.clients.map((c) => c.apiKey),
  );
  const log = createLogger(cfg.logLevel, 'gateway');
  const metrics = new GatewayMetrics();

  const embeddings =
    injected.embeddings ?? (cfg.cache.mode === 'shadow' ? await createEmbeddingService(cfg, log) : undefined);
  const cache = new SemanticCache<ModelResult>(() => cfg.cache);
  const store = cluster.redisUrl ? new SharedStore(cluster) : undefined;
  const quotas = new Quotas(
    cluster.clients,
    Math.max(cfg.requestTimeoutMs, chat?.LLM_TIMEOUT_MS ?? 0) + 2000,
    store,
  );
  const pools = new Map<string, ReplicaPool>();
  const deployments = new Map<
    string,
    { pipeline: InferencePipeline; countTokens: (s: string) => number; pool: ReplicaPool; requests: number }
  >();
  const tokenizers = new Map<string, (s: string) => number>();
  for (const version of cluster.models) {
    const modelCfg = { ...cfg, modelId: version.modelId, modelRevision: version.revision };
    const identity = JSON.stringify([version.modelId, version.revision]);
    const countTokens = tokenizers.get(identity) ?? (await createTokenCounter(modelCfg));
    tokenizers.set(identity, countTokens);
    const pool = new ReplicaPool(version, modelCfg, metrics, log, cluster.attempts, () => cfg.modelTimeoutMs);
    const pipeline = new InferencePipeline({
      cfg: modelCfg,
      log,
      embeddings,
      cache,
      pool,
      metrics,
      countTokens,
      store,
    });
    pools.set(version.name, pool);
    deployments.set(version.name, { pipeline, countTokens, pool, requests: 0 });
  }
  const all = [...deployments.values()];
  const app = Fastify({ logger: false, bodyLimit: 1024 * 1024 });
  await store?.start();
  const router = new Router(cluster, pools, store);
  await router.register(app);
  if (chat) registerChat(app, chat, quotas, metrics);
  const stable = () => deployments.get(router.current.stable)!;

  app.addHook('onResponse', async (req, reply) => {
    if (req.routeOptions.url !== '/infer') return;
    metrics.responses.set(reply.statusCode, (metrics.responses.get(reply.statusCode) ?? 0) + 1);
    metrics.httpLatency.record(reply.elapsedTime);
  });

  app.post(
    '/infer',
    {
      schema: {
        body: {
          type: 'object',
          required: ['text'],
          additionalProperties: false,
          properties: {
            text: { type: 'string', minLength: 1, maxLength: 8192 },
          },
        },
      },
    },
    async (req, reply) => {
      const { text } = req.body as { text: string };
      const headerId = req.headers['x-request-id'];
      const requestId =
        typeof headerId === 'string' && headerId.length > 0 ? headerId.slice(0, 64) : genRequestId();
      const budget = req.headers['x-request-timeout-ms'];
      if (budget !== undefined && (typeof budget !== 'string' || !/^[1-9]\d{0,8}$/.test(budget)))
        return reply.code(400).send({ error: 'invalid_timeout' });
      const timeoutMs =
        budget === undefined ? cfg.requestTimeoutMs : Math.min(cfg.requestTimeoutMs, Number(budget));
      const deadline = Date.now() + timeoutMs;
      const tenant = quotas.enabled ? quotas.identify(req.headers.authorization) : undefined;
      if (quotas.enabled && !tenant)
        return reply.header('www-authenticate', 'Bearer').code(401).send({ error: 'unauthorized' });
      const key = req.headers['x-routing-key'];
      if (key !== undefined && (typeof key !== 'string' || !key.length || key.length > 256))
        return reply.code(400).send({ error: 'invalid_routing_key' });
      // Capture one version before any asynchronous work, including quota admission.
      const version = chooseVersion(router.current, tenant?.id ?? '', key ?? text);
      const deployment = deployments.get(version)!;
      reply.header('x-model-version', version);
      reply.header('x-request-id', requestId);
      const controller = new AbortController();
      const disconnect = () => {
        if (!reply.raw.writableEnded) controller.abort();
      };
      reply.raw.once('close', disconnect);
      metrics.inFlight++;
      let release: (() => Promise<void>) | undefined;
      try {
        let cost: number | undefined;
        if (tenant) {
          cost = deployment.countTokens(text);
          const permit = await quotas.enter(tenant, cost);
          if ('error' in permit) {
            if (permit.retryMs)
              reply.header('retry-after', String(Math.max(1, Math.ceil(permit.retryMs / 1000))));
            return reply.code(permit.status).send({ error: permit.error, request_id: requestId });
          }
          release = permit.release;
        }
        deployment.requests++;
        const res = await deployment.pipeline.handle(
          text,
          requestId,
          controller.signal,
          deadline - Date.now(),
          tenant?.id ?? null,
          cost,
        );
        log.info(res.logFields, 'request.completed');
        if (res.headers) {
          for (const [k, v] of Object.entries(res.headers)) reply.header(k, v);
        }
        reply.code(res.status);
        if (!cfg.exposeMeta && res.body && typeof res.body === 'object') {
          const { meta: _meta, ...rest } = res.body as Record<string, unknown>;
          return rest;
        }
        return res.body;
      } finally {
        reply.raw.off('close', disconnect);
        await release?.();
        metrics.inFlight--;
      }
    },
  );

  app.get('/metrics/prometheus', async (_req, reply) => {
    reply.type('text/plain; version=0.0.4; charset=utf-8');
    return prometheus({
      metrics,
      deployments: all,
      route: router.current,
      quotas,
      store,
      embeddings: embeddings?.latency,
    });
  });

  app.get('/readyz', async (_req, reply) => {
    const route = router.current;
    const active = [...pools.values()].filter(
      (p) =>
        (p.version.name === route.stable && route.percent < 100) ||
        (p.version.name === route.canary && route.percent > 0),
    );
    const checks = await Promise.all(active.map((p) => p.ready()));
    const ok = checks.every(Boolean) && (!quotas.enabled || !store || store.ready);
    return reply
      .code(ok ? 200 : 503)
      .send({ status: ok ? 'ready' : 'unavailable', generation: route.generation });
  });

  app.get('/metrics', async () => {
    const now = Date.now();
    const { pipeline, pool } = stable();
    return {
      service: 'inference-gateway',
      now: new Date(now).toISOString(),
      uptime_s: Math.round((now - metrics.startedAt) / 1000),
      requests: {
        total: metrics.requests.value,
        in_flight: metrics.inFlight,
        rate_10s_per_s: metrics.rate.ratePerSec(10, now),
        rate_60s_per_s: metrics.rate.ratePerSec(60, now),
        coalesced: metrics.coalesced.value,
        active_keys: all.reduce((n, d) => n + d.pipeline.flights.size, 0),
        served_by: {
          model: metrics.servedByModel.value,
          cache: metrics.servedByCache.value,
          cache_degraded: metrics.servedDegraded.value,
        },
        errors: {
          '413_token_budget': metrics.tooLarge.value,
          '499_cancelled': metrics.cancelled.value,
          '504_deadline': metrics.deadlineExceeded.value,
          '429_queue_full': metrics.rejected429.value,
          '502_backend_error': metrics.errors502.value,
          '503_circuit_open': metrics.rejected503.value,
        },
      },
      latency_ms: {
        total_request: metrics.totalLatency.snapshot(),
        model_backend_call: metrics.modelCallLatency.snapshot(),
        model_backend_reported_inference: metrics.backendInferenceLatency.snapshot(),
        embedding: embeddings?.latency.snapshot() ?? null,
        batch_queue_wait: metrics.queueWait.snapshot(),
      },
      batching: {
        ...metrics.batchSizes.snapshot(),
        live: pipeline.batcher.stats(),
        input_tokens: metrics.inputTokens.value,
        padded_tokens: metrics.paddedTokens.value,
        rejected_queue_full: metrics.queueRejections.value,
        config: {
          adaptive: cfg.batch.adaptive,
          max_padded_tokens: cfg.batch.maxPaddedTokens,
          window_ms: cfg.batch.windowMs,
          max_batch_size: cfg.batch.maxSize,
          max_concurrent_batches: cfg.batch.maxConcurrentBatches,
          max_queue_depth: cfg.batch.maxQueueDepth,
        },
      },
      semantic_cache: { mode: cfg.cache.mode, ...cache.snapshot() },
      circuit_breaker:
        pool.members.length === 1 ? pool.members[0]!.breaker.snapshot() : { state: pool.currentState() },
      chat: chat
        ? {
            model: chat.LLM_MODEL,
            in_flight: metrics.chatActive,
            succeeded: metrics.chatSuccess.value,
            failed: metrics.chatFailed.value,
            overloaded: metrics.chatOverload.value,
            cancelled: metrics.chatCancelled.value,
            latency_ms: metrics.chatLatency.snapshot(),
          }
        : undefined,
      rollout: router.current,
      versions: all.map((d) => ({
        name: d.pool.version.name,
        model: d.pool.version.modelId,
        revision: d.pool.version.revision,
        requests: d.requests,
        state: d.pool.currentState(),
        replicas: d.pool.snapshot(),
        batching: d.pipeline.batcher.stats(),
      })),
      shared_cache: store?.snapshot() ?? null,
      quotas: quotas.snapshot(),
      model_backend: {
        items: metrics.backendItems.value,
        successes: metrics.backendSuccesses.value,
        cancelled: metrics.backendCancelled.value,
        calls: metrics.backendCalls.value,
        failures: metrics.backendFailures.value,
        timeout_ms: cfg.modelTimeoutMs,
      },
      embedder: {
        name: embeddings?.name ?? 'disabled',
        dims: embeddings?.dims ?? 0,
        ready: embeddings?.ready ?? true,
        queue: embeddings?.stats(),
        failures: metrics.embedFailures.value,
      },
    };
  });

  app.get('/healthz', async () => ({
    status: 'ok',
    embedder_ready: embeddings?.ready ?? true,
    breaker_state: stable().pool.currentState(),
    version: router.current.stable,
  }));

  if (cfg.adminEnabled) {
    app.get('/admin/config', async () => ({ ...cfg, modelBackendUrl: undefined }));

    app.post('/admin/config', async (req, reply) => {
      const patch = (req.body ?? {}) as Record<string, unknown>;
      const previousCache = cfg.cache.enabled;
      const { applied, rejected } = applyRuntimeConfig(cfg, patch);
      if (previousCache !== cfg.cache.enabled) cache.clear();
      if (Object.keys(applied).length > 0) {
        for (const d of all) d.pipeline.batcher.reschedule();
        log.warn({ applied }, 'admin.config_changed');
      }
      if (Object.keys(rejected).length > 0 && Object.keys(applied).length === 0) {
        return reply.code(400).send({ applied, rejected });
      }
      return { applied, rejected };
    });

    app.post('/admin/metrics/reset', async (_req, reply) => {
      if (
        metrics.inFlight ||
        metrics.chatActive ||
        metrics.backendCalls.value !==
          metrics.backendFailures.value + metrics.backendSuccesses.value + metrics.backendCancelled.value ||
        all.some((d) => d.pipeline.batcher.stats().inFlight) ||
        embeddings?.stats().inFlight
      )
        return reply.code(409).send({ error: 'busy' });
      embeddings?.latency.reset();
      metrics.resetAll();
      cache.resetStats();
      for (const d of all) {
        d.pool.reset();
        d.requests = 0;
      }
      quotas.reset();
      store?.reset();
      log.warn('admin.metrics_reset');
      return { ok: true };
    });

    app.post('/admin/cache/clear', async () => {
      cache.clear();
      log.warn('admin.cache_cleared');
      return { ok: true };
    });
  }

  const sweepTimer = setInterval(() => {
    const removed = cache.sweep();
    if (removed > 0) log.debug({ removed }, 'cache.sweep');
  }, cfg.cache.sweepIntervalMs);
  sweepTimer.unref();
  app.addHook('onClose', async () => {
    clearInterval(sweepTimer);
    store?.close();
    await embeddings?.close();
  });

  return {
    app,
    cfg,
    log,
    metrics,
    cache,
    breaker: stable().pool.members[0]!.breaker,
    pipeline: stable().pipeline,
    embeddings,
  };
}
