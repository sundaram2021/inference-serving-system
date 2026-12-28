import { BackendBusyError } from './semaphore.js';
import Fastify, { type FastifyInstance } from 'fastify';
import { loadConfig, type BackendConfig } from './config.js';
import { createLogger, type Logger } from './logger.js';
import { FaultInjector, type FaultMode } from './faults.js';
import { StubModel, type InferenceInput } from './stubModel.js';
import { RealModel } from './realModel.js';

export interface BuiltBackend {
  app: FastifyInstance;
  cfg: BackendConfig;
  log: Logger;
  faults: FaultInjector;
  modelName: string;
}

interface InferBody {
  batch_id?: string;
  inputs: InferenceInput[];
}

export async function buildBackend(overrides: Partial<BackendConfig> = {}): Promise<BuiltBackend> {
  const base = loadConfig();
  const cfg: BackendConfig = {
    ...base,
    ...overrides,
    stub: { ...base.stub, ...(overrides.stub ?? {}) },
    real: { ...base.real, ...(overrides.real ?? {}) },
  };
  const log = createLogger(cfg.logLevel, 'model-backend');
  const faults = new FaultInjector();

  let model: StubModel | RealModel;
  if (cfg.mode === 'real') {
    const real = new RealModel(
      cfg.real.modelId,
      faults,
      cfg.revision,
      cfg.maxQueue,
      cfg.real.threads,
      cfg.real.device,
    );
    log.info({ model: cfg.real.modelId }, 'model.loading');
    await real.init();
    if (cfg.real.device === 'cuda') await real.inferBatch([{ id: 'warmup', text: 'A wonderful movie.' }]);
    log.info({ model: cfg.real.modelId, device: cfg.real.device }, 'model.ready');
    model = real;
  } else {
    model = new StubModel(cfg.stub, faults, Math.random, cfg.maxQueue);
    log.info({ model: model.name, ...cfg.stub }, 'model.ready (stub)');
  }

  const app = Fastify({ logger: false, bodyLimit: 8 * 1024 * 1024 });

  if (model instanceof RealModel) {
    const real = model;
    app.addHook('onClose', async () => real.close());
  }
  const stats = { active: 0, batches: 0, items: 0, failures: 0, cancelled: 0, rejected: 0 };

  app.post(
    '/infer',
    {
      schema: {
        body: {
          type: 'object',
          required: ['inputs'],
          additionalProperties: false,
          properties: {
            batch_id: { type: 'string', maxLength: 128 },
            inputs: {
              type: 'array',
              minItems: 1,
              maxItems: cfg.maxBatchSize,
              items: {
                type: 'object',
                required: ['id', 'text'],
                additionalProperties: false,
                properties: {
                  id: { type: 'string', minLength: 1, maxLength: 128 },
                  text: { type: 'string', minLength: 1, maxLength: cfg.maxTextLen },
                },
              },
            },
          },
        },
      },
    },
    async (req, reply) => {
      const body = req.body as InferBody;
      const controller = new AbortController();
      const disconnect = () => {
        if (!reply.raw.writableEnded) controller.abort();
      };
      reply.raw.once('close', disconnect);
      const t0 = performance.now();
      stats.active++;
      try {
        const out = await model.inferBatch(body.inputs, controller.signal);
        stats.batches++;
        stats.items += body.inputs.length;
        log.info(
          {
            batch_id: body.batch_id ?? null,
            batch_size: body.inputs.length,
            queue_wait_ms: out.queueWaitMs,
            inference_ms: out.inferenceMs,
            total_ms: Math.round(performance.now() - t0),
          },
          'batch.served',
        );
        return {
          batch_id: body.batch_id ?? null,
          model: model.name,
          revision: cfg.mode === 'real' ? cfg.revision : undefined,
          batch_size: body.inputs.length,
          inference_ms: out.inferenceMs,
          queue_wait_ms: out.queueWaitMs,
          outputs: out.outputs,
        };
      } catch (err) {
        if (controller.signal.aborted) {
          stats.cancelled++;
          return;
        }
        if (err instanceof BackendBusyError) {
          stats.rejected++;
          return reply.code(429).send({ error: 'device_queue_full' });
        }
        stats.failures++;
        const message = err instanceof Error ? err.message : String(err);
        log.error(
          { batch_id: body.batch_id ?? null, batch_size: body.inputs.length, err: message },
          'batch.failed',
        );
        return reply.code(500).send({ error: 'inference_failed' });
      } finally {
        stats.active--;
        reply.raw.off('close', disconnect);
      }
    },
  );

  // The listener starts only after model initialization completes.
  app.get('/readyz', async () => ({ status: 'ready', mode: cfg.mode }));
  app.get('/healthz', async () => ({
    status: 'ok',
    model: model.name,
    device: cfg.mode === 'real' ? cfg.real.device : undefined,
    mode: cfg.mode,
    revision: cfg.mode === 'real' ? cfg.revision : undefined,
    queue_depth: model.queueDepth,
    fault: cfg.faultEnabled ? faults.current() : undefined,
    stats,
  }));

  if (cfg.faultEnabled) {
    // ---- Fault-injection admin API (used by the load test / demos) ----
    app.post('/admin/fault', async (req, reply) => {
      const body = (req.body ?? {}) as {
        mode?: FaultMode;
        error_rate?: number;
        extra_latency_ms?: number;
        duration_ms?: number;
      };
      const mode = body.mode ?? 'none';
      if (!['none', 'error', 'slow'].includes(mode)) {
        return reply.code(400).send({ error: 'bad_request', message: `unknown fault mode: ${mode}` });
      }
      const state = faults.set(mode, {
        errorRate: body.error_rate,
        extraLatencyMs: body.extra_latency_ms,
        durationMs: body.duration_ms,
      });
      log.warn({ fault: state }, 'fault.set');
      return state;
    });

    app.get('/admin/fault', async () => faults.current());
  }

  return { app, cfg, log, faults, modelName: model.name };
}
