/** Thin HTTP client for the model backend, with per-call timeout. */
import type { GatewayConfig } from './config.js';
import { BackendHttpError } from './errors.js';
import type { BackendBatchResponse, InferenceInput } from './types.js';

export class ModelClient {
  constructor(private readonly opts: () => { baseUrl: string; timeoutMs: number }) {}

  async inferBatch(
    inputs: InferenceInput[],
    batchId: string,
    signal?: AbortSignal,
  ): Promise<BackendBatchResponse> {
    const o = this.opts();
    let res: Response;
    try {
      res = await fetch(`${o.baseUrl}/infer`, {
        method: 'POST',
        redirect: 'error',
        headers: {
          'content-type': 'application/json',
          // Avoid pinning long-lived connections to old pods after Service scale-out.
          ...(process.env.MODEL_SERVICE_BALANCING === 'true' ? { connection: 'close' } : {}),
        },
        body: JSON.stringify({ batch_id: batchId, inputs }),
        signal: signal
          ? AbortSignal.any([signal, AbortSignal.timeout(o.timeoutMs)])
          : AbortSignal.timeout(o.timeoutMs),
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      throw new BackendHttpError(0, `model backend unreachable: ${msg}`);
    }
    if (!res.ok) {
      await res.body?.cancel().catch(() => {});
      throw new BackendHttpError(res.status, 'model backend returned ' + res.status);
    }
    return (await res.json()) as BackendBatchResponse;
  }

  async health(cfg: GatewayConfig): Promise<boolean> {
    try {
      const res = await fetch(`${this.opts().baseUrl}/healthz`, {
        signal: AbortSignal.timeout(1500),
        redirect: 'error',
      });
      if (!res.ok) {
        await res.body?.cancel();
        return false;
      }
      const body = (await res.json()) as Record<string, unknown>;
      return (
        body.status === 'ok' &&
        body.mode === cfg.modelMode &&
        (cfg.modelMode === 'stub' || (body.model === cfg.modelId && body.revision === cfg.modelRevision))
      );
    } catch {
      return false;
    }
  }
}
