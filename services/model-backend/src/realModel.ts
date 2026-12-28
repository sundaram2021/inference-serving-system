import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { access } from 'node:fs/promises';
import { setTimeout as sleep } from 'node:timers/promises';
import type { PreTrainedModel, PreTrainedTokenizer } from '@huggingface/transformers';
import type { FaultInjector } from './faults.js';
import { Semaphore } from './semaphore.js';
import type { BatchOutput, InferenceInput, ModelResult } from './stubModel.js';

/** Binary SST-2 classifier. Measure tokens using the attention
 * mask of the exact input sent to ONNX, excluding padding. */
export class RealModel {
  private device: Semaphore;
  private tokenizer?: PreTrainedTokenizer;
  private model?: PreTrainedModel;
  constructor(
    readonly name: string,
    private faults: FaultInjector,
    private revision: string,
    limit: number,
    private threads = 0,
    private executionDevice: 'cpu' | 'cuda' = 'cpu',
  ) {
    this.device = new Semaphore(1, limit);
  }
  get queueDepth() {
    return this.device.queueDepth;
  }

  async init() {
    if (this.executionDevice === 'cuda') {
      // The CPU-only package also advertises CUDA as supported. Verify the actual provider file.
      const runtime = dirname(createRequire(import.meta.url).resolve('onnxruntime-node'));
      const lib = join(runtime, '../bin/napi-v3/linux/x64/libonnxruntime_providers_cuda.so');
      await access(lib).catch(() => {
        throw new Error('ONNX_DEVICE=cuda requires the Linux x64 CUDA provider. Use the CUDA image.');
      });
    }
    const { AutoTokenizer, AutoModelForSequenceClassification, env } = await import(
      '@huggingface/transformers'
    );
    if (process.env.TRANSFORMERS_CACHE_DIR) env.cacheDir = process.env.TRANSFORMERS_CACHE_DIR;
    const options = { revision: this.revision };
    this.tokenizer = await AutoTokenizer.from_pretrained(this.name, options);
    this.model = await AutoModelForSequenceClassification.from_pretrained(this.name, {
      ...options,
      device: this.executionDevice,
      dtype: this.executionDevice === 'cuda' ? 'fp32' : 'q8',
      // Co-located replicas must not each allocate a full host-sized thread pool.
      session_options: this.threads ? { intraOpNumThreads: this.threads, interOpNumThreads: 1 } : {},
    });
    const labels = (this.model.config as { id2label?: Record<number, string> }).id2label;
    if (
      labels?.[0]?.toLowerCase() !== 'negative' ||
      labels?.[1]?.toLowerCase() !== 'positive' ||
      Object.keys(labels).length !== 2
    )
      throw new Error('Expected an SST-2 model with negative and positive labels');
  }

  async close() {
    await this.model?.dispose();
  }

  async inferBatch(inputs: InferenceInput[], signal?: AbortSignal): Promise<BatchOutput> {
    if (!this.model || !this.tokenizer) throw new Error('model not initialized');
    const queuedAt = performance.now();
    await this.device.acquire(signal);
    const t = performance.now();
    const queueWaitMs = Math.round(t - queuedAt);
    try {
      signal?.throwIfAborted();
      this.faults.maybeFail();
      const extra = this.faults.extraLatencyMsNow();
      if (extra) await sleep(extra, undefined, { signal });
      const encoded = this.tokenizer(
        inputs.map((i) => i.text),
        { padding: true, truncation: true },
      );
      const mask = encoded.attention_mask.tolist() as bigint[][];
      const { logits } = await this.model(encoded);
      const scores = logits.tolist() as number[][];
      const outputs = inputs.map(({ id }, idx) => {
        const [neg, pos] = scores[idx]!;
        if (neg === undefined || pos === undefined || !Number.isFinite(neg) || !Number.isFinite(pos))
          throw new Error('invalid model logits');
        // Stable two-class softmax for the winning label.
        const result: ModelResult = {
          label: pos > neg ? 'positive' : 'negative',
          score: Math.round(1000 / (1 + Math.exp(-Math.abs(pos - neg)))) / 1000,
          model: this.name,
          tokens: mask[idx]!.reduce((n, v) => n + Number(v), 0),
        };
        return { id, result };
      });
      return { outputs, queueWaitMs, inferenceMs: Math.round(performance.now() - t) };
    } finally {
      this.device.release();
    }
  }
}
