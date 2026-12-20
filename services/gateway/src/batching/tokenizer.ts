import type { GatewayConfig } from '../config.js';

export async function createTokenCounter(cfg: GatewayConfig): Promise<(text: string) => number> {
  if (cfg.modelMode === 'stub')
    return (text) => Math.max(1, text.split(/[^a-zA-Z']+/).filter(Boolean).length);
  const { AutoTokenizer, env } = await import('@huggingface/transformers');
  if (cfg.embedding.cacheDir) env.cacheDir = cfg.embedding.cacheDir;
  const tokenizer = await AutoTokenizer.from_pretrained(cfg.modelId, { revision: cfg.modelRevision });
  // Match TextClassificationPipeline including special tokens and truncation.
  return (text) => tokenizer(text, { truncation: true, return_tensor: false }).input_ids.length;
}
