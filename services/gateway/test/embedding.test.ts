import { expect, it } from 'vitest';
import { EmbeddingService } from '../src/embedding/embeddingService.js';
import { QueueFullError } from '../src/errors.js';

it('bounds embedding work and cancels a waiter before an embedding slot opens', async () => {
  const calls: string[][] = [];
  const release: Array<() => void> = [];
  const embeddings = new EmbeddingService(
    {
      name: 'controlled',
      dims: 1,
      async init() {},
      async embed(texts) {
        calls.push(texts);
        await new Promise<void>((done) => release.push(done));
        return texts.map(() => new Float32Array([1]));
      },
    },
    () => ({ windowMs: 1, maxBatchSize: 1, maxQueueDepth: 1 }),
  );
  await embeddings.init();
  const a = embeddings.embedOne('a'),
    b = embeddings.embedOne('b');
  const c = new AbortController();
  const queued = embeddings.embedOne('cancel', { signal: c.signal });
  await expect(embeddings.embedOne('overflow')).rejects.toBeInstanceOf(QueueFullError);
  c.abort();
  await expect(queued).rejects.toThrow();
  expect(embeddings.stats().queueDepth).toBe(0);
  release.forEach((r) => r());
  await Promise.all([a, b]);
  expect(calls).toEqual([['a'], ['b']]);
});
