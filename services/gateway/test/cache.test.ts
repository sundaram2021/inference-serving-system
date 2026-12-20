import { describe, it, expect } from 'vitest';
import { SemanticCache } from '../src/cache/semanticCache.js';

const v = (x: number) => new Float32Array([x, Math.sqrt(1 - x * x)]);
function setup() {
  let now = 0;
  const opts = {
    enabled: true,
    similarityThreshold: 0.9,
    ttlMs: 1000,
    maxSize: 2,
    serveStaleWhenOpen: true,
    staleGraceFactor: 3,
  };
  const cache = new SemanticCache<string>(
    () => opts,
    () => now,
  );
  return { cache, opts, tick: (ms: number) => (now += ms) };
}
describe('exact cache and read-only similarity candidates', () => {
  it('keeps raw inputs distinct even for identical vectors', () => {
    const { cache } = setup();
    cache.insert('Hello World', v(1), 'one');
    expect(cache.exact('hello world')).toBeNull();
    expect(cache.exact('Hello  World')).toBeNull();
    expect(cache.candidate(v(1))?.response).toBe('one');
    expect(cache.snapshot().hits).toBe(0);
  });
  it('finds the closest neighbor above threshold', () => {
    const { cache } = setup();
    cache.insert('a', v(0.98), 'A');
    cache.insert('b', v(0.94), 'B');
    expect(cache.candidate(v(1))?.response).toBe('A');
  });
  it('isolates shadow comparisons and retains the original age of a shared prediction', () => {
    const { cache, tick } = setup();
    cache.insert('a', v(1), 'private', 'tenant-one/v1', 900);
    expect(cache.candidate(v(1), 'tenant-two/v1')).toBeNull();
    expect(cache.candidate(v(1), 'tenant-one/v2')).toBeNull();
    expect(cache.candidate(v(1), 'tenant-one/v1')?.response).toBe('private');
    tick(101);
    expect(cache.exact('a')).toBeNull();
  });
  it('misses below threshold', () => {
    const { cache } = setup();
    cache.insert('a', v(0.8999), 'A');
    expect(cache.candidate(v(1))).toBeNull();
  });
  it('supports vector-free entries and never exposes the key', () => {
    const { cache } = setup();
    cache.insert('a', null, 'one');
    expect(cache.exact('a')).toEqual({ response: 'one', similarity: 1, ageMs: 0, stale: false });
    expect(cache.candidate(v(1))).toBeNull();
  });
  it('allows stale exact answers only during grace and by opt-in', () => {
    const { cache, tick, opts } = setup();
    cache.insert('a', v(1), 'A');
    tick(1001);
    expect(cache.exact('a')).toBeNull();
    expect(cache.candidate(v(1))).toBeNull();
    expect(cache.exact('b', true)).toBeNull();
    expect(cache.exact('a', true)?.stale).toBe(true);
    opts.serveStaleWhenOpen = false;
    expect(cache.exact('a', true)).toBeNull();
    opts.serveStaleWhenOpen = true;
    tick(2000);
    expect(cache.exact('a', true)).toBeNull();
  });
  it('evicts LRU and candidate scans do not touch recency', () => {
    const { cache } = setup();
    cache.insert('a', v(1), 'A');
    cache.insert('b', v(0), 'B');
    cache.exact('a');
    cache.candidate(v(0));
    cache.insert('c', null, 'C');
    expect(cache.exact('b')).toBeNull();
    expect(cache.exact('a')?.response).toBe('A');
    expect(cache.snapshot().evictions_lru).toBe(1);
  });
  it('refreshes the same key without eviction', () => {
    const { cache, tick } = setup();
    cache.insert('a', null, 'A');
    tick(900);
    cache.insert('a', null, 'B');
    tick(900);
    expect(cache.size).toBe(1);
    expect(cache.exact('a')?.response).toBe('B');
  });
  it('accounts for shadow disagreement separately from hit rate', () => {
    const { cache } = setup();
    cache.insert('a', v(1), 'A');
    cache.evaluate(cache.candidate(v(1)), false, 0.4);
    cache.evaluate(cache.candidate(v(0.95)), true, 0.2);
    cache.evaluate(null, false, 0);
    expect(cache.snapshot().shadow).toMatchObject({
      coverage: 0.6667,
      disagreement_rate: 0.5,
      mean_absolute_score_delta: 0.3,
    });
    expect(cache.snapshot().hits).toBe(0);
    cache.resetStats();
    expect(cache.snapshot().shadow.evaluated).toBe(0);
  });
  it('sweeps grace-expired entries only', () => {
    const { cache, tick } = setup();
    cache.insert('a', null, 'A');
    tick(1500);
    cache.insert('b', null, 'B');
    expect(cache.sweep()).toBe(0);
    tick(1600);
    expect(cache.sweep()).toBe(1);
  });
  it('disables all access and storage', () => {
    const { cache, opts } = setup();
    opts.enabled = false;
    cache.insert('a', v(1), 'A');
    expect(cache.exact('a')).toBeNull();
    expect(cache.size).toBe(0);
  });
  it('invalidates pending insertions on clear', () => {
    const { cache } = setup();
    const epoch = cache.generation;
    cache.insert('a', null, 'A');
    cache.clear();
    expect(cache.generation).toBeGreaterThan(epoch);
    expect(cache.size).toBe(0);
  });
});
