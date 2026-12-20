import { dot } from '../embedding/embedder.js';

export interface CacheOptions {
  enabled: boolean;
  similarityThreshold: number;
  ttlMs: number;
  maxSize: number;
  serveStaleWhenOpen: boolean;
  staleGraceFactor: number;
}

export interface CacheHit<T> {
  response: T;
  similarity: number;
  ageMs: number;
  stale: boolean;
}

interface Entry<T> {
  response: T;
  vector: Float32Array | null;
  createdAt: number;
  scope: string;
}

const counters = () => ({
  lookups: 0,
  hits: 0,
  stale: 0,
  evictions: 0,
  removed: 0,
  insertions: 0,
  evaluated: 0,
  candidates: 0,
  mismatches: 0,
  scoreError: 0,
  similaritySum: 0,
});
const ratio = (n: number, d: number) => (d ? Number((n / d).toFixed(4)) : null);

/** One LRU per deployment. Only a byte-for-byte matching input can be
 * served. Vector neighbors are read-only candidates for quality metrics. */
export class SemanticCache<T = unknown> {
  private entries = new Map<string, Entry<T>>();
  private stats = counters();
  private epoch = 0;
  get generation() {
    return this.epoch;
  }
  get size() {
    return this.entries.size;
  }
  constructor(
    private opts: () => CacheOptions,
    private now: () => number = Date.now,
  ) {}

  exact(key: string, degraded = false): CacheHit<T> | null {
    const o = this.opts();
    if (!o.enabled) return null;
    if (!degraded) this.stats.lookups++;
    const e = this.entries.get(key);
    if (!e) return null;
    const ageMs = this.now() - e.createdAt;
    if (ageMs > o.ttlMs * o.staleGraceFactor) {
      this.entries.delete(key);
      this.stats.removed++;
      return null;
    }
    const stale = ageMs > o.ttlMs;
    if (stale && !(degraded && o.serveStaleWhenOpen)) return null;
    this.entries.delete(key);
    this.entries.set(key, e);
    if (stale) this.stats.stale++;
    else this.stats.hits++;
    return { response: e.response, similarity: 1, ageMs, stale };
  }

  candidate(vector: Float32Array, scope = ''): CacheHit<T> | null {
    const o = this.opts();
    if (!o.enabled) return null;
    const now = this.now();
    let best: CacheHit<T> | null = null;
    for (const e of this.entries.values()) {
      const ageMs = now - e.createdAt;
      if (e.scope !== scope || ageMs > o.ttlMs || !e.vector || e.vector.length !== vector.length) continue;
      const similarity = Math.min(1, dot(vector, e.vector));
      if (similarity >= o.similarityThreshold && (!best || similarity > best.similarity))
        best = { response: e.response, similarity, ageMs, stale: false };
    }
    return best;
  }

  evaluate(candidate: CacheHit<T> | null, agrees: boolean, scoreError: number) {
    this.stats.evaluated++;
    if (!candidate) return;
    this.stats.candidates++;
    this.stats.similaritySum += candidate.similarity;
    if (!agrees) this.stats.mismatches++;
    this.stats.scoreError += Math.abs(scoreError);
  }

  insert(key: string, vector: Float32Array | null, response: T, scope = '', ageMs = 0) {
    const o = this.opts();
    if (!o.enabled) return;
    this.entries.delete(key);
    while (this.entries.size >= o.maxSize) {
      this.entries.delete(this.entries.keys().next().value!);
      this.stats.evictions++;
    }
    this.entries.set(key, { response, vector, scope, createdAt: this.now() - ageMs });
    this.stats.insertions++;
  }

  sweep() {
    const now = this.now(),
      o = this.opts();
    let removed = 0;
    for (const [key, e] of this.entries) {
      if (now - e.createdAt > o.ttlMs * o.staleGraceFactor) {
        this.entries.delete(key);
        removed++;
      }
    }
    this.stats.removed += removed;
    return removed;
  }
  clear() {
    this.entries.clear();
    this.epoch++;
  }
  resetStats() {
    this.stats = counters();
  }
  snapshot() {
    const o = this.opts(),
      s = this.stats;
    return {
      enabled: o.enabled,
      size: this.size,
      max_size: o.maxSize,
      ttl_ms: o.ttlMs,
      lookups: s.lookups,
      hits: s.hits,
      misses: s.lookups - s.hits,
      hit_rate: ratio(s.hits, s.lookups),
      stale_served_degraded: s.stale,
      insertions: s.insertions,
      evictions_lru: s.evictions,
      expired_removed: s.removed,
      similarity_threshold: o.similarityThreshold,
      shadow: {
        evaluated: s.evaluated,
        candidates: s.candidates,
        disagreements: s.mismatches,
        coverage: ratio(s.candidates, s.evaluated),
        disagreement_rate: ratio(s.mismatches, s.candidates),
        mean_absolute_score_delta: ratio(s.scoreError, s.candidates),
        mean_similarity: ratio(s.similaritySum, s.candidates),
      },
    };
  }
}
