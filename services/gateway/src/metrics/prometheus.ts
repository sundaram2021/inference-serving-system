import type { GatewayMetrics, LatencyTracker } from './registry.js';
import type { ReplicaPool } from '../distributed/pool.js';
import type { Quotas } from '../distributed/quotas.js';
import type { SharedStore } from '../distributed/store.js';
import type { Rollout } from '../distributed/config.js';
import type { InferencePipeline } from '../pipeline.js';

interface Deployment {
  pipeline: InferencePipeline;
  pool: ReplicaPool;
  requests: number;
}
export interface Scrape {
  metrics: GatewayMetrics;
  deployments: Deployment[];
  route: Rollout;
  quotas: Quotas;
  store?: SharedStore;
  embeddings?: LatencyTracker;
}

// Expose only fixed labels and identifiers from the bounded server registry.
// Never construct a metric series from input text, routing keys or tenant identity.
export function prometheus({ metrics: m, deployments, route, quotas, store, embeddings }: Scrape) {
  const families = new Map<string, string[]>();
  function metric(
    name: string,
    help: string,
    type: 'counter' | 'gauge' | 'histogram',
    value: number,
    labels: Record<string, string> = {},
    suffix = '',
  ) {
    const key = 'inference_' + name;
    if (!families.has(key)) families.set(key, ['# HELP ' + key + ' ' + help, '# TYPE ' + key + ' ' + type]);
    const tags = Object.entries(labels)
      .map(([k, v]) => k + '=' + JSON.stringify(v))
      .join(',');
    families.get(key)!.push(key + suffix + (tags ? '{' + tags + '}' : '') + ' ' + value);
  }
  function histogram(name: string, help: string, tracker: LatencyTracker) {
    const { buckets, count, seconds } = tracker.histogram();
    for (const b of buckets) metric(name, help, 'histogram', b.count, { le: b.le }, '_bucket');
    metric(name, help, 'histogram', seconds, {}, '_sum');
    metric(name, help, 'histogram', count, {}, '_count');
  }
  histogram(
    'http_request_duration_seconds',
    'Time from receiving an inference HTTP request through sending its response.',
    m.httpLatency,
  );
  histogram('request_duration_seconds', 'Time in the inference pipeline after admission.', m.totalLatency);
  histogram('queue_duration_seconds', 'Queue wait for successfully returned batch items.', m.queueWait);
  histogram(
    'model_duration_seconds',
    'Inference time reported by validated backend calls.',
    m.backendInferenceLatency,
  );
  histogram(
    'backend_duration_seconds',
    'Wall time of backend attempts including network and queue wait.',
    m.modelCallLatency,
  );
  if (embeddings)
    histogram(
      'embedding_duration_seconds',
      'Time spent embedding an input including queue wait.',
      embeddings,
    );
  for (const status of new Set([200, 400, 401, 413, 429, 500, 502, 503, 504, ...m.responses.keys()])) {
    metric(
      'http_responses_total',
      'Completed inference responses by status.',
      'counter',
      m.responses.get(status) ?? 0,
      { status: String(status) },
    );
  }
  metric('chat_in_flight', 'Chat requests occupying a gateway slot.', 'gauge', m.chatActive);
  histogram('chat_duration_seconds', 'Chat slot occupancy including admission and streaming.', m.chatLatency);
  for (const [outcome, counter] of Object.entries({
    succeeded: m.chatSuccess,
    failed: m.chatFailed,
    cancelled: m.chatCancelled,
    overloaded: m.chatOverload,
  }))
    metric('chat_events_total', 'Chat completions and operational errors.', 'counter', counter.value, {
      outcome,
    });
  metric('in_flight', 'Active requests to the gateway.', 'gauge', m.inFlight);
  metric('coalesced_total', 'Subscribers joining existing work.', 'counter', m.coalesced.value);
  metric(
    'backend_items_total',
    'Items submitted across all backend attempts.',
    'counter',
    m.backendItems.value,
  );
  metric('rollout_generation', 'Latest locally applied rollout generation.', 'gauge', route.generation);
  for (const [source, count] of Object.entries({
    model: m.servedByModel,
    cache: m.servedByCache,
    degraded: m.servedDegraded,
  }))
    metric('predictions_total', 'Successful predictions by source.', 'counter', count.value, { source });
  for (const [reason, count] of Object.entries(quotas.snapshot()))
    if (typeof count === 'number')
      metric('admission_events_total', 'Quota events by outcome.', 'counter', count, { reason });
  if (store) {
    const { ready, ...counters } = store.snapshot();
    metric('redis_ready', 'Redis client is ready.', 'gauge', Number(ready));
    for (const [event, count] of Object.entries(counters))
      metric('shared_cache_events_total', 'Redis cache events.', 'counter', count, { event });
  }
  for (const { pool, pipeline, requests } of deployments) {
    const version = pool.version.name;
    const live = pipeline.batcher.stats();
    metric('version_requests_total', 'Admitted requests pinned to a model version.', 'counter', requests, {
      version,
    });
    metric('queue_depth', 'Pending classifier inputs.', 'gauge', live.queueDepth, { version });
    metric('batches_in_flight', 'Currently dispatched classifier batches.', 'gauge', live.inFlight, {
      version,
    });
    metric(
      'traffic_percent',
      'Configured traffic percentage.',
      'gauge',
      version === route.stable ? 100 - route.percent : version === route.canary ? route.percent : 0,
      { version },
    );
    for (const r of pool.snapshot()) {
      const labels = { version, replica: r.id };
      metric('replica_in_flight', 'Active backend calls.', 'gauge', r.in_flight, labels);
      metric(
        'replica_failovers_total',
        'Retry attempts sent to this replica.',
        'counter',
        r.failovers,
        labels,
      );
      metric('replica_probes_total', 'Recovery probes sent to this replica.', 'counter', r.probes, labels);
      for (const outcome of ['successes', 'failures', 'cancelled'] as const)
        metric('replica_attempts_total', 'Settled backend attempts by outcome.', 'counter', r[outcome], {
          ...labels,
          outcome,
        });
      for (const state of ['closed', 'open', 'half_open'])
        metric(
          'replica_circuit_state',
          'Current replica circuit breaker state.',
          'gauge',
          Number(r.breaker.state === state),
          { ...labels, state },
        );
    }
  }
  return [...families.values()].flat().join('\n') + '\n';
}
