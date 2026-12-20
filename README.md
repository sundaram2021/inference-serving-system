# Inference Serving System

A TypeScript and Fastify gateway for batched sentiment inference. Run quantized **DistilBERT on CPU** or use the built-in latency simulator. Start with one backend or [run a cluster](#distributed-inference) with replica failover, versioned canaries, Redis caching and tenant quotas.

In a local real-model test, **32 concurrent copies of one input needed one classifier item and one embedding**. The next 100 exact repeats skipped both models. The [HTTP regression suite](loadtest/real.test.mjs) checks those counts.

## Start locally

Use Docker Compose v2. The first build downloads the pinned MiniLM weights and classifier tokenizer. The real backend downloads its weights on first start.

```sh
MODEL_MODE=real docker compose up --build
```

Omit `MODEL_MODE=real` for the simulated backend. In another terminal, send a review.

```sh
curl -s http://127.0.0.1:8080/infer \
  -H 'Content-Type: application/json' \
  -H 'X-Request-Id: review-42' \
  -H 'X-Request-Timeout-Ms: 2000' \
  -d '{"text":"Overall, I am not satisfied with the quality of this product."}'
```

The real classifier returns a response like this.

```json
{
  "id": "review-42",
  "result": {
    "model": "Xenova/distilbert-base-uncased-finetuned-sst-2-english",
    "label": "negative",
    "score": 1,
    "tokens": 15
  }
}
```

The default Compose stack publishes the gateway on loopback only. The model backend stays on the private Compose network. Debug metadata, admin routes, stale serving and fault injection are disabled.

### Without Docker

Use Node.js 24, npm and Make. The Make and Docker builds skip optional CUDA downloads for CPU inference by default. Run these commands from the repository root in a POSIX shell or WSL.

```sh
make install
make build
export MODEL_MODE=real
export TRANSFORMERS_CACHE_DIR="$PWD/.hf-cache"
HOST=127.0.0.1 node services/model-backend/dist/index.js &
HOST=127.0.0.1 MODEL_BACKEND_URL=http://127.0.0.1:8081 node services/gateway/dist/index.js
```

Use the same model settings for both services. Wait for both to finish loading. Check `GET /healthz` for process status and `GET /metrics` for JSON counters and latency percentiles.

## Distributed inference

The [distributed Compose stack](docker-compose.distributed.yml) runs **two gateways, three classifier processes and Redis**. The stable pool has two Xenova replicas. The canary is a separate ONNX Community export of the same SST-2 DistilBERT classifier. Both exports use quantized weights and immutable revisions. The demo binds gateway ports to loopback. Only the gateways can be reached from the host.

### Run the cluster

Generate two distinct temporary credentials in the same shell. Keep this shell open for the remaining commands.

```sh
export TENANT_KEY="$(openssl rand -hex 32)"
export ROLLOUT_TOKEN="$(openssl rand -hex 32)"
docker compose -f docker-compose.distributed.yml up -d --build --wait
export URL=http://127.0.0.1:8080

for port in 8080 8082; do
  curl -si "http://127.0.0.1:$port/infer" \
    -H "Authorization: Bearer $TENANT_KEY" \
    -H 'Content-Type: application/json' \
    -H 'X-Routing-Key: customer-42' \
    -d '{"text":"A wonderful film."}'
done
curl -s http://127.0.0.1:8082/metrics | jq '{shared_cache,rollout,versions}'
```

On a fresh stack the second gateway should report a Redis hit. Check `X-Model-Version` on both responses. To test failover manually, stop `east` with `docker compose -f docker-compose.distributed.yml stop east`, send **new** reviews to one gateway and inspect its `versions[].replicas`. Start the worker again with `docker compose -f docker-compose.distributed.yml start east`. Recovery probes use new misses after the cooldown. Cached traffic alone cannot exercise a worker.

### Canary, promote and roll back

Each gateway selects a version before quota admission, cache lookup and batching. It hashes the tenant and `X-Routing-Key` (1–256 characters), falling back to the original text. Increasing the percentage retains the previous cohort. Percentages describe a fraction of keys. A frequently repeated key can skew the share of requests.

The rollout endpoint is available only with `ROLLOUT_TOKEN`. Use the **current generation** from `GET` when publishing a policy. These examples use `jq`.

```sh
rollout() {
  curl -fsS "$URL/admin/rollout" -H "Authorization: Bearer $ROLLOUT_TOKEN" "$@"
}
publish_rollout() {
  local generation
  generation=$(rollout | jq -er .generation) || return 1
  rollout -X PUT -H 'Content-Type: application/json' \
    -d "$(jq -cn --argjson version "$generation" --argjson route "$1" '$route + {generation:$version}')"
}
rollout
publish_rollout '{"stable":"v1","canary":"v2","percent":10}'
# Check per-version traffic and failures before promoting.
curl -s "$URL/metrics" | jq '.versions[] | {name, requests, state, replicas}'
publish_rollout '{"stable":"v2"}'
# Roll back if needed.
publish_rollout '{"stable":"v1"}'
```

A change must pass real inference and response validation on the selected pools. A rejected target returns 503 and leaves the previous policy active. Invalid names or percentages return 400. Concurrent updates use compare-and-set and return 409 on conflict. Read the latest generation before retrying. Each process switches its route atomically and lets old requests finish on their original version. Gateways with the same registry, prefix and Redis poll for updates every 250 ms, so they can briefly serve different generations. A restarted gateway reads the persisted policy when Redis is reachable.

Use `docker compose -f docker-compose.distributed.yml down` to stop the stack. The named Redis volume retains rollout state and unexpired keys.

### Operating rules

- **Scheduling** — Each version has an independent token-aware batch queue. A sealed batch prefers idle replicas, then uses outstanding batches, outstanding items, smoothed call latency and backend queue time. Periodic sampling gives slower idle replicas another chance.
- **Failover** — A connection error, timeout, 408, 429, 5xx or invalid model response can trigger a retry on a different healthy replica of the **same version**. IDs stay unchanged. The attempt cap includes the first call. With multiple attempts, the fetch timeout is bounded by the configured request budget divided by that cap. Shorter client deadlines still cancel abandoned work. An interrupted worker may have computed the result, so this policy assumes idempotent inference.
- **Recovery** — Each gateway observes its own per-replica circuit breakers. Healthy peers continue serving. Half-open replicas receive bounded single-item probes, including while other replicas are healthy. Exhausted pools fail fast on subsequent misses. The example canary has one replica, so add a second before relying on failover for that version.
- **Shared cache** — Exact Redis keys are digests of the tenant, version, model identity, preprocessing and original input. Values contain the prediction and creation time. Each gateway keeps its own bounded LRU and preserves the age of imported entries. Shadow vectors, stale fallback, in-flight deduplication and the demo cache-clear operation are process-local. To invalidate shared entries, change the model version or deploy a fresh namespace. Keep gateway clocks synchronized.
- **Tenant limits** — `TENANTS_JSON` enables bearer authentication on `/infer`. Each entry requires `id`, `apiKey`, `rps`, `burst`, `maxInFlight`, `maxTokens` and `tokensPerMinute`. Request and token buckets refill continuously. Each admitted request, including a hit or coalesced caller, spends its own budget using the selected tokenizer's truncated length. Redis atomically checks both buckets and grants an expiring concurrency lease. Leases are released when requests finish. A crashed gateway's leases expire after the configured request timeout plus two seconds.
- **Redis outage** — Cache-only deployments bypass Redis. Shared quotas reject requests with 503 until the store recovers. Rollout writes fail while Redis is unreachable. Running gateways retain their last policy. With no `REDIS_URL`, quotas, cache and rollout changes are local to one process. Use persistent Redis with a no-eviction policy, enough capacity and a unique prefix for each environment. The demo Redis instance is a single point of failure.

### Configure your own replicas

Set `MODEL_REGISTRY` on each gateway to a JSON object like the following. Each real version must resolve to a full 40-character revision. Omitting `modelId` and `revision` inherits the gateway defaults. Configure matching `REAL_MODEL_ID` and `REAL_MODEL_REVISION` on each backend. Adding a model or changing addresses requires updating the registry and restarting the gateways. Promotion and rollback among registered versions need no restart.

```json
{
  "stable": "v1",
  "versions": [
    {
      "name": "v1",
      "replicas": [
        {"id": "east", "url": "http://east:8081"},
        {"id": "west", "url": "http://west:8081"}
      ]
    }
  ]
}
```

| Setting | Default | Scope |
|---|---|---|
| `MODEL_REGISTRY` | One `default` version at `MODEL_BACKEND_URL` | Version names, backend addresses and optional initial `canary` and `percent` |
| `MAX_REPLICA_ATTEMPTS` | 2 | At most 1–8 unique replicas per batch, limited by pool size |
| `REDIS_URL` / `REDIS_PREFIX` | Disabled / `inference` | `redis://` or `rediss://` for shared predictions, quotas and rollouts |
| `REDIS_TIMEOUT_MS` | 150 | Command timeout, 10–5,000 ms |
| `ROLLOUT_TOKEN` / `TENANTS_JSON` | Both unset | Distinct bearer credentials of 16–512 printable non-space ASCII characters |
| `ONNX_THREADS` | 0 | Backend thread count per operator. Zero uses the runtime default. The distributed example uses two per process |

Use the same tenant configuration and registry on every gateway. Keep `/metrics`, `/healthz`, Redis and the backends private. Terminate TLS at a trusted ingress. The separate `ADMIN_ENABLED` demo controls are unauthenticated and remain disabled in the distributed stack.

## Request lifecycle

```mermaid
flowchart TD
  A[Validate and pin tenant and version] --> B{Within quota?}
  B -->|No| C[Reject request]
  B -->|Yes| D{Local exact hit?}
  D -->|Yes| E[Return prediction]
  D -->|No| F[Join shared work and check Redis]
  F -->|Hit| E
  F -->|Miss| G{Replica availability}
  G -->|Open| H[Bounded stale fallback or 503]
  G -->|Probe| I[Send one item]
  G -->|Healthy| J[Batch by length and deadline]
  I --> K[Validate model and outputs]
  J --> K
  K -->|Valid| L[Update caches]
  L --> E
  K -->|Failed| M{Retry allowed?}
  M -->|Yes| N[Send the batch to a different peer]
  N --> K
  M -->|No| O[Return failure or allowed fallback]
```

- **Request isolation.** `X-Request-Id` is a correlation label. Each item gets its own internal ID. Reordered outputs are matched by that ID. Missing, repeated, unknown or malformed outputs invalidate the entire attempt before any result is cached. Normal calls and probes share one validator.
- **Singleflight.** Concurrent identical misses share one prediction. Each caller retains its own deadline and response ID. When the final subscriber leaves, pending work is removed. A backend fetch is cancelled only if every item in its batch has been abandoned. An ONNX operation already executing may finish.
- **Adaptive scheduling.** Sparse traffic usually waits one millisecond. Small groups get a short window of up to 5 ms. Fast bursts can use up to 20 ms by default. The scheduler uses interarrival gaps, queue occupancy and a rolling estimate of backend service time. Full batches dispatch as soon as a slot is free. An approaching deadline can shorten the wait. The window only bounds batch formation.
- **Token budget.** The gateway uses the classifier tokenizer, including special tokens and truncation. The default model truncates at 512 tokens. Length buckets end at 32, 64, 128, 256 and 512 tokens. A classifier batch must satisfy both the item cap and `longest sequence × items ≤ BATCH_MAX_PADDED_TOKENS`. The backend reports each real input's attention-mask count. The stub uses lexical counts.
- **Recovery.** Failed or slow backend calls contribute one breaker sample each. Timed-out subscribers do not trip the circuit when their cancellation aborts the fetch. After cooldown, bounded single-item probes can close the circuit. Late results from previous generations cannot change its state.

### Why semantic matches run in shadow mode

Exact lookups run before embedding. With tenant quotas enabled the gateway first counts input tokens for admission. Both exact and shadow comparisons are scoped to the tenant and model deployment.

`CACHE_MODE=shadow` also embeds misses with MiniLM. It finds the nearest fresh cached candidate, obtains a fresh classifier prediction and records label agreement and the absolute score difference. Only exact hits can bypass inference. The response never includes a previous caller's text.

| Change to a cached review | MiniLM cosine | Cached label | Fresh label served |
|---|---:|---|---|
| “satisfied” → “not satisfied” | 0.9263 | Positive | Negative |
| “good experience” → “bad experience” | 0.9475 | Positive | Negative |

Both changes cleared a 0.90 similarity threshold. These deliberately difficult examples test for regressions. They do not measure the typical error rate of a production workload. See [the evaluation pairs](loadtest/scenarios.mjs) and [recorded shadow metrics](loadtest/results/phase1-load.json).

## Verify and benchmark

The real-model commands run their own services on ephemeral loopback ports. They work without a running Compose stack. Set `TRANSFORMERS_CACHE_DIR` to an absolute writable path to reuse downloads.

| Command | Coverage |
|---|---|
| `make test` | 102 unit and integration tests with deterministic doubles and the stub |
| `make test-real` | Eight HTTP tests using pinned DistilBERT and MiniLM, including cancellations, overload, stale fallback and recovery |
| `make test-distributed` | Ten real-model scenarios using Redis 7 and independent processes, including hard process termination, timeout, recovery, canary, rollback and quota enforcement |
| `make test-monitoring` | Scrape real CPU inference using local `redis-server`, `prometheus` and `promtool`, then evaluate the dashboard queries |
| `make bench-failover` | Run the distributed suite and regenerate the incident chart and per-request data |
| `make bench-real` | Three rounds of four scheduling policies at 1, 8 and 32 concurrent clients |
| `make loadtest` | Batching, exact and shadow cache checks, forced failure and recovery, mixed-length bursts |
| `MODEL_MODE=real make demo` | Isolated Compose demo with local admin controls and fault injection enabled |

```sh
node loadtest/local.mjs --phase mixed --requests 320 --rate 60 --target 250
node loadtest/local.mjs --phase batching --requests 320 --concurrency 32 --rounds 3
```

The runner writes JSON under `loadtest/results/`. It reports attempted, successful and on-time requests per second separately. Each phase restores its runtime settings. Run the underlying `loadtest/run.mjs` only against a dedicated demo stack. It clears caches, resets counters and can inject backend failures.

### Replica failure and recovery

Install `redis-server` on your PATH and run `make test-distributed` from Linux or WSL. The [suite](loadtest/distributed.test.mjs) launches a private temporary Redis instance. It starts the three model processes sequentially to avoid simultaneous weight downloads. It checks both CPU exports, kills a worker during an eight-item burst, brings it back on the same port, and waits for two successful single-item probes. It also exercises a full stable-pool outage, a Redis restart, cross-gateway admission and a version switch with an outstanding request.

![Measured latency and successful predictions across a slow replica incident](loadtest/results/phase2-failover.svg)

The [recorded incident](loadtest/results/phase2-failover.json) uses repeated positive and negative movie reviews with distinct suffixes. Each stage has 32 requests. Both replicas run on the same host. The test uses a 350 ms backend timeout and a 250 ms **measurement target**. A retried prediction can be correct and still miss that target. The test trips on one failure, admits one probe at a time after 1.5 seconds and needs two successes to close. These settings make the failure sequence reproducible. The labels check this workload only.

### Single-backend CPU results

The [full matrix](loadtest/results/phase1-cpu.json) contains 5,352 successful requests and zero failures. Values are medians of three warmed runs with rotating policy order. Each throughput column is in successful requests per second. The last column gives the adaptive p95 in milliseconds.

| Clients | Batching off | Fixed 50 ms | Fixed 5 ms | Adaptive | Adaptive p95 |
|---:|---:|---:|---:|---:|---:|
| 1 | 113.2 | 15.9 | 63.2 | 98.0 | 22.8 |
| 8 | 102.3 | 100.2 | 172.9 | 188.6 | 51.5 |
| 32 | 120.8 | 293.5 | 220.5 | 303.0 | 143.7 |

With one client the fastest policy was immediate dispatch. Adaptive scheduling lowered median latency from 62.6 ms with the 50 ms window to 9.0 ms. At eight clients it reduced p95 from 92.5 to 51.5 ms. At 32 clients the throughput ranges overlapped, so the small median advantage over 50 ms may be noise.

The client, gateway and backend ran in separate processes over localhost on a shared AMD EPYC CPU environment with Node.js 24.24.0. Caching was disabled for these closed-loop comparisons. Each policy ran 30, 96 and 320 requests per round at the respective concurrency levels. Four backend slots were available. All batching policies used a maximum of 32 items. Production capacity depends on hardware and traffic. This run used no GPU.

A [separate run](loadtest/results/phase1-load.json) scheduled 320 mixed-length requests in bursts of four at 60 requests per second. All 320 completed within the 250 ms target. Client p95 was 116.2 ms. The same report includes the forced outage, failed probe, second recovery and shadow evaluation.

## API and operating limits

`POST /infer` accepts one JSON field, `text`, between 1 and 8,192 characters. Both headers in the example are optional. An integer `X-Request-Timeout-Ms` can shorten the server's deadline. A client disconnect is tracked as 499 internally.

| HTTP status | Meaning |
|---|---|
| 200 | Model result, fresh exact hit or explicitly flagged stale result |
| 400 | Invalid body, routing key or timeout header |
| 401 | Missing or invalid tenant credential when quotas are configured |
| 413 | Input exceeds the token budget or HTTP body limit |
| 429 | Queue full or tenant rate, concurrency or token budget exhausted |
| 502 | Backend failed, timed out or returned invalid outputs |
| 503 | No eligible replica or fallback, or the shared quota store is unavailable |
| 504 | End-to-end request deadline expired |

Queue and breaker rejections include `Retry-After`. When enabled, stale fallback is restricted to the same exact key within the grace interval while the breaker is open or refusing probes. The response includes `degraded: true`, `stale: true` and `X-Inference-Degraded: true` even when debugging is disabled.

### Configuration

| Environment variable | Default | Purpose |
|---|---|---|
| `MODEL_MODE` | `stub` | Select `real` for the binary SST-2 model |
| `REQUEST_TIMEOUT_MS` / `MODEL_TIMEOUT_MS` | 15000 / 10000 | Caller budget / backend fetch timeout |
| `BATCH_ADAPTIVE` / `BATCH_WINDOW_MS` | true / 20 | Dynamic timing / maximum formation window |
| `BATCH_MAX_SIZE` / `BATCH_MAX_PADDED_TOKENS` | 32 / 4096 | Classifier item and padded token limits |
| `BATCH_MAX_CONCURRENT` / `BATCH_MAX_QUEUE` | 4 / 500 | Active model batches / waiting items |
| `EMBED_MAX_QUEUE` / `BACKEND_MAX_QUEUE` | 500 / 64 | Waiting embedding items / waiting device batches |
| `CACHE_ENABLED` / `CACHE_MODE` | true / `exact` | Enable storage / opt into `shadow` evaluation |
| `CACHE_MAX_SIZE` / `CACHE_TTL_MS` | 1000 / 300000 | LRU capacity / freshness |
| `CACHE_SIMILARITY_THRESHOLD` | 0.90 | Shadow candidate cutoff |
| `CACHE_SERVE_STALE_WHEN_OPEN` | false | Opt into bounded stale exact fallback. Default grace ends at three times the TTL |
| `BREAKER_FAILURE_THRESHOLD` / `BREAKER_LATENCY_THRESHOLD_MS` | 3 / 2000 | Consecutive failing or slow calls / latency ceiling |
| `BREAKER_COOLDOWN_MS` / `BREAKER_HALF_OPEN_RATIO` | 10000 / 0.25 | Recovery wait / probe admission probability |
| `BREAKER_HALF_OPEN_MAX_PROBES` / `BREAKER_HALF_OPEN_SUCCESSES_TO_CLOSE` | 2 / 2 | Concurrent probes / successes required to close |
| `EXPOSE_META` / `ADMIN_ENABLED` / `FAULT_INJECTION_ENABLED` | false | Debug details / gateway controls / backend fault controls |

The [gateway](services/gateway/src/config.ts) and [backend](services/model-backend/src/config.ts) pin the real classifier revision. Single-version custom deployments should set matching `REAL_MODEL_ID` and `REAL_MODEL_REVISION` on both services. The backend expects a binary classifier with negative and positive labels in that order. The optional embedder has its own [pinned revision](services/gateway/src/embedding/transformersEmbedder.ts).

### Health and monitoring

Use `GET /healthz` for process liveness. `GET /readyz` on a gateway checks the model identity of eligible replicas for every version receiving traffic. It also checks the Redis connection when tenant admission depends on it. Readiness returns 503 during a full outage and allows half-open pools to receive recovery probes. Neither health endpoint runs inference or records breaker outcomes.

The JSON counters remain at `GET /metrics`. Prometheus can scrape `GET /metrics/prometheus` for cumulative histograms and bounded labels. The HTTP histogram includes validation, quota admission and sending the response. The pipeline histogram starts after admission. Queue, inference, backend round-trip and optional embedding histograms measure different parts of a prediction. Each histogram covers all observations since startup or reset.

To add a [Grafana dashboard](ops/monitoring/inference.json) and [five alert rules](ops/monitoring/alerts.yml), keep both distributed credentials exported, then run the following.

```sh
export GRAFANA_PASSWORD="$(openssl rand -hex 24)"
docker compose -f docker-compose.distributed.yml -f docker-compose.monitoring.yml up -d --build
```

Open [Grafana](http://127.0.0.1:3000) as `admin` with that password, or [Prometheus](http://127.0.0.1:9090) for individual queries. The demo retains 24 hours of samples while the container runs. Alert rules are evaluated locally. External notifications require a separate Alertmanager configuration.

### Reading the metrics

- At idle, `requests.total` equals the sum of `served_by` and `errors` for requests admitted to inference. See `quotas` for admission rejections. Coalesced callers are a subset. Degraded serves count once.
- `model_backend.calls` counts attempts, including retries, probes and rollout checks. `model_backend.items` counts inputs submitted to those calls. Compare those numbers to separate batching savings from duplicate suppression.
- Compare `batching.input_tokens` with `batching.padded_tokens` to see padding cost. Compare queue wait with model call and reported inference latency to locate delays.
- `semantic_cache.shadow` reports candidate coverage, label disagreement and score drift. Percentiles use the latest 4,096 observations per latency tracker.
- `versions[]` reports each pool's request count, live queue, replica calls, failovers, moving averages and breaker transitions. The top-level `circuit_breaker` and `batching.live` describe the stable pool.
- `shared_cache` reports Redis readiness, hits, writes, invalid entries and errors. The local cache counters exclude Redis hits.
