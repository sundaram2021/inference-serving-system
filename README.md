# Inference Serving System

A TypeScript and Fastify gateway for batched sentiment inference. Run quantized **DistilBERT on CPU** or use the built-in latency simulator. The gateway coalesces identical work, schedules batches by token length and deadline, and checks every model response before caching it.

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

Use Node.js 24, npm and Make. Run these commands from the repository root in a POSIX shell or WSL.

```sh
make install
make build
export MODEL_MODE=real
export TRANSFORMERS_CACHE_DIR="$PWD/.hf-cache"
HOST=127.0.0.1 node services/model-backend/dist/index.js &
HOST=127.0.0.1 MODEL_BACKEND_URL=http://127.0.0.1:8081 node services/gateway/dist/index.js
```

Use the same model settings for both services. Wait for both to finish loading. Check `GET /healthz` for process status and `GET /metrics` for JSON counters and latency percentiles.

## Request lifecycle

```mermaid
flowchart TD
  A[Validate input and set deadline] --> B{Fresh exact hit?}
  B -->|Yes| C[Return prediction]
  B -->|No| D[Join or start shared work]
  D --> E{Circuit state}
  E -->|Open| F[Opt-in stale exact answer or 503]
  E -->|Half open| G[Bounded single-item probe]
  E -->|Closed| H[Group by length and deadline]
  H --> I[Classifier]
  G --> I
  I --> J[Validate output identities and schema]
  J -->|Valid| K[Evaluate shadow match and update cache]
  K --> C
  J -->|Invalid| L[Record one failure and reject batch]
```

- **Request isolation.** `X-Request-Id` is a correlation label. Each item gets its own internal ID. Reordered outputs are matched by that ID. Missing, repeated, unknown or malformed outputs fail the whole batch before any result is cached. Normal calls and probes share one validator.
- **Singleflight.** Concurrent identical misses share one prediction. Each caller retains its own deadline and response ID. When the final subscriber leaves, pending work is removed. A backend fetch is cancelled only if every item in its batch has been abandoned. An ONNX operation already executing may finish.
- **Adaptive scheduling.** Sparse traffic usually waits one millisecond. Small groups get a short window of up to 5 ms. Fast bursts can use up to 20 ms by default. The scheduler uses interarrival gaps, queue occupancy and a rolling estimate of backend service time. Full batches dispatch as soon as a slot is free. An approaching deadline can shorten the wait. The window only bounds batch formation.
- **Token budget.** The gateway uses the classifier tokenizer, including special tokens and truncation. The default model truncates at 512 tokens. Length buckets end at 32, 64, 128, 256 and 512 tokens. A classifier batch must satisfy both the item cap and `longest sequence × items ≤ BATCH_MAX_PADDED_TOKENS`. The backend reports each real input's attention-mask count. The stub uses lexical counts.
- **Recovery.** Failed or slow backend calls contribute one breaker sample each. Timed-out subscribers do not trip the circuit when their cancellation aborts the fetch. After cooldown, bounded single-item probes can close the circuit. Late results from previous generations cannot change its state.

### Why semantic matches run in shadow mode

The exact cache uses the original text, deployment mode, model ID, revision and preprocessing version. It checks the key before tokenization or embedding. A local LRU bounds storage. The cache and in-flight work are scoped to one gateway process and one model deployment.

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
| `make test` | 81 unit and integration tests with deterministic doubles and the stub |
| `make test-real` | Eight HTTP tests using pinned DistilBERT and MiniLM, including cancellations, overload, stale fallback and recovery |
| `make bench-real` | Three rounds of four scheduling policies at 1, 8 and 32 concurrent clients |
| `make loadtest` | Batching, exact and shadow cache checks, forced failure and recovery, mixed-length bursts |
| `MODEL_MODE=real make demo` | Isolated Compose demo with local admin controls and fault injection enabled |

```sh
node loadtest/local.mjs --phase mixed --requests 320 --rate 60 --target 250
node loadtest/local.mjs --phase batching --requests 320 --concurrency 32 --rounds 3
```

The runner writes JSON under `loadtest/results/`. It reports attempted, successful and on-time requests per second separately. Each phase restores its runtime settings. Run the underlying `loadtest/run.mjs` only against a dedicated demo stack. It clears caches, resets counters and can inject backend failures.

### Real CPU results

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
| 400 | Invalid body or timeout header |
| 413 | Input exceeds the token budget or HTTP body limit |
| 429 | Embedding, batching or backend queue full |
| 502 | Backend failed, timed out or returned invalid outputs |
| 503 | Breaker rejected work and no allowed fallback exists |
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

The [gateway](services/gateway/src/config.ts) and [backend](services/model-backend/src/config.ts) pin the real classifier revision. Custom deployments must set the same `REAL_MODEL_ID` and `REAL_MODEL_REVISION` on both services. The backend expects a binary classifier with negative and positive labels in that order. The optional embedder has its own [pinned revision](services/gateway/src/embedding/transformersEmbedder.ts).

### Reading the metrics

- At idle, `requests.total` equals the sum of `served_by` and `errors` for validated requests. Coalesced callers are a subset. Degraded serves count once.
- `model_backend.calls` counts attempts. `model_backend.items` counts inputs submitted to those calls. Compare those numbers to separate batching savings from duplicate suppression.
- Compare `batching.input_tokens` with `batching.padded_tokens` to see padding cost. Compare queue wait with model call and reported inference latency to locate delays.
- `semantic_cache.shadow` reports candidate coverage, label disagreement and score drift. Percentiles use the latest 4,096 observations per latency tracker.

This release targets a single deployment. Cache state and breaker history live in memory. There is no tenant isolation or authentication layer. Keep the demo controls private.
