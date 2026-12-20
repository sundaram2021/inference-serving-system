# Inference benchmarks and regression tests

[Overview](../README.md) · [Operations](operations.md) · [Metrics](operations.md#reading-the-metrics)

Run commands from the repository root after `make install`. The tests start local processes and use the same pinned model artifacts as the services.

## Verify and benchmark

The real-model commands run their own services on ephemeral loopback ports. They work without a running Compose stack. Set `TRANSFORMERS_CACHE_DIR` to an absolute writable path to reuse downloads.

| Command | Coverage |
|---|---|
| `make test` | 102 unit and integration tests with deterministic doubles and the stub |
| `make test-real` | Eight HTTP tests using pinned DistilBERT and MiniLM, including cancellations, overload, stale fallback and recovery |
| `make test-distributed` | Ten real-model scenarios using Redis 7 and independent processes, including hard process termination, timeout, recovery, canary, rollback and quota enforcement |
| `make test-monitoring` | Scrape real CPU inference using local `redis-server`, `prometheus` and `promtool`, then evaluate the dashboard queries |
| `make bench-failover` | Run the distributed suite and regenerate the incident chart and per-request data |
| `make test-showcase` | Run the full local dashboard sequence and check the interactive classifier and access restrictions |
| `make bench-real` | Three rounds of four scheduling policies at 1, 8 and 32 concurrent clients |
| `make loadtest` | Batching, exact and shadow cache checks, forced failure and recovery, mixed-length bursts |
| `MODEL_MODE=real make demo` | Isolated Compose demo with local admin controls and fault injection enabled |

```sh
node loadtest/local.mjs --phase mixed --requests 320 --rate 60 --target 250
node loadtest/local.mjs --phase batching --requests 320 --concurrency 32 --rounds 3
```

The runner writes JSON under `loadtest/results/`. It reports attempted, successful and on-time requests per second separately. Each phase restores its runtime settings. Run the underlying `loadtest/run.mjs` only against a dedicated demo stack. It clears caches, resets counters and can inject backend failures.

### Replica failure and recovery

Install `redis-server` on your PATH and run `make test-distributed` from Linux or WSL. The [suite](../loadtest/distributed.test.mjs) launches a private temporary Redis instance. It starts the three model processes sequentially to avoid simultaneous weight downloads. It checks both CPU exports, kills a worker during an eight-item burst, brings it back on the same port, and waits for two successful single-item probes. It also exercises a full stable-pool outage, a Redis restart, cross-gateway admission and a version switch with an outstanding request.

![Measured latency and successful predictions across a slow replica incident](../loadtest/results/phase2-failover.svg)

The [recorded incident](../loadtest/results/phase2-failover.json) uses repeated positive and negative movie reviews with distinct suffixes. Each stage has 32 requests. Both replicas run on the same host. The test uses a 350 ms backend timeout and a 250 ms **measurement target**. A retried prediction can be correct and still miss that target. The test trips on one failure, admits one probe at a time after 1.5 seconds and needs two successes to close. These settings make the failure sequence reproducible. The labels check this workload only.

### Single-backend CPU results

The [full matrix](../loadtest/results/phase1-cpu.json) contains 5,352 successful requests and zero failures. Values are medians of three warmed runs with rotating policy order. Each throughput column is in successful requests per second. The last column gives the adaptive p95 in milliseconds.

| Clients | Batching off | Fixed 50 ms | Fixed 5 ms | Adaptive | Adaptive p95 |
|---:|---:|---:|---:|---:|---:|
| 1 | 113.2 | 15.9 | 63.2 | 98.0 | 22.8 |
| 8 | 102.3 | 100.2 | 172.9 | 188.6 | 51.5 |
| 32 | 120.8 | 293.5 | 220.5 | 303.0 | 143.7 |

With one client the fastest policy was immediate dispatch. Adaptive scheduling lowered median latency from 62.6 ms with the 50 ms window to 9.0 ms. At eight clients it reduced p95 from 92.5 to 51.5 ms. At 32 clients the throughput ranges overlapped, so the small median advantage over 50 ms may be noise.

The client, gateway and backend ran in separate processes over localhost on a shared AMD EPYC CPU environment with Node.js 24.24.0. Caching was disabled for these closed-loop comparisons. Each policy ran 30, 96 and 320 requests per round at the respective concurrency levels. Four backend slots were available. All batching policies used a maximum of 32 items. Production capacity depends on hardware and traffic. This run used no GPU.

A [separate run](../loadtest/results/phase1-load.json) scheduled 320 mixed-length requests in bursts of four at 60 requests per second. All 320 completed within the 250 ms target. Client p95 was 116.2 ms. The same report includes the forced outage, failed probe, second recovery and shadow evaluation.

## Why semantic matches run in shadow mode

Exact lookups run before embedding. With tenant quotas enabled the gateway first counts input tokens for admission. Both exact and shadow comparisons are scoped to the tenant and model deployment.

`CACHE_MODE=shadow` also embeds misses with MiniLM. It finds the nearest fresh cached candidate, obtains a fresh classifier prediction and records label agreement and the absolute score difference. Only exact hits can bypass inference. The response never includes a previous caller's text.

| Change to a cached review | MiniLM cosine | Cached label | Fresh label served |
|---|---:|---|---|
| “satisfied” → “not satisfied” | 0.9263 | Positive | Negative |
| “good experience” → “bad experience” | 0.9475 | Positive | Negative |

Both changes cleared a 0.90 similarity threshold. These deliberately difficult examples test for regressions. They do not measure the typical error rate of a production workload. See [the evaluation pairs](../loadtest/scenarios.mjs) and [recorded shadow metrics](../loadtest/results/phase1-load.json).

## Reading a replay

The interactive dashboard runs a new 96-request workload for each policy with 16 clients. The longer matrix above uses three rounds and multiple client counts. The dashboard reports what happened on your CPU. The snapshot in the README is one separate local run.

The failover chart orders requests by submission index. Each stage includes four waves of eight requests. During the slowdown, later waves are allowed to reach the healthy peer before the first delayed batch returns. The 250 ms line measures useful on-time work. It does not cancel late requests. Set `X-Request-Timeout-Ms` in the HTTP API for an enforced deadline.

All 320 requests in the published mixed run met its target. Additional mixed replays on a shared CPU completed all requests but had widely varying tail latency. Report a fresh measurement from the target machine before sizing a deployment.
