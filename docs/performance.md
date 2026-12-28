# Inference benchmarks and regression tests

[Overview](../README.md) · [Operations](operations.md) · [Metrics](operations.md#reading-the-metrics)

Run commands from the repository root after `make install`. The tests start local processes and use the same pinned model artifacts as the services.

## Verify and benchmark

The real-model commands run their own services on ephemeral loopback ports. They work without a running Compose stack. Set `TRANSFORMERS_CACHE_DIR` to an absolute writable path to reuse downloads.

| Command | Coverage |
|---|---|
| `make test` | 112 service tests, including real HTTP transport, deterministic doubles and the stub |
| `make test-real` | Eight HTTP tests using pinned DistilBERT and MiniLM, including cancellations, overload, stale fallback and recovery |
| `make test-distributed` | Ten real-model scenarios using Redis 7 and independent processes, including hard process termination, timeout, recovery, canary, rollback and quota enforcement |
| `make test-monitoring` | Scrape real CPU inference using local `redis-server`, `prometheus` and `promtool`, then evaluate the dashboard queries |
| `make bench-failover` | Run the distributed suite and regenerate the incident chart and per-request data |
| `make test-showcase` | Run the full local dashboard sequence and check the interactive classifier and access restrictions |
| `make bench-real` | Three rounds of four scheduling policies at 1, 8 and 32 concurrent clients |
| `make test-chart` | Render the CPU, CUDA, chat and combined Helm profiles. Validate their scaling and placement rules. |
| `make test-kind` | Run a disposable two-worker Kubernetes cluster and exercise classifier scaling under HTTP traffic. |
| `make soak-local` | Run DistilBERT and Qwen locally with two gateways, Redis and a mix of streaming and JSON replies. |
| `make loadtest` | Batching, exact and shadow cache checks, forced failure and recovery, mixed-length bursts |
| `MODEL_MODE=real make demo` | Isolated Compose demo with local admin controls and fault injection enabled |

```sh
node loadtest/local.mjs --phase mixed --requests 320 --rate 60 --target 250
node loadtest/local.mjs --phase batching --requests 320 --concurrency 32 --rounds 3
```

The runner writes JSON under `loadtest/results/`. It reports attempted, successful and on-time requests per second separately. Each phase restores its runtime settings. Run the underlying `loadtest/run.mjs` only against a dedicated demo stack. It clears caches, resets counters and can inject backend failures.

### Hugging Face GPU benchmarks

[Raw measurements](../loadtest/results/hugging-face-gpu.json) · [Load generator](../loadtest/gpu.mjs)

Each Hugging Face Job used one GPU. The client and one authenticated gateway ran alongside the model on loopback. Redis and classifier caching were off. The tests ran separately, with two warmup requests per job. Gateway counters include warmups. The table in the README and the per-run counts exclude them.

Each client sends its next request after reading and checking the previous response. Latency includes the complete response body. Throughput divides successful requests by wall time. The script samples GPU utilization and memory every 250 ms with `nvidia-smi` and requires observed GPU activity. A failed response check sets a failing exit status. Missing a latency target counts as late.

**Classifier.** Use Linux x64 with Node.js 24, CUDA 12 and cuDNN 9 on the library search path. Install the CUDA provider even if you previously ran the CPU setup.

```sh
(cd services/gateway && ONNXRUNTIME_NODE_INSTALL_CUDA=skip npm ci && npm run build)
(cd services/model-backend && ONNXRUNTIME_NODE_INSTALL_CUDA=v12 npm ci && npm run build)
TRANSFORMERS_CACHE_DIR="$PWD/.hf-cache" node loadtest/gpu.mjs classifier
```

The T4 ran FP32 DistilBERT. The test alternates short “love” and “hate” reviews with distinct numeric suffixes. It verifies the request ID, expected label and score range. These checks cover the test inputs only. For a 64-request CPU smoke test with standard CPU dependencies, use `make build && node loadtest/gpu.mjs cpu-check`.

**Chat.** On a separate GPU host with Node.js 24 and vLLM 0.36.0, run the following from the repository root in Bash. The shell generates a temporary engine key and stops the local server on exit. If you rent a machine, release it separately when finished.

```bash
(
  set -eu
  (cd services/gateway && ONNXRUNTIME_NODE_INSTALL_CUDA=skip npm ci && npm run build)
  export VLLM_API_KEY="$(openssl rand -hex 32)" OMP_NUM_THREADS=2 VLLM_NO_USAGE_STATS=1
  vllm serve Qwen/Qwen2.5-1.5B-Instruct \
    --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
    --served-model-name qwen --host 127.0.0.1 --port 8000 \
    --max-model-len 4096 --max-num-seqs 32 --gpu-memory-utilization 0.85 --enforce-eager &
  engine=$!
  trap 'kill "$engine" 2>/dev/null || true; wait "$engine" || true' EXIT
  for i in {1..180}; do
    kill -0 "$engine"
    if curl -fs http://127.0.0.1:8000/health >/dev/null; then break; fi
    sleep 2
  done
  curl -fsS http://127.0.0.1:8000/health >/dev/null
  node loadtest/gpu.mjs chat
)
```

The L4 workload alternates streaming and JSON, varies the prompt and caps output at 64 tokens. It checks the model, nonempty output, finish reason and final stream marker. The test measures delivery. It does not grade answer quality. In the raw report, `jsonTokens` counts output tokens from JSON responses with usage data only.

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

## Mixed load test

Run the [Two-hour mixed CPU benchmark](https://github.com/sundaram2021/inference-serving-system/actions/workflows/soak.yml) from the Actions tab for 256 classifier clients and 12 chat clients on a fresh Ubuntu runner. The workflow uploads the raw JSON as `mixed-cpu-report` and prints timings and failure counts in the job summary. It has read-only repository permissions. Pushing application changes does not trigger the two-hour job.

Run `make install` once. On Linux x64 with Node 24, Make, Redis 7, curl and sha256sum, the local runner downloads a pinned llama.cpp release and Qwen GGUF with checksum verification. The default run lasts two hours. Use a clean host and allow several gigabytes for the models and runtime.

```sh
SOAK_SECONDS=30 INFER_CLIENTS=16 CHAT_CLIENTS=2 make soak-local
SOAK_OUT=loadtest/results/run-two-hours.json make soak-local
for n in 32 64 128; do
  INFER_CLIENTS=$n CHAT_CLIENTS=12 SOAK_SECONDS=90 SOAK_OUT="loadtest/results/run-$n.json" make soak-local
done
CHAT_SCENARIO=write INFER_CLIENTS=32 CHAT_CLIENTS=4 SOAK_SECONDS=120 \
  SOAK_OUT=loadtest/results/run-writing.json make soak-local
```

Use `make soak` with `GGUF` and a compatible `llama-server` on PATH for a different local model. For an existing **dedicated staging** stack, set `SOAK_URL` to the gateway origin, `SOAK_KEY` to a test tenant's key and `SOAK_MODEL` to the served alias. Use an isolated test namespace, disable classifier caching on the test gateways, set quotas for the intended traffic and check available GPU capacity. Start small and increase traffic gradually. The remote runner sends authenticated requests without changing cluster state or clearing caches.

```sh
SOAK_URL=https://inference.staging.example SOAK_MODEL=qwen \
  SOAK_SECONDS=60 INFER_CLIENTS=8 CHAT_CLIENTS=2 make soak
```

### What is measured

- Each local run starts two real two-thread ONNX classifiers, two authenticated gateways, one Redis server and one llama.cpp server with four slots, two threads and GPU offload disabled. Classifier caching is off. A warmup verifies both endpoints on each gateway. Worker processes are separate and share a single machine with the client.
- Each client issues the next request after the previous one finishes. This closed-loop test measures throughput at fixed concurrency. Offered traffic falls when the system slows. It does not establish an open-loop arrival-rate limit.
- Classifier requests alternate love and hate with a numeric suffix. The client checks correlation IDs, expected labels and score bounds. This is a narrow correctness check.
- Chat clients alternate JSON and SSE. The default prompt asks for YES with a four-token output cap. Reusable prefixes can favor the engine's prompt cache. The writing scenario varies an engineering prompt and allows 64 generated tokens. Success checks model identity and nonempty text, plus a finish reason and terminal event for streams. This measures transport and generation, without grading the quality of the answer.
- The report tracks attempts, outcome counts, successful responses per second and end-to-end latency through the last response byte. Percentiles are nearest ranks over successful calls in rounded-up millisecond buckets. Throughput includes draining the last in-flight requests. Late responses count as successes with a separate counter. Targets of 250 ms for classification and five seconds for chat are measurement thresholds.
- Reports default to `loadtest/results/run-soak.json` and update atomically every minute. Only `complete: true` means the run finished. Linux samples sum the service processes' resident memory, which includes shared mappings and excludes the driver. A failed response makes the command exit nonzero. Review latency and observed resource headroom before choosing production limits.
