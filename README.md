<h1 align="center">Inference Serving System</h1>

<p align="center">
  Serve DistilBERT predictions and streaming LLM chat from one TypeScript gateway. Run on CPU or NVIDIA GPUs and scale across Kubernetes workers.
</p>

<p align="center">
  <a href="https://github.com/sundaram2021/inference-serving-system/actions/workflows/verify.yml"><img src="https://github.com/sundaram2021/inference-serving-system/actions/workflows/verify.yml/badge.svg?branch=main" alt="Verify inference on main"></a>
  <a href="https://github.com/sundaram2021/inference-serving-system/actions/workflows/scaling.yml"><img src="https://github.com/sundaram2021/inference-serving-system/actions/workflows/scaling.yml/badge.svg?branch=main" alt="Verify serving and scaling"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="docs/deployment.md">GPU and Kubernetes</a> ·
  <a href="#http-api">HTTP API</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="docs/operations.md">Operations</a> ·
  <a href="#contributing">Contributing</a>
</p>

<a href="docs/inference-lab.png">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/inference-lab.png">
    <img src="docs/replica-failover.gif" width="100%" alt="Inference Lab replay showing east slowing down, west taking all traffic and east rejoining after two successful probes">
  </picture>
</a>

<p align="center">
  <em>A 1.5-second delay on east shifts all traffic to west. Two successful probes bring east back.</em><br>
  <a href="docs/inference-lab.png">View the full dashboard</a> · <a href="docs/performance.md#replica-failure-and-recovery">Inspect the experiment</a>
</p>

## Quickstart

Run **Inference Lab** locally with Node.js 24, npm and Make on Linux, macOS or WSL. The first run installs dependencies and downloads pinned DistilBERT and MiniLM weights. You can run the demo without Docker, Redis, a GPU or an API key.

```sh
git clone https://github.com/sundaram2021/inference-serving-system.git
cd inference-serving-system
make showcase
```

Open **[127.0.0.1:4173](http://127.0.0.1:4173)**. The lab starts two real model processes and measures inference on your machine.

- Select **Isolated** to see west serve every request. Select **Recovery** to inspect the probes that bring east back online.
- Submit the same review twice under **Try the classifier** to see an exact cache hit.
- Switch **Batching policies** between **Req/s** and **p95** to compare throughput and tail latency.

Use **Export run** to save your measurements. Press **Ctrl+C** in the terminal to stop the lab.

### Choose a serving profile

| Goal | What runs | Start here |
|---|---|---|
| Classify reviews | One gateway and a CPU classifier | [HTTP quickstart](#http-api) |
| Try CPU chat and classification under load | Two gateways, two DistilBERT workers, Redis and Qwen via llama.cpp | [Local benchmark](docs/performance.md#mixed-load-test) |
| Stream chat with an NVIDIA GPU | CPU classifier and Qwen via vLLM | [GPU Compose](docs/deployment.md#run-chat) |
| Scale across machines | Independent gateway, classifier and optional GPU chat pools | [Kubernetes deployment](docs/deployment.md#install-across-machines) |

## HTTP API

Start the standalone API with Docker Compose v2 from the repository root. The command below downloads and runs DistilBERT. Omit `MODEL_MODE=real` to use the latency simulator.

```sh
MODEL_MODE=real docker compose up -d --build --wait
```

Send a review to `POST /infer`.

```sh
curl -fsS http://127.0.0.1:8080/infer \
  -H 'Content-Type: application/json' \
  -H 'X-Request-Id: review-1' \
  -d '{"text":"I loved this film."}'
```

```json
{
  "id": "review-1",
  "result": {
    "model": "Xenova/distilbert-base-uncased-finetuned-sst-2-english",
    "label": "positive",
    "score": 1,
    "tokens": 7
  }
}
```

The gateway echoes `X-Request-Id` and reports the selected deployment in the `X-Model-Version` response header. Send the same text again, then check `GET /metrics` for an increase in `requests.served_by.cache`.

Run `docker compose down` before starting the distributed stack on the same port.

[Run without Docker](docs/operations.md#without-docker) · [Headers, limits and errors](docs/operations.md#api-and-operating-limits) · [Troubleshooting](docs/operations.md#troubleshooting)

### Stream a chat reply

After [configuring the engine and tenant credentials](docs/deployment.md#run-chat), send a text-only chat request. The example uses the `qwen` alias. Set `stream` to false for a single JSON response.

```sh
curl -fsSN http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $TENANT_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"What is batching?"}],"max_tokens":64,"stream":true}'
```

Chat requires authentication and has its own timeout, output cap and concurrency limit. It shares tenant quotas with classification. The gateway cancels generation when a client disconnects and never caches or retries a partial stream.

## Architecture

The **TypeScript** gateway uses **Fastify** for HTTP and sends batches to **ONNX Runtime** workers. In the [distributed stack](docs/operations.md#run-the-cluster), two gateways share cached predictions, tenant quotas and rollout settings through **Redis**. Each gateway manages its own queues and circuit breakers.

```mermaid
flowchart TD
  Client[HTTP clients] --> A[Gateway A]
  Client --> B[Gateway B]
  A <--> Redis[(Redis)]
  B <--> Redis
  A --> Stable[Stable pool]
  B --> Stable
  A --> Canary[Canary pool]
  B --> Canary
  Stable --> East[DistilBERT east]
  Stable --> West[DistilBERT west]
  Canary --> Candidate[Candidate model]
  A --> Chat[Chat service]
  B --> Chat
  Chat --> Engine[vLLM or llama.cpp]
```

1. **[Route](services/gateway/src/distributed/rollout.ts)** each request to a model version. The tenant and `X-Routing-Key` determine which requests reach the canary.
2. **[Reuse](services/gateway/src/pipeline.ts)** exact matches within the same tenant and deployment. Concurrent duplicates on one gateway share a prediction and keep independent deadlines.
3. **[Batch](services/gateway/src/batching/batcher.ts)** inputs of similar token lengths to reduce padding. The scheduler respects each request’s deadline.
4. **[Dispatch](services/gateway/src/distributed/pool.ts)** to a healthy replica. On a retryable failure, the gateway can send the batch to another replica of the same version. It validates the returned IDs, model revision and scores before caching.

**Why exact matches?** Changing “satisfied” to “not satisfied” flipped the prediction even though MiniLM measured 92.6% similarity. [Shadow mode](docs/performance.md#why-semantic-matches-run-in-shadow-mode) measures those disagreements while serving a fresh prediction for each new text.

The diagram combines the optional chat route with the registry layout. The distributed Compose example runs on one host with a single Redis instance and one canary replica. Failover covers the two stable workers. Review the [deployment boundaries](docs/operations.md#deployment-boundaries) before exposing the API.

[Deploy a canary and roll back](docs/operations.md#canary-promote-and-roll-back) · [Configure replicas](docs/operations.md#configure-your-own-replicas) · [Monitor with Prometheus and Grafana](docs/operations.md#health-and-monitoring)

### Autoscaling

The [Helm chart](ops/chart) spreads each workload across at least two eligible nodes. CPU pools scale on utilization. GPU pools scale on in-flight work through KEDA and Prometheus. A configured node autoscaler provides extra machines when pods cannot fit. The chart requires an external Redis endpoint. A separate [Karpenter example](ops/karpenter.example.yaml) shows how to set limits for CPU and GPU capacity on AWS.

## Benchmarks

### GPU inference on Hugging Face

**DistilBERT reached 2,692 predictions/s on a T4. Qwen delivered 9.41 replies/s on an L4.** These were separate short runs through one authenticated gateway per GPU, with caching off. The client and model shared the same host.

| Model · GPU | Clients | Passed | Requests/s | Full response p95 | Within target |
|---|---:|---:|---:|---:|---:|
| DistilBERT · T4 | 32 | 4,096/4,096 | 1,370.60 | 36.9 ms | 100% |
| DistilBERT · T4 | 128 | 8,192/8,192 | 2,545.46 | 62.8 ms | 100% |
| DistilBERT · T4 | 256 | 12,288/12,288 | 2,692.40 | 103.7 ms | 99.72% |
| Qwen2.5-1.5B · L4 | 4 | 64/64 | 2.48 | 1.70 s | 100% |
| Qwen2.5-1.5B · L4 | 16 | 160/160 | 9.41 | 1.77 s | 100% |

All **24,576** short reviews returned the expected label. At 256 clients, 35 took longer than 250 ms. All **224** chat replies finished within five seconds, including 112 streams. Chat used varied prompts and a 64-token output cap. Each run lasted 3–26 seconds after warmup. The sustained CPU tests below use different models and workloads.

[Raw GPU results](loadtest/results/hugging-face-gpu.json) · [Reproduce the GPU tests](docs/performance.md#hugging-face-gpu-benchmarks)

### Two-hour CPU test on GitHub Actions

**All 5,219,123 responses passed the workload checks, but only 7.34% of classifications finished within 250 ms.** At 256 classifier clients, the service sustained 717 predictions per second and missed its latency target. Chat met its five-second target for 99.65% of replies.

| Route | Clients | Passed | Failed | Passed/s | Full response p95 | Late responses |
|---|---:|---:|---:|---:|---:|---:|
| Classification | 256 | 5,162,755 | 0 | 717.00 | 463 ms | 4,783,639 over 250 ms |
| Chat | 12 | 56,368 | 0 | 7.83 | 3,146 ms | 196 over 5 s |

The [December 28, 2026 run (UTC)](https://github.com/sundaram2021/inference-serving-system/actions/runs/52370053775) measured **7,200.489 seconds** after warmup on one Intel Xeon 6975P-C runner with four logical CPUs. The client, two gateways, two DistilBERT workers, Redis and Qwen via llama.cpp shared the runner. Classifier caching was off. Chat used a repeated prompt with a four-token output cap and included 28,186 streamed replies.

[Raw report and minute-by-minute counts](loadtest/results/mixed-cpu-two-hours.json) · [Test method](docs/performance.md#mixed-load-test)

### Local CPU comparison

**With 64 classifier clients, 95% of predictions finished within 225 ms.** This was the highest throughput that met the 250 ms p95 target on the test host. Doubling to 128 increased throughput from 494 to 670 predictions per second and pushed p95 to 292 ms.

| Classifier clients | Classifications/s | Classifier p95 | Within 250 ms | Chat replies/s | Chat p95 | Failed checks |
|---|---:|---:|---:|---:|---:|---:|
| [32](loadtest/results/mixed-cpu-32.json) | 409.0 | 133 ms | 98.9% | 18.9 | 1,075 ms | 0 |
| [64](loadtest/results/mixed-cpu-64.json) | 493.9 | 225 ms | 96.4% | 15.8 | 1,045 ms | 0 |
| [128](loadtest/results/mixed-cpu-128.json) | 669.7 | 292 ms | 87.1% | 12.8 | 1,091 ms | 0 |
| [256 · checkpoint](loadtest/results/mixed-cpu-30m-checkpoint.json) | 571.6 | 728 ms | 1.7% | 16.2 | 1,216 ms | 0 |

Each row includes 12 concurrent chat clients alternating streaming and JSON, with a repeated prompt capped at four output tokens. The first three rows are separate 90-second runs. The last row is the 30-minute checkpoint from an interrupted two-hour run. In that checkpoint, all **1,058,023 recorded responses** passed the workload checks, including 14,591 chat streams. Only 1.7% of classifications met the latency target at that load.

The load generator, two gateways, two DistilBERT workers, Redis and Qwen2.5-0.5B via llama.cpp shared a nine-vCPU Intel Xeon Platinum 8573C host. Classifier caching was disabled. Other checks overlapped part of the 30-minute sample. The [test method](docs/performance.md#mixed-load-test) explains the workload and response checks.

**Longer replies.** A [separate two-minute run](loadtest/results/mixed-cpu-writing.json) used varied prompts with a 64-token cap, four chat clients and 32 classifier clients. All 56 chat requests completed, but every reply exceeded the five-second target. Median latency was 7.07 s, p95 was 26.42 s and throughput was 0.47 replies/s.

### Scaling and hardware checks

[GitHub Actions](https://github.com/sundaram2021/inference-serving-system/actions/runs/52366557308) verified **2 → 4 → 2** ready classifier pods across two kind workers on one host. The load generator validated at least 19,600 predictions. CI also built the CUDA image, loaded its native bindings and checked the vLLM image manifest. GPU autoscaling and provisioning additional machines remain untested.

### Classifier batching

With one client, immediate dispatch was fastest. With 32 concurrent clients, adaptive batching served **2.5× as many requests per second** as immediate dispatch on the same CPU.

| Concurrent clients | Batching off (req/s) | Adaptive (req/s) | Adaptive p95 |
| ---: | ---: | ---: | ---: |
| 1 | 113.2 | 98.0 | 22.8 ms |
| 8 | 102.3 | 188.6 | 51.5 ms |
| 32 | 120.8 | 303.0 | 143.7 ms |

These are medians of three warmed runs on a shared AMD EPYC CPU with one backend and caching disabled. The [full comparison](docs/performance.md#single-backend-cpu-results) includes both fixed batching windows and all 5,352 requests.

In a separate [two-replica failure test](loadtest/results/phase2-failover.json), **192 of 192** reviews received the expected label. **187 arrived within 250 ms**. Four ran late during the initial slowdown and one during a failed recovery probe. While east was isolated, west served all 32 requests in that stage on time.

Reproduce the runs with `make bench-real` and `make bench-failover` after `make install`. The [failover benchmark](docs/performance.md#replica-failure-and-recovery) also requires `redis-server`.

## Contributing

[Open an issue](https://github.com/sundaram2021/inference-serving-system/issues/new) with a minimal reproduction, your Node.js version and the model mode. For a code change, fork the repository, add a regression test and open a pull request against `main`.

```sh
make install
make build
make test
```

Run the [checks](docs/performance.md#verify-and-benchmark) that cover your change.

| Change | Command | Requirements |
| --- | --- | --- |
| Model or gateway | `make test-real` | Model weights download automatically |
| Routing, failover or quotas | `make test-distributed` | Redis 7 (`redis-server`) |
| Metrics or dashboards | `make test-monitoring` | Redis, Prometheus and `promtool` |
| Inference Lab | `make test-showcase` | Same as the quickstart |
| Real CPU chat | `SOAK_SECONDS=30 INFER_CLIENTS=16 CHAT_CLIENTS=2 make soak-local` | Linux x64, Redis 7 and curl |
| Deployment profiles | `make test-chart` | Helm and PyYAML, optionally kubeconform |
| Kubernetes scaling | `make test-kind` | Docker, kind, kubectl, Helm and OpenSSL |

For performance changes, include the hardware, concurrency, cache settings and before-and-after measurements. [CI](.github/workflows/verify.yml) runs the test suites and checks the distributed Docker Compose stack on pull requests and pushes to `main`.
