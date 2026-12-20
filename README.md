<h1 align="center">Inference Serving System</h1>

<p align="center">
  A CPU inference gateway for sentiment analysis with DistilBERT, adaptive batching and replica failover.
</p>

<p align="center">
  <a href="https://github.com/sundaram2021/inference-serving-system/actions/workflows/verify.yml"><img src="https://github.com/sundaram2021/inference-serving-system/actions/workflows/verify.yml/badge.svg?branch=main" alt="Verify inference on main"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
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
```

1. **[Route](services/gateway/src/distributed/rollout.ts)** each request to a model version. The tenant and `X-Routing-Key` determine which requests reach the canary.
2. **[Reuse](services/gateway/src/pipeline.ts)** exact matches within the same tenant and deployment. Concurrent duplicates on one gateway share a prediction and keep independent deadlines.
3. **[Batch](services/gateway/src/batching/batcher.ts)** inputs of similar token lengths to reduce padding. The scheduler respects each request’s deadline.
4. **[Dispatch](services/gateway/src/distributed/pool.ts)** to a healthy replica. On a retryable failure, the gateway can send the batch to another replica of the same version. It validates the returned IDs, model revision and scores before caching.

**Why exact matches?** Changing “satisfied” to “not satisfied” flipped the prediction even though MiniLM measured 92.6% similarity. [Shadow mode](docs/performance.md#why-semantic-matches-run-in-shadow-mode) measures those disagreements while serving a fresh prediction for each new text.

The example cluster runs on one host with a single Redis instance and one canary replica. Failover covers the two stable workers. Review the [deployment boundaries](docs/operations.md#deployment-boundaries) before exposing the API.

[Deploy a canary and roll back](docs/operations.md#canary-promote-and-roll-back) · [Configure replicas](docs/operations.md#configure-your-own-replicas) · [Monitor with Prometheus and Grafana](docs/operations.md#health-and-monitoring)

## Benchmarks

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

For performance changes, include the hardware, concurrency, cache settings and before-and-after measurements. [CI](.github/workflows/verify.yml) runs the test suites and checks the distributed Docker Compose stack on pull requests and pushes to `main`.
