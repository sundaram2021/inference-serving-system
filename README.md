# Inference Serving System

[![Verify inference](https://github.com/sundaram2021/inference-serving-system/actions/workflows/verify.yml/badge.svg)](https://github.com/sundaram2021/inference-serving-system/actions/workflows/verify.yml)

A distributed sentiment inference gateway built with **TypeScript, Fastify, ONNX Runtime and Redis**. It batches requests by token length and deadline, serves exact matches from cache and retries failed batches on a healthy replica of the same model version.

[Run the cluster](docs/operations.md#distributed-inference) · [HTTP API](docs/operations.md#api-and-operating-limits) · [Benchmarks](docs/performance.md) · [Monitoring](docs/operations.md#health-and-monitoring)

## Try it on your CPU

Use Node.js 24, npm and Make on Linux, macOS or WSL. The first run installs dependencies and downloads the pinned DistilBERT and MiniLM models. No API key, GPU, Redis or Docker is needed for the local showcase.

```sh
git clone https://github.com/sundaram2021/inference-serving-system.git
cd inference-serving-system
make showcase
```

Open [Inference Lab](http://127.0.0.1:4173). It launches two real classifier processes, compares four batching policies and injects a 1.5 second delay into one replica. Select **Isolated** to see its peer handle the traffic. Select **Recovery** to see when the failed replica returns.

![Inference Lab showing the latency of 192 real predictions, failover to west, policy comparisons and two similar reviews with opposite labels](docs/inference-lab.png)

Try a review twice to see an exact cache hit. Change a word and compare the new label. **Replay demo** reruns the experiment. **Export run** downloads the measured results. Press Ctrl+C to stop the temporary services. Fault controls are confined to the local demo.

## What happens when a worker fails?

In the [recorded two-replica CPU test](loadtest/results/phase2-failover.json), **192 of 192** predictions had the expected label. **187 arrived within 250 ms**. Four requests missed the target when the worker slowed down and one missed it during a failed recovery probe. After isolation, the healthy worker returned all 32 requests in that stage on time.

![Failover stages with correct predictions within 250 milliseconds, retries and p95](loadtest/results/phase2-failover.svg)

The [distributed regression suite](loadtest/distributed.test.mjs) also kills a process mid-batch, restarts it on its original port, checks two successful recovery probes, tests a full pool outage, and verifies shared cache and quota behavior through a Redis restart.

## Serve requests

```sh
MODEL_MODE=real docker compose up -d --build --wait
curl -si http://127.0.0.1:8080/infer \
  -H 'Content-Type: application/json' \
  -H 'X-Request-Timeout-Ms: 2000' \
  -d '{"text":"I loved the film."}'
```

The response includes a correlation ID, a sentiment label, the score, the model ID and its token count. The `X-Model-Version` header identifies the selected deployment. Omit `MODEL_MODE=real` for the latency simulator. Stop this stack with `docker compose down` before launching the distributed example on the same port.

### Distributed topology

```mermaid
flowchart TD
  Clients[HTTP clients] --> A[Gateway A]
  Clients --> B[Gateway B]
  A --> Redis[(Redis)]
  B --> Redis
  A --> Stable[Stable pool]
  B --> Stable
  A --> Canary[Canary pool]
  B --> Canary
  Stable --> East[DistilBERT east]
  Stable --> West[DistilBERT west]
  Canary --> Green[Candidate export]
```

Each gateway owns its queues and circuit breakers. Redis shares predictions, rollout generations and tenant budgets. The pools are logical routing groups inside the gateways. The [distributed quickstart](docs/operations.md#run-the-cluster) starts both gateways, both stable replicas, a candidate export and Redis. It includes commands to send a sticky canary percentage, promote a version, or roll back while in-flight requests finish.

| Design choice | Why it matters |
|---|---|
| Token-aware adaptive batches | Short and long inputs are grouped separately to limit padding. Waiting requests retain independent deadlines. |
| Duplicate suppression | In a real-model check, 32 simultaneous copies needed one embedding and one classifier item. The next 100 hits bypassed both models. |
| Exact reuse with shadow evaluation | MiniLM measured 92.6% similarity for two reviews with opposite sentiments. Only exact keys can serve a cached answer. |
| Independent replica breakers | A slow or failed replica can be isolated while peers keep serving. Returned IDs, versions and scores are validated before caching. |
| Per-tenant admission | Bearer keys select independent request, concurrency and token budgets. With Redis, both gateways enforce the same limits. |
| Operational visibility | JSON metrics, Prometheus histograms and Grafana panels expose queue wait, latency, retries, traffic split and circuit state. |

## Verify the project

```sh
make install
make build
make test               # Unit and integration tests
make test-real          # DistilBERT and MiniLM over HTTP
make test-distributed   # Requires redis-server
make test-monitoring    # Also requires prometheus and promtool
make test-showcase      # Runs the local demo end to end
```

[GitHub Actions](.github/workflows/verify.yml) runs the suites with locked dependencies on pushes to `main` and pull requests. See [performance and methodology](docs/performance.md) for the 5,352-request CPU matrix, mixed traffic tests and reproducible commands.

The example uses one host, one Redis instance and a single canary replica. It demonstrates replica failover within the stable pool. Review the [deployment boundaries](docs/operations.md#deployment-boundaries) before exposing a service to external traffic.
