# Deploying classification and chat

[Overview](../README.md) · [Classifier operations](operations.md) · [Load tests](performance.md)

The gateway serves two independent HTTP contracts. DistilBERT classifies English reviews at `POST /infer`. A separately configured language model handles `POST /v1/chat/completions`. CPU inference works without an NVIDIA device. The GPU profiles require compatible drivers and a working NVIDIA container runtime.

## Run chat

Set a client key and a different key for the private engine. These example budgets suit a smoke test. Size them against your workload before deployment.

```sh
export TENANT_KEY="$(openssl rand -hex 32)"
export LLM_API_KEY="$(openssl rand -hex 32)"
export TENANTS_JSON="$(printf '[{"id":"app","apiKey":"%s","rps":100,"burst":200,"maxTokens":8192,"maxInFlight":64,"tokensPerMinute":500000}]' "$TENANT_KEY")"
```

**One NVIDIA GPU.** The [Compose overlay](../docker-compose.gpu.yml) puts Qwen2.5-1.5B-Instruct on a single GPU with vLLM. DistilBERT uses CPU. The engine has no published host port. Allow time and disk space for the first image and model download.

```sh
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d --wait --wait-timeout 1200
curl -fsS http://127.0.0.1:8080/readyz/chat
```

**Existing engine.** For a private vLLM or llama.cpp process serving the alias `qwen`, use its origin without a path. Set `LLM_API_KEY` to its actual key. For a keyless engine on loopback, unset that variable. Start a classifier too for the full API. These commands use the variables above.

```sh
make install && make build
export MODEL_MODE=real HOST=127.0.0.1 TRANSFORMERS_CACHE_DIR="$PWD/.hf-cache"
node services/model-backend/dist/index.js &
MODEL_BACKEND_URL=http://127.0.0.1:8081 LLM_URL=http://127.0.0.1:8000 LLM_MODEL=qwen \
  node services/gateway/dist/index.js
```

Send a request from a shell with the same tenant key. Set `stream` to false for a single JSON reply.

```sh
curl -fsSN http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $TENANT_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Explain batching in one sentence."}],"max_tokens":64,"stream":true}'
```

The gateway implements the text-only subset of OpenAI chat completions. It accepts one configured model and up to 64 system, user or assistant messages, plus `temperature`, `max_tokens` and `stream`. Tool calls, multimodal messages, multiple choices and other fields return 400. The body limit is 128 KiB. The gateway validates generated JSON and streamed events, never caches chat, and cancels work on disconnect. A stream is complete only after a finish reason and `data: [DONE]`. An interrupted stream closes without a success marker. Clients should surface that interruption and avoid automatic replay of partial responses.

| Setting | Default | Purpose |
|---|---|---|
| `LLM_URL`, `LLM_MODEL` | Off | Private HTTP(S) origin and exact served alias. Configure both and `TENANTS_JSON` to enable chat. |
| `LLM_API_KEY` | Unset | Engine bearer credential. The client key stays at the gateway. |
| `LLM_MAX_IN_FLIGHT` | 64 | Per-gateway slot cap including admission, generation and streaming. Excess calls receive 429. |
| `LLM_TIMEOUT_MS` | 120000 | End-to-end chat budget, up to 300000. Keep proxy and termination windows above this value. |
| `LLM_MAX_TOKENS` | 512 | Maximum requested output. Requests default to 128 or the configured ceiling if lower. |
| `ONNX_DEVICE` | cpu | Classifier worker only. CPU uses quantized weights. CUDA uses FP32 and runs a warmup before listening. |
| `MODEL_SERVICE_BALANCING` | false | Open a fresh HTTP connection per classifier batch when routing through a Kubernetes Service. |

Both routes share tenant concurrency, rate and budget limits. Chat reserves **one unit per UTF-8 content byte, eight per message, 32 for framing and the requested output limit**. This admission estimate differs from billed model tokens. The engine enforces its own context window. The gateway returns 413 for requests exceeding a tenant's per-call budget, 429 for exhausted quotas, 503 for unavailable shared admission or an overloaded engine, 502 for invalid engine responses and 504 for an expired budget before streaming begins.

## Install across machines

Use Kubernetes 1.30 or newer, Helm, Metrics Server, a network policy implementation and at least two eligible machines. Use a dedicated namespace with private networking. Supply a highly available Redis endpoint with TLS and a separate key prefix per installation. Use the same secret in every gateway replica. The chart creates internal Services and requires existing credentials. It does not create public ingress or purchase compute.

Build and publish both images to your registry. Use immutable release tags or digests. Run these commands from the repository root, with `REGISTRY` set to a registry path you control.

```sh
export TAG="$(git rev-parse --short=12 HEAD)"
export GW_IMAGE="${REGISTRY:?Set REGISTRY}/inference-gateway:$TAG"
export CPU_IMAGE="$REGISTRY/inference-classifier:$TAG"
docker build -t "$GW_IMAGE" services/gateway
docker build -t "$CPU_IMAGE" services/model-backend
docker push "$GW_IMAGE"
docker push "$CPU_IMAGE"
```

Provision `inference-credentials` with your secret manager. It must contain `REDIS_URL`, `TENANTS_JSON` and, when using chat, `LLM_API_KEY`. For a temporary test cluster you can create it from the shell variables without writing plaintext to the repository.

```sh
kubectl create namespace inference
printf 'REDIS_URL=%s\nTENANTS_JSON=%s\nLLM_API_KEY=%s\n' \
  "${REDIS_URL:?Set REDIS_URL}" "${TENANTS_JSON:?Set TENANTS_JSON}" "${LLM_API_KEY:?Set LLM_API_KEY}" |
  kubectl -n inference create secret generic inference-credentials --from-env-file=/dev/stdin
helm upgrade --install serving ops/chart -n inference --wait --atomic --timeout 30m \
  --set-string gateway.image="$GW_IMAGE",classifier.image="$CPU_IMAGE"
kubectl -n inference get pods,hpa,pdb -o wide
```

**Add GPU chat.** Install the NVIDIA device plugin, KEDA and Prometheus Operator. Confirm the cluster exposes `nvidia.com/gpu`. Use a Prometheus instance that selects the chart's ServiceMonitor in this namespace. Set `serviceMonitorLabels` if it filters monitors by label. The default chat pool needs two suitable GPUs on separate nodes. Each chat pod uses one GPU, downloads the pinned weights into ephemeral storage and reserves shared memory. Allow model downloads on startup or mirror the model and adapt the storage policy.

```sh
helm upgrade --install serving ops/chart -n inference --wait --atomic --timeout 30m \
  --set-string gateway.image="$GW_IMAGE",classifier.image="$CPU_IMAGE" \
  --set chat.enabled=true --set-string prometheusAddress="${PROMETHEUS_URL:?Set PROMETHEUS_URL}"
kubectl -n inference get scaledobjects,hpa,pods -o wide
kubectl -n inference port-forward service/serving-gateway 8080:8080
```

**Move the classifier to CUDA.** Build `services/model-backend/Dockerfile.cuda` on Linux x86-64 with the same build context as the CPU image. Pass its image as `classifier.image` with `--set classifier.device=cuda` and the Prometheus address. Each classifier pod needs another GPU. Plan capacity for both pools and use a fresh release for a precision change. The CUDA image installs the ONNX Runtime CUDA 12 provider. Verify inference and GPU utilization on the target hardware before routing client traffic.

### How scaling works

| Workload | Default range | Scale signal |
|---|---|---|
| Gateway | 2–12 | CPU utilization of 65% of requested CPU |
| CPU classifier | 2–16 | CPU utilization of 70% of requested CPU |
| CUDA classifier | 2–16 | One active classifier batch per GPU, summed across gateways |
| GPU chat | 2–8 | Eight active chat requests per GPU, summed across gateways |

Each workload has one autoscaler. The CPU policies use a horizontal pod autoscaler. KEDA uses Prometheus for GPU workloads with an average target per replica. A missing series is an error. Check the query in the rendered ScaledObject against your Prometheus installation before testing load. Changing `chat.requestsPerGPU` and `classifier.batchesPerGPU` changes the targets. Tune both for the model, prompt sizes and latency objective. The chat metric counts requests, so a long generation occupies a slot longer than a short one.

Kubernetes spreads each workload by hostname, keeps a disruption budget and removes unready endpoints from the Service. New connections reach ready pods after scale-out. In this installation the classifier Service is one logical backend. Kubernetes handles membership. The explicit per-replica retry demo uses the [separate registry configuration](operations.md#distributed-inference).

**Machine provisioning** requires a cluster node autoscaler. Existing eligible nodes are used first. If requests cannot be scheduled, Cluster Autoscaler or Karpenter can provision machines within its configured limits. [Example Karpenter pools](../ops/karpenter.example.yaml) are optional AWS resources outside the chart. Supply your own EC2NodeClasses, roles, subnets and compatible NVIDIA AMIs. Check region availability, quotas and cost limits, and set `gpuNodeSelector.inference-pool=gpu` for those GPU nodes. The example caps total GPUs at eight. Reduce the sum of GPU pool maxima to that capacity or adjust the pool deliberately. CPU and GPU node provisioning incur cloud charges.

### Release checks

1. Check `/healthz` for liveness, `/readyz` for classifier and shared admission, and `/readyz/chat` for engine model availability. Chat availability is independent of the classifier probe. Send authenticated requests through both routes.
2. Keep admin routes, models, Redis, probes and metrics private. Terminate TLS at the ingress and route only the public POST endpoints. Disable buffering for SSE. Rotate secrets through the secret manager and restart dependent pods. Use a staged release for key or model changes.
3. Scrape `/metrics/prometheus`. Check `inference_chat_in_flight`, `inference_chat_events_total`, `inference_chat_duration_seconds`, classifier queue depth and response latency. Alert on missing scrapes, failures and overload. Confirm the chart's PromQL label selectors match your scrape labels.
4. Run the [mixed test](performance.md#mixed-load-test) against a dedicated staging deployment. Watch desired and ready replicas, machine count, NVIDIA utilization, failed calls and the latency of successful calls. Confirm scale-in after the stabilization window. Reject the rollout if error or latency budgets are exceeded.
5. Recover with `helm history serving -n inference` and `helm rollback serving REVISION -n inference --wait --timeout 30m`. Keep the previous images and secret versions available until verification finishes.

Run `make test-chart` with Helm, Python and PyYAML. Installing kubeconform enables schema validation including the monitoring and scaling resources. Run `make test-kind` with Docker, kind, kubectl, Helm and OpenSSL to start and remove a disposable Kubernetes cluster. The test uses two worker containers on one host. It does not test cloud machine provisioning.

[GPU scheduling](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/) · [Node autoscaling](https://kubernetes.io/docs/concepts/cluster-administration/node-autoscaling/) · [KEDA Prometheus scaler](https://keda.sh/docs/2.18/scalers/prometheus/) · [Karpenter pools](https://karpenter.sh/docs/concepts/nodepools/) · [vLLM images](https://docs.vllm.ai/en/stable/deployment/docker/)
