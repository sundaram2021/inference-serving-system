#!/usr/bin/env bash
# Run only in a disposable, two-worker kind cluster. Never change the user's current kubeconfig.
set -euo pipefail
tmp=$(mktemp -d)
export KUBECONFIG="$tmp/kubeconfig"
name="inference-$RANDOM-$$"
cleanup() {
  if [[ $? -ne 0 && -s "$KUBECONFIG" ]]; then
    kubectl get pods,hpa -o wide || true
    kubectl get events --sort-by=.lastTimestamp | tail -30 || true
    kubectl logs load --tail=20 || true
    kubectl describe hpa bench-classifier || true
  fi
  kind delete cluster --name "$name"
  rm -rf "$tmp"
}
trap cleanup EXIT
kind create cluster --name "$name" --wait 180s --config=- <<'YAML'
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
nodes:
  - role: control-plane
  - role: worker
  - role: worker
YAML
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/download/v0.8.0/components.yaml
# Only kind has these ephemeral self-signed kubelet certificates.
kubectl -n kube-system patch deployment metrics-server --type=json \
  -p='[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'
docker build -t inference-gateway:ci services/gateway
docker build -t inference-worker:ci services/model-backend
# Bake the exact real model into the test image so scaling does not depend on a network download.
docker build -t inference-classifier:ci - <<'DOCKER'
FROM inference-worker:ci
ENV TRANSFORMERS_CACHE_DIR=/home/node/.hf-cache MODEL_MODE=real ONNX_THREADS=2
RUN node --input-type=module -e "import {buildBackend} from './dist/server.js';const {app}=await buildBackend();await app.close()"
DOCKER
docker pull redis:7-alpine
kind load docker-image --name "$name" inference-gateway:ci inference-classifier:ci redis:7-alpine
kubectl create deployment redis --image=redis:7-alpine
kubectl expose deployment redis --port=6379
kubectl create secret generic inference-credentials --from-literal=REDIS_URL=redis://redis:6379 \
  --from-literal=TENANTS_JSON="[{\"id\":\"ci\",\"apiKey\":\"$(openssl rand -hex 32)\",\"maxTokens\":512,\"maxInFlight\":128,\"rps\":5000,\"burst\":5000,\"tokensPerMinute\":50000000}]"
kubectl -n kube-system rollout status deployment/metrics-server --timeout=180s
helm upgrade --install bench ops/chart --wait --timeout 5m \
  --set gateway.image=inference-gateway:ci,classifier.image=inference-classifier:ci \
  --set classifier.resources.requests.cpu=250m,classifier.cpuTarget=50,classifier.max=4 \
  --set gateway.resources.requests.cpu=250m,gateway.max=3

wait_for_workers() {
  for i in {1..90}; do
    if [[ $(kubectl get deployment "$1" -o jsonpath='{.status.readyReplicas}') -ge $2 ]]; then
      return 0
    fi
    sleep 3
  done
  return 1
}
for component in gateway classifier; do
  wait_for_workers "bench-$component" 2
  hosts=$(kubectl get pods -l app.kubernetes.io/component="$component" -o jsonpath='{range .items[*]}{.spec.nodeName}{"\n"}{end}' | sort -u | grep -c worker)
  test "$hosts" -eq 2
done
kubectl apply -f - <<'YAML'
apiVersion: v1
kind: Pod
metadata: {name: load}
spec:
  restartPolicy: Never
  automountServiceAccountToken: false
  containers:
    - name: load
      image: inference-gateway:ci
      imagePullPolicy: Never
      envFrom: [{secretRef: {name: inference-credentials}}]
      command: ["node", "-e"]
      args:
        - |
          const headers = {'content-type':'application/json', authorization:'Bearer '+JSON.parse(process.env.TENANTS_JSON)[0].apiKey};
          const end = Date.now()+300000;
          let n=0, ok=0;
          async function worker() {
            while(Date.now()<end) {
              const text = 'I love this film. Review '+(++n);
              const r = await fetch('http://bench-gateway:8080/infer', {
                method:'POST', headers, body:JSON.stringify({text}),signal:AbortSignal.timeout(20000)
              });
              const data = await r.json();
              if (!r.ok || data.result?.label!=='positive') throw new Error('Unexpected inference result '+r.status);
              if (++ok % 100===0) console.log('verified',ok);
            }
          }
          Promise.all(Array.from({length:32},worker)).catch(e=>{console.error(e); process.exit(1)});
YAML
kubectl wait --for=condition=Ready pod/load --timeout=90s
wait_for_workers bench-classifier 3
kubectl get hpa
kubectl get pods -o wide
sleep 10
test "$(kubectl get pod load -o jsonpath='{.status.phase}')" = Running
kubectl logs load | tail -5 | grep 'verified'
kubectl delete pod load --wait
# Exercise the real stabilization delay and bounded downscale rate.
for i in {1..100}; do
  replicas=$(kubectl get deployment bench-classifier -o jsonpath='{.spec.replicas}/{.status.readyReplicas}')
  if [[ "$replicas" == 2/2 ]]; then
    echo "Classifier returned to two ready replicas after load stopped."
    kubectl get hpa
    exit 0
  fi
  sleep 6
done
echo "Classifier failed to scale back to its minimum" >&2
exit 1
