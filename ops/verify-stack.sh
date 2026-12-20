#!/usr/bin/env bash
# Ephemeral local verification. Uses the demo's fixed loopback ports.
set -euo pipefail
cd "$(dirname "$0")/.."
project="inference-test-$(openssl rand -hex 6)"
export TENANT_KEY="$(openssl rand -hex 32)"
export ROLLOUT_TOKEN="$(openssl rand -hex 32)"
export GRAFANA_PASSWORD="$(openssl rand -hex 24)"
compose() {
  docker compose -p "$project" -f docker-compose.distributed.yml -f docker-compose.monitoring.yml "$@"
}
cleanup() {
  local status=$?
  if [ "$status" -ne 0 ]; then
    compose ps --all || true
    compose logs --tail 40 || true
  fi
  compose down --volumes --remove-orphans
}
trap cleanup EXIT

compose up --build --detach --wait --wait-timeout 360
gateway=http://127.0.0.1:8080
peer=http://127.0.0.1:8082

predict() {
  curl -fsS --max-time 20 "$1/infer" -H "Authorization: Bearer $TENANT_KEY" \
    -H 'Content-Type: application/json' -d '{"text":"A wonderful film."}'
}
switch_to() {
  curl -fsS --max-time 20 -X PUT "$gateway/admin/rollout" \
    -H "Authorization: Bearer $ROLLOUT_TOKEN" -H 'Content-Type: application/json' \
    -d "{\"generation\":$1,\"stable\":\"$2\"}" | jq -e --arg version "$2" '.stable == $version'
}
wait_for() {
  for attempt in {1..45}; do
    if "$@"; then return 0; fi
    sleep 1
  done
  echo "Timed out waiting for $1" >&2
  return 1
}
second_version() {
  curl -fsS "$peer/metrics" | jq -e '.rollout.stable == "v2"' >/dev/null
}
targets_up() {
  curl -fsS --get http://127.0.0.1:9090/api/v1/query --data-urlencode 'query=sum(up{job="inference"})' \
    | jq -e '.data.result[0].value[1] == "2"' >/dev/null
}
dashboard_ready() {
  curl -fsS -u "admin:$GRAFANA_PASSWORD" http://127.0.0.1:3000/api/dashboards/uid/inference \
    | jq -e '.dashboard.panels | length == 10' >/dev/null
}
curl -fsS "$gateway/readyz" | jq -e '.status == "ready"'
curl -fsS "$peer/readyz" | jq -e '.status == "ready"'
predict "$gateway" | jq -e '.result.label == "positive" and (.result.model | startswith("Xenova/"))'
predict "$peer" | jq -e '.result.label == "positive"'
curl -fsS "$peer/metrics" | jq -e '.shared_cache.hits == 1 and .model_backend.calls == 0'
switch_to 0 v2
wait_for second_version
predict "$peer" | jq -e '.result.label == "positive" and (.result.model | startswith("onnx-community/"))'
switch_to 1 v1
wait_for targets_up
wait_for dashboard_ready
echo "Verified two gateways, both model versions, Redis sharing, rollback and monitoring."
