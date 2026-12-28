#!/usr/bin/env bash
set -euo pipefail
chart=ops/chart
images=(--set gateway.image=gateway:test,classifier.image=classifier:test)
gpu=(--set prometheusAddress=http://prometheus:9090)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
helm lint "$chart" "${images[@]}"
render() {
  local file="$tmp/$1.yaml"
  shift
  helm template bench "$chart" --namespace inference --kube-version 1.32.0 "${images[@]}" "$@" > "$file"
  if command -v kubeconform >/dev/null; then
    kubeconform -strict -summary -kubernetes-version 1.32.0 -schema-location default \
      -schema-location 'https://raw.githubusercontent.com/datreeio/CRDs-catalog/main/{{.Group}}/{{.ResourceKind}}_{{.ResourceAPIVersion}}.json' "$file"
  fi
}
render cpu
render mixed "${gpu[@]}" --set chat.enabled=true
render classifier "${gpu[@]}" --set classifier.device=cuda
render gpu "${gpu[@]}" --set classifier.device=cuda,chat.enabled=true
for bad in classifier.device=gpu chat.enabled=true chat.enabled=true,chat.revision=main gateway.min=1 classifier.max=1; do
  if helm template bench "$chart" "${images[@]}" --set "$bad" >/dev/null 2>&1; then
    echo "configuration should have failed: $bad" >&2
    exit 1
  fi
done
python3 - "$tmp" <<'PY'
import sys, yaml
from pathlib import Path
for f in Path(sys.argv[1]).glob('*.yaml'):
    docs = list(yaml.safe_load_all(f.read_text()))
    index = {(d['kind'], d['metadata']['name']): d['spec'] for d in docs}
    chat = f.stem in ['mixed', 'gpu']
    cuda = f.stem in ['classifier', 'gpu']
    for component in ['gateway', 'classifier', 'chat']:
        name = 'bench-' + component
        if component == 'chat' and not chat:
            assert ('Deployment', name) not in index
            continue
        deploy = index['Deployment', name]
        pod = deploy['template']['spec']
        container = pod['containers'][0]
        assert deploy['selector']['matchLabels'] == index['Service', name]['selector']
        assert pod['topologySpreadConstraints'][0]['minDomains'] == 2
        assert index['PodDisruptionBudget', name]['maxUnavailable'] == 1
        assert not pod['automountServiceAccountToken']
        if component != 'gateway':
            assert ('NetworkPolicy', name) in index
        use_gpu = component == 'chat' or (component == 'classifier' and cuda)
        assert container['resources']['limits'].get('nvidia.com/gpu', 0) == int(use_gpu)
        assert (('HorizontalPodAutoscaler', name) in index) != use_gpu
        assert (('ScaledObject', name) in index) == use_gpu
        if use_gpu:
            assert ('ServiceMonitor', 'bench-gateway') in index
            trigger = index['ScaledObject', name]['triggers'][0]
            assert trigger['metricType'] == 'AverageValue'
            assert 'namespace="inference",service="bench-gateway"' in trigger['metadata']['query']
            assert trigger['metadata']['ignoreNullValues'] == 'false'
    print(f.stem, 'OK')
PY
