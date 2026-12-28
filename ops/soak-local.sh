#!/usr/bin/env bash
# Reproduce the CPU benchmark on Linux x64. Downloads only the pinned runner and model.
set -euo pipefail
cd "$(dirname "$0")/.."
test "$(uname -sm)" = "Linux x86_64" || { echo 'Use make soak with your own llama-server and GGUF on this platform.' >&2; exit 1; }
command -v redis-server >/dev/null
cache="$PWD/.hf-cache/soak"
mkdir -p "$cache"
fetch() {
  local sha="$1" url="$2" file="$cache/$3"
  if ! echo "$sha  $file" | sha256sum --check --status 2>/dev/null; then
    curl -fsSL --retry 3 "$url" -o "$file.part"
    echo "$sha  $file.part" | sha256sum --check
    mv "$file.part" "$file"
  fi
}
fetch 4971de8851e40a2cc83d5ef77eac2f8757a36dfe4aea43cddb50bfc48c9b08f9 \
  https://github.com/ggml-org/llama.cpp/releases/download/b13759/llama-b13759-bin-ubuntu-x64.tar.gz runner.tar.gz
fetch 74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db \
  https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf qwen.gguf
tar -xzf "$cache/runner.tar.gz" -C "$cache"
export GGUF="$cache/qwen.gguf" PATH="$cache/llama-b13759:$PATH"
export TRANSFORMERS_CACHE_DIR="${TRANSFORMERS_CACHE_DIR:-$PWD/.hf-cache}"
exec node loadtest/soak.mjs
