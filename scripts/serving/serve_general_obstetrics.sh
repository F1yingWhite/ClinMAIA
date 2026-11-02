#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ "${1:-}" == "--help" ]]; then
  cat <<'USAGE'
Serve one explicitly selected general obstetrics adapter with a compatible vLLM environment.

Configuration example: cfg/serving/general_obstetrics.env.example

Required environment:
  BASE_MODEL_PATH     Reviewed base model directory
  LORA_PATH           Final reviewed adapter directory
  GPU_INDEX           One explicitly selected GPU index
Optional environment:
  VLLM_BIN            Defaults to this checkout's .venv/bin/vllm
  SERVED_MODEL_NAME   Defaults to general_obstetrics
  SERVICE_HOST        Defaults to 127.0.0.1
  SERVICE_PORT        Defaults to 18019
  MAX_MODEL_LEN       Defaults to 16384; set the reviewed serving context explicitly
  ALLOWED_LOCAL_MEDIA_PATH  Reviewed media directory, if images are enabled

This command starts a service. --help only displays this usage.
USAGE
  exit 0
fi
[[ $# -eq 0 ]] || {
  echo "Only --help or no positional arguments are supported" >&2
  exit 2
}
VLLM_BIN="${VLLM_BIN:-$ROOT_DIR/.venv/bin/vllm}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:?Set BASE_MODEL_PATH to the reviewed base model}"
LORA_PATH="${LORA_PATH:?Set LORA_PATH to the explicitly selected adapter}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-general_obstetrics}"
SERVICE_HOST="${SERVICE_HOST:-127.0.0.1}"
SERVICE_PORT="${SERVICE_PORT:-18019}"
GPU_INDEX="${GPU_INDEX:?Set GPU_INDEX after checking GPU ownership and availability}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
ALLOWED_LOCAL_MEDIA_PATH="${ALLOWED_LOCAL_MEDIA_PATH:-}"

[[ -x "$VLLM_BIN" ]] || {
  echo "vLLM executable is unavailable: $VLLM_BIN" >&2
  exit 1
}
[[ -r "$BASE_MODEL_PATH/config.json" ]] || {
  echo "base model config is unavailable" >&2
  exit 1
}
[[ -r "$LORA_PATH/adapter_config.json" && -r "$LORA_PATH/adapter_model.safetensors" ]] \
  || {
    echo "LoRA adapter is incomplete: $LORA_PATH" >&2
    exit 1
  }
[[ "$GPU_INDEX" =~ ^[0-9]+$ ]] || {
  echo "GPU_INDEX must be numeric" >&2
  exit 1
}
[[ "$MAX_MODEL_LEN" =~ ^[1-9][0-9]*$ ]] || {
  echo "MAX_MODEL_LEN must be positive" >&2
  exit 1
}
[[ "$SERVICE_PORT" =~ ^[1-9][0-9]*$ ]] && ((SERVICE_PORT <= 65535)) \
  || {
    echo "SERVICE_PORT must be an integer from 1 to 65535" >&2
    exit 1
  }

export PATH="$(dirname "$VLLM_BIN"):$PATH"
export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
serve_args=(
  serve "$BASE_MODEL_PATH"
  --host "$SERVICE_HOST"
  --port "$SERVICE_PORT"
  --served-model-name qwen35-9b-base
  --trust-remote-code
  --dtype bfloat16
  --gpu-memory-utilization 0.90
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs 64
  --max-num-batched-tokens 32768
  --enable-lora
  --max-loras 1
  --max-cpu-loras 1
  --max-lora-rank 64
  --lora-dtype bfloat16
  --lora-modules "$SERVED_MODEL_NAME=$LORA_PATH"
)
if [[ -n "$ALLOWED_LOCAL_MEDIA_PATH" ]]; then
  [[ -d "$ALLOWED_LOCAL_MEDIA_PATH" ]] || {
    echo "Allowed local media path is unavailable: $ALLOWED_LOCAL_MEDIA_PATH" >&2
    exit 1
  }
  serve_args+=(--allowed-local-media-path "$ALLOWED_LOCAL_MEDIA_PATH")
fi
exec "$VLLM_BIN" "${serve_args[@]}"
