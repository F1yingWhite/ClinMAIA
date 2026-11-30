#!/usr/bin/env bash
set -euo pipefail

# Serve Qwen3.5-9B with all four ClinMAIA specialty LoRA adapters on one GPU via vLLM.
#
# Example:
#   CUDA_VISIBLE_DEVICES=0 \
#   BASE_MODEL_PATH=/path/to/Qwen3.5-9B \
#   MATERNAL_LORA_PATH=/path/to/lora/maternal_medicine \
#   FETAL_LORA_PATH=/path/to/lora/fetal_medicine \
#   OBSTETRICS_LORA_PATH=/path/to/lora/general_obstetrics \
#   NEONATOLOGY_LORA_PATH=/path/to/lora/neonatology \
#   scripts/serving/serve_four_specialties.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VLLM_BIN="${VLLM_BIN:-$ROOT_DIR/.venv/bin/vllm}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
MODEL_ROOT="${MODEL_ROOT:-}"

if [[ -n "$MODEL_ROOT" ]]; then
  BASE_MODEL_PATH="${BASE_MODEL_PATH:-$MODEL_ROOT/Qwen3.5-9B}"
  MATERNAL_LORA_PATH="${MATERNAL_LORA_PATH:-$MODEL_ROOT/lora/maternal_medicine}"
  FETAL_LORA_PATH="${FETAL_LORA_PATH:-$MODEL_ROOT/lora/fetal_medicine}"
  OBSTETRICS_LORA_PATH="${OBSTETRICS_LORA_PATH:-$MODEL_ROOT/lora/general_obstetrics}"
  NEONATOLOGY_LORA_PATH="${NEONATOLOGY_LORA_PATH:-$MODEL_ROOT/lora/neonatology}"
else
  BASE_MODEL_PATH="${BASE_MODEL_PATH:-}"
  MATERNAL_LORA_PATH="${MATERNAL_LORA_PATH:-}"
  FETAL_LORA_PATH="${FETAL_LORA_PATH:-}"
  OBSTETRICS_LORA_PATH="${OBSTETRICS_LORA_PATH:-}"
  NEONATOLOGY_LORA_PATH="${NEONATOLOGY_LORA_PATH:-}"
fi

SERVICE_HOST="${SERVICE_HOST:-127.0.0.1}"
SERVICE_PORT="${SERVICE_PORT:-28086}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"
MAX_LORA_RANK="${MAX_LORA_RANK:-64}"
REQUIRE_READY="${REQUIRE_READY:-0}"

die() {
  echo "ClinMAIA specialist serving preflight failed: $*" >&2
  exit 1
}

[[ -x "$VLLM_BIN" ]] || die "vLLM executable not found: $VLLM_BIN (set VLLM_BIN or install --extra eval)"
[[ -x "$PYTHON_BIN" ]] || die "Python executable not found: $PYTHON_BIN"
[[ -n "${CUDA_VISIBLE_DEVICES:-}" ]] || die "set CUDA_VISIBLE_DEVICES to one numeric GPU index"
[[ "$CUDA_VISIBLE_DEVICES" != *,* ]] || die "CUDA_VISIBLE_DEVICES must contain exactly one GPU index"
[[ "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+$ ]] || die "CUDA_VISIBLE_DEVICES must be a numeric GPU index"
[[ "$SERVICE_PORT" =~ ^[1-9][0-9]*$ ]] || die "SERVICE_PORT must be a positive integer"
(( SERVICE_PORT <= 65535 )) || die "SERVICE_PORT must not exceed 65535"
[[ "$MAX_MODEL_LEN" =~ ^[1-9][0-9]*$ ]] || die "MAX_MODEL_LEN must be a positive integer"
[[ "$MAX_LORA_RANK" =~ ^(1|8|16|32|64|128|256|320|512)$ ]] \
  || die "MAX_LORA_RANK is not supported by vLLM: $MAX_LORA_RANK"
[[ "$REQUIRE_READY" == "0" || "$REQUIRE_READY" == "1" ]] \
  || die "REQUIRE_READY must be 0 or 1"

case "$SERVICE_HOST" in
  127.0.0.1 | localhost | ::1) ;;
  *) [[ -n "${VLLM_API_KEY:-}" ]] || die "set VLLM_API_KEY when binding to a non-loopback host" ;;
esac

require_model_dir() {
  local label="$1"
  local path="$2"
  local required_file="$3"
  local resolved

  [[ -n "$path" ]] || die "$label path is empty; set the corresponding environment variable or MODEL_ROOT"
  [[ -d "$path" ]] || die "$label directory is missing: $path"
  resolved="$(readlink -f "$path")"
  [[ -r "$resolved/$required_file" ]] || die "$label is missing readable $required_file: $resolved"
  if [[ "$REQUIRE_READY" == "1" ]]; then
    [[ -r "$resolved/READY" ]] || die "$label has no readable READY marker: $resolved"
  fi
  printf '%s\n' "$resolved"
}

base_model="$(require_model_dir "base model (BASE_MODEL_PATH)" "$BASE_MODEL_PATH" config.json)"
maternal_lora="$(require_model_dir "maternal medicine LoRA (MATERNAL_LORA_PATH)" "$MATERNAL_LORA_PATH" adapter_config.json)"
fetal_lora="$(require_model_dir "fetal medicine LoRA (FETAL_LORA_PATH)" "$FETAL_LORA_PATH" adapter_config.json)"
obstetrics_lora="$(require_model_dir "general obstetrics LoRA (OBSTETRICS_LORA_PATH)" "$OBSTETRICS_LORA_PATH" adapter_config.json)"
neonatology_lora="$(require_model_dir "neonatology LoRA (NEONATOLOGY_LORA_PATH)" "$NEONATOLOGY_LORA_PATH" adapter_config.json)"
compgen -G "$base_model/*.safetensors" >/dev/null \
  || die "base model has no safetensors weights: $base_model"

"$PYTHON_BIN" - "$MAX_LORA_RANK" "$GPU_MEMORY_UTILIZATION" \
  "$maternal_lora" "$fetal_lora" "$obstetrics_lora" "$neonatology_lora" <<'PY'
import json
import sys
from pathlib import Path

max_rank = int(sys.argv[1])
gpu_memory_utilization = float(sys.argv[2])
if not 0 < gpu_memory_utilization <= 1:
    raise SystemExit("GPU_MEMORY_UTILIZATION must be in (0, 1]")

for raw_path in sys.argv[3:]:
    path = Path(raw_path)
    weights = path / "adapter_model.safetensors"
    if not weights.is_file():
        raise SystemExit(f"missing LoRA weights: {weights}")
    config = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    rank = int(config.get("r", 0))
    if rank <= 0:
        raise SystemExit(f"invalid LoRA rank in {path / 'adapter_config.json'}: {rank}")
    if rank > max_rank:
        raise SystemExit(f"LoRA rank {rank} exceeds MAX_LORA_RANK={max_rank}: {path}")
    if config.get("task_type") != "CAUSAL_LM":
        raise SystemExit(f"unsupported LoRA task_type in {path}: {config.get('task_type')!r}")
PY

cmd=(
  "$VLLM_BIN" serve "$base_model"
  --host "$SERVICE_HOST"
  --port "$SERVICE_PORT"
  --tensor-parallel-size 1
  --dtype bfloat16
  --max-model-len "$MAX_MODEL_LEN"
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --enable-lora
  --max-loras 4
  --max-cpu-loras 4
  --max-lora-rank "$MAX_LORA_RANK"
  --lora-dtype bfloat16
  --lora-modules
  "maternal_medicine=$maternal_lora"
  "fetal_medicine=$fetal_lora"
  "general_obstetrics=$obstetrics_lora"
  "neonatology=$neonatology_lora"
)

if [[ -n "${VLLM_API_KEY:-}" ]]; then
  cmd+=(--api-key "$VLLM_API_KEY")
fi

echo "Starting ClinMAIA four-specialty Qwen3.5-9B vLLM service on GPU $CUDA_VISIBLE_DEVICES."
echo "Endpoint: http://$SERVICE_HOST:$SERVICE_PORT/v1"
exec "${cmd[@]}"
