#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'HELP'
Run the reviewed adaptive LoRA recipe with uv and Accelerate.
Required: CONFIG_PATH (or CONFIG_NAME), CUDA_VISIBLE_DEVICES.
Recipe paths use CLINMAIA_MODEL_PATH and either CLINMAIA_STAGE_DATA_ROOT
or CLINMAIA_M503_DATA_ROOT. Optional CLINMAIA_FILER_BASE_URL selects HTTP
image loading; otherwise the configured local read mount is used.

Optional overrides: OUTPUT_DIR, MAX_STEPS, RESUME_FROM_CHECKPOINT,
AUTO_RESUME=0, NO_EVAL=1, NPROC_PER_NODE, MAIN_PROCESS_PORT,
LENGTH_BUCKET_FILTER, BUCKET_MICRO_BATCH_SIZE, BUCKET_VISION_ONLY=1,
SMOKE_LOGICAL_BATCH_SIZE. Additional arguments go to train.adaptive-lora.
Prepare the repository uv environment before launching this script.
HELP
  exit 0
fi

TRAINING_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -n "${CONFIG_PATH:-}" ]]; then
  TRAINING_CONFIG="$CONFIG_PATH"
elif [[ -n "${CONFIG_NAME:-}" ]]; then
  TRAINING_CONFIG="$TRAINING_ROOT/cfg/training/${CONFIG_NAME}.yaml"
else
  echo "Set CONFIG_PATH or CONFIG_NAME to a reviewed training config." >&2
  exit 64
fi
if [[ ! -f "$TRAINING_CONFIG" ]]; then
  echo "Missing config: $TRAINING_CONFIG" >&2
  exit 66
fi
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Set CUDA_VISIBLE_DEVICES after checking GPU availability and process ownership." >&2
  exit 64
fi
IFS=',' read -r -a TRAINING_DEVICES <<<"$CUDA_VISIBLE_DEVICES"
TRAINING_PROCESSES="${NPROC_PER_NODE:-${#TRAINING_DEVICES[@]}}"
if [[ ! "$TRAINING_PROCESSES" =~ ^[1-9][0-9]*$ ]] || ((TRAINING_PROCESSES > ${#TRAINING_DEVICES[@]})); then
  echo "NPROC_PER_NODE must be positive and no larger than the visible GPU count." >&2
  exit 64
fi
TRAINING_PORT="${MAIN_PROCESS_PORT:-$((20000 + RANDOM % 20000))}"
if [[ ! "$TRAINING_PORT" =~ ^[0-9]+$ ]] || ((TRAINING_PORT < 1 || TRAINING_PORT > 65535)); then
  echo "MAIN_PROCESS_PORT must be between 1 and 65535." >&2
  exit 64
fi
export CUDA_VISIBLE_DEVICES
export CLINMAIA_ROOT="${CLINMAIA_ROOT:-$TRAINING_ROOT}"
export TMPDIR="${CLINMAIA_TMPDIR:-$TRAINING_ROOT/.tmp}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True,garbage_collection_threshold:0.90}"
export PYTHONPATH="$TRAINING_ROOT/src:${PYTHONPATH:-}"
# Local data artifact folders must not shadow Hugging Face's datasets package.
export PYTHONSAFEPATH="${PYTHONSAFEPATH:-1}"
mkdir -p "$TMPDIR"

cmd=(uv run --project "$TRAINING_ROOT" --no-sync accelerate launch)
if ((TRAINING_PROCESSES > 1)); then
  cmd+=(--multi_gpu)
fi
cmd+=(
  --num_processes "$TRAINING_PROCESSES" --num_machines 1 --mixed_precision bf16
  --dynamo_backend no --main_process_port "$TRAINING_PORT"
  -m clinmaia train.adaptive-lora --config "$TRAINING_CONFIG"
)
if [[ -n "${MAX_STEPS:-}" ]]; then cmd+=(--max-steps "$MAX_STEPS"); fi
if [[ -n "${OUTPUT_DIR:-}" ]]; then cmd+=(--output-dir "$OUTPUT_DIR"); fi
if [[ -n "${RESUME_FROM_CHECKPOINT:-}" ]]; then cmd+=(--resume-from-checkpoint "$RESUME_FROM_CHECKPOINT"); fi
if [[ "${AUTO_RESUME:-1}" == "0" ]]; then cmd+=(--no-auto-resume); fi
if [[ "${NO_EVAL:-0}" == "1" ]]; then cmd+=(--no-eval); fi
if [[ -n "${LENGTH_BUCKET_FILTER:-}" ]]; then cmd+=(--length-bucket-filter "$LENGTH_BUCKET_FILTER"); fi
if [[ -n "${BUCKET_MICRO_BATCH_SIZE:-}" ]]; then cmd+=(--bucket-micro-batch-size "$BUCKET_MICRO_BATCH_SIZE"); fi
if [[ "${BUCKET_VISION_ONLY:-0}" == "1" ]]; then cmd+=(--bucket-vision-only); fi
if [[ -n "${SMOKE_LOGICAL_BATCH_SIZE:-}" ]]; then cmd+=(--smoke-logical-batch-size "$SMOKE_LOGICAL_BATCH_SIZE"); fi
cmd+=("$@")
exec "${cmd[@]}"
