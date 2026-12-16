#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'HELP'
Run the reviewed general obstetrics static-bucket recipe on four GPUs.
Required: CONFIG_PATH, CUDA_VISIBLE_DEVICES (four distinct indices).
Optional: MAIN_PROCESS_PORT, RESUME_FROM_CHECKPOINT, CLINMAIA_ROOT.
Prepare the root uv environment and review data and GPU availability first.
HELP
  exit 0
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG_PATH="${CONFIG_PATH:?Set CONFIG_PATH to the reviewed static-bucket training config}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-29631}"

die() {
  echo "General obstetrics static-bucket four-GPU training preflight failed: $*" >&2
  exit 1
}

command -v uv >/dev/null || die "uv is required"
[[ -r "$CONFIG_PATH" ]] || die "Training config is missing: $CONFIG_PATH"
[[ -n "${CUDA_VISIBLE_DEVICES:-}" ]] || die "set CUDA_VISIBLE_DEVICES to exactly four GPU indices"
[[ "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+,[0-9]+,[0-9]+,[0-9]+$ ]] || die "CUDA_VISIBLE_DEVICES must contain four indices"
IFS=, read -r GPU_A GPU_B GPU_C GPU_D <<<"$CUDA_VISIBLE_DEVICES"
[[ "$(printf '%s\n' "$GPU_A" "$GPU_B" "$GPU_C" "$GPU_D" | sort -u | wc -l)" -eq 4 ]] \
  || die "CUDA_VISIBLE_DEVICES must name four distinct GPUs"
[[ "$MAIN_PROCESS_PORT" =~ ^[1-9][0-9]*$ ]] || die "MAIN_PROCESS_PORT must be a positive integer"
((MAIN_PROCESS_PORT <= 65535)) || die "MAIN_PROCESS_PORT must not exceed 65535"

export CLINMAIA_ROOT="${CLINMAIA_ROOT:-$ROOT_DIR}"
export PYTHONPATH="$ROOT_DIR/src:${PYTHONPATH:-}"
export PYTHONSAFEPATH="${PYTHONSAFEPATH:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-true}"
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True,garbage_collection_threshold:0.90}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TMPDIR="${TMPDIR:-$ROOT_DIR/.tmp}"
mkdir -p "$TMPDIR"

TRAINER_ARGS=(--config "$CONFIG_PATH")
if [[ -n "${RESUME_FROM_CHECKPOINT:-}" ]]; then
  [[ -d "$RESUME_FROM_CHECKPOINT" ]] || die "resume checkpoint is missing: $RESUME_FROM_CHECKPOINT"
  TRAINER_ARGS+=(--resume-from-checkpoint "$RESUME_FROM_CHECKPOINT")
else
  TRAINER_ARGS+=(--no-auto-resume)
fi

NUM_PROCESSES=4
LAUNCH_ARGS=(uv run --project "$ROOT_DIR" --no-sync accelerate launch)
if ((NUM_PROCESSES > 1)); then
  LAUNCH_ARGS+=(--multi_gpu)
fi
LAUNCH_ARGS+=(
  --num_processes "$NUM_PROCESSES"
  --num_machines 1
  --mixed_precision bf16
  --dynamo_backend no
  --main_process_port "$MAIN_PROCESS_PORT"
  -m clinmaia train.lora
  "${TRAINER_ARGS[@]}"
)
exec "${LAUNCH_ARGS[@]}"
