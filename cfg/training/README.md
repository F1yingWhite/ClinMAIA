# Training recipes

Run from the project root with `uv run --no-sync clinmaia COMMAND --config FILE`:

| File | Command | Use |
| --- | --- | --- |
| `cfg/training/general_obstetrics_lora.yaml` | `train.lora` | Four-GPU general-obstetrics SFT |
| `cfg/training/joint_lora_initial.yaml` | `train.adaptive-lora` | Shared-task LoRA, one epoch |
| `cfg/training/joint_lora_resume.yaml` | `train.adaptive-lora` | Resume from `runs/shared_stage1/checkpoint-4098` through step `8196` |
| `cfg/training/m503_lora.yaml` | `train.adaptive-lora` | M5-03 specialty LoRA, one epoch |

The general-obstetrics recipe requires the [protocol dataset](../../src/clinmaia/data/README.md), model authority, a sampling plan and token lengths. Replace its model, dataset, authority, sampling-plan and cost-cache placeholders.

The adaptive recipes read `CLINMAIA_MODEL_PATH` and either `CLINMAIA_STAGE_DATA_ROOT` or `CLINMAIA_M503_DATA_ROOT`. Dataset roots contain `train.jsonl` and `validation.jsonl`, with media available through local paths or `CLINMAIA_FILER_BASE_URL`. Original Chinese label aliases in the YAML bind source dataset values. Resume training requires the complete checkpoint state.

[scripts/training/adaptive_lora.sh](../../scripts/training/adaptive_lora.sh) launches Accelerate with `CONFIG_PATH` or `CONFIG_NAME` and explicit `CUDA_VISIBLE_DEVICES`; `NPROC_PER_NODE` defaults to the number of visible GPUs. Use `--help` for launch options.
