# Configuration

Replace model, dataset, protected-reference and output paths with local paths. Run commands from the project root.

| File | Use |
| --- | --- |
| [data/general_obstetrics.yaml](data/general_obstetrics.yaml) | Reviewed JSONL conversion; see the [data contract](../src/clinmaia/data/README.md) |
| [training/](training/README.md) | General-obstetrics, shared-task and specialty LoRA recipes |
| [serving/general_obstetrics.env.example](serving/general_obstetrics.env.example) | Environment for `scripts/serving/serve_general_obstetrics.sh` |
| [serving/mdt_system.env.example](serving/mdt_system.env.example) | Environment for the multi-agent MDT orchestrator, HippoRAG retrieval, unified modality service and [scripts/serving/serve_four_specialties.sh](../scripts/serving/serve_four_specialties.sh) |
| [examples/model_selection.example.json](examples/model_selection.example.json) | Base model, adapter, checkpoint, decision policy and target fields; paths are placeholders |

The general-obstetrics configuration and model-selection example predict intraoperative blood loss `>=1000 mL` in women with placenta praevia from preoperative evidence. See the data contract for protected reference and input-review fields.

For general-obstetrics serving, export the environment-template values and set `BASE_MODEL_PATH`, `LORA_PATH` and `GPU_INDEX`. The template and launcher use `MAX_MODEL_LEN=16384`, matching the general-obstetrics context in Supplementary Table S36. For multi-specialty MDT serving on a single GPU via vLLM, export the base model and four specialty LoRA paths (`MATERNAL_LORA_PATH`, `FETAL_LORA_PATH`, `OBSTETRICS_LORA_PATH`, `NEONATOLOGY_LORA_PATH`) or `MODEL_ROOT` and launch [scripts/serving/serve_four_specialties.sh](../scripts/serving/serve_four_specialties.sh) alongside [serving/mdt_system.env.example](serving/mdt_system.env.example). Use the root `eval` extra for vLLM, plus `agent`, `rag` and `imaging` extras for the MDT, retrieval and modality services.

Keep credentials and local run configuration in ignored `cfg/local`.
