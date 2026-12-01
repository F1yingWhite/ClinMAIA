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

For general-obstetrics serving, export the environment-template values and set `BASE_MODEL_PATH`, `LORA_PATH` and `GPU_INDEX`. The template and launcher use `MAX_MODEL_LEN=16384`, matching the general-obstetrics context in Supplementary Table S36. For multi-specialty MDT serving via vLLM, run the base Qwen3.5-9B model on `:28082` (`MDT_WORKER_VLLM_BASE_URL` / `MDT_COORDINATOR_VLLM_BASE_URL` / `RAG_LLM_BASE_URL`), export `CLINMAIA_MODEL_PATH` and the four specialty LoRA paths (`MDT_MATERNAL_LORA_PATH`, `MDT_FETAL_LORA_PATH`, `MDT_OBSTETRICS_LORA_PATH`, `MDT_NEONATOLOGY_LORA_PATH`), and launch [scripts/serving/serve_four_specialties.sh](../scripts/serving/serve_four_specialties.sh) on `:28086` (`MDT_PREDICTION_VLLM_BASE_URL`, serving `maternal-medicine-specialist`, `fetal-medicine-specialist`, `general-obstetrics-specialist` and `neonatology-specialist`) alongside [serving/mdt_system.env.example](serving/mdt_system.env.example). All FastAPI services default to `127.0.0.1` and require `CLINMAIA_AGENT_API_KEY` or `CLINMAIA_INFERENCE_API_KEY` for non-loopback binds (and `CLINMAIA_ALLOWED_MEDIA_ROOT` for local CV media). Use the root `eval` extra for vLLM, plus `agent`, `rag` and `imaging` extras for the MDT, retrieval and modality services.

Keep credentials and local run configuration in ignored `cfg/local`.
