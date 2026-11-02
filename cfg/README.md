# Configuration

Replace model, dataset, protected-reference and output paths with local paths. Run commands from the project root.

| File | Use |
| --- | --- |
| [data/general_obstetrics.yaml](data/general_obstetrics.yaml) | Reviewed JSONL conversion; see the [data contract](../src/clinmaia/data/README.md) |
| [training/](training/README.md) | General-obstetrics, shared-task and specialty LoRA recipes |
| [serving/general_obstetrics.env.example](serving/general_obstetrics.env.example) | Environment for `scripts/serving/serve_general_obstetrics.sh` |
| [examples/model_selection.example.json](examples/model_selection.example.json) | Base model, adapter, checkpoint, decision policy and target fields; paths are placeholders |
| [release/paper_code_bundle.json](release/paper_code_bundle.json) | Delivery file allowlist |

The general-obstetrics configuration and model-selection example use the manuscript `en_v3` protocol: major intraoperative haemorrhage in placenta praevia, `>=1000 mL`, predicted from preoperative evidence. The historical `en_v2` protocol retains `>1000 mL` when explicitly selected. See the data contract for protected reference and input-review fields.

For serving, export the environment-template values and set `BASE_MODEL_PATH`, `LORA_PATH` and `GPU_INDEX`. The template and launcher use `MAX_MODEL_LEN=16384`, matching the general-obstetrics context in Supplementary Table S36. Use the root `eval` extra for vLLM.

Keep credentials and local run configuration in ignored `cfg/local`.
