# Inference and evaluation

Run `uv run --no-sync clinmaia COMMAND --help` from the project root:

| Command | Use |
| --- | --- |
| `eval.general-obstetrics` | Validate inputs or run protocol inference |
| `eval.protocol-worker` | Run a model from a worker configuration |
| `eval.protocol-score` | Score protocol predictions against protected references |
| `eval.three-task-score` | Score three tasks using frozen references and patient draws |
| `eval.export-three-task-results` | Export scored results and workbooks |
| `eval.external-bootstrap` | Bootstrap external-cohort predictions by patient |
| `eval.exam-ablation` | Score examination-input ablations |
| `eval.preterm-bootstrap` | Bootstrap preterm predictions by patient |
| `eval.preterm-auroc` | Export AUROC from existing continuous predictions |
| `analysis.preterm-curves` | Plot existing preterm prediction results |
| `eval.tasks` | Run and score task evaluation |

`eval.general-obstetrics` requires a prepared dataset `--root`, `--split val|test|hva100` and a new `--output` directory. Inference also requires `--endpoint` and `--model` for an OpenAI-compatible service. The [serving script](../../../scripts/serving/serve_general_obstetrics.sh) uses the [environment template](../../../cfg/serving/general_obstetrics.env.example) to select the base model, adapter, GPU and media root.

`--validate-only` checks input messages, identities, manifest counts and media, then writes `INPUT_AUDIT.json`. It does not read references or contact the service. Inference sends only system/user messages; protected labels are supplied separately to scoring. Input requirements are described in the [data guide](../data/README.md).

Three-task scoring takes `--config` and `--output-name`, checks actual predictions against references and frozen patient draws, and writes schema `three_task_results_v1`. Export takes the scored-source configuration and writes a new output directory. Historical `>1000 mL` and later `>=1000 mL` label definitions remain distinct.

General-obstetrics inference and scoring use `s3_general_obstetrics_protocol_en_v3`. Worker JSON configurations use the same `protocol_profile`; the worker checks each system prompt against it. Examination-ablation scoring also takes `--protocol` for its frozen protocol snapshot. References and predictions must use the target field declared in that snapshot.

Protocol scoring counts incomplete service responses as invalid, even if their partial text parses as JSON. Task inference uses the model's generation template and preserves image inputs; unsupported image requests fail explicitly.

`eval.tasks` uses the paper's task IDs in input records and results. For example, `--tasks M1-04 M3-02` selects blood-pressure and fetal-growth prediction; each record's `task_key` uses the same ID.
