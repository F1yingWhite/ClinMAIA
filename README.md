# ClinMAIA

**A generalist multimodal agent for longitudinal maternal-fetal decision support.**

This repository contains model training, inference and evaluation code accompanying the ClinMAIA manuscript. The Python distribution is named `ClinMAIA`, with the `clinmaia` implementation package and command-line entrypoint and the `CLINMAIA_*` environment-variable prefix.

[中文说明](readmecn.md)

## Study overview

ClinMAIA integrates clinical text, imaging, physiological time series and genetic evidence across pregnancy, delivery and early neonatal care. The manuscript describes a Clinical Planner, four Specialty Agents (Maternal Medicine, Fetal Medicine, General Obstetrics and Neonatology), four shared Modality Agents (Text, Imaging, Time-series and Genetics), and a multidisciplinary team (MDT) Agent. Specialty assessments and retrieved knowledge inform MDT review; a persistent case state preserves the evidence and decisions at successive clinical time points. Task models primarily use Qwen3.5-9B with LoRA adaptation.

The study reports:

- **16.3 million records** from ten development centres, covering 1,934,338 pregnant women and 616,014 fetuses or neonates.
- **34 clinical tasks** across five domains, with independent external validation at five additional centres.
- **240 clinicians at eight centres** in a crossover study of assisted and unaided decisions.
- Internal gestational-diabetes identification AUROC of **0.945**. Clinician assistance improved six of eight primary binary outcomes by **3.1–23.2 percentage points** and reduced interpretation time in six tasks by **3.4–41.9%**.

The figures above summarize the manuscript. The clinician-study primary metrics were sensitivity for seven adverse outcomes and accuracy for VBAC. Task-specific cohort sizes and estimates are reported in the supplementary material.

| Clinical domain | Paper task IDs | Number of tasks | Examples |
| --- | --- | ---: | --- |
| Maternal health and pregnancy risk | M1-01–M1-07 | 7 | Gestational diabetes, hypertensive disorders, spontaneous preterm birth |
| Fetal imaging and prenatal genetics | M2-01–M2-09 | 9 | Ultrasound, MRI reporting, NIPT, CMA/CNV-seq, WES |
| Fetal growth and surveillance | M3-01–M3-04 | 4 | Amniotic fluid, fetal growth, umbilical artery Doppler |
| Intrapartum and postpartum care | M4-01–M4-07 | 7 | Delivery mode, VBAC, CTG, acidemia, haemorrhage |
| Neonatal assessment and outcomes | M5-01–M5-07 | 7 | Apgar, asphyxia, ventilation, bilirubin, neonatal complications |

See Supplementary Table S2 for all task definitions, Tables S33–S37 for input boundaries and model configurations, and Methods 7–11 for training and evaluation.

## Repository scope

The current tree provides reusable model and data components, LoRA training, CTG and Apgar models, pH and time-series models, text generation and scoring, protocol evaluation, bootstrap summaries and figures. Clinical prompts, vocabularies and output contracts live alongside these implementations.

The manuscript describes the complete clinical agent system. This code release covers its model training and evaluation components. The shared-task LoRA recipes implement structured generation with Qwen3.5-9B; the CTG, pH and Moirai modules provide specialized development models and numerical analyses.

```text
src/clinmaia/
  clinical/          Clinical protocols, prompts, vocabularies and output formats
  data/              Reviewed-data readers, validation, manifests and archive inventory
    builders/        Reviewed JSONL conversion, media copying and WebDataset export
  models/            Model loading, tokenizers, vision adaptation and asphyxia rules
  training/          LoRA, adaptive batching, pH and time-series training
  ctg/               CTG, multiple-instance learning and Apgar models
  text/              Text training, generation, scoring and longitudinal evaluation
  evaluation/        Inference, metrics, bootstrap and result export
  analysis/          Result readers and figures
scripts/             Evaluation, training, serving and release entrypoints
cfg/                 Data, training, serving and release configuration templates
examples/            Synthetic inputs, predictions and scores
third_party/         Trimmed uni2ts core and attribution
```

## Installation

Use Python **3.13** and [uv](https://docs.astral.sh/uv/). Run commands from the repository root:

```bash
uv sync --locked
uv run --no-sync clinmaia --version
uv run --no-sync clinmaia --list-commands
```

When updating an existing checkout, run `uv sync --locked` once to refresh the installed `clinmaia` command before using `--no-sync`.

Install optional components as needed:

```bash
uv sync --locked --extra eval        # vLLM inference and serving (vLLM: Linux)
uv sync --locked --extra timeseries  # Moirai dependencies
uv sync --locked --extra server      # Text MCP services
uv sync --locked --extra all         # All runtime extras above
uv sync --locked --group training    # Linux CUDA training extensions
```

Combine flags when several components are needed, for example `uv sync --locked --extra eval --group training`. The `all` extra does not include the `training` dependency group. Development tools, including Ruff, are installed by default.

All components share the root `pyproject.toml` and `uv.lock`. The environment pins PyTorch 2.11.0 and Transformers 5.12.1; Linux and Windows PyTorch wheels use the CUDA 13.0 index. GPU workflows require compatible hardware and drivers, and CUDA extensions additionally require a compatible toolkit and compiler. Resource requirements depend on the model, context length, media and batch configuration. Moirai uses the bundled [uni2ts core](third_party/README.md) and an explicitly supplied local foundation checkpoint.

If `UV_DEFAULT_INDEX` overrides the project's HTTPS index, use `env -u UV_DEFAULT_INDEX uv sync --locked`.

## Getting started

Inspect the available interfaces before supplying local models and reviewed datasets:

```bash
uv run --no-sync clinmaia --help
uv run --no-sync clinmaia train.lora --help
uv run --no-sync clinmaia train.adaptive-lora --help
uv run --no-sync clinmaia text --help
uv run --no-sync clinmaia eval.general-obstetrics --help
```

For an example of metric calculation using only synthetic scores and predictions:

```bash
uv run --no-sync clinmaia text demo --out outputs/examples/demo_metrics.json
```

This example reads [examples/text/](examples/text/) and writes binary, multilabel and longitudinal metric summaries without loading model weights. The separate [VBAC request](examples/inference_input.synthetic.json) and [manually written response](examples/output.synthetic.json) illustrate the inference interface. All files under `examples/` are synthetic.

### Training

The [training recipes](cfg/training/README.md) document the launchers and required paths:

| Configuration | Command | Purpose |
| --- | --- | --- |
| `cfg/training/general_obstetrics_lora.yaml` | `train.lora` | General-obstetrics supervised fine-tuning |
| `cfg/training/joint_lora_initial.yaml` | `train.adaptive-lora` | Initial shared-task LoRA training |
| `cfg/training/joint_lora_resume.yaml` | `train.adaptive-lora` | Resume shared-task training with complete checkpoint state |
| `cfg/training/m503_lora.yaml` | `train.adaptive-lora` | Neonatal specialty task M5-03 |

Replace model, dataset, manifest, sampling-plan and cache placeholders before launching a run. The adaptive recipes use `CLINMAIA_MODEL_PATH` and `CLINMAIA_STAGE_DATA_ROOT` or `CLINMAIA_M503_DATA_ROOT`. Configure visible GPUs and process counts explicitly in the launchers. Supplementary Table S36 records the manuscript's agent-specific training settings; repository templates and alternative model commands require their own configuration and provenance.

For external reviewed training authorities, set `CLINMAIA_TRAINING_ROOT` to the existing storage root; Agent SFT also accepts `CLINMAIA_READONLY_TRAINING_ROOT` for a read-only mount. `train.check-data --training-root` can supply the root explicitly. Repository-local authorities retain their documented dataset locations.

### Inference and evaluation

The [evaluation guide](src/clinmaia/evaluation/README.md) describes input validation, inference, protected-reference scoring and result export. General-obstetrics inference uses an OpenAI-compatible model service; the [serving environment template](cfg/serving/general_obstetrics.env.example) configures its model, adapter, GPU and media root.

To inspect a prepared dataset without contacting a model service, replace `/path/to/reviewed_dataset` with its local path and choose a new output directory:

```bash
uv run --no-sync clinmaia eval.general-obstetrics \
  --root /path/to/reviewed_dataset --split val \
  --output outputs/input_audit --validate-only
```

This writes `INPUT_AUDIT.json` after checking input messages, identities, manifest counts and media. Inference sends only system/user messages. Protected labels are supplied separately to scoring. Result audits check prediction identity, cohort membership, source rows, units, prediction time, labels and information leakage.

## Data and reproducibility

Hospital database access, centre imports and source extraction are outside this package. Training and evaluation consume prepared, reviewed datasets under the [data contract](src/clinmaia/data/README.md). Patient records, media, model weights, credentials and internal run results are not included. The manuscript describes access to de-identified clinical data through requests to the corresponding authors and review by the participating institutions.

- Preserve patient, pregnancy, admission, examination and maternal–infant linkage. Provenance must identify source rows, fields, units and timestamps.
- Restrict predictive inputs to evidence available at the task's index time. Keep future outcomes and reference labels out of inference inputs, and retain missingness explicitly.
- Freeze evaluation cohorts. Fixed test, human-validation and external-validation cohorts must not determine prompts, thresholds, checkpoints, parameters or cohort membership.
- CTG workflows require prepared records and feature arrays; signal models additionally require signal arrays. External pH expert/model requirements are listed in [assets.py](src/clinmaia/training/ph/assets.py).
- Time-series workflows require source-row sidecars, fitting manifests and matching cache/label manifests.
- Text training records contain `instruction`, `input` and `output`. Text inference accepts input-only records with a unique integer or nonempty string `idx` or `original_idx`; `frozen_idx` is optional. Evaluation reads labels through `--references` and checks task, identity and order.

The default general-obstetrics protocol, `s3_general_obstetrics_protocol_en_v3`, defines major intraoperative haemorrhage in placenta praevia as **>=1000 mL**, following Supplementary Table S2 and Method 9.3. Reviewed references bind the target, population and preoperative input boundary. The explicitly selected historical `en_v2` protocol retains **strictly >1000 mL**. Each dataset carries its own protocol ID, target field and reference provenance.

Metric denominators and parsing policies are task-specific. Text Task-8 generation metrics use valid parses and report failures separately; three-task scoring includes failures in the full-cohort denominator. Candidate-label scores are not calibrated probabilities. The manuscript reports 1,000 nonparametric bootstrap resamples for model-evaluation confidence intervals, with resampling at the appropriate independent evaluation unit.

For a manuscript-result reproduction, use the corresponding approved datasets, selected checkpoints, recorded prompts, decoding settings and frozen evaluation configurations. Supplementary Table S37 lists the run-provenance fields.

New prompt, catalog and output identifiers use the `clinmaia` namespace. Twelve-task readers preserve declared schema identifiers and recognize the supported `v1` and `en-v2` layouts by revision. Existing dataset manifests and checkpoints retain their recorded provenance.

## Code delivery

Create a new delivery bundle with the maintained release entrypoint:

```bash
uv run --no-sync python -m scripts.release.package_paper_code --output outputs/release/new_bundle
```

The [release allowlist](cfg/release/paper_code_bundle.json) controls bundle contents. It includes code, configuration and synthetic examples. Third-party attribution and license information are in [third_party/](third_party/README.md).
