# ClinMAIA

**A generalist multimodal agent for longitudinal maternal-fetal decision support.**

Code accompanying the ClinMAIA manuscript, covering the multi-agent MDT runtime, graph-enhanced knowledge retrieval, unified multimodal inference routing, model training and evaluation.

[中文说明](readmecn.md) · [Clinician crossover evaluation in R](clinician_evaluation/README.md)

## Study overview

ClinMAIA integrates clinical text, imaging, physiological time series and genetic evidence across pregnancy, delivery and early neonatal care. The manuscript describes an Evidence Processor, a Clinical Planner with deterministic guardrails, four Specialty Agents (Maternal Medicine, Fetal Medicine, General Obstetrics and Neonatology), four shared Modality Agents (Text, Imaging, Time-series and Genetics), a graph-enhanced knowledge retrieval module (HippoRAG Personalized PageRank), and a multidisciplinary team (MDT) Agent with claim alignment, one-round constrained reflection, deterministic conflict resolution, a Consensus Matrix and a Human Review Gate. A persistent case state preserves evidence and decisions at successive clinical time points. Task models primarily use Qwen3.5-9B with LoRA adaptation.

The study reports:

- **2,550,352 source participants** across ten development centres (**1,934,338** pregnant women and **616,014** fetuses or neonates), yielding a filtered **Internal Development Dataset** of **16,324,946 records (16.3 million)** covering **722,102** pregnant women and **209,390** neonates.
- **34 clinical tasks** across five domains, with independent external validation at **five additional centres** (**95,283** pregnant women, **12,050** fetuses or neonates and **7.6 million** records).
- **240 clinicians at eight centres** in a crossover study of assisted and unaided decisions.
- Internal gestational-diabetes identification AUROC of **0.945**. Clinician assistance improved six of eight primary binary outcomes by **3.1–23.2 percentage points** and reduced interpretation time in six tasks by **3.4–41.9%**.

The clinician-study primary metrics were sensitivity for seven adverse outcomes and accuracy for VBAC. Task-specific cohort sizes and estimates are reported in the supplementary material.

| Clinical domain | Paper task IDs | Number of tasks | Examples |
| --- | --- | ---: | --- |
| Maternal health and pregnancy risk | M1-01–M1-07 | 7 | Gestational diabetes, hypertensive disorders, spontaneous preterm birth |
| Fetal imaging and prenatal genetics | M2-01–M2-09 | 9 | Ultrasound, MRI reporting, NIPT, CMA/CNV-seq, WES |
| Fetal growth and surveillance | M3-01–M3-04 | 4 | Amniotic fluid, fetal growth, umbilical artery Doppler |
| Intrapartum and postpartum care | M4-01–M4-07 | 7 | Delivery mode, VBAC, CTG, acidemia, haemorrhage |
| Neonatal assessment and outcomes | M5-01–M5-07 | 7 | Apgar, asphyxia, ventilation, bilirubin, neonatal complications |

See Supplementary Table S2 for all task definitions, Tables S33–S37 for input boundaries and model configurations, and Supplementary Methods 7–11 for training and evaluation.

## Code layout

```text
src/clinmaia/
  agent/             Evidence Processor, Clinical Planner + guardrails, 4 Specialty Agents,
                     MDT claim alignment, 1-round reflection, conflict resolution,
                     Consensus Matrix, longitudinal state update and Human Review Gate
  rag/               HippoRAG Personalized PageRank retrieval (3,000-char chunks with
                     1-sentence overlap, cosine 0.8 synonymy edges, linking top-5,
                     beta=0.05, alpha=0.5, top-3 passages)
  inference/         Unified Modality Service (Text, Imaging/CV 13 tasks incl. ultrasound,
                     MRI and CXR, Time-series and Genetics dispatcher)
  clinical/          Clinical protocols, prompts, vocabularies and output formats
  data/              Reviewed-data readers, validation, manifests and archive inventory
    builders/        Reviewed JSONL conversion, media copying and WebDataset export
  models/            Model loading, tokenizers, vision adaptation and asphyxia rules
  training/          LoRA, adaptive batching, pH and time-series training
  ctg/               CTG, multiple-instance learning and Apgar models
  text/              Text training, generation, scoring and longitudinal evaluation
  evaluation/        Inference, metrics, bootstrap and result export
  analysis/          Result readers and figures
clinician_evaluation/ R 4.4.1 analyses for Figure 5 and Supplementary Tables S4–S32 and Figures S15–S17
scripts/             Evaluation, training and serving entrypoints
cfg/                 Data, training, serving and example configuration templates
examples/            Synthetic MDT, inference, text prediction and score examples
third_party/         Trimmed uni2ts core and attribution
```

### Repository scope

- **Included in this repository:** The full multi-agent MDT runtime (`agent/`), HippoRAG PPR knowledge retrieval (`rag/`), unified four-modality inference routing (`inference/`), seven specialty prediction tools, clinical protocols and prompts (`clinical/`), plus training and evaluation pipelines for shared time-series LoRA, text tasks, general obstetrics, neonatal specialty task M5-03, and supplementary CTG, pH and Moirai development baselines.
- **Outside this repository:** Standalone LoRA training scripts for the Imaging, Genetics, Maternal and Fetal agents, and the external `genediag` genetics runtime and SQLite knowledge base (invoked via `CLINMAIA_GENEDIAG_RUNTIME_ROOT` when present).

## Clinician crossover evaluation

The [R module](clinician_evaluation/README.md) generates Figure 5a–i, Supplementary Figures S15–S17 and Supplementary Tables S4–S32. It uses **R 4.4.1** and runs independently of the Python environment. The public example generates synthetic records locally. Reproducing the study estimates requires authorised access to the [four study inputs](clinician_evaluation/docs/input_schema.md).

For a short demonstration with the locked package versions, start in the repository root.

```bash
(
  cd clinician_evaluation || exit 1
  Rscript scripts/install.R --locked &&
  Rscript scripts/install.R --check &&
  Rscript run.R demo &&
  Rscript tests/check_demo.R outputs/demo
)
```

The [module guide](clinician_evaluation/README.md) also covers standard installation, the full demonstration, model diagnostics and citation.

## System requirements and installation

### System requirements

- **Operating systems:** Linux (x86_64, primary; required for `vllm` and CUDA training extensions). Core Python offline evaluation/agent tools and `clinician_evaluation/` (R) also run on macOS and Windows.
- **Software dependencies:** Python **3.13** with [uv](https://docs.astral.sh/uv/) (exact pinned versions in [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock), including `torch==2.11.0`, `transformers==5.12.1`, `accelerate==1.13.0`, `peft==0.19.1`, `vllm==0.20.0`); **R 4.4.1** with 52 pinned packages in [clinician_evaluation/renv.lock](clinician_evaluation/renv.lock) for the clinician crossover study.
- **Tested environment:** Ubuntu 22.04.5 LTS (Linux x86_64), Python 3.13.13, CUDA 13.0, PyTorch 2.11.0+cu130, Transformers 5.12.1, PEFT 0.19.1, and R 4.4.1.
- **Hardware requirements:**
  - *Standard desktop computer (CPU only, no GPU required):* Offline synthetic demos (`agent.run --dry-run`, `text demo`), evaluation/scoring, RAG chunking, and the full `clinician_evaluation/` R analysis module.
  - *Non-standard hardware (NVIDIA CUDA GPU):* Required only for full Qwen3.5-9B vLLM serving (`--extra eval`), multimodal LoRA inference, and LoRA/deep-learning training (`--group training`; multi-GPU configurations are documented in [cfg/training/README.md](cfg/training/README.md)).

### Installation

Official PyPI is the default package index recorded in `uv.lock`; if you override it with a custom PyPI mirror via `UV_DEFAULT_INDEX`, replace `--locked` with `--frozen` (or omit `--locked`). Typical installation time on a normal desktop computer with broadband internet is **2–5 minutes** for `uv sync --locked` (longer if compiling optional CUDA extensions in `--group training` from source). Run commands from the repository root:

```bash
uv sync --locked
uv run --no-sync clinmaia --version
uv run --no-sync clinmaia --list-commands
```

When updating an existing checkout, run `uv sync --locked` once to refresh the installed `clinmaia` command before using `--no-sync`.

Install optional components as needed:

```bash
uv sync --locked --extra agent       # MDT orchestrator, planner, runner and FastAPI service
uv sync --locked --extra rag         # HippoRAG PPR graph retrieval and service
uv sync --locked --extra imaging     # DICOM, OpenCV and PDF helpers for CV/imaging inference
uv sync --locked --extra eval        # vLLM inference and serving (vLLM: Linux)
uv sync --locked --extra timeseries  # Moirai dependencies
uv sync --locked --extra server      # Text MCP services
uv sync --locked --extra all         # All runtime extras above (eval, timeseries, server, agent, rag, imaging)
uv sync --locked --group training    # Linux CUDA training extensions
```

Combine flags when several components are needed, for example `uv sync --locked --extra eval --group training`. The `all` extra does not include the `training` dependency group. Development linters and type checkers are installed by default.

All components share the root `pyproject.toml` and `uv.lock`. The environment pins PyTorch 2.11.0 and Transformers 5.12.1; Linux and Windows PyTorch wheels use the CUDA 13.0 index. GPU workflows require compatible hardware and drivers, and CUDA extensions additionally require a compatible toolkit and compiler. Resource requirements depend on the model, context length, media and batch configuration. Moirai uses the bundled [uni2ts core](third_party/README.md) and an explicitly supplied local foundation checkpoint.

## Getting started

View available commands and options:

```bash
uv run --no-sync clinmaia --help
uv run --no-sync clinmaia agent.run --help
uv run --no-sync clinmaia agent.serve --help
uv run --no-sync clinmaia rag.serve --help
uv run --no-sync clinmaia rag.chunk --help
uv run --no-sync clinmaia rag.index --help
uv run --no-sync clinmaia rag.retrieve --help
uv run --no-sync clinmaia inference.serve --help
uv run --no-sync clinmaia train.lora --help
uv run --no-sync clinmaia train.adaptive-lora --help
uv run --no-sync clinmaia text --help
uv run --no-sync clinmaia eval.general-obstetrics --help
```

### Offline synthetic quickstarts (Demo)

Both offline demos run on a normal CPU desktop computer without GPU hardware or model weights:

1. Install the `agent` extra, then run the MDT Evidence Processor and deterministic Clinical Planner guardrails locally on the synthetic maternal-fetal case without calling an LLM server:

```bash
uv sync --locked --extra agent
uv run --no-sync clinmaia agent.run --input examples/mdt/demo_case.synthetic.json --dry-run
```

- **Expected run time:** `< 2 seconds` on a normal desktop computer (~0.4 s measured on Linux CPU).
- **Expected output:** JSON printed to stdout with `"mode": "dry_run"`, `"case_id": "demo_mfm_001"`, `"case_phase": "mixed"`, `"evidence_count": 14`, 8 `available_evidence_types`, and deterministic `guardrail_selected_agents` covering all four clinical specialties (`maternal_medicine`, `fetal_medicine`, `general_obstetrics`, `neonatology`).

2. Calculate binary, multilabel and longitudinal text metrics from synthetic predictions without loading model weights:

```bash
uv run --no-sync clinmaia text demo --out outputs/examples/demo_metrics.json
```

- **Expected run time:** `< 5 seconds` on a normal desktop computer (~1.5 s measured on Linux CPU).
- **Expected output:** JSON printed to stdout and written to `outputs/examples/demo_metrics.json` containing `"data_type": "synthetic_examples"`, binary metrics (`n=8`, `auroc=0.8125`, `auprc=0.8542`), multilabel `M5-05` (`macro_f1=0.8730`) and `M5-06` (`macro_f1=0.9167`) metrics, and longitudinal `continuous` timepoint summaries (`early` AUROC `0.8125` → `late` AUROC `1.0`).

For the R clinician crossover study demo (`10–20 seconds` expected run time, generating 10 CSV tables, 1 Excel workbook, and 2 PDF figures verified by `check_demo.R`), see [Clinician crossover evaluation](#clinician-crossover-evaluation).

All files under [examples/](examples/README.md) are synthetic, including [examples/mdt/demo_case.synthetic.json](examples/mdt/demo_case.synthetic.json), [examples/text/](examples/text/), [examples/inference_input.synthetic.json](examples/inference_input.synthetic.json) and [examples/output.synthetic.json](examples/output.synthetic.json).

### Multi-agent MDT, RAG and modality serving

Configure local model, LoRA adapter, corpus (`CLINMAIA_RAG_CORPUS_DIR`) and endpoint paths using [cfg/serving/mdt_system.env.example](cfg/serving/mdt_system.env.example), then start the services as needed:

- Four-specialty vLLM server: `scripts/serving/serve_four_specialties.sh` serves the four specialty LoRAs (`maternal-medicine-specialist`, `fetal-medicine-specialist`, `general-obstetrics-specialist`, `neonatology-specialist`) on `:28086` (`MDT_PREDICTION_VLLM_BASE_URL`), separate from the base LLM on `:28082` (see [cfg/README.md](cfg/README.md)).
- Unified modality inference service: `uv run --no-sync clinmaia inference.serve` (Text, Imaging/CV 13 tasks, Time-series and Genetics dispatcher; set `CLINMAIA_ALLOWED_MEDIA_ROOT` for local CV media files).
- HippoRAG corpus chunking, offline graph indexing, CLI retrieval and service: `clinmaia rag.chunk`, `clinmaia rag.index`, `clinmaia rag.retrieve` and `clinmaia rag.serve` (using `CLINMAIA_RAG_CORPUS_DIR`).
- MDT orchestrator service and CLI runner (including longitudinal updates via `--prior-state` or `POST /mdt/update`): `clinmaia agent.serve` and `clinmaia agent.run`.

All FastAPI services default to `127.0.0.1` and require `CLINMAIA_AGENT_API_KEY` or `CLINMAIA_INFERENCE_API_KEY` when binding to non-loopback addresses.

### Training

The [training recipes](cfg/training/README.md) document the launchers and required paths:

| Configuration | Command | Purpose |
| --- | --- | --- |
| `cfg/training/general_obstetrics_lora.yaml` | `train.lora` | General-obstetrics supervised fine-tuning |
| `cfg/training/joint_lora_initial.yaml` | `train.adaptive-lora` | Initial shared-task LoRA training |
| `cfg/training/joint_lora_resume.yaml` | `train.adaptive-lora` | Resume shared-task training with complete checkpoint state |
| `cfg/training/m503_lora.yaml` | `train.adaptive-lora` | Neonatal specialty task M5-03 |

Replace model, dataset, manifest, sampling-plan and cache placeholders before launching a run. The adaptive recipes use `CLINMAIA_MODEL_PATH` and `CLINMAIA_STAGE_DATA_ROOT` or `CLINMAIA_M503_DATA_ROOT`. Configure visible GPUs and process counts explicitly in the launchers. Supplementary Table S36 records the manuscript's agent-specific training settings; repository templates and supplementary CTG, pH and Moirai development commands require their own configuration and provenance.

Set dataset paths in the training configuration. For `train.check-data`, supply `--training-root` or set `CLINMAIA_TRAINING_ROOT`.

### Inference and evaluation

The [evaluation guide](src/clinmaia/evaluation/README.md) describes input validation, inference, protected-reference scoring and result export. General-obstetrics inference uses an OpenAI-compatible model service; the [serving environment template](cfg/serving/general_obstetrics.env.example) configures its model, adapter, GPU and media root.

To inspect a prepared dataset without contacting a model service, replace `/path/to/reviewed_dataset` with its local path and choose a new output directory:

```bash
uv run --no-sync clinmaia eval.general-obstetrics \
  --root /path/to/reviewed_dataset --split val \
  --output outputs/input_audit --validate-only
```

This writes `INPUT_AUDIT.json` after checking input messages, identities, manifest counts and media. Inference sends only system/user messages. Protected labels are supplied separately to scoring. Result audits check prediction identity, cohort membership, source rows, units, prediction time, labels and information leakage.

## Data preparation

Prepare the data and model weights for your task, then set their paths in the configuration. See the [data guide](src/clinmaia/data/README.md) for file formats and conversion commands, and [examples/](examples/README.md) for synthetic inputs and outputs.

## Data and model availability

Individual-level clinical data used in the study are not publicly available owing to patient confidentiality, institutional data-governance and ethical restrictions. De-identified data supporting the findings may be requested from the corresponding author (`luoq@zju.edu.cn`) with a brief research proposal, subject to institutional data-access committee review at the participating hospitals as described in the manuscript Data Availability statement. Model weights trained on restricted clinical records are not distributed in this repository.

### Public datasets

Representative public datasets corresponding to fetal ultrasound tasks in this study are openly accessible at their original repositories:

| Paper task ID | Abbreviation | Task | Public dataset | Link |
| --- | --- | --- | --- | --- |
| M2-01 | FUS-L | Fetal ultrasound localisation and segmentation | Ultrasound Fetus Dataset | https://data.mendeley.com/datasets/yrzzw9m6kk/1 |
| M2-02 | FUSP-C | Classification of fetal ultrasound planes | FETAL_PLANES_DB: Common maternal-fetal ultrasound images | https://zenodo.org/records/3904280 |

## Clinical disclaimer

This repository is provided for academic research and reproducibility purposes only. ClinMAIA is not a cleared or approved medical device and must not be used directly for clinical diagnosis, prognosis or patient management without qualified clinical oversight and appropriate regulatory approval.

## License

This project is released under the **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** license for non-commercial academic and research use; see [LICENSE](LICENSE). Commercial use is not permitted without prior written permission from the corresponding author. Bundled third-party `uni2ts` components retain their original Apache License 2.0 notices in [third_party/uni2ts/LICENSE.txt](third_party/uni2ts/LICENSE.txt).
