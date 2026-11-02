# Repository conventions

This repository contains the ClinMAIA paper code. All first-party implementations belong in `src/clinmaia` and use the root `pyproject.toml`, `uv.lock` and `clinmaia` command. The original research repository provides source references and frozen evidence, rather than current runtime entrypoints.

## Code organization

```text
src/clinmaia/
  clinical/          Clinical protocols, prompts, vocabularies and output formats
  data/              Dataset readers, record validation, training manifests and archive inventory
    builders/        Reviewed JSONL conversion, media copying and WebDataset export
  models/            Base models, tokenizers, vision adaptation and asphyxia rules
  training/          LoRA, adaptive batching, pH and time-series training
  ctg/               CTG, multiple-instance learning and Apgar models
  text/              Text training, generation, scoring and longitudinal evaluation
  evaluation/        Inference, metrics, bootstrap and result export
  analysis/          Result readers and figures
scripts/             Evaluation, training, serving and release entrypoints
cfg/                 Data, training, serving, example and release configuration
```

Use direct domain names and ordinary functions. Each module must have clear inputs, outputs, failure conditions and callers. Do not add unused registries, base classes, managers or forwarding layers. Production modules must not obtain business implementations by loading batch scripts by path or invoking them in subprocesses. Model definitions must not depend on training commands; inference must not read reference answers.

Hospital database connections, center imports, source extraction and local dataset-building workflows are outside the public codebase. Training and evaluation consume prepared, reviewed datasets.

## Data and evaluation

- Preserve patient, pregnancy, admission and maternal–infant linkage rules. Provenance must identify the source file or table, row, field, unit and time.
- Inputs must precede the prediction time. Labels and future information remain protected; inference sends only system and user messages.
- Construct and audit the historical hemorrhage target, strictly `>1000 mL`, separately from the later `>=1000 mL` target.
- Fixed test, HVA and external-validation cohorts must not determine parameters, checkpoints, thresholds, prompts or cohort membership.
- Preserve the actual semantics of missingness, unit conversion, truncation, sampling, supervision, parsing, metric denominators and failure handling. Record necessary corrections, their versions and their effects separately.
- Audit actual results for case and admission identity, source rows, fields and units, prediction time, labels, row counts, deduplication, partition overlap, and answer or future-information leakage. Source inspection cannot replace an audit of actual results.

## Execution and delivery

- Use uv for Python and retain the Ruff configuration. Do not add, maintain or run a code test suite. Maintain one root `pyproject.toml`/`uv.lock`; Moirai uses the trimmed core in `third_party/uni2ts`, without a separate upstream dependency environment.
- Repository cleanup must not start training, inference or database rebuilding, or rewrite frozen artifacts. Actual runs require task authorization and resource checks.
- Patient records, weights, credentials, internal results and caches must not enter the repository or delivery bundle.
- Use `scripts/release/package_paper_code.py` and `cfg/release/paper_code_bundle.json` for delivery.
- Do not compute file or content digests. Workflows that bind provenance through existing digests must retain those fields and their historical meanings.
