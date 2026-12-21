# ClinMAIA clinician crossover evaluation

The `clinician_evaluation/` module of [ClinMAIA](https://github.com/F1yingWhite/ClinMAIA) fits the statistical models and generates **Figure 5a–i**, **Supplementary Figures S15–S17** and **Supplementary Tables S4–S32**. It analyses recorded clinician and model responses across seven tasks, eight classification outcomes (including VBAC and major intraoperative haemorrhage) and five fetal growth measurements. The parent repository covers model training and inference.

Two workflows use the same analysis functions.

1. **Public demonstration** — Generate synthetic records locally and check the resulting figures and tables. Start with [environment setup](#1-software-environment-setup), then [run the short example](#2-run-the-public-demonstration).
2. **Study reproduction** — Recompute estimates with authorised access to the [four prepared input files](docs/input_schema.md#authorised-inputs). These contain pseudonymised responses and AI predictions, the study allocation, AI confidence and the ordering of grouping levels.

This module contains no study records, fitted models, study results or manuscript images.

## Directory structure

```text
clinician_evaluation/
├── run.R                         Main entry point
├── clinician_evaluation.Rproj     RStudio project
├── renv.lock                     R 4.4.1, 52 dependencies and renv
├── R/                            Data preparation, models and exports
├── graphics/draw_figure5.R       Composite figure and panels a–i
├── config/layout.tsv             Table titles and column headings
├── environment/                  Package list and platform notes
├── scripts/
│   ├── install.R                 Install or check dependencies
│   ├── generate_demo.R           Generate synthetic inputs
│   ├── import_workbooks.R        Prepare restricted study inputs locally
│   └── record_versions.R         Compare local and reference versions
├── tests/
│   ├── check_demo.R              Check synthetic outputs
│   └── expected/                 Synthetic S26 reference values
├── docs/
│   ├── input_schema.md           Four study input files
│   ├── analysis.md               Statistical methods and diagnostics
│   └── analysis_map.tsv          Script, dimensions and output per display
├── CITATION.bib                  Manuscript and software references
└── LICENSE                       CC BY-NC 4.0 (Non-Commercial)
```

## 1. Software environment setup

Install **R 4.4.1** and open a terminal in `clinician_evaluation/`. Check the active version with `Rscript --version`. Use a UTF-8 locale and a writable R library. This module runs on a CPU without Python, model weights, a GPU or spreadsheet software.

**Choose one installation method.** Installation requires network access if packages are missing. Once the environment is ready, all analyses run offline.

### Option A — Restore the locked environment (recommended)

Use a fresh project copy. The first command installs renv if needed, restores the 52 analysis and import packages to a local project library and activates it. The [lockfile](renv.lock) also records renv 1.1.2. The second command starts a new R process and checks R and all package versions. Install R separately before restoring packages.

```bash
Rscript scripts/install.R --locked
Rscript scripts/install.R --check
```

The expected check reports R 4.4.1 and 52 matching package versions. A mismatch returns a non-zero exit status.

### Option B — Install missing dependencies

For a quick trial, install missing direct dependencies into the active R library. This method keeps existing packages and reports differences from the reference versions.

```bash
Rscript scripts/install.R
```

Binary packages usually install in a few minutes. Source builds may take longer and require compilation tools. See the [environment notes](environment/README.md) for platform details, package versions and local checks.

## 2. Run the public demonstration

### Short example

```bash
Rscript run.R demo
Rscript tests/check_demo.R outputs/demo
```

Allow about 10–20 seconds after installation. In RStudio, open `clinician_evaluation.Rproj` and source `run.R` to generate the same example.

The expected output is ten CSV tables (S6–S9, S11, S13, S14, S19, S26 and S27), one Excel workbook, two PDFs (S15 and S17) and a session report. The test checks table dimensions, headers, response totals and selected estimates against [the synthetic reference](tests/expected/S26_synthetic.tsv). For example, the first simulated outcome has a standalone AI accuracy of 0.75. This is a software check only.

### Figure 5 or the full analysis

| Mode | Output directory on the first run | Contents |
| --- | --- | --- |
| `demo` | `outputs/demo/` | Short example |
| `demo-figure5` | `outputs/demo-figure5/Figure5/` | Composite PDF and PNG, nine panel PDFs, diagnostics and source tables |
| `demo-all` | `outputs/demo-all/` | Figure 5, 29 CSV tables, one Excel workbook, three supplementary PDFs and session reports |

To generate Figure 5 alone, run the following pair of commands.

```bash
Rscript run.R demo-figure5 --cores=4
Rscript tests/check_demo.R outputs/demo-figure5
```

To run the full demonstration, including Figure 5, use this pair instead.

```bash
Rscript run.R demo-all --cores=4
Rscript tests/check_demo.R outputs/demo-all
```

- **Repeated runs** preserve existing results. If the output directory is non-empty, the script prints a new path with a suffix. Pass that exact directory to `tests/check_demo.R`.
- **Runtime** depends on the machine. The full demonstration took about two minutes with six workers on the test system. Allow several minutes with four workers. The default is one worker. Non-interactive Unix terminals support `--cores=N`. Windows and RStudio use one worker. Additional workers increase memory use.
- **Diagnostics** may include singular fits in small simulated subgroups and a redundant sequence or case-set coefficient in the assisted-only uptake model. See the [analysis notes](docs/analysis.md).

## 3. Run with authorised study data

Keep restricted inputs and outputs outside Git working trees. Use the following positional arguments.

```text
Rscript run.R <mode> <input_dir> <output_dir> [--cores=N]
```

| Argument | Meaning |
| --- | --- |
| `<mode>` | `study` for all analyses, `figure5` for Figure 5, `supplement` for S4–S32 and Figures S15–S17, or `s21` for Table S21 alone |
| `<input_dir>` | Existing directory containing the required files below |
| `<output_dir>` | New or empty directory for this run, with an existing parent directory |
| `--cores=N` | Optional positive integer specifying the number of workers |

The full analysis uses four files. The [input guide](docs/input_schema.md) describes their fields, units and preparation from the source workbooks.

| File | Contents | Required by |
| --- | --- | --- |
| `prep_input.rds` | Item-level responses, reference outcomes and model predictions | All study modes |
| `prep_design_S3.csv` | Centre and specialty allocation | All study modes |
| `confidence.csv` | Case-level AI confidence by outcome | `figure5`, `supplement`, `study` |
| `c_anon_order.rds` | Pseudonymised grouping-level order for S15 | `supplement`, `study` |

Choose the command for the required scope. The examples use a private directory under the user's home folder on macOS or Linux.

```bash
Rscript run.R figure5 "$HOME/clinmaia-private/data" "$HOME/clinmaia-private/fig5" --cores=4
Rscript run.R s21 "$HOME/clinmaia-private/data" "$HOME/clinmaia-private/s21" --cores=4
Rscript run.R supplement "$HOME/clinmaia-private/data" "$HOME/clinmaia-private/supp" --cores=4
Rscript run.R study "$HOME/clinmaia-private/data" "$HOME/clinmaia-private/all" --cores=4
```

Public modes generate their own inputs. Study modes require explicit paths and reject directories marked as synthetic. The [analysis map](docs/analysis_map.tsv) lists the entry points, dimensions and output paths for each display.

Inspect `Figure5/tables/model_diagnostics.csv` alongside `Figure5/Figure5_complete.pdf`. Table S21 reports one set of interaction statistics in 56 rows and nine columns. Table S28 retains both centre specifications for sensitivity analysis.

## 4. Data availability, licence and citation

### Data availability

The [generator](scripts/generate_demo.R) creates fictitious observations. The estimates from these examples have no clinical interpretation. Access to study records is governed by the manuscript's Data availability statement and requires institutional review.

### Licence

The code in this module follows the [CC BY-NC 4.0](LICENSE) non-commercial license of the [parent repository](https://github.com/F1yingWhite/ClinMAIA/blob/main/LICENSE). Commercial use is prohibited without prior written permission, and the software licence grants no access to clinical records or permission to redistribute them.

### Citation

Cite the manuscript and identify the exact software release or commit used. [CITATION.bib](CITATION.bib) contains both entries, including the full manuscript author list. Replace `RELEASE_OR_COMMIT` with the tag or commit hash of the version analysed. Update both entries when the article and archived software release are available.

```bibtex
@unpublished{WangClinMAIA,
  author = {Wang, Haishuai and others},
  title  = {{ClinMAIA}: a generalist multimodal agent for longitudinal maternal-fetal decision support},
  note   = {Manuscript. To be updated upon publication}
}

@misc{ClinMAIACrossover,
  title        = {{ClinMAIA} clinician crossover evaluation},
  howpublished = {R analysis module in the ClinMAIA repository},
  url          = {https://github.com/F1yingWhite/ClinMAIA/tree/RELEASE_OR_COMMIT/clinician_evaluation},
  note         = {Software version RELEASE_OR_COMMIT}
}
```
