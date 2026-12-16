# Input files for the clinician evaluation

## Reproduce a synthetic input set

The demo modes create four files in an R temporary directory and remove that directory on exit. To inspect the schema interactively, use a fresh temporary directory.

```r
source("scripts/generate_demo.R", encoding = "UTF-8")
folder <- tempfile("synthetic-")
generate_demo(folder)
x <- readRDS(file.path(folder, "prep_input.rds"))
str(x, max.level = 2)
```

The generator uses 168 fictitious readers rotating across seven tasks and 16 cases per task. It produces 14,976 item responses, 208 case–outcome records and 128 classification confidence records. The example seed fixes only the generated observations. The design and effect sizes in this example have no clinical meaning.

## Authorised inputs

| File | Contents | When required |
| --- | --- | --- |
| `prep_input.rds` | Named list containing `responses` and `ai_detail` in their original row order | All study modes |
| `prep_design_S3.csv` | One row per centre and specialty in the S3 allocation roster | All study modes |
| `confidence.csv` | AI answers, correctness reference and confidence for each classified case and outcome | Figure 5f, S12 and Figure S16 |
| `c_anon_order.rds` | Named list of masked grouping levels, `doctor` and `case`, in reference order | S15 |

Study modes expect the seven-task schema below. Keep the original row order. Encode CSV files as UTF-8 and leave missing confidence scores empty. Only load RDS files from a trusted source.

### Responses and case details

| Field in `responses` | Definition |
| --- | --- |
| `doctor_id`, `patient_id` | Stable masked reader and case labels. Reader keys include centre, and case keys include task. |
| `task_id`, `task_name`, `question_no` | Task code, descriptive name and 1-based item index |
| `unit_code` | ZJ, HRB, GD, HB, JN, GS, NX or NM |
| `rank_code`, `years_experience` | Assigned experience group J, M or H and a separate numeric duration in years |
| `sequence`, `AI_available` | S1–S4 crossover assignment and 0 for unaided or 1 for assisted |
| `human_answer`, `truth_answer` | Classification responses yes, no or unable, or numeric centiles. Missing references are recovered from `ai_detail`. A growth response of −1 means unable. |
| `human_confidence`, `time_consuming` | Clinician confidence from 0 to 100 and reading time in milliseconds |

The original case table uses seven fields. They are `AI_task_section` (first six characters give the task), `患者ID` (masked case), `题目/指标` (item), `数据库正确答案` (reference), `模型预测` (model response), `预测置信度原字段` and `意见置信度` (source confidence fields). Each task, case and outcome must resolve to exactly one reference. The UTF-8 item labels are mapped in `R/01_data.R`.

| Code | Items in question order |
| --- | --- |
| HVA-01 | Early-onset preeclampsia, gestational hypertension |
| HVA-02 | Spontaneous preterm birth before 37 weeks |
| HVA-03 | High-risk pregnancy associated with fetal structural anomalies |
| HVA-04 | BPD, HC, AC, FL and estimated fetal weight centiles |
| HVA-05 | Successful vaginal birth after caesarean |
| HVA-06 | Major intraoperative haemorrhage in placenta previa |
| HVA-07 | Neonatal asphyxia, positive-pressure ventilation |

### Allocation and confidence

The allocation CSV has three columns named `specialty`, `centre` and `clinicians`. Use one row per unique specialty and centre. A specialty may cover several tasks. The allocation table determines the study design count and the centre list displayed in S29.

The AI confidence CSV uses the unique key `task_id`, `patient_id`, `outcome`. It must contain `ai_answer`, `truth_answer`, `ai_confidence_percent`, `ai_confidence_original_category`, `high85_check`, `confidence_source`, and `case_set`. Numerical confidence spans 0–100. A missing score requires an original low, medium or high category. The high stratum means a score of at least 85 or, in the absence of a number, the high category. The derived stratum must match the supplied High or Lower check. Case sets A and B for uptake come from the confidence source. Cross-check model answers and ground truth before interpreting any results.

## Optional local import from the study workbooks

An authorised analyst can regenerate the four inputs from the original Excel workbooks and the S3 allocation CSV. Run from the module directory and choose a new private output folder under an existing parent. This step needs readxl. Extract the three S3 allocation columns once for each distinct specialty and centre.

```sh
Rscript scripts/import_workbooks.R "$HOME/clinmaia-private/analysis.xlsx" "$HOME/clinmaia-private/confidence.xlsx" "$HOME/clinmaia-private/roster.csv" "$HOME/clinmaia-private/prepared"
```

The importer reads the sheets `analysis_long_clean` and `AI_detail` from the analysis workbook and `分类结局明细` from the confidence workbook. It uses the original workbook's ID, site, rank, sequence and case-set conventions. It checks reference data and labels before writing files. Default pseudonyms use deterministic ordering. An optional final integer reproduces a privately managed permutation when the original assignment is known. No identifier crosswalk is exported. Keep any project-specific key private.

Reassigning masked labels can change factor ordering and numerical optimisation in some mixed models. Retain the original prepared files to compare existing runs. The four files are still sensitive after relabelling. Keep them, workbooks, session logs and outputs in an approved restricted environment.
