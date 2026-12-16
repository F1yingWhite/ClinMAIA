# Analysis and output notes

[analysis_map.tsv](analysis_map.tsv) lists the 29 tables, three supplementary figures and nine main figure panels. The modules in `R/` implement the transformations. The graphics file consumes in-memory results. The example reference under `tests/` is used only for testing.

## Observation units

- The main analysis first identifies a reader within centre, case within task, assistance condition and question. It keeps the first occurrence in source order. Only crossover sequences S1–S4 contribute. Period and case set follow the assigned sequence.
- The classification analyses count invalid and indeterminate responses as errors in overall accuracy. Sensitivity and specificity use reference-positive and reference-negative subsets. Determinate-response analyses restrict answers to yes or no. The assigned primary metric is overall accuracy for VBAC and overall sensitivity for the other seven outcomes.
- Growth analyses use valid 0–100 centiles for both estimate and reference. Absolute error is measured in percentile points. A reading with several questions contributes one interpretation time. The time model uses log seconds on the 0.001–600 second interval.
- AI uptake follows the independent uptake analysis. It retains the assisted classification records before the second deduplication step, links AI confidence at the case–outcome level, counts an unable response as non-adoption and excludes missing or invalid answers. Clinician confidence is a separate variable.

## Figure 5

The pipeline in `R/10_figure5.R` calls `R/01_data.R` and `R/09_figure5_models.R`, then renders through `graphics/draw_figure5.R`. The full figure has two formats and each panel has a vector PDF. All plotting data are exported under `Figure5/tables/`.

| Panel | Computation | Output stem |
| --- | --- | --- |
| a | S3 centre and specialty allocations with observed crossover sequences and case counts. The example uses distinct simulated readers. The design icons are vector drawings. | A_design, A_cases, A_sequences |
| b | Adjusted classification probabilities and growth errors. Bars show assisted means and open circles mark unassisted means. The joint growth model adds measure and a reader-by-case intercept. | B_binary, B_growth |
| c | Adjusted contrasts for one minus unable rate and for accuracy in determinate responses | C_heatmap |
| d | Time saved equals 100 × (1 − exp(log-time contrast)). Interval endpoints are reversed after transformation. | D_time |
| e | Joint correctness of assisted clinicians and AI, pooled over assisted responses and by outcome | E_joint, E_counts |
| f | High and lower AI confidence by AI correctness. Empty strata retain missing estimates. | F_uptake, F_counts, F_changes, F_match |
| g | Clinician confidence and observed correctness in ten equally spaced bins. At least 30 readings are required to plot a bin. All valid bins enter the ten-bin calibration error. | G_calibration, G_ten_bins, G_ECE10 |
| h | Assigned experience groups, primary-metric gains, time, advice retention and correction, and high-confidence errors | HI_radar, HI_time, HI_process, HI_counts |
| i | Geographic groups, primary-metric gains, time, advice retention and correction, and inability to answer | HI_radar, HI_time, HI_process, HI_counts |

The classification and time models adjust for the crossover design. The main models include centre and experience group, with random intercepts for reader and case. Regional models use an assistance-by-region interaction, continuous years of practice per five years centred at the median, period and case set, and random intercepts for centre, reader and case. Legacy internal variables called `resource_level` encode the geographic grouping. They do not measure resources directly.

Model-based differences in classification are percentage points. Time savings are relative percentages. The radar charts use the primary metric per outcome. Time significance markers refer to within-group contrasts. Panel h adjusts time contrasts across tasks within each experience group. Panel i follows the within-region unadjusted time contrasts. These markers cannot test heterogeneity between groups.

The five simpler models exported as `S7_growth_check.csv` provide an independent check and omit the centre and experience fixed effects used in panel b. The calibration plot combines the ten-bin definition with the original minimum-display rule. A separate original panel-g plotting script was unavailable. Differences from historical artwork can also arise from calculating contrasts before rounding.

## Supplement

| Module | Scope |
| --- | --- |
| `01_data.R` | Common preparation, missing references, design, outcomes, time and grouping variables |
| `02_main.R` | S4, S5, S9–S11, S16–S18, S21–S24 and S28 |
| `03_growth.R` | S6–S8 and the agreement plots for Figure S15 |
| `04_uptake.R` | S12 and shared uptake data for Figure S16 |
| `05_AB.R` | S13–S15, S19, S20 and S25–S27 |
| `06_C.R` | S29–S32 |
| `07_figures.R` | Figures S16 and S17 |
| `08_export.R` | Layout checks and Excel and CSV export |

- S21 reports the random-centre interaction OR, interval, Wald statistic and P value, likelihood-ratio P value and adjusted interaction P value once. The Benjamini–Hochberg (BH) procedure applies to the interaction likelihood-ratio tests in two separate families of 8 primary and 48 exploratory metrics. S28 compares fixed- and random-centre fits.
- S26 derives standalone performance from case-level predictions. Wilson intervals for positive and negative predictive values are reconstructed from their counts. S29 applies BH to estimable centres within outcome before filtering the display by S3. S31 depends on the available task-load contrasts. The synthetic and study row counts can therefore differ.
- Figure S15 uses observed differences and unrounded S8 agreement estimates. S16a uses observed uptake with Wilson intervals. S16b fits continuous confidence associations for the four outcomes with numeric scores. S17 combines case-level AI accuracy and unaided reading-level accuracy in panel a. Panel b uses the same assisted readings for both potential and observed gains.
- CSV columns are uniquely labelled. Estimates and P values retain numerical precision when stored as numeric fields. Combined intervals are display strings. The slash denotes an unavailable or inapplicable entry. The workbook groups headings to match the supplement.

## Diagnostics and interpretation

Inspect convergence, boundary fits and subgroup counts before interpreting effects. The small synthetic cohort can give boundary estimates. In assisted-only analyses, a case-set indicator can be redundant with sequence. The fitting library drops a linearly dependent coefficient. Sparse or perfectly classified strata can cause unstable Wald statistics. Inspect the underlying model and level ordering when comparing different systems. The CLI records `sessionInfo.txt` and the main figure also records per-model diagnostics. A successful demo validates execution and selected identities. It does not establish agreement with a manuscript or validate the clinical findings.
