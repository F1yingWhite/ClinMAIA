#!/usr/bin/env Rscript
# Optional restricted-data import. Run locally under the study's access controls.
# Rscript scripts/import_workbooks.R analysis.xlsx confidence.xlsx allocation.csv NEW_DIR [key]
# Inputs and outputs must stay out of version control. Pseudonyms and numerical
# keys are not a privacy guarantee. No identifier crosswalk is written.
# All seven tasks in the original workbooks are imported before analytic filters.

check <- function(ok, reason) {
  if (!isTRUE(all(ok))) {
    stop(structure(list(message = reason, call = NULL),
                   class = c("import_validation", "error", "condition")))
  }
}

read_sheet <- function(path, sheet, columns) {
  dat <- as.data.frame(readxl::read_excel(path, sheet = sheet, col_types = "text",
                         trim_ws = FALSE, .name_repair = "minimal"))
  check(nrow(dat) > 0 && !anyDuplicated(names(dat)) && all(columns %in% names(dat)),
        paste("Invalid or incomplete worksheet", sheet))
  dat[, columns, drop = FALSE]
}

# Keep only the published allocation fields, never free-text additions.
read_allocation <- function(path) {
  tab <- read.csv(path, stringsAsFactors = FALSE, colClasses = "character",
                  fileEncoding = "UTF-8", check.names = FALSE, row.names = NULL)
  check(identical(names(tab), c("specialty", "centre", "clinicians")) &&
        nrow(tab) > 0 && !anyDuplicated(tab[1:2]) &&
        all(tab$specialty %in% c("General obstetrics", "Prenatal diagnosis", "Neonatology")) &&
        all(tab$centre %in% c("Hangzhou", "Guangzhou", "Wuhan", "Jinan", "Hohhot",
                              "Lanzhou", "Harbin", "Yinchuan")) &&
        all(grepl("^[0-9]+$", tab$clinicians)), "Invalid S3 allocation table.")
  tab$clinicians <- as.integer(tab$clinicians)
  check(tab$clinicians > 0, "Invalid S3 clinician count.")
  tab
}

# The codebook is in workbook order. It also defines question numbers within tasks.
task_names <- c("早发型子痫前期预测", "自发性早产预测", "胎儿结构异常诊断及妊娠风险预测",
                "胎儿生长指标及生长轨迹预测", "剖宫产后阴道分娩预测", "前置胎盘术中大出血预测",
                "新生儿窒息及干预预测")
names(task_names) <- sprintf("HVA-%02d", seq_along(task_names))
codes <- data.frame(
  task = rep(names(task_names), c(2, 1, 1, 5, 1, 1, 2)),
  question = c(1, 2, 1, 1, 1:5, 1, 1, 1, 2),
  item = c("早发型子痫前期", "新发妊娠期高血压", "37周前自发性早产", "妊娠高风险",
           "双顶径", "头围", "腹围", "股骨长", "估测体重", "VBAC成功", "术中出血超过1000mL",
           "新生儿窒息", "正压通气"),
  outcome = c("early_onset_preeclampsia", "new_onset_gestational_hypertension",
              "spontaneous_preterm_birth_before_37w", "high_risk_pregnancy",
              "bpd_percentile", "hc_percentile", "ac_percentile", "fl_percentile",
              "efw_percentile", "vbac_success", "intraoperative_hemorrhage_gt_1000ml",
              "neonatal_asphyxia", "positive_pressure_ventilation"),
  stringsAsFactors = FALSE
)

# Preserve the original interaction-factor ordering for the model routines.
# Only the new labels are saved. Use the study's ICU root collation if available.
interaction_order <- function(group, original, replacement) {
  original_levels <- interaction(group, original, drop = TRUE)
  replaced_levels <- interaction(group, replacement, drop = TRUE)
  mapping <- unique(data.frame(before = original_levels, after = replaced_levels))
  check(!anyDuplicated(mapping$before) && !anyDuplicated(mapping$after),
        "Non-unique correspondence between source and replacement levels.")
  as.character(mapping$after[order(mapping$before)])
}

case_key <- function(task, patient) {
  check(!is.na(patient) & nzchar(trimws(patient)), "A case identifier is missing.")
  paste(trimws(task), trimws(patient), sep = "/")
}

outcome_key <- function(task, patient, outcome) paste(task, patient, outcome, sep = "|")

convert <- function(d, a, cf, seed = NULL) {
  check(!is.na(d$doctor_id) & nzchar(trimws(d$doctor_id)), "A clinician identifier is missing.")
  check(d$task_name == task_names[d$task_id], "Unexpected task code or description.")
  check(d$AI_available %in% c("0", "1"), "Invalid assistance coding.")
  check(d$truth_answer %in% c(NA, "yes", "no"), "Invalid response-sheet reference answer.")
  numeric_text <- function(x) is.na(x) | grepl("^[+-]?[0-9]+([.][0-9]+)?$", x)
  check(numeric_text(d$years_experience) & numeric_text(d$time_consuming) &
        numeric_text(d$human_confidence) & (numeric_text(d$human_answer) |
        d$human_answer %in% c("yes", "no", "unable")), "Unexpected response or timing field.")
  # The earlier text export used one decimal place for whole years.
  whole <- grepl("^[0-9]+$", d$years_experience)
  d$years_experience[whole] <- paste0(d$years_experience[whole], ".0")

  accounts <- unique(d$doctor_id)
  parts <- strsplit(accounts, "-", fixed = TRUE)
  check(lengths(parts) >= 3L, "Invalid clinician account structure.")
  part <- function(n) vapply(parts, function(v) v[length(v) - n], character(1))
  center <- vapply(parts, function(v) if (length(v) >= 4) v[1] else "ZJ", character(1))
  center[center %in% c("H1", "H6")] <- "HRB"
  center[center %in% c("OB", "NE", "PD")] <- "ZJ"
  at <- match(d$doctor_id, accounts)
  d$unit_code <- center[at]
  d$rank_code <- part(1L)[at]
  d$sequence <- part(0L)[at]
  check(d$unit_code %in% c("ZJ", "HRB", "GD", "HB", "JN", "GS", "NX", "NM") &
        d$rank_code %in% c("J", "M", "H") & d$sequence %in% paste0("S", 1:5),
        "Unrecognized centre, rank or crossover sequence.")

  a <- a[a[["题目/指标"]] %in% codes$item, , drop = FALSE]
  item <- match(a[["题目/指标"]], codes$item)
  task <- codes$task[item]
  check(a$AI_task_section == paste0(task, " ", task_names[task], "：逐题明细"),
        "An AI worksheet section does not match its outcome.")
  p <- case_key(d$task_id, d$patient_id)
  q <- case_key(task, a[["患者ID"]])
  cases <- unique(p)
  check(setequal(cases, q), "Case sets differ between responses and AI details.")

  # The optional key recreates the historic permutation only when both the
  # original input row order and the private key match. It does not fit models.
  if (!is.null(seed)) {
    set.seed(seed, kind = "Mersenne-Twister", normal.kind = "Inversion", sample.kind = "Rejection")
  }
  labels <- function(prefix, keys) {
    values <- sprintf("%s%04d", prefix, seq_along(keys))
    if (!is.null(seed)) sample(values) else values[match(keys, sort(keys, method = "radix"))]
  }
  doctor <- labels("D", accounts)[at]
  case_labels <- labels("C", cases)
  patient <- case_labels[match(p, cases)]
  ordering <- list(doctor = interaction_order(d$unit_code, d$doctor_id, doctor),
                   case = interaction_order(d$task_id, d$patient_id, patient))
  d$doctor_id <- doctor
  d$patient_id <- patient
  a[["患者ID"]] <- case_labels[match(q, cases)]
  cf$patient_id <- case_labels[match(case_key(cf$task_id, cf$patient_id), cases)]
  check(!anyNA(cf$patient_id), "Confidence table contains an unlinked case.")

  # Growth analyses use the reference percentiles. Exclude AI growth details.
  growth <- task == "HVA-04"
  a[growth, c("模型预测", "预测置信度原字段", "意见置信度")] <- NA_character_
  check(numeric_text(a[["数据库正确答案"]][growth]), "Invalid growth reference.")
  check(a[["意见置信度"]] %in% c(NA, "low", "medium", "high", "缺失"), "Invalid AI category.")
  raw <- a[["预测置信度原字段"]]
  check(is.na(raw) | raw == "缺失" |
        grepl('^[{]"confidence": *(null|[0-9.]+|"[0-9.]+")[}]$', raw),
        "Unexpected raw confidence format.")
  normalize <- function(x) {
    x[x %in% c("true", "yes")] <- "yes"
    x[x %in% c("false", "no")] <- "no"
    x
  }
  truth <- normalize(a[["数据库正确答案"]])
  prediction <- normalize(a[["模型预测"]])
  check(truth[!growth] %in% c("yes", "no") & prediction[!growth] %in% c("yes", "no"),
        "Invalid classification answer in AI details.")
  ai_keys <- outcome_key(task, a[["患者ID"]], codes$outcome[item])
  pos <- match(paste(d$task_id, d$question_no), paste(codes$task, codes$question))
  resp_keys <- outcome_key(d$task_id, d$patient_id, codes$outcome[pos])
  check(!anyNA(pos) && !anyDuplicated(ai_keys) && setequal(resp_keys, ai_keys),
        "Response and AI outcome keys do not correspond.")
  check(is.na(d$truth_answer) | d$truth_answer == truth[match(resp_keys, ai_keys)],
        "Reference answers differ between the response and AI sheets.")

  conf_keys <- outcome_key(cf$task_id, cf$patient_id, cf$outcome)
  check(!anyDuplicated(conf_keys) && setequal(conf_keys, ai_keys[!growth]),
        "Confidence rows must match every classification case and outcome exactly once.")
  j <- match(conf_keys, ai_keys)
  check(cf$ai_answer == prediction[j] & cf$truth_answer == truth[j] &
        cf$ai_correct == as.integer(prediction[j] == truth[j]),
        "AI answers, reference answers or correctness differ between workbooks.")
  check(cf$confidence_source %in% c("AI_detail.opinion_confidence_categorical",
                                    "confidence_300.answer_confidence_percent", "AI_detail.numeric"),
        "Unexpected confidence source.")
  check(numeric_text(cf$ai_confidence_percent), "Unexpected confidence percentage.")
  pct <- cf$ai_confidence_percent <- as.numeric(cf$ai_confidence_percent)
  catg <- cf$ai_confidence_original_category
  catg[catg %in% "缺失"] <- NA_character_
  cf$ai_confidence_original_category <- catg
  check(catg %in% c(NA, "low", "medium", "high") &
        ifelse(is.na(pct), !is.na(catg), pct >= 0 & pct <= 100),
        "Missing confidence or percentage outside 0–100.")
  cf$high85_check <- sub(" .*", "", cf$ai_confidence_high85)
  high <- ifelse(is.na(pct), catg == "high", pct >= 85)
  check(cf$high85_check == ifelse(high, "High", "Lower"), "Confidence strata disagree.")
  # This split applies to confidence analyses only. Crossover analyses reconstruct
  # the actual case set from the clinician's sequence and assistance condition.
  check(grepl("[0-9]+$", cf$case_id), "Missing confidence case suffix.")
  suffix <- as.integer(sub("^.*?([0-9]+)$", "\\1", cf$case_id, perl = TRUE))
  check(suffix %in% 1:100, "Confidence case number outside 1–100.")
  cf$case_set <- ifelse(suffix <= 50L, "A", "B")

  d <- d[, c("doctor_id", "unit_code", "rank_code", "sequence", "years_experience",
             "task_id", "task_name", "patient_id", "AI_available", "question_no",
             "human_answer", "human_confidence", "truth_answer", "time_consuming")]
  cf <- cf[order(conf_keys, method = "radix"),
           c("task_id", "patient_id", "outcome", "ai_answer", "truth_answer",
             "ai_confidence_percent", "ai_confidence_original_category", "high85_check",
             "confidence_source", "case_set")]
  list(input = list(responses = d, ai_detail = a), ordering = ordering, confidence = cf)
}

main <- function(args) {
  check(length(args) %in% 4:5, paste("Usage: Rscript scripts/import_workbooks.R",
        "analysis.xlsx confidence.xlsx allocation.csv NEW_DIR [integer_key]"))
  check(requireNamespace("readxl", quietly = TRUE), "Install the readxl package before importing.")
  check(file.exists(args[1:3]) & !dir.exists(args[1:3]), "An input file is missing.")
  out <- sub("[/\\\\]+$", "", args[4])
  check(nzchar(out) && !file.exists(out) && dir.exists(dirname(out)),
        "Use a new output directory under an existing local directory.")
  # Refuse to place restricted data inside a Git working tree.
  parent <- normalizePath(dirname(out), winslash = "/", mustWork = TRUE)
  here <- normalizePath(".", winslash = "/", mustWork = TRUE)
  if (file.exists(file.path(here,"config","layout.tsv"))) {
    check(!startsWith(paste0(tolower(parent), "/"), paste0(tolower(here), "/")),
          "Choose a private output directory outside this module.")
  }
  repeat {
    check(!file.exists(file.path(parent,".git")), "Keep study inputs outside Git working trees.")
    if (identical(parent,dirname(parent))) break
    parent <- dirname(parent)
  }
  seed <- NULL
  if (length(args) == 5L) {
    check(grepl("^[0-9]+$", args[5]) && as.numeric(args[5]) <= .Machine$integer.max,
          "Supply an integer key between 0 and 2147483647.")
    seed <- as.integer(args[5])
  }
  if (capabilities("ICU")) {
    icuSetCollate(locale = "root")
  } else {
    message("ICU unavailable. System collation may change the order of model factor levels.")
  }
  design <- read_allocation(args[3])
  d <- read_sheet(args[1], "analysis_long_clean",
                  c("doctor_id", "years_experience", "task_id", "task_name", "patient_id",
                    "AI_available", "question_no", "human_answer", "human_confidence",
                    "truth_answer", "time_consuming"))
  a <- read_sheet(args[1], "AI_detail",
                  c("AI_task_section", "患者ID", "题目/指标", "数据库正确答案", "模型预测",
                    "预测置信度原字段", "意见置信度"))
  cf <- read_sheet(args[2], "分类结局明细",
                   c("task_id", "patient_id", "outcome", "ai_answer", "truth_answer", "ai_correct",
                     "ai_confidence_percent", "ai_confidence_original_category",
                     "ai_confidence_high85", "confidence_source", "case_id"))
  result <- convert(d, a, cf, seed)
  # Reserve a fresh private directory. Never replace an existing file or directory.
  check(dir.create(out, showWarnings = FALSE, mode = "0700"), "Could not create a new directory.")
  done <- FALSE
  files <- file.path(out, c("prep_input.rds", "c_anon_order.rds", "confidence.csv", "prep_design_S3.csv"))
  on.exit(if (!done) unlink(files, expand = FALSE), add = TRUE)
  saveRDS(result$input, files[1], version = 2)
  saveRDS(result$ordering, files[2])
  write.csv(result$confidence, files[3], row.names = FALSE, na = "", fileEncoding = "UTF-8")
  write.csv(design, files[4], row.names = FALSE, quote = FALSE, fileEncoding = "UTF-8")
  done <- TRUE
  cat(sprintf("Local import complete: %d responses, %d AI details, %d confidence records, %d allocation rows.\n",
              nrow(d), nrow(result$input$ai_detail), nrow(cf), nrow(design)))
  cat("Keep all four pseudonymized study inputs in restricted local storage.\n")
}

# Raw spreadsheet errors may include cell values or local paths.
if (sys.nframe() == 0L) {
  tryCatch(withCallingHandlers(main(commandArgs(trailingOnly = TRUE)),
           warning = function(w) stop("Import warning", call. = FALSE)),
           import_validation = function(e) {
             message(conditionMessage(e))
             quit(save = "no", status = 1L)
           }, error = function(e) {
             message("Import failed. Check workbook sheets, cell types and local read/write permissions.")
             quit(save = "no", status = 1L)
           })
}
