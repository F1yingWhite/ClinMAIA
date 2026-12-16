# Supplementary Tables S4-S32 and Figures S15-S17. Prepare the crossover study data.
# The input contains item-level responses before deduplication and a case-level
# reference and AI prediction table. Chinese field names and values follow the input schema.
prepare_supplement <- function(file="prep_input.rds"){
  raw <- readRDS(file)
  d <- raw$responses
  a <- raw$ai_detail
  normal <- function(x){
    z <- tolower(trimws(as.character(x)))
    z[z %in% c("yes","y","true","t","1","是","阳性")] <- "yes"
    z[z %in% c("no","n","false","f","0","否","阴性")] <- "no"
    z[z %in% c("unable","unknown","无法判断","不能判断","-1")] <- "unable"
    z
  }
  number <- function(x){
    z <- trimws(as.character(x))
    ok <- grepl("^[+-]?([0-9]+[.]?[0-9]*|[.][0-9]+)([eE][+-]?[0-9]+)?$",z)
    z[!ok] <- NA_character_
    as.numeric(z)
  }
  codes <- data.frame(
    task_id=sprintf("HVA-%02d",c(1,1,2,3,4,4,4,4,4,5,6,7,7)),
    question_no=c(1,2,1,1,1:5,1,1,1,2),
    item=c("早发型子痫前期","新发妊娠期高血压","37周前自发性早产","妊娠高风险",
           "双顶径","头围","腹围","股骨长","估测体重","VBAC成功","术中出血超过1000mL",
           "新生儿窒息","正压通气"),
    outcome=c("early_onset_preeclampsia","new_onset_gestational_hypertension",
      "spontaneous_preterm_birth_before_37w","high_risk_pregnancy","bpd_percentile",
      "hc_percentile","ac_percentile","fl_percentile","efw_percentile","vbac_success",
      "intraoperative_hemorrhage_gt_1000ml","neonatal_asphyxia","positive_pressure_ventilation"),
    stringsAsFactors=FALSE)
  growth_fields <- codes$outcome[codes$task_id=="HVA-04"]
  binout <- setdiff(codes$outcome,growth_fields)
  PRIMARY_CLASSIFICATION_METRICS <- data.frame(outcome=binout,
    primary_metric=ifelse(binout=="vbac_success","accuracy_overall","sensitivity_overall"),
    stringsAsFactors=FALSE)
  # Join by task, case and outcome. Fill missing reference answers from the case table.
  lookup <- data.frame(task_id=substr(a$AI_task_section,1,6),
    patient_id=a[["患者ID"]],outcome=codes$outcome[match(a[["题目/指标"]],codes$item)],
    ai_answer_cat=normal(a[["模型预测"]]),ai_truth_cat=normal(a[["数据库正确答案"]]),
    ai_confidence_raw=a[["预测置信度原字段"]],ai_opinion_confidence=a[["意见置信度"]],
    stringsAsFactors=FALSE)
  lookup$ai_correct <- as.integer(lookup$ai_answer_cat==lookup$ai_truth_cat)
  d$question_no <- as.integer(d$question_no)
  d$outcome <- codes$outcome[match(paste(d$task_id,d$question_no),paste(codes$task_id,codes$question_no))]
  key <- function(z)paste(z$task_id,z$patient_id,z$outcome)
  j <- match(key(d),key(lookup))
  stopifnot(!anyDuplicated(key(lookup)), !anyNA(d$outcome), !anyNA(j))
  for(col in setdiff(names(lookup),names(d))) d[[col]] <- lookup[[col]][j]
  d$truth_raw <- trimws(d$truth_answer)
  missing <- is.na(d$truth_raw) | d$truth_raw==""
  d$truth_raw[missing] <- a[["数据库正确答案"]][j[missing]]
  d$truth_cat <- normal(d$truth_raw)
  d$answer_raw <- d$human_answer
  d$answer_cat <- normal(d$human_answer)
  d$answer_type <- ifelse(d$outcome %in% binout,"option","numeric")
  d$confidence <- suppressWarnings(as.numeric(d$human_confidence))
  d$confidence_valid <- ifelse(d$confidence>=0 & d$confidence<=100,d$confidence,NA_real_)
  d$time_sec <- as.numeric(d$time_consuming)/1000
  d$haveAI <- d$AI_available <- as.integer(d$AI_available)
  d$ai <- factor(d$haveAI,levels=0:1,labels=c("NoAI","AI"))
  d$sequence <- factor(d$sequence,levels=paste0("S",1:4))
  d$rank <- factor(d$rank_code,levels=c("J","M","H"))
  d$work_years <- as.numeric(d$years_experience)
  d$doctor_code <- d$doctor_id
  d$doctor_id <- interaction(d$unit_code,d$doctor_code,drop=TRUE)
  d$case_id <- interaction(d$task_id,d$patient_id,drop=TRUE)
  d$doctor_case_id <- interaction(d$doctor_id,d$case_id,drop=TRUE)
  d$record_id <- interaction(d$doctor_case_id,d$haveAI,drop=TRUE,lex.order=TRUE)
  d$center_id <- factor(d$unit_code)
  d$unit <- factor(c(ZJ="浙江",HRB="哈尔滨",GD="广东",HB="湖北",JN="济南",GS="甘肃",NX="宁夏",NM="内蒙古")[d$unit_code])
  d$resource_level <- factor(ifelse(d$unit_code %in% c("GS","NX","NM"),"Resource_limited",
    ifelse(d$unit_code %in% c("ZJ","HRB","GD","HB","JN"),"Higher_resource",NA_character_)),
    levels=c("Higher_resource","Resource_limited"))
  stopifnot(!anyNA(d$resource_level),!anyNA(d$unit),!anyNA(d$rank),!anyNA(d$ai))
  # Reconstruct period and case set for crossover sequences S1-S4. This excludes single-arm sequence S5.
  d <- d[!is.na(d$sequence),,drop=FALSE]
  d$period <- factor(ifelse((d$sequence %in% c("S1","S4"))==(d$haveAI==0L),"P1","P2"),levels=c("P1","P2"))
  d$case_set <- factor(ifelse((d$sequence %in% c("S1","S2"))==(d$haveAI==0L),"A","B"),levels=c("A","B"))
  # Overall accuracy counts invalid and indeterminate responses as errors. Missing predictions remain NA.
  d$valid_answer <- d$answer_cat %in% c("yes","no","unable")
  d$correct_itt <- as.integer(d$valid_answer & d$answer_cat==d$truth_cat)
  d$pred_yes <- as.integer(d$answer_cat=="yes")
  d$pred_no <- as.integer(d$answer_cat=="no")
  d$unable <- as.integer(d$answer_cat=="unable")
  d$missing_or_invalid <- as.integer(!d$valid_answer)
  d$determinate <- as.integer(d$answer_cat %in% c("yes","no"))
  d$correct_determinate <- ifelse(d$determinate==1L,d$correct_itt,NA_integer_)
  d$truth_y <- as.integer(d$truth_cat=="yes")
  cls <- d$answer_type=="option" & d$truth_cat %in% c("yes","no")
  before <- d[cls,,drop=FALSE]
  # Keep the first record in input order. Uptake analyses use the pre-deduplication records.
  duplicates <- duplicated(d[c("doctor_id","task_id","patient_id","haveAI","question_no")])
  d <- d[!duplicates,,drop=FALSE]
  cls <- cls[!duplicates]
  years_center <- median(d$work_years[is.finite(d$work_years)])
  d$work_years5_c <- (d$work_years-years_center)/5
  # All five fetal growth measures share one reading time. A value of -1 denotes an indeterminate answer.
  d$answer_num <- number(d$answer_raw)
  d$truth_num <- number(d$truth_raw)
  d$reference_valid <- d$answer_type=="numeric" & !is.na(d$truth_num) & d$truth_num>=0 & d$truth_num<=100
  num <- d$answer_type=="numeric"
  d$unable[num] <- as.integer(!is.na(d$answer_num[num]) & d$answer_num[num]==-1)
  d$invalid_numeric <- as.integer(num & d$unable==0 & (is.na(d$answer_num) | d$answer_num<0 | d$answer_num>100))
  d$valid_numeric <- d$reference_valid & d$unable==0 & d$invalid_numeric==0
  d$coverage <- ifelse(num,as.integer(d$valid_numeric),d$determinate)
  d$error <- ifelse(d$valid_numeric,d$answer_num-d$truth_num,NA_real_)
  d$abs_error <- abs(d$error)
  d$sq_error <- d$error^2
  d$within10 <- as.integer(d$abs_error<=10)
  cdata <- d[cls,,drop=FALSE]
  gdata <- d[num,,drop=FALSE]
  gdata$outcome <- factor(gdata$outcome,levels=growth_fields)
  stopifnot(setequal(cdata$outcome,binout),setequal(as.character(gdata$outcome),growth_fields))
  tdata <- d[!duplicated(d$record_id),,drop=FALSE]
  tdata <- tdata[is.finite(tdata$time_sec) & tdata$time_sec>=0.001 & tdata$time_sec<=600,,drop=FALSE]
  tdata$log_time <- log(tdata$time_sec)
  count <- function(x)length(unique(x))
  design <- list(n_centres=count(d$center_id),n_clinicians=count(d$doctor_id),
    n_nonwestern=count(d$center_id[d$resource_level=="Higher_resource"]),
    n_western=count(d$center_id[d$resource_level=="Resource_limited"]),
    n_tasks=count(d$task_id),n_sequences=count(d$sequence),n_groups=count(d$rank),
    cases_per_task=tapply(d$patient_id,d$task_id,count),
    cases_per_set=tapply(d$patient_id,list(d$task_id,d$case_set),count),
    assignment=unique(d[c("sequence","period","case_set","ai")]),
    n_deduplicated=sum(duplicates))
  return(list(analysis_data=d,classification_data=cdata,growth_data=gdata,
    growth_valid=gdata[is.finite(gdata$abs_error),,drop=FALSE],time_data=tdata,ai_detail=a,
    ai_case_predictions=lookup[lookup$outcome %in% binout,,drop=FALSE],
    classification_before_dedup=before,PRIMARY_CLASSIFICATION_METRICS=PRIMARY_CLASSIFICATION_METRICS,
    growth_fields=growth_fields,design=design))
}
