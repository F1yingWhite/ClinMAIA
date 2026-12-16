# Synthetic crossover example. No study records or fitted values are read.
# All values, including observations associated with a named site code,
# are fictitious. Site codes only exercise the analysis lookup tables.
generate_demo <- function(directory) {
  if (length(directory) != 1L || !nzchar(directory)) stop("Supply a demo directory.")
  files <- c("prep_input.rds", "prep_design_S3.csv", "confidence.csv", "c_anon_order.rds")
  marker <- file.path(directory, ".synthetic-demo")
  if (any(file.exists(file.path(directory, files))) && !file.exists(marker))
    stop("Refusing to overwrite existing input files. Choose a new demo directory.")
  dir.create(directory, showWarnings = FALSE, recursive = TRUE)
  if (!dir.exists(directory)) stop("Cannot create demo directory.")
  had_seed <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  if (had_seed) old_seed <- get(".Random.seed", envir = .GlobalEnv)
  on.exit({
    if (had_seed) assign(".Random.seed", old_seed, envir = .GlobalEnv)
    else if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE))
      rm(".Random.seed", envir = .GlobalEnv)
  }, add = TRUE)
  set.seed(28031L, kind = "Mersenne-Twister", normal.kind = "Inversion", sample.kind = "Rejection")
  sites <- c(ZJ="Hangzhou", HRB="Harbin", GD="Guangzhou", HB="Wuhan",
             JN="Jinan", GS="Lanzhou", NX="Yinchuan", NM="Hohhot")
  # Chinese column and item names match the input schema.
  task <- c(1,1,2,3,4,4,4,4,4,5,6,7,7)
  question <- c(1,2,1,1,1:5,1,1,1,2)
  item <- c("早发型子痫前期","新发妊娠期高血压","37周前自发性早产","妊娠高风险",
            "双顶径","头围","腹围","股骨长","估测体重","VBAC成功","术中出血超过1000mL",
            "新生儿窒息","正压通气")
  outcome <- c("early_onset_preeclampsia","new_onset_gestational_hypertension",
               "spontaneous_preterm_birth_before_37w","high_risk_pregnancy",
               "bpd_percentile","hc_percentile","ac_percentile","fl_percentile",
               "efw_percentile","vbac_success","intraoperative_hemorrhage_gt_1000ml",
               "neonatal_asphyxia","positive_pressure_ventilation")
  yes_no <- function(z) ifelse(z, "yes", "no")
  bound <- function(x) pmax(0, pmin(100, round(x, 1)))
  # Three independent groups of seven readers per site. A cyclic assignment
  # gives each reader two, three or four tasks and each task nine readers.
  pool <- expand.grid(start = 1:7, load = 2:4, site = seq_along(sites))
  n <- nrow(pool)
  pool$reader <- sprintf("SIM_D%03d", seq_len(n))
  pool$sequence <- paste0("S", sample(rep(1:4, length.out=n)))
  pool$rank <- sample(rep(c("J","M","H"), length.out=n))
  pool$years <- c(J=3,M=9,H=16)[pool$rank] + sample(-2:3, n, replace=TRUE)
  pool$skill <- rnorm(n, 0, .45)
  pool$speed <- rnorm(n, 0, .25)
  pool$bias <- rnorm(n, 0, 4)
  site_effect <- rnorm(length(sites), 0, .2)
  # Two equal case sets per task. Each set has four positives per binary item.
  size <- 16L
  case_set <- rep(c("A","B"), each=size/2)
  answers <- details <- scores <- list()
  for (t in 1:7) {
    task_id <- sprintf("HVA-%02d",t)
    ids <- sprintf("SIM_C%d_%02d", t, seq_len(size))
    readers <- pool[(t - pool$start) %% 7 < pool$load, ]
    ii <- rep(seq_len(size),times=nrow(readers))
    u <- readers[rep(seq_len(nrow(readers)),each=size), ]
    assisted <- as.integer((u$sequence %in% c("S1","S2")) == (case_set[ii]=="B"))
    # One elapsed time per reader, task and case, shared across questions.
    elapsed <- round(1000*exp(3 + u$speed + rnorm(size,0,.18)[ii] -
                               .1*assisted + rnorm(length(ii),0,.35)))
    for (j in which(task == t)) {
      nc <- length(ii)
      challenge <- rnorm(size, 0, .55)
      unable <- runif(nc) < plogis(-2.35 + challenge[ii] - u$skill - .2*assisted)
      if (t == 4L) {
        truth <- bound(runif(size,10,90))
        ai <- high <- rep(NA_character_,size)
        score <- rep(NA_real_,size)
        response <- bound(truth[ii] + u$bias + 7*challenge[ii] +
                            rnorm(nc, 0, 18 - 2*assisted))
        response[unable] <- -1
        certainty <- bound(74 + 5*u$skill + rnorm(nc,0,12))
      } else {
        pos <- unlist(lapply(1:2, function(k) sample(rep(c(TRUE,FALSE),4))))
        truth <- yes_no(pos)
        # Ensure both types of AI error occur and each stratum can be tested.
        error <- c(sample(which(pos),2),sample(which(!pos),sample(1:2,1)))
        correct <- !seq_len(size) %in% error
        ai <- yes_no(ifelse(correct,pos,!pos))
        score <- sample(seq(54,99,3))
        score[error[1:2]] <- c(70,90)
        high <- ifelse(score>=85,"high",ifelse(score>=65,"medium","low"))
        if (t %in% c(1L,7L)) score[] <- NA_real_
        scores[[j]] <- data.frame(
          task_id=task_id, patient_id=ids, outcome=outcome[j],
          ai_answer=ai, truth_answer=truth, ai_confidence_percent=score,
          ai_confidence_original_category=high,
          high85_check=ifelse(high=="high","High","Lower"),
          confidence_source="SIMULATED", case_set=case_set)
        # Readers sometimes adopt the AI advice. Otherwise their own choice
        # depends on reader ability, site and simulated case difficulty.
        own <- runif(nc) < plogis(.65 + u$skill + site_effect[u$site] - challenge[ii])
        adopt <- assisted == 1 & runif(nc) < (.49 + .12*(high[ii]=="high"))
        right <- ifelse(adopt,correct[ii],own)
        response <- yes_no(ifelse(right,pos[ii],!pos[ii]))
        response[unable] <- "unable"
        certainty <- bound(69 + 6*right + 4*u$skill + rnorm(nc,0,16))
      }
      answers[[j]] <- data.frame(
        doctor_id=u$reader, unit_code=names(sites)[u$site], rank_code=u$rank,
        sequence=u$sequence, years_experience=u$years, task_id=task_id,
        task_name=paste("Synthetic task", t), patient_id=ids[ii],
        AI_available=assisted, question_no=question[j],
        human_answer=as.character(response), human_confidence=certainty,
        truth_answer=as.character(truth[ii]), time_consuming=elapsed)
      details[[j]] <- data.frame(
        AI_task_section=task_id, 患者ID=ids, "题目/指标"=item[j],
        数据库正确答案=as.character(truth), 模型预测=ai, 预测置信度原字段=score,
        意见置信度=high, check.names=FALSE)
    }
  }
  d <- do.call(rbind,answers)
  a <- do.call(rbind,details)
  f <- do.call(rbind,scores)
  grouping <- list(doctor=levels(interaction(d$unit_code,d$doctor_id,drop=TRUE)),
                   case=levels(interaction(d$task_id,d$patient_id,drop=TRUE)))
  allocation <- expand.grid(specialty=c("General obstetrics","Prenatal diagnosis","Neonatology"),
                            centre=unname(sites),stringsAsFactors=FALSE)
  allocation$clinicians <- as.integer(sum(unique(pool$load)))
  stopifnot(nrow(d)==14976L,nrow(a)==208L,nrow(f)==128L)
  writeLines("Synthetic demonstration data only.", marker)
  saveRDS(list(responses=d,ai_detail=a),file.path(directory,files[1]),version=2)
  write.csv(allocation,file.path(directory,files[2]),row.names=FALSE)
  write.csv(f,file.path(directory,files[3]),row.names=FALSE,na="")
  saveRDS(grouping,file.path(directory,files[4]),version=2)
  invisible(directory)
}
