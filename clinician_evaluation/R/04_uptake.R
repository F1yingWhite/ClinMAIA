# Prepare clinician uptake data for Table S12 and Figure S16.
add_uptake <- function(prep, file) {
  f <- read.csv(file, stringsAsFactors=FALSE, na.strings=c("","NA"),fileEncoding="UTF-8")
  a <- prep$classification_before_dedup
  a <- a[a$ai=="AI",]
  key <- function(v) paste(v$task_id,v$patient_id,v$outcome,sep="|")
  i <- match(key(a),key(f))
  stopifnot(!anyDuplicated(key(f)),!anyNA(i),setequal(key(f),key(a)),
            all(f$ai_answer[i]==a$ai_answer_cat),all(f$truth_answer[i]==a$truth_cat))
  cf <- f$ai_confidence_percent
  cat_conf <- f$ai_confidence_original_category
  stopifnot(all(cf[!is.na(cf)]>=0 & cf[!is.na(cf)]<=100),
            all(cat_conf[is.na(cf)] %in% c("low","medium","high")))
  high <- ifelse(is.na(cf),cat_conf=="high",cf>=85)
  stopifnot(all(ifelse(high,"High","Lower")==f$high85_check))
  # Use the case sets supplied with AI confidence (study case indices 1-50 and 51-100).
  # These sets apply only to uptake analyses. The crossover models derive case sets from sequence.
  d <- data.frame(task_id=a$task_id,outcome=a$outcome,doctor_id=a$doctor_id,
    patient_id=a$patient_id,rank=factor(c(J="Junior",M="Intermediate",H="Senior")[as.character(a$rank)]),
    sequence=a$sequence,case_set=factor(f$case_set[i]),ai_correct=a$ai_correct,
    ai_confidence_percent=cf[i],confidence10=cf[i]/10,
    confidence_high85=factor(ifelse(high[i],"High","Lower"),levels=c("Lower","High")),
    adopted_ai=ifelse(a$answer_cat %in% c("yes","no"),as.integer(a$answer_cat==a$ai_answer_cat),
                      ifelse(a$answer_cat %in% "unable",0L,NA_integer_)))
  stopifnot(!anyNA(d$case_set),!anyNA(d$ai_correct),!anyNA(d$confidence_high85))
  # Calculate Wilson confidence limits for each observed stratum.
  rates <- lapply(split(d,list(d$outcome,d$ai_correct,d$confidence_high85),drop=TRUE),function(u){
    y <- na.omit(u$adopted_ai); n <- length(y); p <- mean(y)
    z <- qnorm(.975); w <- 1+z^2/n
    half <- z*sqrt(p*(1-p)/n+z^2/(4*n^2))/w
    m <- (p+z^2/(2*n))/w
    data.frame(outcome=u$outcome[1],ai_correct=u$ai_correct[1],confidence_high85=u$confidence_high85[1],
               rate=p,conf_low=max(0,m-half),conf_high=min(1,m+half))
  })
  prep$uptake_rates <- do.call(rbind,rates)
  rownames(prep$uptake_rates) <- NULL
  prep$uptake <- d
  prep
}

# Table S12 tests the interaction between AI confidence category and AI correctness.
# Report four uptake proportions with confidence limits, the interaction P value and the BH adjustment.
uptake_tables <- function(prep,cores=1L,cache_dir=NULL){
  u <- prep$uptake
  rates <- prep$uptake_rates
  out <- prep$PRIMARY_CLASSIFICATION_METRICS$outcome
  if(!is.null(cache_dir)){
    f <- tempfile()
    saveRDS(list(u,rates,deparse(body(sys.function())),R.version.string,packageVersion("lme4")),f,compress=FALSE,version=2L)
    dir.create(cache_dir,recursive=TRUE,showWarnings=FALSE)
    cache <- file.path(cache_dir,paste0("uptake_",tools::md5sum(f),".rds"))
    unlink(f)
    if(file.exists(cache))return(readRDS(cache))
  }
  test <- function(o){
    d <- droplevels(u[u$outcome==o & !is.na(u$adopted_ai),])
    # The interaction is not estimable if any confidence-by-correctness cell is empty.
    if(length(unique(d$ai_correct))<2L || nlevels(d$confidence_high85)<2L ||
       any(table(d$confidence_high85,d$ai_correct)==0L))return(NA_real_)
    base <- "factor(rank) + factor(sequence) + factor(case_set) + (1|doctor_id) + (1|patient_id)"
    fit <- function(term) {
      form <- as.formula(paste("adopted_ai ~",term,"+",base))
      lme4::glmer(form,data=d,family=binomial(),
        control=lme4::glmerControl(optimizer="bobyqa",optCtrl=list(maxfun=2e5),check.conv.singular="ignore"))
    }
    full <- fit("confidence_high85 * factor(ai_correct)")
    reduced <- fit("confidence_high85 + factor(ai_correct)")
    as.numeric(anova(reduced,full,test="Chisq")$"Pr(>Chisq)"[2])
  }
  per <- function(n,q){
    vapply(out,function(o){
      r <- rates[rates$outcome==o & rates$ai_correct==n & rates$confidence_high85==q,,drop=FALSE]
      if(!nrow(r))return("/")
      stopifnot(nrow(r)==1L)
      sprintf("%.3f（%.3f-%.3f）",r$rate,r$conf_low,r$conf_high)
    },"",USE.NAMES=FALSE)
  }
  if(.Platform$OS.type=="windows")cores <- 1L
  p <- unlist(parallel::mclapply(out,test,mc.cores=cores,mc.preschedule=FALSE),use.names=FALSE)
  stopifnot(is.numeric(p),length(p)==length(out))
  dat <- data.frame(
    task=c("EOPE-GH-P","EOPE-GH-P","sPTB-P","FSA-PR-P","VBAC-P","PP-MIH-P","NEA-PPV-P","NEA-PPV-P"),
    outcome=c("Early-onset pre-eclampsia","Gestational hypertension","Spontaneous preterm birth",
       "High-risk pregnancy associated with fetal structural anomalies","Successful vaginal birth after caesarean",
       "Major intraoperative haemorrhage (≥1,000 mL)","Neonatal asphyxia","Positive-pressure ventilation at birth"),
    format=vapply(out,function(o)if(all(is.na(u$ai_confidence_percent[u$outcome==o])))"Ordinal category" else "Continuous value","",USE.NAMES=FALSE),
    correct_lower=per(1L,"Lower"),correct_high=per(1L,"High"),incorrect_lower=per(0L,"Lower"),incorrect_high=per(0L,"High"),
    interaction_p=p,adjusted_p=p.adjust(p,method="BH"),stringsAsFactors=FALSE)
  if(!is.null(cache_dir))saveRDS(list(S12=dat),cache)
  list(S12=dat)
}
