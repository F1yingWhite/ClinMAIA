# ab_tables() returns a named list of the requested confidence and decision-process tables.
# Tables S13-S15 use the S3 allocations in prep$allocation.
# For S15, prep$factor_order preserves the original ordering of random-effect levels.
# Tables S13 and S19 describe clinician confidence. S14 and S15 evaluate high-confidence errors.
# Tables S20 and S25 estimate retention and rescue. S26 and S27 assess AI performance and complementarity.
# The confidence intervals for predictive values in S26 use the Wilson method.
# Retain numerical precision for point estimates, standard errors and P values.

# For S20 and S25, fit separate models for correct and incorrect AI advice.
# Change the order of the fixed effects to put the grouping variable of interest first in each analysis.
ab_process_compact <- function(aided,cores=1L,cache_dir=NULL) {
  vars <- c("outcome","ai_correct","correct_itt","doctor_id","case_id","center_id",
            "rank","resource_level","period","case_set")
  h <- aided[,vars,drop=FALSE]
  if(!is.null(cache_dir)){
    f <- tempfile()
    saveRDS(list(deparse(body(sys.function())),h,R.version.string,lapply(c("lme4","emmeans","Matrix"),packageVersion)),f,compress=FALSE,version=2L)
    cache_dir <- file.path(cache_dir,"process",as.character(tools::md5sum(f)))
    unlink(f)
    dir.create(cache_dir,showWarnings=FALSE,recursive=TRUE)
  }
  jobs <- expand.grid(state=c(1L,0L),outcome=unique(h$outcome),stringsAsFactors=FALSE)
  fit1 <- function(j) {
    no <- jobs$outcome[j]; state <- jobs$state[j]
    if(!is.null(cache_dir)){
      cache <- file.path(cache_dir,paste0(no,"_",state,".rds"))
      if(file.exists(cache))return(readRDS(cache))
    }
    z <- droplevels(h[h$outcome==no & h$ai_correct==state,])
    # A correct final answer retains correct AI advice or rescues an incorrect AI recommendation.
    varies <- function(x)length(unique(x))>1L
    stopifnot(nrow(z)>=60, varies(z$correct_itt),varies(z$rank),varies(z$resource_level))
    terms <- c("period","case_set")
    fixed <- terms[vapply(z[terms],varies,logical(1))]
    random <- c(if(varies(z$center_id))"(1|center_id)", "(1|doctor_id)", "(1|case_id)")
    fit <- function(fx) {
      f <- as.formula(paste("correct_itt ~",paste(c(fx,random),collapse=" + ")))
      lme4::glmer(f,data=z,family=binomial(),na.action=na.omit,
        control=lme4::glmerControl(optimizer="bobyqa",optCtrl=list(maxfun=2e5),check.conv.singular="ignore"))
    }
    get_one <- function(by,adjust) {
      m0 <- fit(c(fixed,adjust))
      m1 <- fit(c(by,fixed,adjust))
      p <- as.numeric(stats::anova(m0,m1,test="Chisq")$'Pr(>Chisq)'[2])
      s <- as.data.frame(emmeans::emmeans(m1,as.formula(paste("~",by)),data=z,type="response"))
      data.frame(outcome=no,process=state,p=p,g=as.character(s[[by]]),
        prob=s$prob,lower=s$asymp.LCL,upper=s$asymp.UCL,stringsAsFactors=FALSE)
    }
    value <- list(S20=get_one("rank","resource_level"),S25=get_one("resource_level","rank"))
    if(!is.null(cache_dir))saveRDS(value,cache)
    value
  }
  ii <- seq_len(nrow(jobs))
  if(.Platform$OS.type=="windows")cores <- 1L
  out <- if(cores>1L) parallel::mclapply(ii,fit1,mc.cores=cores,mc.preschedule=FALSE) else lapply(ii,fit1)
  if(any(!vapply(out,is.list,logical(1))))stop("One or more models for Tables S20 and S25 failed.")
  combine <- function(nm) {
    r <- do.call(rbind,lapply(out,"[[",nm))
    r$q <- ave(r$p,r$process,FUN=function(x)p.adjust(x,"BH"))
    r
  }
  list(S20=combine("S20"),S25=combine("S25"))
}

# S15 estimates the effect of assistance at each threshold and adjusts P values within each threshold.
ab_cutoff_compact <- function(confident,cores=1L,cache_dir=NULL) {
  h <- confident[,c("outcome","correct_itt","confidence_valid","doctor_id","case_id",
                    "ai","rank","unit","period","case_set")]
  if(!is.null(cache_dir)){
    f <- tempfile()
    saveRDS(list(deparse(body(sys.function())),h,R.version.string,lapply(c("lme4","Matrix"),packageVersion)),f,compress=FALSE,version=2L)
    cache_dir <- file.path(cache_dir,"cutoff",as.character(tools::md5sum(f)))
    unlink(f);dir.create(cache_dir,showWarnings=FALSE,recursive=TRUE)
  }
  jobs <- expand.grid(cutoff=c(70,80,90),outcome=unique(h$outcome),stringsAsFactors=FALSE)
  fit1 <- function(j) {
    no <- jobs$outcome[j]; k <- jobs$cutoff[j]
    if(!is.null(cache_dir)){
      cache <- file.path(cache_dir,paste0(no,"_",k,".rds"))
      if(file.exists(cache))return(readRDS(cache))
    }
    z <- droplevels(h[h$outcome==no,])
    z$err <- as.integer(z$correct_itt==0L & z$confidence_valid>=k)
    vars <- c("period","case_set","rank","unit")
    vars <- vars[vapply(z[vars],function(x)length(unique(x))>1L,logical(1))]
    f <- as.formula(paste("err~",paste(c("ai",vars,"(1|doctor_id)","(1|case_id)"),collapse="+")))
    m <- lme4::glmer(f,data=z,family=binomial(),na.action=na.omit,
         control=lme4::glmerControl(optimizer="bobyqa",optCtrl=list(maxfun=2e5),check.conv.singular="ignore"))
    b <- unname(lme4::fixef(m)["aiAI"])
    se <- sqrt(as.matrix(vcov(m))["aiAI","aiAI"])
    # Use the delta method for the standard error on the OR scale. Test the log odds ratio.
    value <- data.frame(outcome=no,confidence_cutoff=k,estimate=exp(b),
      lower=exp(b-qnorm(.975)*se),upper=exp(b+qnorm(.975)*se),std.error=se*exp(b),
      statistic=b/se,p.value=2*pnorm(-abs(b/se)),stringsAsFactors=FALSE)
    if(!is.null(cache_dir))saveRDS(value,cache)
    value
  }
  ii <- seq_len(nrow(jobs))
  if(.Platform$OS.type=="windows")cores <- 1L
  out <- if(cores>1L) parallel::mclapply(ii,fit1,mc.cores=cores,mc.preschedule=FALSE) else lapply(ii,fit1)
  if(any(!vapply(out,is.data.frame,logical(1))))stop("One or more models for Table S15 failed.")
  r <- do.call(rbind,out)
  r$p_fdr <- ave(r$p.value,r$confidence_cutoff,FUN=function(x)p.adjust(x,"BH"))
  r
}

# Build Tables S13-S15, S19, S20 and S25-S27 from the prepared trial data.
# Keep the table-specific task abbreviations used in S25 and S27.
ab_tables <- function(prep,cores=1L,cache_dir=NULL,tables=c(13:15,19,20,25:27)) {
  result <- list()
  require_table <- function(...) any(c(...) %in% tables)
  previous <- options(contrasts=c("contr.treatment","contr.poly"))
  on.exit(options(previous),add=TRUE)
  stopifnot(requireNamespace("lme4",quietly=TRUE),requireNamespace("emmeans",quietly=TRUE))
  dat <- prep$classification_data
  alloc <- prep$allocation
  if(require_table(13:15) && is.null(alloc))stop("Provide the S3 allocation by specialty and centre in prep$allocation.")
  ep <- c(early_onset_preeclampsia="Early-onset pre-eclampsia",
          new_onset_gestational_hypertension="Gestational hypertension",
          spontaneous_preterm_birth_before_37w="Spontaneous preterm birth",
          high_risk_pregnancy="High-risk pregnancy associated with fetal structural anomalies",
          vbac_success="Successful vaginal birth after caesarean",
          intraoperative_hemorrhage_gt_1000ml="Major intraoperative haemorrhage (≥1,000 mL)",
          neonatal_asphyxia="Neonatal asphyxia",
          positive_pressure_ventilation="Positive-pressure ventilation at birth")
  task <- setNames(c("EOPE-GH-P","EOPE-GH-P","sPTB-P","FSA-PR-P","VBAC-P","PP-MIH-P","NEA-PPV-P","NEA-PPV-P"),names(ep))
  rank_text <- c(J="Junior",M="Intermediate",H="Senior")
  reg_text <- c(Higher_resource="Non-western regions of China",Resource_limited="Western regions of China")
  # Set the order explicitly so the descriptive tables do not depend on locale-specific collation.
  desc <- names(ep)[c(6,5,7,8,1,2,4,3)]
  stopifnot(setequal(names(ep),unique(dat$outcome)))
  tx <- function(k)unname(ep[k])
  tn <- function(k)unname(task[k])
  ci <- function(a,b)sprintf("(%.3f, %.3f)",a,b)
  bind <- function(items) {x <- do.call(rbind,items);rownames(x) <- NULL;x}
  # S13-S15 report centres and clinicians from the design, then unique cases for each outcome.
  design <- function(o) {
    specialty <- switch(tn(o),"NEA-PPV-P"="Neonatology","FSA-PR-P"="Prenatal diagnosis","General obstetrics")
    a <- alloc[alloc$specialty==specialty,]
    stopifnot(nrow(a)>0L,!anyDuplicated(a$centre))
    data.frame(n_centres=nrow(a),n_clinicians=sum(a$clinicians),n_cases=length(unique(dat$case_id[dat$outcome==o])))
  }
  # Include determinate responses with valid clinician confidence scores.
  if(require_table(13:15,19)) cbase <- dat[dat$answer_cat %in% c("yes","no") & is.finite(dat$confidence_valid),]
  if(require_table(13,14,19)) {
    groups <- expand.grid(arm=c("NoAI","AI"),o=desc,stringsAsFactors=FALSE)
    confidence <- function(v) {
      p <- v$confidence_valid/100
      y <- v$correct_itt
      n1 <- sum(y==1L);n0 <- sum(y==0L)
      stopifnot(length(y)>=50,n1>0,n0>0)
      # Use mean ranks for ties and ten equal-width bins for ECE. Include probability 1 in the last bin.
      auc <- (sum(rank(p,ties.method="average")[y==1L])-n1*(n1+1)/2)/(n1*n0)
      bins <- pmin(floor(p*10)+1L,10L)
      ece <- sum(abs(rowsum(p-y,bins)))/length(y)
      lp <- qlogis(pmin(pmax(p,1e-4),1-1e-4))
      intercept <- unname(coef(glm(y~1+offset(lp),family=binomial()))[1])
      slope <- unname(coef(glm(y~lp,family=binomial()))[2])
      err <- y==0L & v$confidence_valid>=80
      data.frame(accuracy=mean(y),mean_confidence=mean(p),confidence_accuracy_gap=mean(p)-mean(y),
                 brier_choice_confidence=mean((p-y)^2),ece10=ece,confidence_discrimination_auc=auc,
                 high_confidence_error_rate=mean(err),n_high_confidence_errors=sum(err),
                 calibration_intercept=intercept,calibration_slope=slope)
    }
    conf <- lapply(seq_len(nrow(groups)),function(i){
      o <- groups$o[i]; arm <- groups$arm[i]
      z <- cbase[cbase$outcome==o & cbase$ai==arm,,drop=FALSE]
      id <- data.frame(task_name=tn(o),outcome=tx(o),ai=if(arm=="AI")"Yes" else "No")
      if(require_table(13,14)) info <- design(o)
      values <- list()
      if(require_table(13)) values$S13 <- cbind(id,confidence(z),info)
      if(require_table(14)) values$S14 <- bind(lapply(c(70,80,90),function(k){
        err <- z$correct_itt==0L & z$confidence_valid>=k
        cbind(id,data.frame(confidence_cutoff=k,n_high_confidence_errors=sum(err),
                             high_confidence_error_rate=mean(err)),info)
      }))
      if(require_table(19)) values$S19 <- bind(lapply(names(rank_text),function(g)
        cbind(id,rank=unname(rank_text[g]),confidence(z[z$rank==g,]))))
      values
    })
    collect <- function(k)bind(lapply(conf,"[[",k))
    for(nm in names(conf[[1]]))result[[nm]] <- collect(nm)
  }
  if(require_table(15)) {
    # Sorting pseudonyms can change the order of random-effect columns and numerical standard errors.
    # Use the stored ordering of pseudonymous levels for these sensitivity models.
    if(!is.null(prep$factor_order)) {
      cbase$doctor_id <- factor(cbase$doctor_id,levels=prep$factor_order$doctor)
      cbase$case_id <- factor(cbase$case_id,levels=prep$factor_order$case)
      stopifnot(!anyNA(cbase$doctor_id),!anyNA(cbase$case_id))
    }
    r <- ab_cutoff_compact(cbase,cores,cache_dir)
    result$S15 <- cbind(data.frame(task_name=tn(r$outcome),outcome=sub("≥",">=",tx(r$outcome),fixed=TRUE),
      confidence_cutoff=r$confidence_cutoff,estimate=r$estimate,CI=ci(r$lower,r$upper),
      std.error=r$std.error,statistic=r$statistic,p.value=r$p.value,p_fdr=r$p_fdr),
      bind(lapply(r$outcome,design)))
  }
  # Use assisted readings with a matched AI prediction and concordant reference answers.
  if(require_table(20,25,27)) h <- dat[dat$ai=="AI" & !is.na(dat$ai_correct) & dat$truth_cat==dat$ai_truth_cat,]
  if(require_table(20,25)) ps <- ab_process_compact(h,cores,cache_dir)
  process <- function(z)ifelse(z==1L,"Retention of correct AI advice","Rescue of incorrect AI advice")
  if(require_table(20)) {
    r <- ps$S20
    result$S20 <- data.frame(task_name=tn(r$outcome),outcome=sub("≥",">=",tx(r$outcome),fixed=TRUE),
      process=process(r$process),omnibus_p=r$p,rank=unname(rank_text[r$g]),
      adjusted_probability=r$prob,CI=ci(r$lower,r$upper),omnibus_p_fdr=r$q)
  }
  if(require_table(25)) {
    r <- ps$S25
    result$S25 <- data.frame(task_name=sub("^EOPE-GH-P$","EOPE-P",tn(r$outcome)),
      outcome=sub("≥",">=",tx(r$outcome),fixed=TRUE),process=process(r$process),
      omnibus_p=r$p,rank="/",adjusted_probability=r$prob,CI=ci(r$lower,r$upper),
      resource_level=unname(reg_text[r$g]),omnibus_p_fdr=r$q)
  }
  if(require_table(26)) {
    # Count each AI prediction once per case and outcome, regardless of the number of clinicians.
    # Use Wilson intervals for accuracy, sensitivity, specificity, PPV and NPV.
    ai <- prep$ai_case_predictions
    stopifnot(!anyDuplicated(ai[c("task_id","patient_id","outcome")]))
    wilson <- function(x,n) {
      if(n==0L)return("/")
      z <- qnorm(.975); p <- x/n
      den <- 1+z^2/n; mid <- (p+z^2/(2*n))/den
      half <- z*sqrt(p*(1-p)/n+z^2/(4*n^2))/den
      ci(max(0,mid-half),min(1,mid+half))
    }
    pm <- prep$PRIMARY_CLASSIFICATION_METRICS
    result$S26 <- bind(lapply(names(ep),function(o){
      a <- ai[ai$outcome==o & ai$ai_truth_cat %in% c("yes","no"),]
      pos <- a$ai_truth_cat=="yes"
      yes <- a$ai_answer_cat %in% "yes"; no <- a$ai_answer_cat %in% "no"
      tp <- sum(pos & yes);fn <- sum(pos & no);tn <- sum(!pos & no);fp <- sum(!pos & yes)
      stopifnot(nrow(a)>0L,all(c(tp+fn,tn+fp,tp+fp,tn+fn)>0L))
      n_det <- tp+fn+tn+fp
      sens <- tp/(tp+fn);spec <- tn/(tn+fp);ppv <- tp/(tp+fp);npv <- tn/(tn+fn)
      f1 <- 2*ppv*sens/(ppv+sens); neg <- 2*npv*spec/(npv+spec)
      metric <- pm$primary_metric[match(o,pm$outcome)]
      data.frame(task_name=tn(o),outcome=tx(o),
                 primary_metric=if(metric=="accuracy_overall")"Overall accuracy" else "Overall sensitivity",
                 accuracy=(tp+tn)/n_det,accuracy_ci=wilson(tp+tn,n_det),
                 sensitivity=sens,sensitivity_ci=wilson(tp,tp+fn),
                 specificity=spec,specificity_ci=wilson(tn,tn+fp),
                 ppv=ppv,ppv_ci=wilson(tp,tp+fp),npv=npv,npv_ci=wilson(tn,tn+fn),
                 f1=f1,macro_f1=mean(c(f1,neg),na.rm=TRUE),balanced_accuracy=(sens+spec)/2,
                 coverage=mean(yes|no),unable_rate=mean(a$ai_answer_cat %in% "unable"))
    }))
  }
  if(require_table(27)) {
    # S27 describes the joint correctness of the AI and the clinician across assisted readings.
    summary27 <- function(x,scope,level,o=NULL,rank="/",resource="/") {
      a <- x$ai_correct==1L; d <- x$correct_itt==1L
      stopifnot(length(d)>0L)
      taskname <- if(is.null(o))"/" else sub("^(VBAC|sPTB)-P$","\\1",tn(o))
      data.frame(scope=scope,level=level,AI_accuracy=mean(a),final_human_accuracy=mean(d),
        potential_oracle_accuracy=mean(a|d),conversion_gap=mean((a|d)-d),
        both_correct=mean(a&d),AI_only_correct=mean(a&!d),human_only_correct=mean(!a&d),
        both_wrong=mean(!a&!d),task_name=taskname,outcome=if(is.null(o))"/" else tx(o),
        rank=rank,resource_level=resource)
    }
    result$S27 <- rbind(summary27(h,"Overall","All"),
      bind(lapply(desc,function(o)summary27(h[h$outcome==o,],"Task and outcome",tx(o),o))),
      bind(lapply(desc,function(o)bind(lapply(names(rank_text),function(g) {
        v <- unname(rank_text[g])
        summary27(h[h$outcome==o & h$rank==g,],"Task rank",v,o,rank=v)
      })))),
      bind(lapply(desc,function(o)bind(lapply(names(reg_text),function(g) {
        v <- unname(reg_text[g])
        summary27(h[h$outcome==o & h$resource_level==g,],"Task region",v,o,resource=v)
      })))))
  }
  ids <- paste0("S",c(13:15,19,20,25:27))
  result[intersect(ids,names(result))]
}
