# 3. Figure 5 crossover models and an independent growth check ----------------
# Fit the classification, growth, timing and subgroup models to individual responses.
# The coverage and determinate-accuracy contrasts follow the gain decomposition.
# Export marginal means, contrasts and model diagnostics.
# Stop on fitting errors without substituting estimates.
#
# Example  z <- fig5_models(prep, cache_dir="model_cache", cores=4)
# Requires lme4, emmeans and the standard R packages parallel, tools, stats and utils.
fig5_models <- function(d, cache_dir=NULL, cores=1L) {
  packages <- c("lme4","emmeans")
  for (pkg in packages) if (!requireNamespace(pkg,quietly=TRUE)) stop("Missing R package ", pkg)
  previous <- options(contrasts=c("contr.treatment","contr.poly"))
  on.exit(options(previous),add=TRUE)

  # Use deduplicated responses across panels and one timing record per interpretation.
  if (is.data.frame(d)) {
    a <- as.data.frame(d)
    b <- a[a$task_id!="HVA-04" & a$truth_cat %in% c("yes","no"),]
    g <- a[a$task_id=="HVA-04",]
    t0 <- a[!duplicated(a[,c("doctor_id","task_id","case_id","ai")]),]
    tm <- t0[is.finite(t0$time_sec) & t0$time_sec>=0.001 & t0$time_sec<=600,]
    tm$log_time <- log(tm$time_sec)
  } else {
    b <- as.data.frame(d$classification_data)
    g <- as.data.frame(d$growth_data)
    tm <- as.data.frame(d$time_data)
  }
  tasks <- setNames(c("EOPE-GH-P","sPTB-P","FSA-PR-P","FGT-P","VBAC-P","PP-MIH-P","NEA-PPV-P"),
                    sprintf("HVA-%02d",1:7))
  ep <- c(early_onset_preeclampsia="EOPE-P",new_onset_gestational_hypertension="GH-P",
          spontaneous_preterm_birth_before_37w="sPTB-P",high_risk_pregnancy="FSA-PR-P",
          vbac_success="VBAC-P",intraoperative_hemorrhage_gt_1000ml="PP-MIH-P",
          neonatal_asphyxia="NEA-P",positive_pressure_ventilation="PPV-P")
  growth <- c(overall_5_indices="Overall",bpd_percentile="BPD",hc_percentile="HC",
              ac_percentile="AC",fl_percentile="FL",efw_percentile="EFW")
  primary <- setNames(ifelse(ep=="VBAC-P","accuracy_overall","sensitivity_overall"),names(ep))
  if (!is.data.frame(d) && !is.null(d$PRIMARY_CLASSIFICATION_METRICS)) {
    pm <- d$PRIMARY_CLASSIFICATION_METRICS
    primary <- setNames(as.character(pm$primary_metric[match(names(ep),pm$outcome)]),names(ep))
  }
  age <- c(J="Junior",M="Intermediate",H="Senior")
  region <- c(Higher_resource="Non-western",Resource_limited="Western")
  check_cols <- function(df,cols) {
    miss <- setdiff(cols,names(df))
    if (length(miss)) stop("Missing analysis columns ",paste(miss,collapse=", "))
    df[,cols,drop=FALSE]
  }
  design <- c("task_id","doctor_id","case_id","ai","period","case_set","unit","rank")
  strata <- c("center_id","resource_level","work_years5_c")
  b <- check_cols(b,c(design,strata,"outcome","truth_cat","answer_cat","correct_itt",
                       "correct_determinate","pred_yes","pred_no","unable"))
  g <- check_cols(g,c(design,"outcome","doctor_case_id","abs_error"))
  tm <- check_cols(tm,c(design,strata,"log_time"))
  stopifnot(all(names(ep) %in% b$outcome),all(names(growth)[-1] %in% g$outcome),
            all(names(tasks) %in% tm$task_id),!anyNA(primary))
  if (anyDuplicated(tm[,c("doctor_id","task_id","case_id","ai")]))
    stop("Timing data must contain one row per interpretation.")

  # Fit five metrics per classification outcome and two interactions for each primary metric.
  binary_y <- c(accuracy_overall="correct_itt",sensitivity_overall="pred_yes",
                specificity_overall="pred_no",unable_rate="unable",
                accuracy_determinate="correct_determinate")
  jobs <- list()
  add <- function(kind,id,endpoint,metric,y,mode="main") {
    jobs[[length(jobs)+1L]] <<- list(kind=kind,id=id,endpoint=unname(endpoint),
                                    metric=unname(metric),y=unname(y),mode=mode)
  }
  for (id in names(ep)) {
    for (m in names(binary_y)) add("binary",id,ep[id],m,binary_y[m])
    for (mode in c("rank","region"))
      add("binary",id,ep[id],primary[id],binary_y[primary[id]],mode)
  }
  for (id in names(growth)) add("growth",id,growth[id],"mae","abs_error")
  for (id in names(tasks)) for (mode in c("main","rank","region"))
    add("time",id,tasks[id],"log_time","log_time",mode)

  # Changes to data, function body or software versions invalidate cached fits.
  if (!is.null(cache_dir)) {
    tmp <- tempfile()
    versions <- vapply(c(packages,"Matrix"),function(z) as.character(utils::packageVersion(z)),"")
    saveRDS(list(b,g,tm,jobs,R.version.string,versions,body(sys.function())),tmp,compress=FALSE)
    cache_dir <- file.path(cache_dir,unname(tools::md5sum(tmp)))
    unlink(tmp)
    dir.create(cache_dir,showWarnings=FALSE,recursive=TRUE)
    if (!dir.exists(cache_dir)) stop("Cannot create the model cache directory.")
  }

  run_model <- function(job) {
    id <- job$id
    mode <- job$mode
    metric <- job$metric
    binary <- job$kind=="binary"
    joint <- id=="overall_5_indices"
    if (binary) {
      z <- b[b$outcome==id,,drop=FALSE]
      if (metric=="sensitivity_overall") z <- z[z$truth_cat=="yes",]
      if (metric=="specificity_overall") z <- z[z$truth_cat=="no",]
      if (metric=="accuracy_determinate") z <- z[z$answer_cat %in% c("yes","no"),]
    } else if (job$kind=="growth") {
      z <- if (joint) g else g[g$outcome==id,,drop=FALSE]
    } else {
      z <- tm[tm$task_id==id,,drop=FALSE]
    }
    if (mode=="region") z <- z[!is.na(z$resource_level) & is.finite(z$work_years5_c),]
    z <- droplevels(z)
    z$ai <- factor(z$ai,levels=c("NoAI","AI"))
    z$rank <- factor(z$rank,levels=names(age))
    if (mode=="region") z$resource_level <- factor(z$resource_level,levels=names(region))
    if (joint) z$outcome <- factor(z$outcome)
    stopifnot(length(unique(z$task_id))==1L)
    task <- unname(tasks[as.character(z$task_id[1])])
    varies <- function(x) length(unique(x[!is.na(x)]))>1L

    # Adjust for period, case set, centre and rank, with crossed clinician and case intercepts.
    # Panel h adds the rank interaction. Panel i uses region, years of work and a centre intercept.
    terms <- if (mode=="region") c("period","case_set") else c("ai","period","case_set","unit","rank")
    terms <- terms[vapply(z[,terms,drop=FALSE],varies,logical(1))]
    rand <- c("(1|doctor_id)","(1|case_id)")
    if (mode=="rank") terms <- c(terms,"ai:rank")
    if (mode=="region") {
      terms <- c("ai * resource_level","work_years5_c",terms)
      if (varies(z$center_id)) rand <- c("(1|center_id)",rand)
    }
    if (joint) {
      # Adjust for growth index and add a random intercept for each clinician–case pair.
      terms <- c(terms,"outcome")
      rand <- c(rand,"(1|doctor_case_id)")
    }
    formula_text <- paste(job$y,"~",paste(c(terms,rand),collapse=" + "))
    f <- as.formula(formula_text)
    if (!varies(z[[job$y]])) stop("The dependent variable has no variation.")
    control_args <- list(optimizer="bobyqa",optCtrl=list(maxfun=2e5),check.conv.singular="ignore")
    fit <- if (binary) {
      lme4::glmer(f,data=z,family=binomial(),na.action=na.omit,
                  control=do.call(lme4::glmerControl,control_args))
    } else {
      lme4::lmer(f,data=z,REML=FALSE,na.action=na.omit,
                 control=do.call(lme4::lmerControl,control_args))
    }

    # Estimate marginal means on the fixed-effect grid and contrast AI minus NoAI on the response scale.
    # For log time, exponentiate the contrast to obtain the time ratio.
    specs <- switch(mode,main= ~ ai,rank= ~ ai | rank,region= ~ ai | resource_level)
    em <- suppressMessages(emmeans::emmeans(fit,specs,data=z,lmer.df="asymptotic"))
    means <- as.data.frame(summary(em,type="response",infer=c(TRUE,FALSE)))
    rg <- if (binary) emmeans::regrid(em,transform="response") else em
    contrast <- as.data.frame(summary(emmeans::contrast(rg,method=list(AI_minus_NoAI=c(-1,1))),
                                      infer=c(TRUE,TRUE)))
    field <- function(tbl,choices) {
      k <- intersect(choices,names(tbl))
      if (!length(k)) stop("Missing emmeans field ",paste(choices,collapse=" / "))
      as.numeric(tbl[[k[1L]]])
    }
    lo <- function(tab) field(tab,c("asymp.LCL","lower.CL"))
    hi <- function(tab) field(tab,c("asymp.UCL","upper.CL"))
    groups <- function(tab) switch(mode,main=rep("Overall",nrow(tab)),
            rank=unname(age[as.character(tab$rank)]),
            region=unname(region[as.character(tab$resource_level)]))
    values <- field(means,c("prob","response","emmean"))
    key <- paste(groups(means),means$ai)
    gr <- groups(contrast)
    i0 <- match(paste(gr,"NoAI"),key)
    i1 <- match(paste(gr,"AI"),key)
    stopifnot(!anyNA(c(gr,i0,i1)),all(is.finite(values)),all(is.finite(contrast$estimate)))
    eff <- data.frame(kind=job$kind,task=task,outcome=id,endpoint=job$endpoint,metric=metric,
                      model=mode,group=gr,NoAI=values[i0],AI=values[i1],
                      effect=contrast$estimate,se=contrast$SE,lower=lo(contrast),
                      upper=hi(contrast),p=contrast$p.value,stringsAsFactors=FALSE)
    # Use the aiAI coefficient and its Wald interval for the overall time effect.
    if (job$kind=="time" && mode=="main") {
      est <- unname(lme4::fixef(fit)["aiAI"])
      se <- sqrt(as.matrix(stats::vcov(fit))["aiAI","aiAI"])
      eff$effect <- est
      eff$se <- se
      eff$lower <- est - qnorm(0.975)*se
      eff$upper <- est + qnorm(0.975)*se
      eff$p <- 2*pnorm(-abs(est/se))
    }
    marg <- data.frame(kind=job$kind,task=task,outcome=id,endpoint=job$endpoint,metric=metric,
                       model=mode,group=groups(means),ai=as.character(means$ai),
                       adjusted_estimate=values,conf_low=lo(means),conf_high=hi(means),
                       stringsAsFactors=FALSE)
    cv <- fit@optinfo$conv
    msg <- paste(cv$lme4$messages,collapse=" | ")
    dg <- data.frame(kind=job$kind,task=task,outcome=id,metric=metric,model=mode,
                     n=stats::nobs(fit),formula=formula_text,
                     converged=(!nzchar(msg) && isTRUE(cv$opt==0)),
                     singular=lme4::isSingular(fit,tol=1e-4),message=msg,stringsAsFactors=FALSE)
    list(marg=marg,eff=eff,dg=dg)
  }

  run_one <- function(job) {
    key <- paste(job$kind,job$id,job$metric,job$mode,sep="__")
    tryCatch({
      if (!is.null(cache_dir)) {
        target <- file.path(cache_dir,paste0(key,".rds"))
        if (file.exists(target)) return(readRDS(target))
      }
      message("  ",key)
      res <- run_model(job)
      if (!is.null(cache_dir)) {
        tf <- tempfile(tmpdir=cache_dir)
        saveRDS(res,tf)
        if (!file.rename(tf,target)) stop("Could not write to the model cache.")
      }
      res
    },error=function(e) list(error=paste(key,conditionMessage(e))))
  }
  cores <- max(1L,min(length(jobs),as.integer(cores)))
  if (.Platform$OS.type=="windows") cores <- 1L
  z <- if (cores>1L) parallel::mclapply(jobs,run_one,mc.cores=cores,mc.preschedule=FALSE) else lapply(jobs,run_one)
  bad <- vapply(z,function(a) !is.list(a) || !is.null(a$error) || is.null(a$eff),logical(1))
  if (any(bad)) stop("Model fitting failed for the following models. No values were substituted.\n",
                     paste(vapply(z[bad],function(a) if(is.list(a)) a$error else as.character(a),""),collapse="\n"))
  collect <- function(field) do.call(rbind,lapply(z,"[[",field))
  eff <- collect("eff")
  marg <- collect("marg")
  diagnostics <- collect("dg")

  # Prepare plot inputs at full precision. Round only when plotting.
  bars <- function(tbl,k,src) data.frame(endpoint=tbl$endpoint,NoAI=k*tbl$NoAI,AI=k*tbl$AI,
                                       change=k*tbl$effect,source=src)
  bm <- subset(eff,kind=="binary" & model=="main")
  bt <- subset(bm,metric!="accuracy_determinate")
  B_binary <- bars(bt,100,"GLMM_emmeans")
  B_binary$metric <- bt$metric
  B_binary <- B_binary[,c("endpoint","metric","NoAI","AI","change","source")]
  B_growth <- bars(subset(eff,kind=="growth"),1,"LMM_emmeans")
  # Adjusted response coverage equals one minus the modelled unable rate.
  coverage <- subset(bm,metric=="unable_rate")
  acc <- subset(bm,metric=="accuracy_determinate")
  C_heatmap <- data.frame(endpoint=coverage$endpoint,coverage=-100*coverage$effect,
                          determinate_accuracy=100*acc$effect[match(coverage$endpoint,acc$endpoint)])
  rr <- subset(eff,kind=="binary" & model!="main")
  HI_radar <- data.frame(panel=ifelse(rr$model=="rank","h","i"),endpoint=rr$endpoint,
                         group=rr$group,gain=100*rr$effect,source="GLMM_emmeans")

  # Time saved equals 100 * (1 - time ratio). Reverse the interval endpoints.
  # Apply BH over seven tasks overall and within each rank. Regional strata use raw P values.
  tt <- subset(eff,kind=="time")
  tt$q <- NA_real_
  for (k in unique(tt$group[tt$model!="region"])) {
    i <- tt$group==k
    tt$q[i] <- p.adjust(tt$p[i],method="BH")
  }
  tt$ratio <- exp(tt$effect)
  tt$ratio_lower <- exp(tt$lower)
  tt$ratio_upper <- exp(tt$upper)
  tt$saving <- 100*(1-tt$ratio)
  tt$saving_lower <- 100*(1-tt$ratio_upper)
  tt$saving_upper <- 100*(1-tt$ratio_lower)
  tt$ns <- as.integer(ifelse(tt$model=="region",tt$p,tt$q)>=0.05)
  ts <- data.frame(task=tt$task,saving=tt$saving,lower=tt$saving_lower,upper=tt$saving_upper,ns=tt$ns)
  D_time <- ts[tt$model=="main",]
  HI_time <- data.frame(panel=ifelse(tt$model=="rank","h","i"),group=tt$group,ts,source="LMM_emmeans")
  HI_time <- HI_time[tt$model!="main",c("panel","task","group","saving","lower","upper","ns","source")]
  stopifnot(all(is.finite(C_heatmap$determinate_accuracy)),all(is.finite(ts$saving)),
            all(ts$lower<=ts$saving),all(ts$upper>=ts$saving),!anyNA(ts$ns))
  list(B_binary=B_binary,B_growth=B_growth,C_heatmap=C_heatmap,D_time=D_time,
       HI_radar=HI_radar,HI_time=HI_time,model_marginals=marg,model_contrasts=eff,
       model_time=tt,model_diagnostics=diagnostics)
}

# Independently check the five single-index absolute error differences for S7.
# This check follows the continuous-outcome growth model.
# The fixed effects omit unit and rank. Figure 5b uses separate model estimates.
fig5_growth_check <- function(prep) {
  previous <- options(contrasts=c("contr.treatment","contr.poly"))
  on.exit(options(previous),add=TRUE)
  a <- as.data.frame(prep$growth_valid)
  a$ai <- factor(a$ai,levels=c("NoAI","AI"))
  rows <- lapply(split(a,a$outcome,drop=TRUE),function(z) {
    z <- droplevels(z)
    z$abs_error_ext <- abs(z$answer_num-z$truth_num)
    f <- abs_error_ext ~ ai + period + case_set + (1|doctor_id) + (1|case_id)
    fit <- lme4::lmer(f,data=z,REML=FALSE)
    effect <- unname(lme4::fixef(fit)["aiAI"])
    se <- sqrt(as.matrix(stats::vcov(fit))["aiAI","aiAI"])
    em <- as.data.frame(emmeans::emmeans(fit,~ai,data=z,lmer.df="asymptotic"))
    data.frame(outcome=as.character(z$outcome[1]),metric="mae",n=stats::nobs(fit),
               NoAI=em$emmean[em$ai=="NoAI"],AI=em$emmean[em$ai=="AI"],
               change=effect,se=se,lower=effect-1.96*se,upper=effect+1.96*se,
               p=2*pnorm(-abs(effect/se)),source="S7_LMM_period_case_set",
               stringsAsFactors=FALSE)
  })
  do.call(rbind,rows)
}

# 4. Descriptive analyses -----------------------------------------------------
# Figure 5e–g and the lower sections of panels h and i.
# Use the prepared classification records and case-level AI confidence.
# These summaries cover joint performance, uptake and clinician calibration.
# Calculate curves and percentages directly from observed responses.
# Require complete confidence records for all classification outcomes.
decision_panels <- function(prep, confidence_path = "confidence.csv",
                            g_bins = 10L, uptake_before_dedup = TRUE) {
  ep <- c(early_onset_preeclampsia="EOPE-P",
          new_onset_gestational_hypertension="GH-P",
          spontaneous_preterm_birth_before_37w="sPTB-P",
          high_risk_pregnancy="FSA-PR-P", vbac_success="VBAC-P",
          intraoperative_hemorrhage_gt_1000ml="PP-MIH-P",
          neonatal_asphyxia="NEA-P", positive_pressure_ventilation="PPV-P")
  ends <- unname(ep)
  bind <- function(x) {d <- do.call(rbind,x); rownames(d) <- NULL; d}
  percent <- function(x,n) ifelse(n>0,100*x/n,NA_real_)
  rows <- function(x) {
    x <- as.data.frame(x,stringsAsFactors=FALSE)
    x$endpoint <- unname(ep[as.character(x$outcome)])
    x <- x[!is.na(x$endpoint),,drop=FALSE]
    stopifnot(setequal(x$endpoint,ends),all(x$correct_itt %in% 0:1),
              all(x$ai %in% c("NoAI","AI")))
    x
  }
  aided <- function(x) {
    x <- x[x$ai=="AI",,drop=FALSE]
    stopifnot(all(x$ai_correct %in% 0:1), all(x$ai_answer_cat %in% c("yes","no")),
              all(x$ai_correct == as.integer(x$ai_answer_cat==x$truth_cat)))
    x
  }
  d <- rows(prep$classification_data)
  a <- aided(d)

  # For panel e, tabulate the four joint outcomes for each matched assisted response.
  # Count invalid or unable answers as incorrect. Pool individual responses for Overall.
  counts <- bind(lapply(c("Overall",ends),function(z) {
    x <- if(z=="Overall")a else a[a$endpoint==z,,drop=FALSE]
    j <- 1L + 2L*(x$ai_correct==0) + (x$correct_itt==0)
    v <- tabulate(j,nbins=4L)
    stopifnot(sum(v)==nrow(x),nrow(x)>0)
    data.frame(endpoint=z,n=nrow(x),both_correct=v[1],AI_only=v[2],
               human_only=v[3],neither=v[4])
  }))
  stopifnot(counts$n[1]==sum(counts$n[-1]))
  E <- counts[setdiff(names(counts),"n")]
  E[-1] <- lapply(E[-1],percent,n=counts$n)

  # For panel f, the original uptake analysis used responses before the second deduplication.
  # Use AI confidence of at least 85% or an original categorical rating of high.
  u <- if(uptake_before_dedup) aided(rows(prep$classification_before_dedup)) else a
  # Match each outcome by task, pseudonymized case and outcome.
  # Use high85_check only to validate confidence strata derived from confidence.csv.
  cf <- read.csv(confidence_path,stringsAsFactors=FALSE,na.strings=c("","NA"),
                 colClasses="character",check.names=FALSE,fileEncoding="UTF-8")
  key <- function(v)paste(v$task_id,v$patient_id,v$outcome,sep="|")
  keys <- c("task_id","patient_id","outcome")
  stopifnot(all(c(keys,"ai_answer","truth_answer","ai_confidence_percent",
    "ai_confidence_original_category","high85_check","confidence_source") %in% names(cf)))
  if(anyNA(cf[keys]) || anyDuplicated(key(cf)) || !setequal(key(cf),key(u)))
    stop("AI confidence keys must be complete and unique by task, case and outcome.")
  numerical <- as.numeric(cf$ai_confidence_percent)
  is_num <- !is.na(cf$ai_confidence_percent)
  opinion <- tolower(trimws(cf$ai_confidence_original_category))
  if(any(is_num & (!is.finite(numerical) | numerical<0 | numerical>100)) ||
     any(!is_num & !opinion %in% c("low","medium","high")))
    stop("Missing or out-of-range AI confidence.")
  cf$high <- ifelse(is_num,numerical>=85,opinion=="high")
  if(anyNA(cf$high85_check) || !all(ifelse(cf$high,"High","Lower")==cf$high85_check))
    stop("Recomputed confidence strata disagree with the supplied table.")
  idx <- match(key(u),key(cf))
  stopifnot(!anyNA(idx),all(cf$ai_answer[idx]==u$ai_answer_cat),
            all(cf$truth_answer[idx]==u$truth_cat))
  u$high <- cf$high[idx]
  u$conf_source <- cf$confidence_source[idx]
  cf$endpoint <- unname(ep[cf$outcome])
  # Report cases and matched responses per outcome. Each response belongs to one stratum.
  F_match <- bind(lapply(ends,function(e) {
    ci <- cf$endpoint==e; ai <- u$endpoint==e
    data.frame(endpoint=e,n_cases=sum(ci),numeric_confidence=sum(ci & is_num),
               high_cases=sum(ci & cf$high),lower_cases=sum(ci & !cf$high),
               n_assisted=sum(ai),n_matched=sum(ai & !is.na(u$high)))
  }))
  stopifnot(all(F_match$n_cases==F_match$high_cases+F_match$lower_cases),
            all(F_match$n_matched==F_match$n_assisted))
  message("Panel 5f matched ",nrow(cf)," case–outcome records to ",nrow(u)," assisted responses.")
  # Count unable responses as non-adoption. Exclude other unrecognized answers from the denominator.
  u$adopted <- ifelse(u$answer_cat %in% c("yes","no"),as.integer(u$answer_cat==u$ai_answer_cat),
                      ifelse(u$answer_cat %in% "unable",0L,NA_integer_))
  cells <- c("correct_low","correct_high","incorrect_low","incorrect_high")
  u$cell <- cells[1L + 2L*(u$ai_correct==0L) + as.integer(u$high)]
  wilson <- function(events,n) {
    if(n==0L)return(c(NA_real_,NA_real_))
    z <- qnorm(.975);p <- events/n
    mid <- (p+z^2/(2*n))/(1+z^2/n)
    half <- z*sqrt(p*(1-p)/n+z^2/(4*n^2))/(1+z^2/n)
    c(max(0,mid-half),min(1,mid+half))
  }
  fc <- bind(lapply(ends,function(z){
    v <- u[u$endpoint==z,,drop=FALSE]
    bind(lapply(cells,function(k) {
      y <- v$adopted[v$cell==k]
      n <- sum(!is.na(y)); events <- sum(y,na.rm=TRUE)
      ci <- wilson(events,n)
      data.frame(endpoint=z,cell=k,source=paste(sort(unique(v$conf_source)),collapse="+"),
                 n=n,events=events,estimate=if(n>0)events/n else NA_real_,lower=ci[1],upper=ci[2])
    }))
  }))
  Fplot <- data.frame(endpoint=ends)
  for(k in cells)Fplot[[k]] <- 100*fc$estimate[fc$cell==k]
  # Empty cells retain missing uptake and interval estimates. Round only when plotting.

  F_changes <- data.frame(endpoint=Fplot$endpoint,
      correct_change_pp=Fplot$correct_high-Fplot$correct_low,
      incorrect_change_pp=Fplot$incorrect_high-Fplot$incorrect_low)
  stopifnot(sum(fc$n)==sum(!is.na(u$adopted)),sum(fc$events)==sum(u$adopted,na.rm=TRUE))
  # For panel g, compare confidence in the clinician’s chosen answer with observed correctness.
  # Return all occupied bins. Apply the n >= 30 display threshold only when plotting.
  dc <- d[d$answer_cat %in% c("yes","no") & is.finite(d$confidence_valid),,drop=FALSE]
  stopifnot(all(dc$confidence_valid>=0 & dc$confidence_valid<=100))
  summarize_bins <- function(groups){
    if(!groups %in% c(10L,6L))stop("g_bins must be 10 or 6.")
    # Six display bins pool values below 50%. ECE10 always uses the original ten bins.
    lower <- if(groups==10L) seq(0,90,10) else c(0,50,60,70,80,90)
    bins <- paste0(lower,"-",c(lower[-1]-1,100))
    bin <- bins[findInterval(dc$confidence_valid,lower)]
    g <- data.frame(endpoint=dc$endpoint,arm=as.character(dc$ai),bin=bin,
                    n=1,conf_sum=dc$confidence_valid,correct=dc$correct_itt)
    m <- aggregate(cbind(n,conf_sum,correct)~endpoint+arm+bin,g,sum)
    m <- m[order(match(m$endpoint,ends),m$arm,match(m$bin,bins)),]
    rownames(m) <- NULL
    data.frame(m[c("endpoint","arm","bin","n")],confidence=m$conf_sum/m$n,
               accuracy=percent(m$correct,m$n))
  }
  g10 <- summarize_bins(10L)
  G <- if(g_bins==10L)g10 else summarize_bins(g_bins)
  ec <- transform(g10,weighted_error=n*abs(confidence-accuracy)/100)
  ec <- aggregate(cbind(n,weighted_error)~endpoint+arm,ec,sum)
  ec <- data.frame(ec[c("endpoint","arm","n")],ECE10=ec$weighted_error/ec$n)
  stopifnot(sum(G$n)==nrow(dc),sum(g10$n)==nrow(dc))

  # Retention uses responses with a correct AI answer. Rescue uses those with an incorrect AI answer.
  # Group by J/M/H rank and regional resource category. Among determinate responses with valid
  # confidence, count errors with clinician confidence of at least 80% as high-confidence errors.
  rnk <- c(J="Junior",M="Intermediate",H="Senior")
  reg <- c(Higher_resource="Non-western",Resource_limited="Western")
  stopifnot(all(a$rank %in% names(rnk)),all(a$resource_level %in% names(reg)))
  group_counts <- function(sel,id,label) {
    v <- a[sel,,drop=FALSE]
    stopifnot(nrow(v)>0)
    row <- function(m,x) data.frame(panel=id,group=label,metric=m,
                                    n=length(x),events=sum(x),rate=100*mean(x))
    rbind(row("retained",v$correct_itt[v$ai_correct==1L]),
          row("rescued",v$correct_itt[v$ai_correct==0L]),
          row("unable",v$answer_cat %in% "unable"))
  }
  hc <- bind(lapply(names(rnk),function(k){
    w <- group_counts(a$rank==k,"h",unname(rnk[k]))
    high <- bind(lapply(c("NoAI","AI"),function(arm){
      y <- dc[dc$rank==k & dc$ai==arm,,drop=FALSE]
      err <- y$correct_itt==0 & y$confidence_valid>=80
      data.frame(panel="h",group=unname(rnk[k]),metric=paste0("error_",arm),
                 n=length(err),events=sum(err),rate=100*mean(err))
    }))
    rbind(w[w$metric!="unable",],high)
  }))
  ic <- bind(lapply(names(reg),function(k)group_counts(a$resource_level==k,"i",unname(reg[k]))))
  hi <- rbind(hc,ic)
  stopifnot(all(hi$n>0),!anyNA(hi$rate))
  Hplot <- unique(hi[c("panel","group")])
  for(m in c("retained","rescued","error_NoAI","error_AI","unable")) {
    x <- hi[hi$metric==m,]
    Hplot[[m]] <- x$rate[match(Hplot$group,x$group)]
  }
  rownames(Hplot) <- NULL
  list(E_joint=E,F_uptake=Fplot,G_calibration=G,HI_process=Hplot,
       E_counts=counts,F_counts=fc,F_match=F_match,F_changes=F_changes,HI_counts=hi,G_ten_bins=g10,G_ECE10=ec)
}

