# Supplementary Tables S4-S5, S9-S11, S16-S18, S21-S24 and S28.
# main_tables() takes the output of prepare_supplement() and the S3 allocation table.
# main_fits() estimates shared models. main_format() assembles the requested tables.
main_table_ids <- c(4,5,9,10,11,16,17,18,21,22,23,24,28)
main_cache_key <- function(prep){
  f <- tempfile()
  on.exit(unlink(f))
  # Cache by model code, analysis data and software versions across table selections and CPU counts.
  saveRDS(list(prep$classification_data,prep$growth_data,prep$time_data,
    deparse(body(main_fits)),R.version.string,
    lapply(c("lme4","emmeans","Matrix"),utils::packageVersion)),f,compress=FALSE,version=2L)
  unname(tools::md5sum(f))
}
main_fits <- function(prep,cores=1L,cache_dir=NULL,tables=main_table_ids) {
  tables <- as.integer(sub("^S","",tables))
  if(all(tables %in% c(9,11)))return(list())
  stopifnot(requireNamespace("lme4",quietly=TRUE),requireNamespace("emmeans",quietly=TRUE))
  old <- options(contrasts=c("contr.treatment","contr.poly"))
  on.exit(options(old))
  b <- prep$classification_data; g <- prep$growth_data; tm <- prep$time_data
  bn <- c("neonatal_asphyxia","positive_pressure_ventilation","early_onset_preeclampsia",
          "new_onset_gestational_hypertension","spontaneous_preterm_birth_before_37w",
          "vbac_success","intraoperative_hemorrhage_gt_1000ml","high_risk_pregnancy")
  gn <- prep$growth_fields
  tn <- sprintf("HVA-%02d",c(7,1,2,4,5,6,3))
  # Map the reported metrics to their model response variables.
  bm <- c(accuracy_overall="correct_itt",accuracy_determinate="correct_determinate",
          sensitivity_overall="pred_yes",sensitivity_determinate="pred_yes",
          specificity_overall="pred_no",specificity_determinate="pred_no",unable_rate="unable")
  gm <- c(mae="abs_error",mse="sq_error",bias="error",coverage="coverage",
          within10="within10",unable_rate="unable",confidence="confidence_valid")
  tasks <- list()
  add <- function(kind,id,m,y,what){
    for(x in what){
      key <- paste(kind,id,m,x,sep="__")
      tasks[[key]] <<- list(kind=kind,id=id,m=m,y=unname(y),mode=x,key=key)
    }
  }
  for(id in bn) for(m in names(bm)) add("binary",id,m,bm[m],c("main","region","fixed"))
  for(id in gn) for(m in names(gm)) add("growth",id,m,gm[m],"main")
  add("growth","overall_5_indices","mae","abs_error","main")
  for(id in tn) add("time",id,"log_time","log_time",c("main","region"))
  # Request only the model families needed for these tables. Retain all tests in each FDR family.
  tasks <- Filter(function(job) {
    if(job$kind=="growth")return(17 %in% tables)
    if(job$kind=="time")return(if(job$mode=="main")
      any(c(10,18) %in% tables) else any(c(23,24) %in% tables))
    if(job$mode=="fixed")return(28 %in% tables)
    if(job$mode=="region")return(any(c(21,22,28) %in% tables))
    primary <- if(job$id=="vbac_success")"accuracy_overall" else "sensitivity_overall"
    any(c(5,16) %in% tables) || (4 %in% tables && job$m==primary)
  },tasks)
  if(!is.null(cache_dir)) {
    cache_dir <- file.path(cache_dir,main_cache_key(prep))
    dir.create(cache_dir,recursive=TRUE,showWarnings=FALSE)
    ready <- vapply(tasks,function(job)
      file.exists(file.path(cache_dir,paste0(job$key,".rds"))),TRUE)
    if(all(ready))cores <- 1L
  }
  pair <- function(job) {
    k <- job$kind; id <- job$id; m <- job$m; y <- job$y; mode <- job$mode
    joint <- id=="overall_5_indices"
    if(k=="binary"){
      d <- b[b$outcome==id,,drop=FALSE]
      if(startsWith(m,"sensitivity")) d <- d[d$truth_cat=="yes",]
      if(startsWith(m,"specificity")) d <- d[d$truth_cat=="no",]
      if(endsWith(m,"determinate")) d <- d[d$answer_cat %in% c("yes","no"),]
    } else if(k=="growth") {
      d <- if(joint) g[is.finite(g$abs_error),] else g[as.character(g$outcome)==id,]
      if(m %in% c("coverage","unable_rate")) d <- d[d$reference_valid,]
    } else d <- tm[tm$task_id==id,]
    if(mode!="main")d <- d[!is.na(d$resource_level)&is.finite(d$work_years5_c),]
    d <- droplevels(d)
    d$ai <- factor(d$ai,c("NoAI","AI"))
    d$rank <- factor(d$rank,c("J","M","H"))
    d$resource_level <- factor(d$resource_level,c("Higher_resource","Resource_limited"))
    binary <- k=="binary" || m %in% c("coverage","within10","unable_rate")
    common <- c("period","case_set")
    common <- common[vapply(d[common],function(x)length(unique(x))>1L,logical(1))]
    random <- c("(1|doctor_id)","(1|case_id)")
    if(mode=="main"){
      base <- c("ai",common,"unit","rank")
      if(joint){base <- c(base,"outcome");random <- c(random,"(1|doctor_case_id)")}
      full <- c(base,"ai:rank")
    }else if(mode=="region"){
      base <- c("ai","resource_level","work_years5_c",common)
      full <- c("ai*resource_level","work_years5_c",common)
      random <- c("(1|center_id)",random)
    }else{
      # Centre indicators absorb the region main effect. Encode the AI-by-western-region term directly.
      d$ai_west <- as.numeric(d$ai=="AI" & d$resource_level=="Resource_limited")
      base <- c("ai","work_years5_c","center_id",common)
      full <- c(base,"ai_west")
    }
    fit <- function(terms){
      f <- as.formula(paste(y,"~",paste(c(terms,random),collapse="+")))
      ctrl <- list(optimizer="bobyqa",optCtrl=list(maxfun=2e5),check.conv.singular="ignore")
      if(binary)lme4::glmer(f,data=d,family=binomial(),na.action=na.omit,control=do.call(lme4::glmerControl,ctrl))
      else lme4::lmer(f,data=d,REML=FALSE,na.action=na.omit,control=do.call(lme4::lmerControl,ctrl))
    }
    baseModel <- fit(base); fullModel <- fit(full)
    # Use the likelihood-ratio test for nested models fitted by maximum likelihood.
    l0 <- logLik(baseModel); l1 <- logLik(fullModel)
    lr <- pchisq(max(0,2*as.numeric(l1-l0)),attr(l1,"df")-attr(l0,"df"),lower.tail=FALSE)
    wald <- function(obj,term) {
      beta <- unname(lme4::fixef(obj)[term])
      se <- sqrt(as.matrix(stats::vcov(obj))[term,term])
      stopifnot(is.finite(beta),se>0)
      list(beta=beta,lo=beta-qnorm(.975)*se,hi=beta+qnorm(.975)*se,z=beta/se,p=2*pnorm(-abs(beta/se)))
    }
    margins <- function(obj,grid,contrast=TRUE) {
      em <- suppressMessages(emmeans::emmeans(obj,grid,data=d,lmer.df="asymptotic"))
      a <- as.data.frame(summary(em,type="response",infer=c(TRUE,FALSE)))
      get <- function(df,v) as.numeric(df[[intersect(v,names(df))[1]]])
      out <- list(est=get(a,c("prob","emmean","response")))
      if(!contrast || mode=="region"){
        out$lo <- get(a,c("asymp.LCL","lower.CL")); out$hi <- get(a,c("asymp.UCL","upper.CL"))
      }
      if(contrast) {
        rg <- if(binary) emmeans::regrid(em,transform="response") else em
        ct <- as.data.frame(summary(emmeans::contrast(rg,method=list(AI_minus_NoAI=c(-1,1))),infer=c(TRUE,TRUE)))
        out$effect <- ct$estimate;out$p <- ct$p.value
        # Only Tables S16, S17 and S24 report standard errors for these contrasts.
        if((mode=="main" && k!="time") || (mode=="region" && k=="time"))
          out$se <- ct$SE
        out$cl <- get(ct,c("asymp.LCL","lower.CL"));out$ch <- get(ct,c("asymp.UCL","upper.CL"))
      }
      out
    }
    z <- list(id=id,metric=m,lrt=lr,task=as.character(d$task_id[1]))
    if(mode=="main"){
      z$rank <- margins(fullModel,~ai|rank)
      if(k!="growth")z$w <- wald(baseModel,"aiAI")
      if(k=="binary" && m==if(id=="vbac_success")"accuracy_overall" else "sensitivity_overall")
        z$overall <- margins(baseModel,~ai,FALSE)
    }else if(mode=="region"){
      z$w <- wald(fullModel,"aiAI:resource_levelResource_limited")
      z$region <- margins(fullModel,~ai|resource_level)
    }else z$w <- wald(fullModel,"ai_west")
    z
  }
  worker <- function(job)tryCatch({
    if(!is.null(cache_dir)){
      filename <- file.path(cache_dir,paste0(job$key,".rds"))
      if(file.exists(filename))return(readRDS(filename))
    }
    message(job$key)
    out <- pair(job)
    if(!is.null(cache_dir)){
      tmp <- tempfile(tmpdir=cache_dir)
      saveRDS(out,tmp)
      if(!file.rename(tmp,filename))stop("Failed to write the model cache.")
    }
    out
  },error=function(e)list(error=paste(job$key,conditionMessage(e))))
  if(.Platform$OS.type=="windows") cores <- 1L
  out <- if(cores>1L)parallel::mclapply(tasks,worker,mc.cores=as.integer(cores),mc.preschedule=FALSE) else lapply(tasks,worker)
  errs <- unlist(lapply(out,function(z) if(is.list(z))z$error else "Model worker interrupted."))
  if(length(errs))stop(paste(errs,collapse="\n"))
  out
}

# Assemble the publication columns from fitted models and response records.
main_format <- function(prep,zz,tables=main_table_ids){
  tables <- as.integer(sub("^S","",tables))
  tasks <- setNames(c("EOPE-GH-P","sPTB-P","FSA-PR-P","FGT-P","VBAC-P","PP-MIH-P","NEA-PPV-P"),sprintf("HVA-%02d",1:7))
  labels <- c(neonatal_asphyxia="Neonatal asphyxia",
       positive_pressure_ventilation="Positive-pressure ventilation at birth",
       early_onset_preeclampsia="Early-onset pre-eclampsia",
       new_onset_gestational_hypertension="Gestational hypertension",
       spontaneous_preterm_birth_before_37w="Spontaneous preterm birth",
       vbac_success="Successful vaginal birth after caesarean",
       intraoperative_hemorrhage_gt_1000ml="Major intraoperative haemorrhage (≥1,000 mL)",
       high_risk_pregnancy="High-risk pregnancy associated with fetal structural anomalies",
       bpd_percentile="Biparietal diameter percentile",hc_percentile="Head circumference percentile",
       ac_percentile="Abdominal circumference percentile",fl_percentile="Femur length percentile",
       efw_percentile="Estimated fetal weight percentile",overall_5_indices="Combined five fetal growth measures")
  metrics <- c(accuracy_overall="Overall accuracy",accuracy_determinate="Accuracy among determinate responses",
       sensitivity_overall="Overall sensitivity",sensitivity_determinate="Sensitivity among determinate responses",
       specificity_overall="Overall specificity",specificity_determinate="Specificity among determinate responses",
       unable_rate="Unable-to-answer rate",mae="MAE",mse="MSE",bias="Bias",coverage="Response coverage",
       within10="Within 10 percentage points",confidence="Confidence")
  rank <- c("Junior","Intermediate","Senior")
  regions <- c("Non-western regions of China","Western regions of China")
  combine <- function(x,fn) {
    v <- do.call(rbind,unname(lapply(x,fn))); rownames(v) <- NULL; v
  }
  ci <- function(a,b)sprintf("(%.3f, %.3f)",a,b)
  bh <- function(x,...) ave(x,...,FUN=function(v)p.adjust(v,"BH"))
  group <- function(kind,mode) {
    if(!length(zz))return(list())
    use <- zz[startsWith(names(zz),paste0(kind,"__")) & endsWith(names(zz),paste0("__",mode))]
    if(!length(use))return(use)
    priority <- if(kind=="time")names(tasks)[c(7,1,2,4,5,6,3)] else names(labels)
    metric_order <- if(kind=="growth")c("mae","mse","bias","coverage","within10","unable_rate","confidence") else names(metrics)
    use[order(match(vapply(use,"[[","","id"),priority),match(vapply(use,"[[","","metric"),metric_order))]
  }
  bm <- group("binary","main");gm <- group("growth","main")
  br <- group("binary","region");bf <- group("binary","fixed")
  tm <- group("time","main");tr <- group("time","region")
  out <- list()
  if(4 %in% tables){
    out$S4 <- combine(Filter(function(z)!is.null(z$overall),bm),function(z){
      a <- z$overall
      data.frame(task_name=tasks[[z$task]],outcome=labels[[z$id]],primary_metric=metrics[[z$metric]],
        NoAI=a$est[1],NoAI_CI=ci(a$lo[1],a$hi[1]),AI=a$est[2],AI_CI=ci(a$lo[2],a$hi[2]),
        absolute_gain=a$est[2]-a$est[1])
    })
  }
  if(5 %in% tables){
    v <- combine(bm,function(z){
      w <- z$w
      data.frame(task_name=tasks[[z$task]],outcome=labels[[z$id]],metric=metrics[[z$metric]],
        rank_interaction_p=z$lrt,OR=exp(w$beta),OR_CI=ci(exp(w$lo),exp(w$hi)),statistic=w$z,p_value=w$p)
    })
    v$p_fdr_within_metric <- bh(v$p_value,v$metric)
    out$S5 <- v
  }
  # Pool classification records across centres. Use confusion matrix counts to derive the metrics.
  b <- prep$classification_data
  ord <- names(labels)[c(7,6,1,2,3,4,8,5)]
  ratio <- function(x,n)ifelse(n>0,x/n,NA_real_)
  if(9 %in% tables){
    out$S9 <- combine(ord,function(id)combine(c("NoAI","AI"),function(arm){
      u <- b[b$outcome==id & b$ai==arm,]
      det <- u$answer_cat %in% c("yes","no"); yes <- u$truth_cat=="yes"
      tp <- sum(yes & u$answer_cat %in% "yes");tn <- sum(!yes & u$answer_cat %in% "no")
      fp <- sum(!yes & u$answer_cat %in% "yes");fn <- sum(yes & u$answer_cat %in% "no")
      sen <- ratio(tp,tp+fn);spe <- ratio(tn,tn+fp);ac <- ratio(tp+tn,sum(det))
      ppv <- ratio(tp,tp+fp);npv <- ratio(tn,tn+fn)
      f1 <- ratio(2*ppv*sen,ppv+sen);f0 <- ratio(2*npv*spe,npv+spe)
      ix <- det & is.finite(u$confidence_valid)
      y <- as.integer(yes[ix]);conf <- u$confidence_valid[ix]
      p <- ifelse(u$answer_cat[ix]=="yes",conf/100,1-conf/100)
      h <- sum(y); neg <- length(y)-h
      auc <- ratio(sum(base::rank(p,ties.method="average")[y==1])-h*(h+1)/2,h*neg)
      cuts <- sort(unique(p),decreasing=TRUE)
      ct <- vapply(cuts,function(z)sum(y==1 & p>=z),0)
      pr <- ct/vapply(cuts,function(z)sum(p>=z),0)
      ap <- if(h>0 && neg>0) sum(diff(c(0,ct/h))*pr) else NA_real_
      data.frame(task_name=tasks[[as.character(u$task_id[1])]],outcome=labels[[id]],
        ai=if(arm=="AI")"Yes" else "No",coverage=mean(det),unable_rate=mean(u$unable,na.rm=TRUE),
        invalid_rate=mean(u$missing_or_invalid),accuracy_overall=mean(u$correct_itt),
        sensitivity_overall=ratio(tp,sum(yes)),specificity_overall=ratio(tn,sum(!yes)),
        accuracy=ac,sensitivity_recall=sen,specificity=spe,precision_ppv=ppv,npv=npv,f1=f1,
        macro_f1=mean(c(f1,f0),na.rm=TRUE),micro_f1=ac,weighted_f1=ratio((tp+fn)*f1+(tn+fp)*f0,sum(det)),
        balanced_accuracy=mean(c(sen,spe),na.rm=TRUE),roc_auc=auc,average_precision=ap,
        brier=mean((p-y)^2),mean_confidence=mean(conf))
    }))
  }
  if(10 %in% tables){
    # S10 reports the design allocations in S3, including clinicians without valid timing records.
    alloc <- prep$allocation
    if(is.null(alloc))stop("Table S10 requires the S3 allocation by centre and specialty in prep$allocation.")
    out$S10 <- combine(tm,function(z){
      w <- z$w
      spec <- switch(z$task,"HVA-07"="Neonatology","HVA-03"="Prenatal diagnosis","General obstetrics")
      a <- alloc[alloc$specialty==spec,]
      stopifnot(nrow(a)>0,!anyDuplicated(a$centre))
      data.frame(task_name=tasks[[z$task]],time_ratio_AI_vs_NoAI=exp(w$beta),
        ratio_CI=ci(exp(w$lo),exp(w$hi)),statistic=w$z,p_value=w$p,percent_change=100*expm1(w$beta),
        rank_interaction_p=z$lrt,p_fdr=p.adjust(vapply(tm,function(x)x$w$p,0),"BH")[match(z$task,vapply(tm,"[[","","task"))],
        n_centers=nrow(a),n_doctors=sum(a$clinicians),n_cases=unname(prep$design$cases_per_task[z$task]))
    })
  }
  if(11 %in% tables){
    a <- b[b$ai=="AI" & !is.na(b$ai_correct) & b$truth_cat==b$ai_truth_cat,]
    pattern <- function(scope,id=NULL,reg=NULL,r=NULL){
      u <- a
      if(!is.null(id))u <- u[u$outcome==id,]
      if(!is.null(reg))u <- u[as.integer(u$resource_level)==reg,]
      if(!is.null(r))u <- u[as.integer(u$rank)==r,]
      ai <- u$ai_correct==1;human <- u$correct_itt==1
      det <- u$answer_cat %in% c("yes","no"); unable <- u$answer_cat %in% "unable"
      rescue <- sum(!ai & human);loss <- sum(ai & det & !human)
      data.frame(scope=scope,
        correct_AI_retention_rate_given_AI_correct=ratio(sum(ai & human),sum(ai)),
        human_rescue_rate_given_AI_wrong=ratio(rescue,sum(!ai)),
        correct_AI_loss_rate_given_AI_correct=ratio(loss,sum(ai)),
        correct_AI_nonretention_rate_given_AI_correct=ratio(loss+sum(ai&unable),sum(ai)),
        joint_failure_rate_given_AI_wrong=ratio(sum(!ai & !human & det),sum(!ai)),
        human_unable_rate_all=mean(unable),net_human_contribution_per_all=(rescue-loss)/nrow(u),
        outcome=if(is.null(id))"/" else labels[[id]],resource_level=if(is.null(reg))"/" else regions[reg],
        rank=if(is.null(r))"/" else rank[r])
    }
    out$S11 <- rbind(pattern("Overall"),combine(ord,function(id)pattern("Task and outcome",id)),
      combine(1:2,function(i)combine(ord,function(id)pattern("Region task outcome",id,reg=i))),
      combine(1:3,function(i)combine(ord,function(id)pattern("Rank task outcome",id,r=i))))
  }
  # Calculate response-scale marginal means by seniority from models with AI-by-seniority terms.
  by_rank <- function(jobs,growth=FALSE){
    v <- combine(jobs,function(z){
      g <- z$rank
      ans <- data.frame(outcome=labels[[z$id]],metric=metrics[[z$metric]],rank_interaction_p=z$lrt,
        rank=rank,NoAI=g$est[c(1,3,5)],AI=g$est[c(2,4,6)],
        ai_effect=g$effect,effect_se=g$se,effect_CI=ci(g$cl,g$ch),effect_p=g$p)
      if(growth)ans else data.frame(task_name=tasks[[z$task]],ans)
    })
    v$effect_p_fdr <- bh(v$effect_p,v$metric,v$rank)
    v
  }
  if(16 %in% tables)out$S16 <- by_rank(bm)
  if(17 %in% tables)out$S17 <- by_rank(gm,TRUE)
  if(18 %in% tables){
    v <- combine(tm,function(z) {
      g <- z$rank
      data.frame(task_name=tasks[[z$task]],rank=rank,NoAI_geometric_mean=exp(g$est[c(1,3,5)]),
        AI_geometric_mean=exp(g$est[c(2,4,6)]),time_ratio_AI_vs_NoAI=exp(g$effect),
        ratio_CI=ci(exp(g$cl),exp(g$ch)),effect_p=g$p,rank_interaction_p=z$lrt)
    })
    v$effect_p_fdr <- bh(v$effect_p,v$rank)
    out$S18 <- v
  }
  # S21 (nine columns) and S22 use random centre intercepts. S28 also fits centre as a fixed effect.
  # Adjust AI-by-region interaction P values separately for primary and exploratory metrics using BH.
  if(any(c(21,28) %in% tables)){
    prim <- prep$PRIMARY_CLASSIFICATION_METRICS
    tier <- vapply(br,function(z)any(prim$outcome==z$id & prim$primary_metric==z$metric),TRUE)
    q <- bh(vapply(br,"[[",0,"lrt"),tier)
    if(28 %in% tables) q2 <- bh(vapply(bf,"[[",0,"lrt"),tier)
    if(21 %in% tables)out$S21 <- combine(seq_along(br),function(i){
      z <- br[[i]];w <- z$w
      data.frame(task_name=tasks[[z$task]],outcome=labels[[z$id]],metric=metrics[[z$metric]],
        interaction_OR=exp(w$beta),interaction_CI=ci(exp(w$lo),exp(w$hi)),statistic=w$z,
        wald_p=w$p,interaction_lrt_p=z$lrt,interaction_p_fdr=q[[i]])
    })
    if(28 %in% tables)out$S28 <- combine(seq_along(br),function(i){
      z <- br[[i]]; w <- z$w; z2 <- bf[[i]]; w2 <- z2$w
      stopifnot(z$id==z2$id,z$metric==z2$metric)
      data.frame(task_name=tasks[[z$task]],outcome=labels[[z$id]],metric=metrics[[z$metric]],
        random_center_OR=exp(w$beta),random_center_CI=ci(exp(w$lo),exp(w$hi)),
        random_center_p=w$p,random_center_lrt_p=z$lrt,random_center_p_fdr=q[[i]],
        fixed_center_OR=exp(w2$beta),fixed_center_CI=ci(exp(w2$lo),exp(w2$hi)),
        fixed_center_p=w2$p,fixed_center_lrt_p=z2$lrt,fixed_center_p_fdr=q2[[i]])
    })
  }
  if(22 %in% tables)out$S22 <- combine(br,function(z){
    g <- z$region
    data.frame(task_name=tasks[[z$task]],outcome=labels[[z$id]],metric=metrics[[z$metric]],resource_level=regions,
      NoAI=g$est[c(1,3)],NoAI_CI=ci(g$lo[c(1,3)],g$hi[c(1,3)]),
      AI=g$est[c(2,4)],AI_CI=ci(g$lo[c(2,4)],g$hi[c(2,4)]),ai_gain=g$effect,gain_CI=ci(g$cl,g$ch),
      resource_interaction_p=z$lrt,gain_p=g$p)
  })
  if(23 %in% tables){
    v <- combine(tr,function(z){
      w <- z$w
      data.frame(task_name=tasks[[z$task]],interaction_log_time=w$beta,
        ratio_of_time_ratios=exp(w$beta),ratio_CI=ci(exp(w$lo),exp(w$hi)),wald_p=w$p,interaction_lrt_p=z$lrt)
    })
    v$interaction_p_fdr <- p.adjust(v$interaction_lrt_p,"BH")
    out$S23 <- v
  }
  if(24 %in% tables)out$S24 <- combine(tr,function(z){
    g <- z$region
    data.frame(task_name=tasks[[z$task]],NoAI_geometric_mean_seconds=exp(g$est[c(1,3)]),
      AI_geometric_mean_seconds=exp(g$est[c(2,4)]),AI_vs_NoAI_time_ratio=exp(g$effect),
      ratio_CI=ci(exp(g$cl),exp(g$ch)),resource_interaction_p=z$lrt,resource_level=regions,
      NoAI=g$est[c(1,3)],NoAI_CI=ci(g$lo[c(1,3)],g$hi[c(1,3)]),
      AI=g$est[c(2,4)],AI_CI=ci(g$lo[c(2,4)],g$hi[c(2,4)]),ai_gain=g$effect,gain_se=g$se,
      gain_CI=ci(g$cl,g$ch),gain_p=g$p)
  })
  out[order(as.integer(sub("S","",names(out))))]
}

main_tables <- function(prep,cores=1L,cache_dir=NULL,tables=main_table_ids){
  tables <- as.integer(sub("^S","",tables))
  if(!length(tables) || !all(tables %in% main_table_ids))
    stop("Supported table numbers for main_tables() are ", paste(main_table_ids,collapse=", "))
  zz <- main_fits(prep,cores=cores,cache_dir=cache_dir,tables=tables)
  main_format(prep,zz,tables)
}
