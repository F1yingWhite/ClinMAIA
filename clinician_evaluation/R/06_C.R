# Tables S29-S32. Centre-specific effects and effect modification by clinician and design features.
# S30 tests the three-way interaction of assistance, region and years of clinical experience.
c_fit_tables <- function(prep, cores=1L, cache_dir=NULL) {
  options0 <- options(contrasts=c("contr.treatment","contr.poly"))
  on.exit(options(options0),add=TRUE)
  if (!requireNamespace("lme4",quietly=TRUE)) stop("The lme4 package is required.")
  reg <- prep$PRIMARY_CLASSIFICATION_METRICS
  d <- prep$classification_data[,c("task_id","outcome","doctor_id","case_id","unit","center_id",
    "ai","period","case_set","rank","sequence","work_years5_c","resource_level","truth_cat","correct_itt","pred_yes")]
  # Count distinct assigned tasks, including fetal growth, to measure clinician workload.
  assignments <- unique(prep$analysis_data[c("doctor_id","task_id")])
  load <- table(assignments$doctor_id)
  d$task_load_group <- cut(as.integer(load[as.character(d$doctor_id)]),
    breaks=c(0,2,3,Inf),labels=c("1_to_2_tasks","3_tasks","4_to_5_tasks"))
  stopifnot(!anyNA(d$task_load_group),setequal(reg$outcome,d$outcome))
  if (!is.null(cache_dir)) {
    temp <- tempfile()
    saveRDS(list(reg,d,deparse(body(sys.function())),R.version.string,utils::packageVersion("lme4"),
                 utils::packageVersion("Matrix")),temp,compress=FALSE,version=2L)
    cache_dir <- file.path(cache_dir,"C",unname(tools::md5sum(temp)))
    unlink(temp)
    dir.create(cache_dir,recursive=TRUE,showWarnings=FALSE)
  }
  varies <- function(x)length(unique(x[!is.na(x)]))>1L
  fit <- function(y,rhs,z) {
    f <- as.formula(paste(y,"~",paste(rhs,collapse=" + ")))
    lme4::glmer(f,data=z,family=binomial(),na.action=na.omit,control=lme4::glmerControl(
      optimizer="bobyqa",optCtrl=list(maxfun=2e5),check.conv.singular="ignore"))
  }
  # Report the S29 standard error on the odds-ratio scale using the delta method.
  estimates <- function(model,pattern,table_id) {
    b <- lme4::fixef(model)
    keep <- grep(pattern,names(b))
    if (!length(keep)) stop("No coefficient matches the pattern ",pattern)
    se <- sqrt(diag(as.matrix(vcov(model))))[keep]
    logs <- b[keep]; zz <- logs/se
    ans <- data.frame(OR=unname(exp(logs)),
      CI=sprintf("(%.3f, %.3f)",exp(logs-qnorm(.975)*se),exp(logs+qnorm(.975)*se)),
      P=2*pnorm(-abs(zz)),stringsAsFactors=FALSE,row.names=NULL)
    if(table_id==29L)ans$SE <- unname(exp(logs)*se)
    if(table_id %in% c(29L,30L))ans$Z <- unname(zz)
    if(table_id!=30L)ans$Term <- names(logs)
    ans
  }
  jobs <- expand.grid(id=seq_len(nrow(reg)),mode=c("centre","region","task_load_group","sequence","period","case_set"),
                      stringsAsFactors=FALSE)
  one <- function(i){
    job <- jobs[i,];id <- job$id; mod <- job$mode
    out <- reg$outcome[id]; metric <- reg$primary_metric[id]
    if(!is.null(cache_dir)) {
      f <- file.path(cache_dir,paste0(out,"__",mod,".rds"))
      if(file.exists(f))return(readRDS(f))
    }
    message("S29-S32 ",out," / ",mod)
    z <- d[d$outcome==out,,drop=FALSE]
    y <- if(metric=="accuracy_overall")"correct_itt" else "pred_yes"
    if(y=="pred_yes")z <- z[z$truth_cat=="yes",,drop=FALSE]
    z <- droplevels(z)
    random <- c("(1|doctor_id)","(1|case_id)")
    add_center <- c("(1|center_id)",random)
    adj <- function(z,choices) choices[vapply(z[choices],varies,logical(1))]
    if(mod=="centre"){
      res <- lapply(unique(as.character(z$center_id)),function(cc){
        w <- droplevels(z[z$center_id==cc,,drop=FALSE])
        if(nrow(w)<50 || !varies(w$ai) || !varies(w[[y]]))return(NULL)
        model <- fit(y,c("ai",adj(w,c("period","case_set","rank")),random),w)
        tab <- estimates(model,"^aiAI$",29L)
        tab$Centre <- cc; tab
      })
      tab <- do.call(rbind,res)
    } else {
      if(mod=="region") {
        z <- droplevels(z[!is.na(z$resource_level)&is.finite(z$work_years5_c),,drop=FALSE])
        common <- c(adj(z,c("period","case_set")),if(varies(z$center_id))add_center else random)
        reduced <- c("ai * resource_level","ai * work_years5_c","resource_level * work_years5_c",common)
        full <- c("ai * resource_level * work_years5_c",common)
        pattern <- "^aiAI:resource_levelResource_limited:work_years5_c$"; tid <- 30L
      } else {
        if (!varies(z[[mod]]) || !varies(z[[y]]) || nrow(z)<if(mod=="task_load_group")100 else 60) return(NULL)
        adjust <- switch(mod, task_load_group=c("period","case_set","rank","resource_level"),
                         sequence=c("rank","unit"),period=c("rank","unit","case_set"),
                         case_set=c("rank","unit","period"))
        reduced <- c("ai",mod,adj(z,adjust),if(mod=="task_load_group")add_center else random)
        full <- c(reduced,paste0("ai:",mod));pattern <- paste0("^aiAI:",mod)
        tid <- if(mod=="task_load_group")31L else 32L
      }
      small <- fit(y,reduced,z)
      big <- fit(y,full,z)
      tab <- estimates(big,pattern,tid)
      tab$LRT <- anova(small,big,test="Chisq")$'Pr(>Chisq)'[2]
      if(tid==32L)tab$Interaction <- mod
    }
    tab$Task <- as.character(z$task_id[1])
    tab$Outcome <- out
    tab$Metric <- metric
    if(!is.null(cache_dir)) saveRDS(tab,f)
    tab
  }
  cores <- if(.Platform$OS.type=="windows")1L else max(1L,as.integer(cores))
  index <- seq_len(nrow(jobs))
  values <- if(cores>1L)parallel::mclapply(index,one,mc.cores=cores,mc.preschedule=FALSE) else lapply(index,one)
  bad <- vapply(values,inherits,logical(1),"try-error")
  if(any(bad))stop(paste(unlist(values[bad]),collapse="\n"))
  collect <- function(which) {
    ans <- do.call(rbind,values[jobs$mode %in% which])
    rownames(ans)<-NULL
    ans
  }
  s29 <- collect("centre"); s30 <- collect("region"); s31 <- collect("task_load_group")
  s32 <- collect(c("sequence","period","case_set"))
  # For multi-level factors, each coefficient row contributes its omnibus interaction P value to BH.
  s29$FDR <- ave(s29$P,s29$Outcome,FUN=function(x)p.adjust(x,"BH"))
  s30$FDR <- p.adjust(s30$LRT,"BH")
  s31$FDR <- p.adjust(s31$LRT,"BH")
  s32$FDR <- ave(s32$LRT,s32$Interaction,FUN=function(x)p.adjust(x,"BH"))
  list(S29=s29,S30=s30,S31=s31,S32=s32)
}

# Adjust across all estimable centres within each outcome before applying the S3 display filter.
# Set show_all_centres=TRUE to display every estimable centre in S29.
c_tables <- function(prep,cores=1L,cache_dir=NULL,show_all_centres=FALSE) {
  fit <- c_fit_tables(prep,cores=cores,cache_dir=cache_dir)
  task <- setNames(c("EOPE-GH-P","sPTB-P","FSA-PR-P","FGT-P","VBAC-P","PP-MIH-P","NEA-PPV-P"),
                   sprintf("HVA-%02d",1:7))
  ep <- c(early_onset_preeclampsia="Early-onset pre-eclampsia",
          new_onset_gestational_hypertension="Gestational hypertension",
          spontaneous_preterm_birth_before_37w="Spontaneous preterm birth",
          high_risk_pregnancy="High-risk pregnancy associated with fetal structural anomalies",
          vbac_success="Successful vaginal birth after caesarean",
          intraoperative_hemorrhage_gt_1000ml="Major intraoperative haemorrhage (≥1,000 mL)",
          neonatal_asphyxia="Neonatal asphyxia",
          positive_pressure_ventilation="Positive-pressure ventilation at birth")
  metric <- c(accuracy_overall="Overall accuracy",sensitivity_overall="Overall sensitivity")
  cities <- c(GD="Guangzhou",GS="Lanzhou",HRB="Harbin",HB="Wuhan",JN="Jinan",
              NM="Hohhot",ZJ="Hangzhou",NX="Yinchuan")
  nm <- function(v) v[order(match(v$Outcome,names(ep))),,drop=FALSE]
  describe <- function(v) {
    v$Task <- unname(task[v$Task])
    v$Outcome <- unname(ep[v$Outcome]);v$Metric <- unname(metric[v$Metric])
    stopifnot(!anyNA(v[c("Task","Outcome","Metric")]))
    rownames(v) <- NULL
    v
  }
  v <- fit$S29
  neo <- v$Task=="HVA-07"
  ord <- match(v$Centre,names(cities))
  ord[neo] <- match(v$Centre[neo],c("GD","GS","HRB","HB","JN","ZJ","NM","NX"))
  v$Centre <- unname(cities[v$Centre]);v$Term <- "Doctor + AI"
  stopifnot(!anyNA(v$Centre))
  v <- v[order(match(v$Outcome,names(ep)),ord),]
  if(!show_all_centres) {
    # The S3 roster determines which centre and specialty combinations appear in S29.
    a <- prep$allocation
    if(is.null(a) || !all(c("specialty","centre") %in% names(a))) {
      stop("Provide prep$allocation for the S3 display filter or set show_all_centres=TRUE for all estimable centres.")
    }
    key <- function(x,y)paste(x,y,sep="|")
    specialty <- ifelse(v$Task=="HVA-07","Neonatology",
      ifelse(v$Task=="HVA-03","Prenatal diagnosis","General obstetrics"))
    shown <- key(specialty,v$Centre) %in% key(a$specialty,a$centre)
    if(any(!shown))message("S29 centres affected by the S3 display filter: ",paste(unique(v$Centre[!shown]),collapse=", "),
                           " (",sum(!shown)," rows omitted after BH adjustment).")
    v <- v[shown,,drop=FALSE]
  }
  t29 <- describe(v[c("Task","Outcome","Metric","Centre","Term","OR","CI","SE","Z","P","FDR")])
  v <- fit$S30
  v <- v[order(match(v$Outcome,unique(as.character(prep$classification_data$outcome)))),]
  t30 <- describe(v[c("Task","Outcome","Metric","OR","CI","Z","P","LRT","FDR")])
  v <- nm(fit$S31)
  v$Term <- sub("^aiAI:task_load_group","AI:task load group",v$Term)
  v$Term <- gsub("_to_","-",gsub("_tasks$"," tasks",v$Term,fixed=FALSE),fixed=TRUE)
  t31 <- describe(v[c("Task","Outcome","Metric","LRT","Term","OR","CI","P","FDR")])
  v <- nm(fit$S32)
  v$Term <- gsub("case_set","case set",sub("^aiAI:","AI:",v$Term),fixed=TRUE)
  v$Interaction <- paste("AI x",gsub("case_set","case set",v$Interaction,fixed=TRUE))
  t32 <- describe(v[c("Task","Outcome","Metric","Interaction","LRT","Term","OR","CI","P","FDR")])
  list(S29=t29,S30=t30,S31=t31,S32=t32)
}
