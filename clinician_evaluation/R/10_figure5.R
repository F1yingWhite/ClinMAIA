# Figure 5a-i. Use the same records and outcome definitions as the supplement.
# Draw only the newly computed results. Saved tables and manuscript images are never inputs.
run_figure5 <- function(folder, out, cores=1L, synthetic=FALSE, panel_pdf=TRUE, dpi=240L) {
  old <- options(contrasts=c("contr.treatment","contr.poly"),stringsAsFactors=FALSE,OutDec=".")
  on.exit(options(old),add=TRUE)
  if(!all(vapply(c("lme4","emmeans"),requireNamespace,logical(1),quietly=TRUE)))
    stop("Install lme4 and emmeans before fitting Figure 5.")
  g_bins <- 10L
  min_bin_n <- 30L
  infile <- function(x) file.path(folder,x)
  tables <- file.path(out,"tables")
  dir.create(tables,recursive=TRUE,showWarnings=FALSE,mode="0700")
  if(synthetic) writeLines("Synthetic demonstration only.",file.path(out,"SYNTHETIC_ONLY.txt"))
  export <- function(x,name) {
    stopifnot(is.data.frame(x))
    write.csv(x,file.path(tables,paste0(name,".csv")),row.names=FALSE,na="NA",fileEncoding="UTF-8")
  }
  message("1/4  Figure 5: preparing records and crossover sequences")
  prep <- prepare_supplement(infile("prep_input.rds"))
  design <- prep$design
  # Use S3 slots once for each centre and specialty. Synthetic readers rotate across tasks.
  recruitment <- read.csv(infile("prep_design_S3.csv"),stringsAsFactors=FALSE)
  stopifnot(!anyDuplicated(recruitment[c("specialty","centre")]),
            length(unique(recruitment$centre))==design$n_centres,
            length(unique(design$cases_per_task))==1L,
            length(unique(design$cases_per_set[,"A"]))==1L,
            length(unique(design$cases_per_set[,"B"]))==1L,
            nrow(design$assignment)==2L*design$n_sequences)
  A_clinicians <- if(synthetic) design$n_clinicians else sum(recruitment$clinicians)
  assignment <- design$assignment[order(design$assignment$sequence,design$assignment$period),]
  export(assignment,"A_sequences")
  export(data.frame(task_id=names(design$cases_per_task),cases=unname(design$cases_per_task),
    design$cases_per_set),"A_cases")
  export(data.frame(centres=design$n_centres,clinicians_design=A_clinicians,
    groups=design$n_groups,tasks=design$n_tasks,sequences=design$n_sequences,
    duplicate_answers_removed=design$n_deduplicated,classification=nrow(prep$classification_data),
    growth=nrow(prep$growth_data),growth_valid=nrow(prep$growth_valid),time=nrow(prep$time_data)),"A_design")
  message("2/4  Figure 5: decisions, uptake, calibration and subgroup summaries")
  descriptive <- decision_panels(prep,
     confidence_path=infile("confidence.csv"),g_bins=g_bins)
  descriptive$G_calibration$display <- descriptive$G_calibration$n>=min_bin_n
  message("3/4  Figure 5: fitting models and estimating adjusted changes")
  model <- fig5_models(prep,cache_dir=NULL,cores=cores)
  # The five simplified S7 models provide a separate check and do not set bar heights.
  s7_check <- fig5_growth_check(prep)
  export(s7_check,"S7_growth_check")
  results <- c(model,descriptive)
  for(nm in names(results)) export(results[[nm]],nm)
  dg <- model$model_diagnostics
  message("Figure 5 models: ",nrow(dg),", non-converged: ",sum(!dg$converged),
          ", singular: ",sum(dg$singular),". See Figure5/tables/model_diagnostics.csv.")
  if(any(!dg$converged))warning("Inspect non-converged models in model_diagnostics.csv.")
  capture.output(sessionInfo(),file=file.path(out,"sessionInfo.txt"))
  # Pass fitted and descriptive results directly to the plotting functions.
  B_binary <- model$B_binary
  B_growth <- model$B_growth
  C_heatmap <- model$C_heatmap
  D_time <- model$D_time
  HI_radar <- model$HI_radar
  HI_time <- model$HI_time
  E_joint <- descriptive$E_joint
  F_uptake <- descriptive$F_uptake
  G_calibration <- descriptive$G_calibration
  HI_process <- descriptive$HI_process
  stopifnot(all(abs(B_binary$AI-B_binary$NoAI-B_binary$change)<1e-6),
            all(abs(B_growth$AI-B_growth$NoAI-B_growth$change)<1e-6),
            all(abs(rowSums(E_joint[,-1])-100)<1e-6),
            all(abs(C_heatmap$coverage + B_binary$change[B_binary$metric=="unable_rate"])<1e-6),
            all(D_time$lower<=D_time$saving & D_time$saving<=D_time$upper))
  message("4/4  Figure 5: drawing the composite and panels")

  ends <- c("EOPE-P","GH-P","sPTB-P","FSA-PR-P","VBAC-P","PP-MIH-P","NEA-P","PPV-P")
  tasks <- c("EOPE-GH-P","sPTB-P","FSA-PR-P","FGT-P","VBAC-P","PP-MIH-P","NEA-PPV-P")
  metrics <- c("accuracy_overall","sensitivity_overall","specificity_overall","unable_rate")
  growth <- c("Overall","BPD","HC","AC","FL","EFW")
  ordered_rows <- function(tbl,key,levels){
    stopifnot(!anyDuplicated(tbl[[key]]),setequal(tbl[[key]],levels))
    tbl[match(levels,tbl[[key]]),,drop=FALSE]
  }
  C_heatmap <- ordered_rows(C_heatmap,"endpoint",ends)
  B_growth <- ordered_rows(B_growth,"endpoint",growth)
  E_joint <- ordered_rows(E_joint,"endpoint",c("Overall",ends))
  D_time <- ordered_rows(D_time,"task",tasks)
  F_uptake <- ordered_rows(F_uptake,"endpoint",ends)
  stopifnot(all(abs(rowSums(E_joint[,-1])-100)<0.3),all(B_binary$AI>=0 & B_binary$AI<=100))
  # Keep graphics functions and mutable viewport state local to this render.
  suppressPackageStartupMessages(library(grid))
  source(file.path(supp_dir,"graphics","draw_figure5.R"),local=TRUE,encoding="UTF-8")
  invisible(dg)
}
