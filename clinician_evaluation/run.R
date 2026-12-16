# ClinMAIA clinician crossover evaluation. Run without arguments for a synthetic demo.
# Use source("run.R") in RStudio, or Rscript run.R --help for command-line options.
supp_dir <- local({
  frames <- sys.frames()
  src <- unlist(lapply(frames,function(x) if(!is.null(x$ofile))as.character(x$ofile) else NULL))
  a <- commandArgs(trailingOnly=FALSE)
  opt <- sub("^--file=","",grep("^--file=",a,value=TRUE))
  if("-f" %in% a)opt <- c(opt,a[match("-f",a)+1L])
  here <- unique(c(dirname(as.character(rev(src))),dirname(opt),getwd(),file.path(getwd(),"clinician_evaluation")))
  ok <- file.exists(file.path(here,"config","layout.tsv")) & file.exists(file.path(here,"R","01_data.R"))
  if(!any(ok))stop("Extract the project and run run.R inside clinician_evaluation/.")
  normalizePath(here[ok][1L],winslash="/")
})
for(.module in sort(list.files(file.path(supp_dir,"R"),pattern="[.]R$",full.names=TRUE)))
  source(.module,local=TRUE,encoding="UTF-8",keep.source=FALSE)
rm(.module)

run_supplement <- function(folder, out, tables=4:32, figures=15:17, cores=1L,
                           make_excel=TRUE, use_cache=FALSE, show_all_centres=FALSE,synthetic=FALSE){
  old <- options(contrasts=c("contr.treatment","contr.poly"),stringsAsFactors=FALSE,OutDec=".")
  on.exit(options(old),add=TRUE)
  tables <- sort(unique(as.integer(sub("^S","",tables))))
  figures <- sort(unique(as.integer(sub("^(Fig)?S","",figures))))
  stopifnot(all(tables %in% 4:32),all(figures %in% 15:17),length(c(tables,figures))>0,
            length(cores)==1L,is.finite(cores),cores>=1)
  if(.Platform$OS.type=="windows")cores <- 1L
  pkgs <- c("lme4","emmeans",if(16 %in% figures)"ggplot2",if(make_excel && length(tables))"openxlsx")
  need <- pkgs[!vapply(pkgs,requireNamespace,logical(1),quietly=TRUE)]
  if(length(need))stop("Missing packages. Run Rscript scripts/install.R. Required: ",paste(need,collapse=", "))
  if (dir.exists(out) && length(list.files(out, all.files=TRUE, no..=TRUE)))
    stop("Choose a new or empty output directory to prevent mixing different runs.")
  dir.create(out, recursive=TRUE, showWarnings=FALSE, mode="0700")
  if (!dir.exists(out)) stop("Cannot create the output directory.")
  cache <- function(name) if(use_cache) file.path(out,".cache",name) else NULL
  if(synthetic){
    writeLines("SYNTHETIC EXAMPLE ONLY. All observations and estimates are fictitious.",
               file.path(out,"SYNTHETIC_ONLY.txt"))
  }
  message("Preparing responses, reference outcomes and allocation.")
  prep <- prepare_supplement(file.path(folder,"prep_input.rds"))
  prep$allocation <- read.csv(file.path(folder,"prep_design_S3.csv"),stringsAsFactors=FALSE)
  if(15L %in% tables)prep$factor_order <- readRDS(file.path(folder,"c_anon_order.rds"))
  if(12L %in% tables || 16L %in% figures)prep <- add_uptake(prep,file.path(folder,"confidence.csv"))
  result <- list()
  if(any(tables %in% 6:8) || 15L %in% figures){
    message("Fetal growth and agreement")
    result <- c(result,growth_tables(prep))
    if(15L %in% figures)draw_S15(prep,result,out,synthetic=synthetic)
  }
  if(12L %in% tables){
    message("AI confidence and uptake")
    result <- c(result,uptake_tables(prep,cores,cache("uptake")))
  }
  if(16L %in% figures)draw_S16(prep,result,out,synthetic=synthetic)
  if(17L %in% figures)draw_S17(prep,result,out,synthetic=synthetic)
  if(any(tables %in% c(13:15,19,20,25:27))){
    message("Clinician confidence, calibration, decision processes and complementarity")
    result <- c(result,ab_tables(prep,cores,cache("ab"),tables=tables))
  }
  if(any(tables %in% 29:32)){
    message("Centre effects, three-way interactions and design sensitivity")
    result <- c(result,c_tables(prep,cores,cache("c"),show_all_centres=show_all_centres))
  }
  if(any(tables %in% main_table_ids)){
    message("Classification, growth, time, experience and regional models")
    result <- c(result,main_tables(prep,cores,cache("main"),tables=intersect(tables,main_table_ids)))
  }
  if(length(tables)){
    ids <- paste0("S",tables)
    stopifnot(!anyDuplicated(names(result)),all(ids %in% names(result)))
    result <- result[ids]
    export_supplement(result,file.path(supp_dir,"config","layout.tsv"),out,make_excel,synthetic=synthetic,
      filename=if(setequal(tables,4:32))"Tables_S4_S32.xlsx" else if(identical(tables,21L))"Table_S21_refit.xlsx" else "Tables_selected.xlsx")
  }else result <- list()
  capture.output(sessionInfo(),file=file.path(out,"sessionInfo.txt"))
  message("Finished ",length(result)," tables and ",length(figures)," figures in ",out)
  invisible(result)
}

run_cli <- function(args) {
  if (!length(args)) args <- "demo"
  mode <- args[1L]
  if(mode %in% c("-h","--help")){
    cat("Rscript run.R demo|demo-figure5|demo-all [--cores=N]\n",
        "Rscript run.R study|figure5|supplement|s21 INPUT_DIR OUTPUT_DIR [--cores=N]\n",
        "All study inputs and outputs must stay outside the repository.\n",sep="")
    return(invisible(NULL))
  }
  flag <- grepl("^--cores=[1-9][0-9]*$",args)
  if (sum(flag)>1L) stop("Specify --cores once.")
  cores <- if(any(flag)) as.integer(sub("^--cores=","",args[flag])) else 1L
  args <- args[!flag]
  if (!mode %in% c("demo","demo-figure5","demo-all","study","figure5","supplement","s21")) stop("Unknown mode. See --help.")
  demo <- startsWith(mode,"demo")
  tables <- 4:32
  figures <- 15:17
  if (demo) {
    if(length(args)!=1L) stop("A synthetic run takes no study paths.")
    message("SYNTHETIC DEMONSTRATION. All observations and outputs are fictitious.")
    source(file.path(supp_dir,"scripts","generate_demo.R"),local=TRUE,encoding="UTF-8")
    folder <- tempfile("clinmaia-demo-")
    on.exit(unlink(folder,recursive=TRUE),add=TRUE)
    generate_demo(folder)
    out <- file.path(supp_dir,"outputs",mode)
    if(dir.exists(out) && length(list.files(out,all.files=TRUE,no..=TRUE)))
      out <- tempfile(paste0(mode,"-"),tmpdir=dirname(out))
    if(mode=="demo") {
      tables <- c(6:9,11,13,14,19,26,27)
      figures <- c(15L,17L)
    }
  } else {
    if(length(args)!=3L) stop("Supply prepared study input and a separate, new output directory. See --help.")
    folder <- normalizePath(args[2L],winslash="/",mustWork=TRUE)
    out <- path.expand(args[3L])
    if(!dir.exists(dirname(out))) stop("The parent directory for study outputs must exist.")
    out <- file.path(normalizePath(dirname(out),winslash="/",mustWork=TRUE),basename(out))
    check_private <- function(path) {
      if(dir.exists(path)) path <- normalizePath(path,winslash="/",mustWork=TRUE)
      if(startsWith(paste0(tolower(path),"/"),paste0(tolower(supp_dir),"/")))
        stop("Study paths must be outside clinician_evaluation/.")
      p <- if(dir.exists(path)) path else dirname(path)
      while (TRUE) {
        if(file.exists(file.path(p,".git"))) stop("Keep study inputs and outputs outside Git working trees.")
        if(identical(dirname(p),p)) break
        p <- dirname(p)
      }
    }
    check_private(folder)
    check_private(out)
    if(file.exists(file.path(folder,".synthetic-demo"))) stop("Synthetic inputs detected. Use demo or demo-all.")
    if(mode=="s21"){
      tables <- 21L
      figures <- integer()
    }
    files <- c("prep_input.rds","prep_design_S3.csv",if(mode!="s21")"confidence.csv",
               if(mode %in% c("study","supplement"))"c_anon_order.rds")
    missing <- files[!file.exists(file.path(folder,files))]
    if(length(missing)) stop("Missing study input files: ",paste(missing,collapse=", "))
  }
  if(!is.finite(cores)||cores<1L) stop("Invalid core count.")
  if(.Platform$OS.type=="windows"||interactive()||Sys.getenv("RSTUDIO")=="1") cores <- 1L
  only_fig5 <- mode %in% c("figure5","demo-figure5")
  result <- NULL
  if (!only_fig5) {
    result <- run_supplement(folder,out,tables,figures,cores,synthetic=demo)
  } else {
    if(dir.exists(out) && length(list.files(out,all.files=TRUE,no..=TRUE)))
      stop("Choose a new or empty output directory.")
    dir.create(out,recursive=TRUE,mode="0700",showWarnings=FALSE)
    if(!dir.exists(out)) stop("Cannot create output directory.")
    if(demo) writeLines("Synthetic demonstration only.",file.path(out,"SYNTHETIC_ONLY.txt"))
  }
  if (mode %in% c("demo-all","study") || only_fig5) {
    run_figure5(folder,file.path(out,"Figure5"),cores,synthetic=demo)
  }
  message("Output directory: ", out)
  invisible(result)
}

if(isTRUE(getOption("clinmaia.run",TRUE))) {
  supplementary_tables <- run_cli(if(interactive()) character() else commandArgs(trailingOnly=TRUE))
}
