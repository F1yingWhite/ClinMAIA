# Run from clinician_evaluation/ after a demo, e.g. Rscript tests/check_demo.R outputs/demo-all
# This file is an independent output check. It is never sourced by the analysis.
args <- commandArgs(trailingOnly=TRUE)
if(length(args)>1L) stop("Supply at most one synthetic output directory.")
out <- if(length(args)) args[1L] else "outputs/demo"
if(!file.exists(file.path(out,"SYNTHETIC_ONLY.txt")))
  stop("Choose a synthetic demo output folder.")
csv <- function(...) read.csv(file.path(out,...),check.names=FALSE,stringsAsFactors=FALSE,
                              na.strings=c("/","NA"),fileEncoding="UTF-8")
exists_nonempty <- function(paths){
  files <- file.path(out,paths)
  stopifnot(all(file.exists(files)),all(file.info(files)$size>0))
}
map <- read.delim("docs/analysis_map.tsv",fileEncoding="UTF-8",check.names=FALSE,quote="")
layout <- read.delim("config/layout.tsv",fileEncoding="UTF-8",check.names=FALSE,quote="")
has_sup <- dir.exists(file.path(out,"tables"))
has_fig <- dir.exists(file.path(out,"Figure5"))
is_full <- file.exists(file.path(out,"Tables_S4_S32.xlsx"))
stopifnot(has_sup||has_fig)
if (is_full) stopifnot(has_fig)
if(has_sup) {
  ids <- if(is_full) 4:32 else c(6:9,11,13,14,19,26,27)
  plots <- if(is_full) 15:17 else c(15L,17L)
  exists_nonempty(c("sessionInfo.txt",paste0("FigS",plots,".pdf"),
                    if(is_full) "Tables_S4_S32.xlsx" else "Tables_selected.xlsx"))
  stopifnot(setequal(list.files(file.path(out,"tables"),pattern="[.]csv$"),paste0("S",ids,".csv")))
  for (id in paste0("S",ids)) {
    d <- csv("tables",paste0(id,".csv"))
    stopifnot(nrow(d)==map$synthetic_rows[map$display==id],
              identical(names(d),layout$flat_header[layout$id==id]))
  }
  ref <- read.delim("tests/expected/S26_synthetic.tsv",fileEncoding="UTF-8",check.names=FALSE)
  ai <- csv("tables","S26.csv")
  j <- match(ref$Outcome,ai$Outcome)
  stopifnot(!anyNA(j),!anyDuplicated(j),all(ref[[1]]==ai[[1]][j]))
  for(key in names(ref)[3:5]) stopifnot(max(abs(ref[[key]]-ai[[key]][j]))<1e-10)
  growth <- csv("tables","S7.csv")
  stopifnot(nrow(growth)==10L,all(is.finite(growth[[4]])),all(growth[[5]]>0))
  reads <- csv("tables","S9.csv")
  stopifnot(max(abs(rowSums(reads[,4:6])-1))<1e-9)
  if(is_full) {
    s <- csv("tables","S21.csv")
    primary <- s$Metric==ifelse(s[["Task name"]]=="VBAC-P","Overall accuracy","Overall sensitivity")
    stopifnot(nrow(s)==56L,ncol(s)==9L,sum(primary)==8L)
    for(index in list(primary,!primary)){
      lrt <- s[["Interaction LRT P value"]][index]
      q <- s[["FDR-adjusted interaction P value"]][index]
      stopifnot(all(is.finite(lrt)),max(abs(p.adjust(lrt,"BH")-q))<1e-9)
    }
  }
  message("Passed synthetic checks for ",length(ids)," tables and ",length(plots)," supplementary plots.")
}
if(has_fig) {
  exists_nonempty(file.path("Figure5",c("sessionInfo.txt","Figure5_complete.pdf","Figure5_complete.png",
                                     file.path("panels",paste0("Figure5",letters[1:9],".pdf")))))
  fig <- function(key) csv("Figure5","tables",paste0(key,".csv"))
  counts <- fig("A_design")
  stopifnot(counts$centres==8L,counts$clinicians_design==168L,counts$tasks==7L,
            counts$sequences==4L,nrow(fig("model_diagnostics"))==83L,
            nrow(fig("HI_radar"))==40L,nrow(fig("B_growth"))==6L)
  b <- fig("B_binary")
  stopifnot(nrow(b)==32L,max(abs(b$AI-b$NoAI-b$change))<1e-7)
  j <- fig("E_joint")
  stopifnot(max(abs(rowSums(j[,-1])-100))<1e-7)
  f <- fig("F_counts")
  stopifnot(nrow(f)==32L,all(f$n>0),max(abs(f$events/f$n-f$estimate))<1e-9,
            sum(fig("F_match")$n_cases)==128L)
  if(has_sup && is_full){
    uptake <- csv("tables","S12.csv")
    values <- fig("F_uptake")
    # The two exports use the same outcome order. Check all uptake rates at table precision.
    for(i in 1:4){
      rounded <- as.numeric(substr(uptake[[i+3]],1L,5L))
      stopifnot(max(abs(rounded-values[[i+1]]/100))<=0.000501)
    }
  }
  message("Passed synthetic checks for Figure 5a-i.")
}
