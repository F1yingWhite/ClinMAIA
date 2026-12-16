# Fetal growth prediction and Bland-Altman agreement in Tables S6-S8 and Figure S15.
# Use individual estimates for plotted points and unrounded S8 estimates for reference lines.
.growth_labels <- c(bpd_percentile = "Biparietal diameter percentile",
                    hc_percentile = "Head circumference percentile",
                    ac_percentile = "Abdominal circumference percentile",
                    fl_percentile = "Femur length percentile",
                    efw_percentile = "Estimated fetal weight percentile")

growth_tables <- function(prep, cores = 1L, cache_dir = NULL) {
  d <- prep$growth_data
  # S6 and S8 report planned general obstetrics allocations from S3.
  allocation <- prep$allocation
  if (is.null(allocation)) {
    paths <- c("data/prep_design_S3.csv","prep_design_S3.csv")
    path <- paths[file.exists(paths)][1L]
    if (is.na(path)) stop("Tables S6 and S8 require the S3 allocation by centre and specialty.")
    allocation <- read.csv(path, stringsAsFactors=FALSE)
  }
  ob <- allocation[allocation$specialty == "General obstetrics", , drop=FALSE]
  stopifnot(nrow(ob)>0L, !anyDuplicated(ob$centre), all(is.finite(ob$clinicians)))
  doctors <- sum(ob$clinicians)
  centres <- length(unique(ob$centre))
  stopifnot(setequal(as.character(d$outcome), names(.growth_labels)))
  ci <- function(estimate, se) sprintf("(%.3f, %.3f)", estimate-1.96*se, estimate+1.96*se)
  rows6 <- rows7 <- rows8 <- list()
  for (code in names(.growth_labels)) {
    one <- droplevels(d[d$outcome == code, , drop=FALSE])
    label <- unname(.growth_labels[code])
    one$ai <- factor(one$ai, levels=c("NoAI","AI"))
    one$signed <- one$answer_num-one$truth_num
    valid <- one$valid_numeric %in% TRUE & is.finite(one$signed)
    for (arm in levels(one$ai)) {
      key <- paste(code,arm,sep="__")
      in_arm <- one$ai==arm
      ref <- in_arm & one$reference_valid %in% TRUE
      take <- in_arm & valid
      delta <- one$signed[take]
      denom <- sum(ref)
      n <- length(delta)
      stopifnot(denom>0, n>1, n<=denom)
      aid <- if (arm=="AI") "Yes" else "No"
      bias <- mean(delta)
      sd_delta <- sd(delta)
      mse <- mean(delta^2)
      cases <- length(unique(one$case_id[take]))

      # S6 uses all valid references for response rates and only valid estimates for prediction errors.
      rows6[[key]] <- data.frame(
        outcome=label, ai=aid, coverage=n/denom,
        unable_rate=sum(one$unable[ref]==1L,na.rm=TRUE)/denom,
        invalid_rate=sum(one$invalid_numeric[ref]==1L,na.rm=TRUE)/denom,
        mae=mean(abs(delta)),mse=mse,rmse=sqrt(mse),bias=bias,sd_error=sd_delta,
        median_absolute_error=median(abs(delta)),within_10_points=mean(abs(delta)<=10),
        n_centres=centres,n_doctors=doctors,n_cases=cases,
        stringsAsFactors=FALSE)

      # S8 retains unrounded agreement limits for Figure S15. Combine each pair of confidence limits.
      se_loa <- sd_delta*sqrt(1/n + 1.96^2/(2*(n-1)))
      lo <- bias-1.96*sd_delta
      hi <- bias+1.96*sd_delta
      rows8[[key]] <- data.frame(
        outcome=label, ai=aid, mean_bias=bias, bias_ci=ci(bias,sd_delta/sqrt(n)),
        sd_difference=sd_delta, lower_loa=lo, lower_loa_ci=ci(lo,se_loa),
        upper_loa=hi, upper_loa_ci=ci(hi,se_loa),
        n_centres=centres,n_doctors=doctors,n_cases=cases,
        stringsAsFactors=FALSE)
    }
    # S7 adjusts for period and case set, with crossed random intercepts for clinicians and cases.
    z <- droplevels(one[valid,,drop=FALSE])
    fixed <- c("period","case_set")
    fixed <- fixed[vapply(z[fixed], function(x)length(unique(na.omit(x)))>1L,logical(1))]
    rhs <- c("ai", fixed, "(1|doctor_id)","(1|case_id)")
    stopifnot(nlevels(z$ai)==2L, nrow(z)>=20L)
    contrasts(z$ai) <- contr.treatment(levels(z$ai),base=1L)
    for (endpoint in c("Absolute error","Signed error")) {
      z$err <- if (endpoint=="Absolute error") abs(z$signed) else z$signed
      fit <- lme4::lmer(as.formula(paste("err ~",paste(rhs,collapse=" + "))),
                        data=z, REML=FALSE)
      b <- unname(lme4::fixef(fit)["aiAI"])
      se <- unname(sqrt(as.matrix(stats::vcov(fit))["aiAI","aiAI"]))
      stopifnot(is.finite(b),is.finite(se),se>0)
      rows7[[length(rows7)+1L]] <- data.frame(
        outcome=label,endpoint=endpoint,contrast="Doctor + AI vs Doctor alone",
        estimate=b,std_error=se,ci=ci(b,se),p_value=2*pnorm(-abs(b/se)),
        stringsAsFactors=FALSE)
    }
  }
  bind <- function(items) { z <- do.call(rbind,items); rownames(z)<-NULL; z }
  # List AC, BPD, EFW, FL and HC in that order, with AI assistance first within each measure.
  list(S6=bind(rows6),S7=bind(rows7),S8=bind(rows8[order(names(rows8),method="radix")]))
}

# Figure S15 displays hexagonal counts in a two-by-five grid.
# Binning changes the shading only. The agreement lines use Table S8.
draw_S15 <- function(prep,tables,output_dir,synthetic=FALSE) {
  dir.create(output_dir,recursive=TRUE,showWarnings=FALSE)
  path <- file.path(output_dir,"FigS15.pdf")
  d <- prep$growth_data
  d <- d[d$valid_numeric %in% TRUE & is.finite(d$answer_num) & is.finite(d$truth_num),,drop=FALSE]
  s <- tables$S8
  # Extract unrounded S8 estimates by position, independently of display labels.
  stopifnot(ncol(s)==12L)
  BA <- data.frame(code=names(.growth_labels)[match(s[[1]],.growth_labels)],
                   ai=ifelse(s[[2]]=="Yes","AI","NoAI"),
                   bias=as.numeric(s[[3]]),lo=as.numeric(s[[6]]),hi=as.numeric(s[[8]]))
  if(anyNA(BA) || anyDuplicated(BA[c("code","ai")]))stop("Figure S15 requires one S8 result for each measure and assistance group.")
  # Assign each point to the nearest centre on two offset grids to form hexagonal bins.
  hexagons <- function(x,y, nx=30L) {
    ny <- floor(nx/sqrt(3))
    rx <- range(x); ry <- range(y)
    rx <- rx+c(-1,1)*1e-9*diff(rx)
    dx <- diff(rx)/nx; dy <- diff(ry)/ny
    stopifnot(dx>0,dy>0)
    xx <- (x-rx[1])/dx
    yy <- (y-ry[1])/dy
    x1 <- round(xx); y1 <- round(yy)
    x2 <- floor(xx)+0.5; y2 <- floor(yy)+0.5
    even <- (x1-xx)^2+3*(y1-yy)^2 < (x2-xx)^2+3*(y2-yy)^2
    centers <- aggregate(rep(1L,length(x)),list(i=ifelse(even,x1,x2),j=ifelse(even,y1,y2)),sum)
    stopifnot(sum(centers$x)==length(x))
    intensity <- (centers$x-1)/max(1,max(centers$x)-1)
    grey_level <- approx(seq(0,1,length.out=9),c(255,240,217,189,150,115,82,37,0),xout=intensity)$y
    colors <- gray(0.15 + 0.85*grey_level/255)
    horizontal <- dx*c(0.5,0.5,0,-0.5,-0.5,0)
    vertical <- dy*c(-1,1,2,1,-1,-2)/6
    px <- rbind(outer(horizontal, rx[1]+centers$i*dx, "+"),NA_real_)
    py <- rbind(outer(vertical, ry[1]+centers$j*dy, "+"),NA_real_)
    polygon(c(px),c(py),col=colors,border=NA)
  }
  if (capabilities("cairo")) {
    grDevices::cairo_pdf(path,width=16,height=6.89,family="sans")
  } else {
    grDevices::pdf(path,width=16,height=6.89,family="Helvetica",useDingbats=FALSE)
  }
  on.exit(grDevices::dev.off(),add=TRUE)
  par(mai=rep(0,4),xaxs="i",yaxs="i",lend="butt",fg="#1D1D1D",col="#111111")
  for(i in 1:2)for(j in 1:5){
    arm <- c("NoAI","AI")[i]
    code <- names(.growth_labels)[j]
    sub <- d[d$ai==arm & d$outcome==code,,drop=FALSE]
    vals <- BA[BA$code==code & BA$ai==arm,,drop=FALSE]
    stopifnot(nrow(vals)==1,nrow(sub)>0)
    x0 <- 0.060 + (j-1)*0.1887
    y0 <- c(.475,.079)[i]
    par(fig=c(x0,x0+.170,y0,y0+.357),new=(i>1||j>1))
    plot.new(); plot.window(c(0,100),c(-100,100))
    hexagons((sub$answer_num+sub$truth_num)/2,sub$answer_num-sub$truth_num)
    col_line <- c("#91899D","#6F9486")[i]
    abline(h=0,col="#CBC9CB",lwd=1.3)
    abline(h=vals$bias,col=col_line,lwd=2.7)
    abline(h=c(vals$lo,vals$hi),col=col_line,lty="42",lwd=2.05)
    box(lwd=1.2)
    axis(1,at=seq(0,100,20),labels=(i==2),tck=-.021,mgp=c(0,.32,0),cex.axis=.90,lwd=1)
    axis(2,at=seq(-100,100,25),labels=(j==1),las=1,tck=-.021,mgp=c(0,.47,0),cex.axis=.90,lwd=1)
    text(2,89,sprintf("Bias %.1f   LoA %.1f to %.1f",vals$bias,vals$lo,vals$hi),
         adj=c(0,.5),cex=.69)
    if(i==1)text(50,113,paste(c("BPD","HC","AC","FL","EFW")[j],"centile"),
                 cex=1.03,font=2,xpd=NA)
    if(i==2)text(50,-131,"Mean estimate and reference",cex=.84,xpd=NA)
    if(j==1) {
      text(-30,0,c("Doctor alone","Doctor + AI")[i],cex=.82,srt=90,xpd=NA)
      text(-24,0,"Difference (percentage points)",cex=.82,srt=90,xpd=NA)
    }
  }
  par(fig=c(0,1,0,1),new=TRUE)
  plot.new();plot.window(c(0,1),c(0,1))
  text(.5,.97,"Agreement of fetal growth centile estimates with reference values",font=2,cex=1.4)
  if(synthetic) text(.986,.973,"SYNTHETIC EXAMPLE",col="#9E461B",font=2,adj=c(1,.5),cex=.85)
  invisible(path)
}
