# Figures S16 and S17. Derive plot coordinates from the individual records.
# Figure S16a shares the unrounded uptake rates in S12. Figure S16b fits a separate
# interaction model on the continuous confidence scale for outcomes with numeric scores.
fig16_predictions <- function(u) {
  fields <- c("outcome","adopted_ai","ai_correct","ai_confidence_percent","rank",
              "sequence","case_set","doctor_id","patient_id")
  if (!all(fields %in% names(u))) stop("Figure S16b requires the case-level response and confidence fields.")
  x <- u[is.finite(u$ai_confidence_percent) & !is.na(u$adopted_ai) &
           !is.na(u$ai_correct),fields,drop=FALSE]
  sets <- split(x,as.character(x$outcome))
  sets <- sets[vapply(sets,function(z)length(unique(z$ai_confidence_percent))>=4L,logical(1))]
  if(!length(sets))stop("No outcome has sufficient continuous confidence values for Figure S16b.")
  result <- lapply(sets,function(z) {
    z <- droplevels(z)
    z$confidence10 <- z$ai_confidence_percent/10
    z$ai_correct <- as.integer(as.character(z$ai_correct))
    stopifnot(setequal(z$ai_correct,0:1))
    # Allow lme4 to omit redundant columns when sequence and case set are collinear.
    varying <- function(v) length(unique(stats::na.omit(v)))>=2
    cv <- c("rank","sequence","case_set")
    cv <- cv[vapply(z[cv],varying,logical(1))]
    ran <- c("doctor_id","patient_id")
    ran <- ran[vapply(z[ran],varying,logical(1))]
    terms <- c("confidence10 * factor(ai_correct)",
               if(length(cv))paste0("factor(",cv,")"),if(length(ran))paste0("(1|",ran,")"))
    f <- stats::as.formula(paste("adopted_ai ~",paste(terms,collapse=" + ")))
    fit <- lme4::glmer(f,data=z,family=stats::binomial(),
       control=lme4::glmerControl(optimizer="bobyqa",optCtrl=list(maxfun=2e5),
                                  check.conv.singular="ignore"))
    if(length(fit@optinfo$conv$lme4$messages))warning(z$outcome[1],"  ",paste(fit@optinfo$conv$lme4$messages,collapse=" "))
    # Use five-point grid values within the observed range, including endpoints on the grid.
    rr <- range(z$ai_confidence_percent)
    grid <- sort(unique(c(floor(rr[1]/5)*5,seq(50,95,5),ceiling(rr[2]/5)*5)))
    grid <- grid[grid>=rr[1] & grid<=rr[2]]
    em <- as.data.frame(emmeans::emmeans(fit,~ai_correct|confidence10,
      at=list(confidence10=grid/10),data=z,type="response"))
    field <- function(choices)em[[intersect(choices,names(em))[1L]]]
    ans <- data.frame(outcome=as.character(z$outcome[1]),ai_correct=as.integer(as.character(em$ai_correct)),
                      ai_confidence_percent=em$confidence10*10,prob=field(c("prob","response")),
                      lower=field(c("asymp.LCL","lower.CL")),upper=field(c("asymp.UCL","upper.CL")))
    if(anyNA(ans) || nrow(ans)!=2L*length(grid))stop("Figure S16b predictions could not be estimated for ",z$outcome[1])
    ans
  })
  out <- do.call(rbind,result); rownames(out)<-NULL; out
}

# Open the vector PDF device for each figure.
supp_pdf_device <- function(file,width,height){
  dir.create(dirname(file),showWarnings=FALSE,recursive=TRUE)
  if(capabilities("cairo")) grDevices::cairo_pdf(file,width=width,height=height,family="sans",bg="white")
  else grDevices::pdf(file,width=width,height=height,family="Helvetica",useDingbats=FALSE)
}

draw_S16 <- function(prep,tables,output_dir,synthetic=FALSE) {
  if (!requireNamespace("ggplot2",quietly=TRUE))stop("Figure S16 requires ggplot2.")
  r <- prep$uptake_rates
  if(is.null(r) || is.null(prep$uptake))stop("Run add_uptake() before drawing Figure S16.")
  z <- fig16_predictions(prep$uptake)
  status <- function(v) factor(ifelse(as.character(v)=="1","Correct AI","Incorrect AI"),
                               levels=c("Correct AI","Incorrect AI"))
  r$AI_status <- status(r$ai_correct);z$AI_status <- status(z$ai_correct)
  r$confidence_high85 <- factor(r$confidence_high85,levels=c("Lower","High"))
  ord <- function(x)factor(x,levels=sort(unique(as.character(x)),method="radix"))
  r$outcome <- ord(r$outcome);z$outcome <- ord(z$outcome)
  pal <- c("Correct AI"="#6F8F83","Incorrect AI"="#B9828B")
  pct <- function(v)sprintf("%.0f%%",100*v)
  pos <- ggplot2::position_dodge(width=.25)
  common <- list(
     ggplot2::scale_y_continuous(labels=pct,limits=c(0,1)),
     ggplot2::scale_color_manual(values=pal),
     ggplot2::theme_classic(base_size=12),
     ggplot2::theme(legend.position="top",strip.text=ggplot2::element_text(size=10),
                     plot.margin=ggplot2::margin(6,15,12,16)))
  p_cat <- ggplot2::ggplot(r,ggplot2::aes(x=confidence_high85,y=rate,colour=AI_status,group=AI_status)) +
    ggplot2::geom_point(position=pos,size=2.8) +
    ggplot2::geom_errorbar(ggplot2::aes(ymin=conf_low,ymax=conf_high),position=pos,width=.12,linewidth=.8)+
    ggplot2::facet_wrap(~outcome,ncol=4)+
    ggplot2::labs(x="AI confidence stratum",y="Physician uptake of AI advice",colour=NULL)+common
  p_cont <- ggplot2::ggplot(z,ggplot2::aes(x=ai_confidence_percent,y=prob,colour=AI_status,fill=AI_status))+
    ggplot2::geom_ribbon(ggplot2::aes(ymin=lower,ymax=upper),alpha=.16,linewidth=0,colour=NA)+
    ggplot2::geom_line(linewidth=1.1)+ggplot2::facet_wrap(~outcome,scales="free_x",ncol=2)+
    ggplot2::scale_fill_manual(values=pal)+
    ggplot2::labs(x="AI confidence (%)",y="Model-adjusted physician uptake",colour=NULL,fill=NULL)+
    common+ggplot2::theme(strip.text=ggplot2::element_text(size=11))
  supp_pdf_device(file.path(output_dir,"FigS16.pdf"),13.3,17.2)
  on.exit(grDevices::dev.off(),add=TRUE)
  grid::grid.newpage()
  print(p_cat,newpage=FALSE,vp=grid::viewport(x=.51,y=.783,width=.965,height=.41))
  print(p_cont,newpage=FALSE,vp=grid::viewport(x=.51,y=.28,width=.965,height=.545))
  grid::grid.text(c("a","b"),x=.01,y=c(.985,.548),gp=grid::gpar(fontsize=19,fontface="bold"))
  if(synthetic) grid::grid.text("SYNTHETIC EXAMPLE",x=.98,y=.986,just="right",gp=grid::gpar(col="#9E461B",fontface="bold"))
  invisible(list(a=prep$uptake_rates,b=z))
}

# Figure S17a compares case-weighted AI accuracy with reading-weighted unaided accuracy.
# These correspond to S26 and S9, respectively, for the study predictions.
# Figure S17b uses assisted readings for all terms, following the joint outcomes in S27.
# The oracle counts a reading as correct when either the clinician or the AI is correct.
# Express both the oracle and observed gains relative to AI accuracy on the same readings.
fig17_values <- function(prep) {
  ids <- c("early_onset_preeclampsia","new_onset_gestational_hypertension",
           "spontaneous_preterm_birth_before_37w","high_risk_pregnancy","vbac_success",
           "intraoperative_hemorrhage_gt_1000ml","neonatal_asphyxia","positive_pressure_ventilation")
  a <- prep$ai_case_predictions
  d <- prep$classification_data
  ans <- lapply(ids,function(id){
    ai <- a[a$outcome==id,,drop=FALSE]
    solo <- d[d$ai=="NoAI" & d$outcome==id,,drop=FALSE]
    assisted <- d[d$ai=="AI" & d$outcome==id,,drop=FALSE]
    stopifnot(nrow(ai)>0,!anyDuplicated(ai$patient_id),nrow(solo)>0,nrow(assisted)>0,
              all(assisted$ai_correct %in% 0:1),all(ai$ai_correct %in% 0:1),
              all(solo$correct_itt %in% 0:1),all(assisted$correct_itt %in% 0:1))
    oracle <- mean(assisted$ai_correct==1L | assisted$correct_itt==1L)
    base <- mean(assisted$ai_correct)
    data.frame(outcome=id,doctor_alone_accuracy=mean(solo$correct_itt),
               AI_alone_accuracy=mean(ai$ai_correct),
               potential_complementarity_gain=oracle-base,
               realized_gain_over_AI=mean(assisted$correct_itt)-base)
  })
  do.call(rbind,ans)
}
draw_S17 <- function(prep,tables,output_dir,synthetic=FALSE){
  d <- fig17_values(prep)
  labels <- c("Early-onset preeclampsia","Gestational hypertension","Spontaneous preterm birth",
              "High-risk pregnancy","VBAC","Intraoperative hemorrhage","Neonatal asphyxia",
              "Positive-pressure ventilation")
  colors <- c(rep("#6D92B2",3),"#8FA79C",rep("#6D92B2",2),rep("#C88A8A",2))
  ink <- "#2D3335"; light <- "#D8D9D5"; ref <- "#84909C"
  supp_pdf_device(file.path(output_dir,"FigS17.pdf"),14,8.2)
  on.exit(grDevices::dev.off(),add=TRUE)
  grid::grid.newpage()
  if(synthetic) grid::grid.text("SYNTHETIC EXAMPLE",x=.985,y=.978,just="right",gp=grid::gpar(col="#9E461B",fontface="bold",fontsize=10))
  # Layout units are hundredths of an inch. Transform the estimates to fixed axis ranges.
  x0 <- function(x)grid::unit(x/1400,"npc")
  y0 <- function(y)grid::unit(1-y/820,"npc")
  line <- function(x,y,a,b,col=ink,lw=2,lt=1)
    grid::grid.segments(x0(x),y0(y),x0(a),y0(b),gp=grid::gpar(col=col,lwd=lw,lty=lt,lineend="butt"))
  tx <- function(x,y,s,sz=17,just="centre",bold=FALSE,col=ink,rot=0)
    grid::grid.text(s,x0(x),y0(y),just=c(just,"centre"),rot=rot,
                    gp=grid::gpar(fontsize=.72*sz,col=col,fontface=if(bold)"bold" else "plain",lineheight=1))
  for(k in 1:2) {
    left <- c(101,844)[k]; top <- 119; width <- 484; bottom <- top+width
    ax <- if(k==1)c(35,95) else c(0,11.5)
    ay <- if(k==1)c(35,95) else c(-40,13)
    xt <- if(k==1)seq(40,90,10) else seq(0,10,2)
    yt <- if(k==1)seq(40,90,10) else seq(-40,10,10)
    x <- function(v)left+width*(v-ax[1])/diff(ax)
    y <- function(v)bottom-width*(v-ay[1])/diff(ay)
    tx(left-81,31,letters[k],28,bold=TRUE)
    tx(left+width/2,66,c("Task-specific performance:\nAI alone versus doctors alone",
        "Potential complementarity versus\nrealized human-AI gain")[k],24,bold=TRUE)
    line(x(xt),top,x(xt),bottom,light,1.35);line(left,y(yt),left+width,y(yt),light,1.35)
    line(left,top,left,bottom,ink,2.5);line(left,bottom,left+width,bottom,ink,2.5)
    line(x(xt),bottom,x(xt),bottom+8,ink,2.3);line(left-8,y(yt),left,y(yt),ink,2.3)
    tx(x(xt),bottom+22,xt,17);tx(left-14,y(yt),yt,17,just="right")
    line(x(ax[1]),y(ax[1]),x(ax[2]),y(ax[2]),ref,2.8,"53")
    if(k==1){
      xx <- d$doctor_alone_accuracy*100; yy <- d$AI_alone_accuracy*100
      tx(x(75),y(77.8),"Equal performance",16,col=ref,rot=45)
    }else{
      line(x(0),y(0),x(ax[2]),y(0),ref,2.8)
      xx <- d$potential_complementarity_gain*100; yy <- d$realized_gain_over_AI*100
      tx(x(7.5),y(9.9),"Perfect conversion",15.5,col=ref,rot=atan(diff(ax)/diff(ay))*180/pi)
    }
    if(any(xx<ax[1]|xx>ax[2]|yy<ay[1]|yy>ay[2]))stop("Figure S17 estimates exceed the plotting range. Expand the axis limits.")
    px <- x(xx)
    py <- y(yy)
    lx <- px
    ly <- py
    if (synthetic) {
      # Separate overlapping labels in the compact example. Dots stay at the estimates.
      gap <- as.matrix(dist(cbind(px,py)))
      diag(gap) <- Inf
      for (a in which(apply(gap,1,min)<18)) {
        b <- which.min(gap[a,])
        shift <- if(a<b) -24 else 24
        ly[a] <- py[a]+shift
        lx[a] <- px[a]+11
        line(px[a],py[a],lx[a],ly[a],colors[a],1.25)
        grid::grid.circle(x0(px[a]),y0(py[a]),r=grid::unit(.028,"inches"),
                          gp=grid::gpar(col="white",fill=colors[a],lwd=.6))
      }
    }
    grid::grid.circle(x0(lx),y0(ly),r=grid::unit(.086,"inches"),gp=grid::gpar(col="white",fill=colors,lwd=.75))
    tx(lx,ly,seq_along(xx),14.3,bold=TRUE,col="white")
    tx(left+width/2,bottom+48,c("Doctor-alone accuracy (%)","Potential oracle gain (percentage points)")[k],18.5,bold=TRUE)
    tx(left-65,top+width/2,c("AI-alone accuracy (%)","Realized gain over AI alone\n(percentage points)")[k],18.5,bold=TRUE,rot=90)
    for(j in seq_along(labels)) {
      tx(left-4+((j-1)%/%4)*264,bottom+82+((j-1)%%4)*33,paste(j,labels[j],sep="  "),16,just="left")
    }
  }
  invisible(d)
}
