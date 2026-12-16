# 6. Shared styles and drawing helpers ------------------------------------------------------
ink <- "#332D3C"; pale <- "#E3DDE7"; muted <- "#A9A2AD"
bars <- c("#6E688E","#B8879B","#8292AA","#C79A8B")
sage <- "#748E84"; teal <- "#5E9089"; rose <- "#B3889A"
agecol <- c("#60547D","#9E758C","#CB99A8"); regcol <- c("#657393","#BC8C71")
steel <- "#527598"; brick <- "#AD787A"; joint <- c("#728F83","#C18C9A","#7E8FAB","#9D8D89")
# Use a private environment so nested drawing helpers share the page bounds.
canvas <- new.env(parent=emptyenv())
canvas$bounds <- c(0,0,1600,1943)
X <- function(x) unit((x-canvas$bounds[1])/canvas$bounds[3],"npc")
Y <- function(y) unit(1-(y-canvas$bounds[2])/canvas$bounds[4],"npc")
W <- function(w) unit(w/canvas$bounds[3],"npc")
H <- function(h) unit(h/canvas$bounds[4],"npc")
pen <- function(col,w=1,fill=NA,lt=1) gpar(col=col,lwd=.96*w,fill=fill,lty=lt,lineend="butt",linejoin="round")
rect <- function(x,y,w,h,fill,border=NA,lw=1,rad=0){
  if(rad>0) grid.roundrect(X(x+w/2),Y(y+h/2),W(w),H(h),r=W(rad),gp=pen(border,lw,fill))
  else grid.rect(X(x+w/2),Y(y+h/2),W(w),H(h),gp=pen(border,lw,fill))
}
line <- function(x,y,u,v,col=ink,lw=1,lt=1) grid.segments(X(x),Y(y),X(u),Y(v),gp=pen(col,lw,lt=lt))
path <- function(x,y,col=ink,lw=1,lt=1) grid.lines(X(x),Y(y),gp=pen(col,lw,lt=lt))
poly <- function(x,y,fill,border=NA,lw=1) grid.polygon(X(x),Y(y),gp=pen(border,lw,fill))
dot <- function(x,y,r,fill,border=NA,lw=1) grid.circle(X(x),Y(y),r=W(r),gp=pen(border,lw,fill))
txt <- function(x,y,s,sz=13,col=ink,align="centre",bold=FALSE,rot=0,limit=Inf){
  style <- function(size) gpar(col=col,fontsize=size*.72,fontfamily="sans",fontface=if(bold)"bold" else "plain",lineheight=.98)
  if(is.finite(limit)) {
    if(limit<=0) return(invisible(NULL))
    wd <- convertWidth(grobWidth(textGrob(s,gp=style(sz))),"inches",valueOnly=TRUE)*100
    sz <- sz*min(1,limit/max(wd,.001))
  }
  if(!capabilities("cairo"))s <- gsub("≥",">=",s,fixed=TRUE)
  grid.text(s,X(x),Y(y),just=c(align,"centre"),rot=rot,gp=style(sz))
}
label <- function(x,y,s) txt(x,y,s,35,"black",bold=FALSE)
fmt <- function(n) sprintf("%+.1f",n)
whisker <- function(lo,hi,x,y,col,cap=4,lw=3,r=4){
  line(lo,y,hi,y,col,lw); line(c(lo,hi),y-cap,c(lo,hi),y+cap,col,lw)
  dot(x,y,r,col,"white",1.4)
}
# Vector pictograms for the study design. All positions use the same units
# as the manuscript layout, with the origin at the upper left of the page.
icon <- function(n,x,y,w,h){
  navy <- "#4F627D"; blue <- "#84A0B5"; mist <- "#E3ECF1"
  grape <- "#796383"; pink <- "#BE8290"; paper <- "#FBFAFC"
  if(n %in% c("north","west")){
    count <- if(n=="north")design$n_nonwestern else design$n_western
    for(i in seq_len(count)){
      cx <- x+(i-.5)*w/count
      rect(cx-17,y+12,34,21,mist,navy,1.3,1.6)
      rect(cx-9,y+1,18,32,paper,navy,1.3,1.6)
      rect(cx-10,y,20,3,navy)
      rect(cx-2,y+5,4,11,pink); rect(cx-5.5,y+8.5,11,4,pink)
      for(z in c(-13,13))rect(cx+z-1.7,y+c(16,22,28),3.4,3.1,blue)
      rect(cx-5,y+21,10,12,blue); line(cx,y+21,cx,y+33,paper,1.1)
      line(cx-19,y+33,cx+19,y+33,navy,1.7)
    }
    return(invisible(NULL))
  }
  if(n=="doctors"){
    for(i in 1:3){
      cx <- x+c(41,138,233)[i]
      hair <- c("#48465B","#6B5260","#9C96A2")[i]
      skin <- c("#E4B192","#D09B80","#ECC3A6")[i]
      if(i==2)rect(cx-17,y+3,34,37,hair,rad=12)
      rect(cx-27,y+39,54,33,paper,navy,1.5,10)
      rect(cx-7,y+29,14,14,skin)
      poly(cx+c(-11,11,0),y+c(39,39,67),c(blue,grape,sage)[i])
      path(cx+c(-12,-17,-10,-14,0,14,10,17,12),
           y+c(38,46,47,51,67,51,47,46,38),navy,1.35)
      dot(cx,y+18,16,hair)
      dot(cx,y+21,13.2,skin)
      poly(cx+c(-14,-13,0,13,14,6,-2,-7),y+c(17,9,4,9,16,14,10,15),hair)
      dot(cx+c(-5,5),y+20,1.25,navy)
      path(cx+c(-3,0,3),y+c(26,27,26),navy,1.1)
      if(i==3){
        dot(cx+c(-5.4,5.4),y+20,4.2,NA,navy,1.3)
        line(cx-1.5,y+20,cx+1.5,y+20,navy,1.2)
      }
      path(cx+c(-12,-19,-19,-16,-12),y+c(38,44,55,59,59),navy,1.8)
      dot(cx-12,y+59,2.6,blue,navy,1.25)
      rect(cx+9,y+55,12,8,mist,blue,1)
      rect(cx+11,y+57,7,2,pink)
    }
    return(invisible(NULL))
  }
  cx <- x+w/2; cy <- y+h/2
  if(n=="form"){
    rect(x+3,y+5,w-6,h-7,mist,navy,1.8,3)
    rect(x+7,y+9,w-14,h-15,paper)
    rect(cx-8,y+1,16,10,blue,navy,1.5,2.6)
    for(j in 0:2){
      yy <- y+18+9*j
      path(x+c(9,11,15),yy+c(0,2,-3),sage,1.8)
      line(x+18,yy,x+28,yy,navy,1.6)
    }
  } else if(n=="gauge"){
    a <- seq(pi,2*pi,length.out=61)
    for(i in 1:3){
      z <- a[(1:21)+20*(i-1)]
      path(cx+16*cos(z),cy+8+16*sin(z),c(pink,"#D8AE83",sage)[i],5)
    }
    line(cx,cy+8,cx+7,cy-5,navy,2.4)
    dot(cx,cy+8,3.2,navy)
  } else if(n=="comment"){
    poly(x+c(2,39,39,18,9,9,2),y+c(5,5,30,30,37,30,30),mist,navy,1.9)
    line(x+8,y+c(12,17,22),x+c(32,32,23),y+c(12,17,22),navy,1.8)
  } else if(n=="clock"){
    dot(cx,cy,17,paper,navy,2)
    a <- (0:11)*pi/6
    line(cx+13*cos(a),cy+13*sin(a),cx+15*cos(a),cy+15*sin(a),blue,1.5)
    path(cx+c(0,0,9),cy+c(-10,0,4),navy,2.6)
    dot(cx,cy,2.3,pink)
  }
}
draw_a <- function(){
  label(94,31,"a")
  p <- c(116,393,674,1022,1311); q <- c(373,650,1005,1291,1575)
  heads <- c("Participating centres","Clinician cohort","Clinical tasks","Crossover design","Outputs and evaluation")
  purple <- "#736180"; black <- "#111111"
  for(j in 1:5){
    x <- p[j]; z <- q[j]
    poly(c(x,z-16,z,z-16,x),c(24,24,41,59,59),c("#EEDAC6","#EDDCDE","#E3DDEB","#D9CFE2","#EEDAC6")[j])
    txt(x+16,41,heads[j],18.7,black,"left",TRUE,limit=z-x-36)
    if(j<5) line(z+11,40,z+11,376,pale,1.4)
  }
  big <- function(x,v) txt(x,87,v,36,purple,"left",TRUE)
  left <- function(x,y,s,size=17,b=FALSE,m=260) txt(x,y,s,size,black,"left",b,limit=m)
  big(130,design$n_centres); left(159,92,"centres",22,TRUE)
  icon("north",114,124,225,35); icon("west",114,226,132,35)
  left(97,176,sprintf("Non-western-China centres (n=%d)",design$n_nonwestern),18,TRUE,280)
  left(97,198,"HZ, GZ, WH, JN, HB",18); line(102,218,350,218,pale,1.3)
  left(99,278,sprintf("Western-China centres (n=%d)",design$n_western),18,TRUE); left(99,300,"YC, HH, LZ",18)
  big(404,A_clinicians); left(472,92,"clinicians",22,TRUE);left(405,121,paste(design$n_groups,"seniority groups"),22,TRUE,239)
  line(c(467,572),163,c(467,572),333,pale,1.3);icon("doctors",381,168,278,74)
  for(j in 1:3){
    x <- c(422,519,614)[j]; txt(x,266,c("Junior","Intermediate","Senior")[j],16,black,bold=TRUE,limit=97)
    txt(x,286,paste("Group",levels(prep$classification_data$rank)[j]),15.6,black)
  }
  big(689,design$n_tasks);left(716,92,"tasks",22,TRUE);dot(781,91,2,black)
  big(793,unique(design$cases_per_task));left(857,92,"cases each",22,TRUE,140)
  content <- c("Prediction of early-onset pre-eclampsia\nand gestational hypertension",
    "Prediction of spontaneous preterm birth","Prediction of pregnancy risk associated\nwith fetal structural anomalies",
    "Prediction of fetal growth trajectory","Prediction of vaginal birth after caesarean",
    "Prediction of major intraoperative haemorrhage\n  (≥1,000 mL) in women with placenta praevia",
    "Prediction of neonatal asphyxia and\npositive-pressure ventilation at birth")
  for(j in 1:7){
    y <- 127+(j-1)*36.6;dot(697,y,14.5,"#E8E5EC");txt(697,y,j,18,purple)
    left(726,y+1,content[j],13.5,FALSE,271)
    if(j<7)line(721,y+19,987,y+19,pale,1.3)
  }
  txt(1037,81,design$n_sequences,36,purple,"left",TRUE);left(1065,85,"balanced sequences",22,TRUE,218)
  rect(1024,103,265,22,"#F3EDE8");txt(1156,115,"Case split (per task)",17,black)
  bg <- c(A="#E4DFEC",B="#EFDDCC")
  badge <- function(x,y){rect(x-12,y-9,24,18,"#CC9397", "white",1,3);txt(x,y,"AI",14,"white")}
  for(j in 1:2){
    x <- c(1025,1160)[j];rect(x,129,128,33,bg[j]);txt(x+64,146,sprintf("%s group n=%d",names(bg)[j],unique(design$cases_per_set[,j])),16,black)
  }
  for(j in 1:4){
    y <- 190+(j-1)*41.7; dot(1053,y,14,"#E8E5EC"); txt(1053,y,j,18,purple)
    for(k in 1:2){
      x <- c(1117,1229)[k]; idx <- which(assignment$sequence==paste0("S",j) & assignment$period==paste0("P",k))
      stopifnot(length(idx)==1L)
      z <- as.character(assignment$case_set[idx])
      dot(x,y,17,bg[z]);txt(x,y,z,18,black)
      if(assignment$ai[idx]=="AI")badge(x+18,y+10)
    }
    if(j<4)line(1072,y+21,1286,y+21,pale,1.3)
  }
  badge(1104,361);left(1117,362,"AI-assisted",16)
  left(1325,87,"Clinician submissions",22,TRUE,244);left(1339,112,"(per case)",21)
  for(j in 1:4){
    y <- c(161,216,269,320)[j]; h <- c(49,33,40,40)[j]
    icon(c("form","gauge","comment","clock")[j],1330,y-h/2,c(38,38,41,41)[j],h)
    left(1382,y,c("Decision outcome","Confidence score (0-100)","Rationale","Automatic time logging")[j],16,FALSE,182)
    if(j<4)line(1321,c(191,243,295)[j],1559,c(191,243,295)[j],pale,1.4)
  }
}
# 7. Performance, coverage and interpretation time --------------------------------------------------
draw_b <- function(){
  label(131,453,"b")
  legend_names <- c("Accuracy","Sensitivity","Specificity","Unable-to-answer rate","MAE","Doctor-alone baseline")
  lx <- c(369,447,529,609,755,815,968)
  for(k in 1:6){
    if(k==6)dot(lx[k],466,5,"white",ink,2.6) else rect(lx[k]-6,460,12,12,c(bars,sage)[k])
    txt(lx[k]+11,466,legend_names[k],12,ink,"left",limit=lx[k+1]-23-lx[k])
  }
  yb <- 724; xx <- 138+c(0,3,4,6,8)*79
  for(k in 1:4){
    rect(xx[k],490,xx[k+1]-xx[k]-1,234,c("#F9F7F9","#F0F1F4","#F9F6F5","#F4EFF2")[k])
    txt(mean(xx[k:(k+1)]),500,c("Maternal risk","Fetal risk","Labour and delivery","Neonatal transition")[k],14,"#5E5268",limit=diff(xx)[k]-5)
  }
  for(t in seq(0,100,20)){
    y <- yb-t*2.08;line(138,y,770,y,pale);txt(132,y,t,12,ink,"right")
  }
  line(138,491,138,yb);line(138,yb,770,yb);txt(111,629,"Adjusted rate (%)",14,rot=90)
  bar <- function(x,w,ai,no,change,scale,color,top){
    y <- yb-ai*scale; z <- yb-no*scale
    rect(x-w/2,y,w,yb-y,color,"white",.9)
    dot(x,z,3.5,"white","#403A46",2.7)
    s <- fmt(change)
    txt(x,max(top+if(nchar(s)>4)16 else 13,min(y-2,z-5)-if(nchar(s)>4)19 else 15),s,12.3,rot=90)
  }
  for(i in 1:8){
    data <- ordered_rows(subset(B_binary,endpoint==ends[i]),"metric",metrics)
    mid <- 138+(i-.5)*79
    for(j in 1:4)bar(mid+(j-2.5)*17.5,16.4,data$AI[j],data$NoAI[j],data$change[j],2.08,bars[j],511)
    txt(mid,742,ends[i],12,limit=75)
  }
  rect(782,490,190,234,"#F1F2EF")
  max_mae <- if(synthetic)max(30,5*ceiling(max(B_growth$AI,B_growth$NoAI)/4)) else 30
  mae_scale <- 7.73*30/max_mae
  for(t in seq(0,max_mae,if(max_mae>35)10 else 5)){
    y <- yb-t*mae_scale;line(782,y,972,y,pale);txt(976,y,t,12,ink,"left")
  }
  line(782,yb,972,yb);line(972,yb,972,491)
  txt(877,501,"Fetal growth trajectory",14,"#5E5268")
  for(i in 1:6){
    x <- 798+(i-1)*31.6; z <- B_growth[i,]
    bar(x,21,z$AI,z$NoAI,z$change,mae_scale,if(i==1)sage else "#8FA49A",510)
    txt(x-6,743,z$endpoint,12,rot=45)
  }
}
draw_c <- function(){
  label(1024,453,"c")
  span <- if(synthetic)max(25,5*ceiling(max(abs(as.matrix(C_heatmap[,2:3])))/5)) else 25
  color <- colorRampPalette(c("#B97786","#F6F4F3","#718F82"))(201)
  txt(1098,494,"Coverage",11);txt(1178,489,"Determinate\naccuracy",11)
  for(i in 1:8){
    y <- 523+(i-1)*24.5;txt(1054,y,ends[i],10.6,ink,"right")
    for(k in 1:2){
      n <- C_heatmap[i,k+1];x <- 1098+(k-1)*80
      rect(x-39,y-11.3,78,22.6,color[max(1,min(201,101+round(n*100/span)))])
      txt(x,y,fmt(n),12.7,"#25222A")
    }
  }
  for(k in 0:19)rect(1038+k*9.6,711,9.75,8,color[1+round(k*200/19)])
  txt(c(1038,1134,1230),732,c(paste0("-",span),"0",paste0("+",span)),12,"#645968")
  txt(1134,749,"Change (percentage points)",11,"#645968")
}
draw_d <- function(){
  label(1264,452,"d")
  ticks <- seq(0,50,10)
  if(synthetic) ticks <- pretty(range(c(0,1.25*D_time$lower,1.4*D_time$upper)),n=5)
  scale <- 220/diff(range(ticks))
  Xd <- function(z)1318+scale*(z-min(ticks))
  for(i in 1:7){
    r <- D_time[i,];y <- 497+(i-1)*32.1; col <- if(r$ns==1)muted else bars[1]
    txt(1306,y,r$task,12,ink,"right")
    rect(min(Xd(0),Xd(r$saving)),y-9.5,abs(r$saving)*scale,19,"#D9D2E1")
    whisker(Xd(r$lower),Xd(r$upper),Xd(r$saving),y,col,4.5,3.3,4.6)
    txt(Xd(r$upper)+9,y,paste0(sprintf("%.1f%%",r$saving),if(r$ns==1)"  ns" else ""),14,col,"left",limit=1549-Xd(r$upper))
  }
  line(Xd(0),479,Xd(0),712,ink,1.5);line(1318,712,1538,712)
  txt(Xd(ticks),726,ticks,13);txt(1428,743,"Model-estimated time saving (%)",13.5)
}
# 8. Decisions and confidence --------------------------------------------------------
draw_e <- function(){
  label(121,838,"e")
  starts <- c(124,242,398,544,695)
  for(k in 1:4){
    rect(starts[k],860,12,12,joint[k])
    txt(starts[k]+17,866,c("AI & clinician correct","Correct AI advice not retained","Incorrect AI advice rescued","AI & clinician not correct")[k],10,ink,"left",limit=diff(starts)[k]-23)
  }
  ticks <- seq(20,80,20);line(169+ticks*5.16,882,169+ticks*5.16,1138,pale)
  for(i in 1:9){
    r <- as.numeric(E_joint[i,-1]); y <- 898+(i-1)*28;x <- 169
    txt(164,y,E_joint$endpoint[i],12,"#19191A","right",limit=55)
    for(j in 1:4){
      w <- 516*r[j]/sum(r)
      rect(x,y-10,w,20,joint[j],"white",1.4)
      txt(x+w/2,y,sprintf("%.1f%%",r[j]),14,if(j==2)ink else "white",limit=w-2)
      x <- x+w
    }
    if(i==1)rect(169,y-10,516,20,NA,ink,2.3)
  }
  line(169,1138,685,1138,ink,1.8);txt(169+ticks*5.16,1152,ticks,12)
}
draw_f <- function(){
  label(717,846,"f")
  low <- "#C9C3CD"; high <- c("#6389AC","#D1848A")
  dot(c(769,865,865),c(863,863,876),4.7,c(low,high))
  txt(777,863,"Lower confidence",9.5,align="left")
  txt(875,c(863,876),c("Higher confidence (correct AI)","Higher confidence (incorrect AI)"),9.6,align="left")
  start <- if(synthetic)0 else 20
  xf <- function(z)783+(z-start)*if(synthetic)2.43 else 3.04
  ticks <- seq(start,100,20);line(xf(ticks),890,xf(ticks),1125,pale,1.15)
  for(i in 1:8){
    ym <- 907+(i-1)*28.5;txt(739,ym,ends[i],12,"#655E63","left",limit=42)
    for(j in 1:2){
      y <- ym+c(-4.8,4.8)[j]; a <- F_uptake[i,2*j];b <- F_uptake[i,2*j+1]
      if(!is.na(b)){
        line(xf(a),y,xf(b),y,if(b>a)high[j] else low,5.4)
        dot(xf(b),y,4.7,high[j],"white",1.4)
        x <- xf(max(a,b))+10;txt(x,y,paste0(fmt(b-a)," pp"),9.2,"#695F65","left",limit=1052-x)
      }else txt(xf(a)+13,y,"No high-confidence AI errors",7,"#685F65","left")
      dot(xf(a),y,4.6,low,"white",1.5)
    }
  }
  line(783,1125,1026,1125,ink,1.6);txt(xf(ticks),1137,ticks,10)
  txt(900,1162,"Clinician uptake of AI advice (%)",12)
}
draw_g <- function(){
  label(1079,839,"g")
  line(1097,872,1127,872,rose,4);dot(1112,872,5,"white",rose,3)
  txt(1132,872,"Doctor alone",12,align="left")
  line(1222,872,1246,872,teal,4);dot(1234,872,5,teal)
  txt(1250,872,"Doctor + AI",12,align="left")
  line(1340,872,1381,872,muted,3,2);txt(1393,872,"Perfect calibration",12,align="left")
  for(i in seq_along(ends)){
    x <- 1112+((i-1)%%4)*104; y <- 905+((i-1)%/%4)*122
    gx <- function(z)x+z*.90; gy <- function(z)y+99-z*.99
    tick <- seq(0,100,25)
    line(gx(tick),y,gx(tick),y+99,pale);line(x,gy(tick),x+90,gy(tick),pale)
    line(x,y,x,y+99);line(x,y+99,x+90,y+99);line(x,y+99,x+90,y,muted,2,2)
    if(i%%4==1)txt(x-7,gy(tick),tick,11,ink,"right")
    if(i>4)txt(gx(tick[-1]),y+113,tick[-1],10.5)
    txt(x+45,y-9,ends[i],12.5)
    for(j in 1:2){
      f <- subset(G_calibration,endpoint==ends[i] & arm==c("NoAI","AI")[j] & display)
      f <- f[order(f$confidence),]; if(!nrow(f))next
      col <- c(rose,teal)[j];xx <- gx(f$confidence);yy <- gy(f$accuracy)
      if(nrow(f)>1)path(xx,yy,col,2.6,if(j==1)"21" else 1)
      dot(xx,yy,3.6,if(j==1)"white" else col,col,if(j==1)2.3 else 1)
    }
  }
  txt(1075,1025,"Accuracy (%)",12,rot=90)
  txt(1312,1161,"Clinician-reported confidence (%)",12)
}
# 9. Stratification by experience and region --------------------------------------------------------
radar <- function(id,groups,colors){
  cx <- if(id=="h")280 else 1005;cy <- 1433
  ang <- (0:7)*pi/4
  # Keep identical radial scales across h and i. The manuscript uses -5 to +30.
  first <- -5
  last <- 30
  step <- 5
  if(synthetic){
    width <- diff(range(c(-5,30,HI_radar$gain)))
    step <- max(5,ceiling(width/45)*5)
    first <- step * floor(min(-5,HI_radar$gain)/step)
    last <- step * ceiling(max(30,HI_radar$gain)/step)
  }
  radius <- function(v)(v-first)*108/(last-first)
  line(cx,cy,cx+sin(ang)*108,cy-cos(ang)*108,"#D9CFDE",1.35)
  for(k in seq(first+step,last,step)){
    r <- radius(k)
    dot(cx,cy,r,NA,if(k==0)"#8E8394" else "#D9CFDE",if(k==0)1.9 else 1.3)
    if(k>0 || (synthetic && first < -step))txt(cx+r*.49+2,cy-r*.88,k,11.5,"#665A6B")
  }
  txt(cx+sin(ang)*c(117,126,135,132,123,130,117,109),
      cy-cos(ang)*c(116,106,120,105,123,103,125,105),ends,15)
  for(j in seq_along(groups)){
    df <- subset(HI_radar,panel==id & group==groups[j])
    rr <- radius(ordered_rows(df,"endpoint",ends)$gain)
    if(any(rr<0 | rr>108+1e-8))stop("Increase the radial axis limits to include every estimate.")
    x <- cx+sin(ang)*rr;y <- cy-cos(ang)*rr
    path(c(x,x[1]),c(y,y[1]),colors[j],2.9);dot(x,y,2.6,colors[j])
  }
  txt(cx+12,1578,"Primary performance gain (percentage points)",13.2)
}
forest <- function(id,groups,colors){
  h <- id=="h"; n <- length(groups)
  x0 <- if(h)548 else 1302; scale <- if(h)3.24 else 2.70
  xx <- function(z)x0+scale*z
  left <- if(h)503 else 1254
  ticks <- if(h)c(0,20,40,60) else c(-10,0,20,40,60)
  limits <- c(-15,61)
  if(synthetic){
    ticks <- pretty(range(c(0,HI_time$lower,HI_time$upper)),n=4)
    limits <- range(ticks)
    scale <- (if(h)210 else 205)/diff(limits)
    x0 <- left+12-limits[1]*scale
  }
  line(xx(ticks),1308,xx(ticks),1565,pale,1.2)
  line(x0,1308,x0,1565,"#8D8297",1.4)
  for(i in 1:7){
    ym <- 1325+(i-1)*36.6
    txt(left,ym,tasks[i],12,ink,"right")
    for(j in seq_len(n)){
      y <- ym+(j-(n+1)/2)*if(h)10.2 else 14
      r <- subset(HI_time,task==tasks[i] & panel==id & group==groups[j])
      stopifnot(nrow(r)==1)
      col <- if(r$ns==1)muted else colors[j]
      rect(min(x0,xx(r$saving)),y-if(h)4 else 5,abs(scale*r$saving),if(h)8 else 10,
           grDevices::adjustcolor(col,alpha.f=.31))
      whisker(xx(r$lower),xx(r$upper),xx(r$saving),y,col,if(h)3.6 else 5,3,if(h)4.4 else 5.3)
      # Round the displayed labels only. Plot the unrounded model estimates.
      s <- round(r$saving)
      txt(xx(r$upper)+10,y,paste0(sprintf("%+d",as.integer(s)),"%",if(r$ns==1)" ns" else ""),
          if(h)9.7 else 10.5,ink,"left")
    }
  }
  line(xx(limits[1]),1565,xx(limits[2]),1565,ink,1.6);txt(xx(ticks),1576,ticks,11)
  txt(xx(if(synthetic)mean(limits) else 26),1593,"Interpretation-time saving (%)",13.5)
}
axes <- function(left,right,base,top,vmax,by,title,offset=34){
  y <- function(z)base-(base-top)*z/vmax
  z <- seq(0,vmax,by)
  line(left,top,left,base,"#384047",1.35);line(left,base,right,base,"#384047",1.35)
  txt(left-8,y(z),z,11,"#444E56","right")
  txt(left-offset,(top+base)/2,title,13,"#28313B",rot=90)
  y
}
process_plots <- function(id,groups){
  h <- id=="h"
  d <- ordered_rows(subset(HI_process,panel==id),"group",groups)
  names <- if(h)groups else c("Non-western-China\ncentres","Western-China\ncentres")
  x <- if(h)c(203,279,360) else c(937,1098)
  l <- if(h)177 else 907
  y <- axes(l,if(h)380 else 1128,1867,1674,if(synthetic)100 else 90,20,"Conditional response rate (%)",33)
  txt(if(h)c(203,281,365) else x,1893,names,11.6,"#24282D")
  for(j in 1:2){
    col <- c(steel,brick)[j];v <- d[[j+2]]
    path(x,y(v),col,2.9)
    sy <- 1754+(j-1)*23; sx <- if(h)245 else 965
    line(sx-9,sy,sx+9,sy,col,3)
    if(!h && j==2){
      rect(x-5,y(v)-5,10,10,col);rect(sx-5,sy-5,10,10,col)
    } else {dot(x,y(v),5.5,col);dot(sx,sy,5.5,col)}
    txt(x,y(v)+if(j==1)-18 else 22,sprintf("%.1f%%",v),14.4,col)
    txt(sx+16,sy,c("Correct AI advice retained","Incorrect AI advice rescued")[j],9.7,"#222B31","left")
  }
  if(h){
    vmax <- if(synthetic)max(30,10*ceiling(max(d$error_AI,d$error_NoAI)/10)) else 30
    y <- axes(528,747,1877,1683,vmax,if(vmax>35)10 else 5,"High-confidence error rate (%)",34)
    x <- c(561,632,703);txt(x,1894,names,11.5,"#24282D")
    for(k in 1:2){
      col <- c("#9F96B0",steel)[k];v <- d[[k+4]];xx <- x+c(-12,12)[k]
      rect(xx-11,y(v),22,1877-y(v),col)
      txt(xx,y(v)-9,sprintf("%.1f%%",v),9.7,"#222B31")
      sx <- c(532,651)[k]
      rect(sx,1654,17,10,col);txt(sx+23,1659,c("Doctor alone","Doctor + AI")[k],11.4,"#222B31","left")
    }
  }else{
    vmax <- if(synthetic)max(25,5*ceiling(max(d$unable)/5)) else 25
    y <- axes(1262,1489,1863,1660,vmax,if(vmax>35)10 else 5,"Unable-to-answer rate (%)",39)
    x <- c(1319,1425);v <- d$unable
    rect(x-24,y(v),48,1863-y(v),c("#718FAF","#C78C8D"))
    txt(x,y(v)-14,sprintf("%.1f%%",v),16,"#222B31")
    txt(x,1890,names,11.6,"#24282D")
  }
}
draw_group <- function(id){
  h <- id=="h";label(if(h)119 else 841,1260,id)
  groups <- if(h)c("Junior","Intermediate","Senior") else c("Non-western","Western")
  cols <- if(h)agecol else regcol
  lx <- if(h)c(169,297,452,564) else c(964,1161,1330)
  leg <- if(h)c(groups,"Non-significance") else c("Non-western-region centre","Western-region centre","Non-significance")
  for(k in seq_along(lx)){
    x <- lx[k]; c1 <- c(cols,muted)[k]
    if(k<=length(groups))line(x-15,1282,x+15,1282,c1,3.5)
    dot(x,1282,4.8,if(k>length(groups))"white" else c1,c1,2)
    txt(x+20,1282,leg[k],11.7,"#312D36","left")
  }
  radar(id,groups,cols);forest(id,groups,cols);process_plots(id,groups)
}
# 10. Page geometry and individual panels ---------------------------------------------------
parts <- list(a=draw_a,b=draw_b,c=draw_c,d=draw_d,e=draw_e,f=draw_f,g=draw_g,
              h=function()draw_group("h"),i=function()draw_group("i"))
boxes <- list(a=c(72,10,1516,378),b=c(96,423,906,341),c=c(998,423,257,341),d=c(1234,423,329,341),
              e=c(101,815,601,364),f=c(697,815,362,364),g=c(1054,815,505,364),
              h=c(98,1229,704,686),i=c(819,1230,745,685))
render <- function(which="all",ext="pdf"){
  full <- which=="all"
  bounds <- if(full)c(0,0,1600,1943) else boxes[[which]]
  if(synthetic) bounds <- bounds + c(0,-34,0,34)
  canvas$bounds <- bounds
  f <- if(full)file.path(out,paste0("Figure5_complete.",ext)) else file.path(out,"panels",paste0("Figure5",which,".pdf"))
  w <- canvas$bounds[3]/100; h <- canvas$bounds[4]/100
  if(ext=="pdf"){
    if(capabilities("cairo"))cairo_pdf(f,width=w,height=h,family="sans",bg="white")
    else pdf(f,width=w,height=h,family="Helvetica",useDingbats=FALSE,bg="white")
  } else png(f,width=w,height=h,units="in",res=dpi,bg="white")
  on.exit(dev.off(),add=TRUE)
  grid.newpage()
  if(synthetic){
    rect(bounds[1],bounds[2],bounds[3],32,"#78314D")
    txt(bounds[1]+bounds[3]/2,bounds[2]+16,"SYNTHETIC EXAMPLE",19,"white",bold=TRUE)
  }
  if(full){
    rect(101,421,1463,348,NA,"#D6D0E0",1.9,7)
    rect(101,814,1463,367,NA,"#8FA89B",1.9,7)
    rect(98,1229,704,686,NA,"#EDD8DD",1.9,22)
    rect(819,1232,745,683,NA,"#D1D6E4",1.9,22)
    for(fn in parts)fn()
  }else parts[[which]]()
}
# 11. Export the full figure and optional panel PDFs ---------------------------------------------------------------
render()
render(ext="png")
if(panel_pdf){
  dir.create(file.path(out,"panels"),showWarnings=FALSE)
  for(k in names(parts))render(k)
}
message("Figure 5 saved in ",normalizePath(out))
