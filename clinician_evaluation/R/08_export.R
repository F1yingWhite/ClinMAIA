# Validate table structures and write CSV and Excel outputs.
# The layout file contains titles and headers. Adjacent repeated headers span multiple columns.
export_supplement <- function(tables,layout,output_dir,make_excel=TRUE,filename="Tables_S4_S32.xlsx",synthetic=FALSE){
  dir.create(output_dir,showWarnings=FALSE,recursive=TRUE)
  csv_dir <- file.path(output_dir,"tables")
  dir.create(csv_dir,showWarnings=FALSE,recursive=TRUE)
  if(is.character(layout))layout <- read.delim(layout,quote="",comment.char="",fileEncoding="UTF-8",
    check.names=FALSE,stringsAsFactors=FALSE)
  stopifnot(!anyDuplicated(names(tables)),all(names(tables) %in% unique(layout$id)))
  tables <- tables[order(as.integer(sub("^S","",names(tables))))]
  if(make_excel){
    w <- openxlsx::createWorkbook(creator="ClinMAIA",title="Supplementary Tables S4–S32")
    title <- openxlsx::createStyle(fontName="Calibri",fontSize=13,textDecoration="bold",
      fontColour="#FFFFFF",fgFill="#123347",valign="center",halign="left",wrapText=TRUE)
    hdr <- openxlsx::createStyle(fontName="Calibri",fontSize=11,textDecoration="bold",
      fgFill="#DAEDEB",fontColour="#154E54",halign="center",valign="center",wrapText=TRUE)
    tint <- openxlsx::createStyle(fgFill="#F1F6F8")
    body <- openxlsx::createStyle(fontName="Calibri",fontSize=11,halign="center",valign="center",wrapText=TRUE)
    key <- openxlsx::createStyle(halign="left",textDecoration="bold",fontColour="#214158")
    formats <- list(count=openxlsx::createStyle(numFmt="0"),dec=openxlsx::createStyle(numFmt="0.000"),
      test=openxlsx::createStyle(numFmt='[<0.001]"<0.001";0.000'))
  }
  for(id in names(tables)){
    dat <- tables[[id]]
    g <- layout[layout$id==id,]
    if(!is.data.frame(dat)||nrow(dat)<1 || ncol(dat)!=nrow(g) || anyDuplicated(names(dat)) ||
       !identical(g$column,seq_len(ncol(dat))))stop(id," has an empty table, duplicate column names or a mismatch with the header layout.")
    # Give estimates and intervals unique CSV headings. Preserve numerical precision for estimates and P values.
    names(dat) <- g$flat_header
    stopifnot(!anyDuplicated(names(dat)))
    write.csv(dat,file.path(csv_dir,paste0(id,".csv")),row.names=FALSE,na="/",fileEncoding="UTF-8")
    if(!make_excel)next
    openxlsx::addWorksheet(w,id,gridLines=FALSE)
    js <- seq_len(ncol(dat)); rows <- 2L+seq_len(nrow(dat))
    openxlsx::writeData(w,id,paste0(if(synthetic)"[SYNTHETIC] " else "","Supplementary Table ",id,". ",g$title[1]),startRow=1)
    openxlsx::mergeCells(w,id,cols=js,rows=1)
    openxlsx::addStyle(w,id,title,cols=js,rows=1,gridExpand=TRUE)
    openxlsx::setRowHeights(w,id,rows=c(1,2),heights=c(35,60))
    openxlsx::setRowHeights(w,id,rows=rows,heights=37)
    h <- g$header
    h[duplicated(h)] <- ""
    openxlsx::writeData(w,id,matrix(h,nrow=1L),startRow=2,colNames=FALSE)
    openxlsx::addStyle(w,id,hdr,rows=2,cols=js,gridExpand=TRUE)
    for(j in which(duplicated(g$header))){
      stopifnot(g$header[j]==g$header[j-1L])
      openxlsx::mergeCells(w,id,cols=c(j-1L,j),rows=2L)
    }
    openxlsx::writeData(w,id,dat,startRow=3,colNames=FALSE,rowNames=FALSE,keepNA=TRUE,na.string="/")
    openxlsx::addStyle(w,id,body,cols=js,rows=rows,gridExpand=TRUE)
    openxlsx::addStyle(w,id,key,cols=1,rows=rows,gridExpand=TRUE,stack=TRUE)
    openxlsx::addStyle(w,id,tint,cols=js,rows=rows[rows%%2L==0L],gridExpand=TRUE,stack=TRUE)
    widths <- vapply(js,function(j){
      nm <- g$header[j]
      len <- max(nchar(as.character(dat[[j]]),type="width"),na.rm=TRUE)
      if(is.numeric(dat[[j]])){
        kind <- if(grepl("^Number of |^Confidence threshold",nm))"count" else if(grepl("\\bP( value)?$",nm))"test" else "dec"
        openxlsx::addStyle(w,id,formats[[kind]],cols=j,rows=rows,gridExpand=TRUE,stack=TRUE)
        return(ifelse(g$flat_header[j]!=nm,14,ifelse(nchar(nm)>24,22,17)))
      }
      if(nm=="Outcome" || nm=="Level")return(41)
      if(nm=="Task name")return(17)
      if(nm=="Term")return(27)
      if(nm=="Centre regions")return(26)
      if(nm=="Process")return(30)
      if(nm=="Scope")return(24)
      if(id=="S12" && j %in% 4:7)return(30)
      max(17,min(32,len+4))
    },numeric(1))
    openxlsx::setColWidths(w,id,cols=js,widths=widths)
    openxlsx::freezePane(w,id,firstActiveRow=3,firstActiveCol=if(g$header[2]=="Outcome")3 else 2)
    openxlsx::pageSetup(w,id,orientation="landscape",fitToWidth=1,fitToHeight=0)
  }
  if(make_excel){
    # These worksheets have no embedded drawings. Remove empty drawing references for reader compatibility.
    if(!is.null(w$worksheets_rels))
      w$worksheets_rels <- lapply(w$worksheets_rels,function(x)x[!grepl("/(drawing|vmlDrawing)\"",x)])
    openxlsx::saveWorkbook(w,file.path(output_dir,filename),overwrite=TRUE)
  }
  invisible(tables)
}
