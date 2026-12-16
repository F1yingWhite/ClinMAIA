# Run in a fresh R session from the clinician_evaluation directory.
# Write a local, path-free environment report without changing the release lock.
local({
  if (!file.exists("environment/packages.tsv")) {
    stop("Run this command from the clinician_evaluation directory.", call. = FALSE)
  }
  reference <- read.delim("environment/packages.tsv", colClasses = "character",
                          stringsAsFactors = FALSE, check.names = FALSE)
  local_versions <- vapply(reference$package, function(pkg) {
    if (!length(find.package(pkg, quiet = TRUE))) return(NA_character_)
    utils::packageDescription(pkg, fields = "Version")
  }, character(1), USE.NAMES = FALSE)
  result <- data.frame(package = reference$package, role = reference$role,
                       scope = reference$scope, tested = reference$version,
                       installed = local_versions, matches = local_versions == reference$version,
                       stringsAsFactors = FALSE)
  dir.create("output", showWarnings = FALSE)
  path <- file.path("output", "local_versions.tsv")
  utils::write.table(result, path, quote = FALSE, sep = "\t", row.names = FALSE,
                     na = "missing")
  report <- c(paste("R", getRversion()), R.version$platform,
              paste("Collation", Sys.getlocale("LC_COLLATE")),
              paste("Numeric locale", Sys.getlocale("LC_NUMERIC")),
              paste("LAPACK", La_version()))
  writeLines(report, file.path("output", "local_platform.txt"))
  message("Wrote ", path, " and output/local_platform.txt.")
})
