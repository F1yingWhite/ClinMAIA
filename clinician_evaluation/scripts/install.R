# Run from the clinician_evaluation directory with Rscript scripts/install.R [--check | --locked].
# Default: install missing direct dependencies from CRAN.
# --check: verify the tested R and package versions without installing anything.
# --locked: restore renv.lock and enable the project library for new R sessions.

local({
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) > 1L || any(!args %in% c("--check", "--locked"))) {
    stop("Usage: Rscript scripts/install.R [--check | --locked]", call. = FALSE)
  }
  if (!all(file.exists(c("renv.lock", "environment/packages.tsv")))) {
    stop("Run this command from the clinician_evaluation directory.", call. = FALSE)
  }
  tested <- read.delim("environment/packages.tsv", colClasses = "character",
                       check.names = FALSE, stringsAsFactors = FALSE)
  direct <- tested$package[tested$role == "direct"]
  expected_r <- "4.4.1"
  cran <- c(CRAN = "https://cloud.r-project.org")
  installed_versions <- function(packages) {
    vapply(packages, function(name) {
      tryCatch(as.character(utils::packageDescription(name, fields = "Version")),
               error = function(e) NA_character_)
    }, character(1), USE.NAMES = FALSE)
  }
  check_versions <- function(strict) {
    actual <- suppressWarnings(installed_versions(tested$package))
    different <- is.na(actual) | tested$version != actual
    if (any(different)) {
      print(data.frame(package = tested$package[different],
                       tested = tested$version[different],
                       installed = actual[different]), row.names = FALSE)
    }
    same_r <- as.character(getRversion()) == expected_r
    message("R ", getRversion(), " (reference R ", expected_r, "). ",
            sum(!different), " of ", nrow(tested), " package versions match.")
    if (strict && (!same_r || any(different))) {
      stop("The current environment differs from the recorded environment.", call. = FALSE)
    }
  }
  install_missing <- function(packages) {
    missing <- packages[!vapply(packages, function(name) {
      length(find.package(name, quiet = TRUE)) > 0L
    }, logical(1))]
    if (length(missing)) {
      utils::install.packages(missing, repos = cran, dependencies = NA)
    }
    failed <- packages[!vapply(packages, requireNamespace, logical(1), quietly = TRUE)]
    if (length(failed)) {
      stop("Could not load ", paste(failed, collapse = ", "),
           ". Check the R version, package library permissions and build tools.", call. = FALSE)
    }
  }
  if (identical(args, "--locked")) {
    if (!identical(as.character(getRversion()), expected_r)) {
      warning("This lock targets R ", expected_r, ". renv does not install R.",
              call. = FALSE)
    }
    install_missing("renv")
    root <- normalizePath(".", winslash = "/")
    lib <- renv::paths$library(project = root)
    dir.create(lib, recursive = TRUE, showWarnings = FALSE)
    renv::restore(project = root, library = lib, prompt = FALSE, clean = FALSE)
    message("Enabling renv for new R sessions opened in the project root.")
    renv::activate(project = root)
    message("In a new terminal session, run Rscript scripts/install.R --check.")
  } else {
    strict <- identical(args, "--check")
    if (!strict) install_missing(direct)
    check_versions(strict)
    if (strict) {
      failed <- direct[!vapply(direct, requireNamespace, logical(1), quietly = TRUE)]
      if (length(failed)) stop("Could not load ", paste(failed, collapse = ", "))
    }
    message("Direct dependencies load successfully.")
  }
})
