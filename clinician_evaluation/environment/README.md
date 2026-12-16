# Software environment

The study used **R 4.4.1**. The project lock targets that version. The package list records the environment used to test this distribution. The original workstation's complete package list was unavailable.

## Reference configuration

| Component | Version or setting |
| --- | --- |
| R | 4.4.1 |
| Test platform | Debian GNU/Linux 13, x86_64 |
| BLAS and LAPACK | Debian reference libraries, LAPACK 3.12.0 as reported by `La_version()` |
| Locale | C.UTF-8 |
| Numerical threads | `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` |
| Modelling | lme4 1.1-37, Matrix 1.7-3, emmeans 1.10.7 |
| Graphics and workbooks | ggplot2 3.5.1, openxlsx 4.2.8 |
| Excel import | readxl 1.4.5 |
| Project environment manager | renv 1.1.2 |

## Choose an installation method

Run commands inside `clinician_evaluation/`. Use the same R executable for setup and analysis. The two installation methods are alternatives.

### A. Restore the project library

Install R 4.4.1 first. In a fresh module directory, run the commands separately so the second process starts with the project's local `.Rprofile`.

```bash
Rscript scripts/install.R --locked
Rscript scripts/install.R --check
```

The installer restores [renv.lock](../renv.lock) and activates a project-specific library. The lock records the 52 analysis and import dependencies and a separate record for renv itself. The check compares R and the 52 dependencies with [packages.tsv](packages.tsv), then loads the five direct packages. To inspect the renv project state, run `Rscript -e 'renv::status()'`.

A missing package may require internet access, compilation tools and system libraries. If the installed R version differs from 4.4.1, switch to the reference version before restoring packages. Build or install binaries for that version of R and the local platform.

### B. Install missing direct dependencies

```bash
Rscript scripts/install.R
```

This installs missing direct packages from CRAN in the active library, including the optional Excel reader. Existing versions are retained. The script reports version differences and checks that the five direct packages load. This route is suitable for a trial with a local package library.

## Compare a workstation

To inspect the packages used in an existing R installation, run the following command in a fresh copy before activating renv.

```bash
Rscript scripts/record_versions.R
```

The two local reports, `output/local_versions.tsv` and `output/local_platform.txt`, record version matches and platform settings. The command leaves the reference lock unchanged.

## Validation and limitations

The synthetic demonstrations were tested under R 4.4.1. The restore and activation checks used an isolated library pre-populated with the recorded package versions. A clean installation from archived CRAN source packages and installation on other operating systems have not been tested.

The lock covers R package versions. Native numerical libraries, locale and factor ordering can affect mixed-model optimisation, particularly in sparse subgroups. Compare unrounded results and review convergence and singular-fit diagnostics when investigating differences. The runner writes a session report with each set of results.
