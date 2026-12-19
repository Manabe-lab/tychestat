# Installs the R packages TycheStat can use (all optional).
#
#   Rscript tools/install_r_packages.R            # into the default library of this R
#   R/bin/Rscript tools/install_r_packages.R      # into an R placed next to the app (see README, "R")
#
# jsonlite              : every R-backed feature (and the F test to compare variances)
# emmeans, mvtnorm      : Tukey / Dunnett with an ANOVA error term
# lme4, lmerTest        : mixed-effects models (repeated measures with missing values,
#                         model-based comparisons after two-way repeated measures ANOVA)
pkgs <- c("jsonlite", "emmeans", "mvtnorm", "lme4", "lmerTest", "pbkrtest", "multcompView")  # pbkrtest: Kenward-Roger df; multcompView: compact letter display
missing <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing)) {
  install.packages(missing, repos = "https://cloud.r-project.org")
} else {
  message("All packages are already installed.")
}
for (p in pkgs) cat(sprintf("%-10s %s\n", p, if (requireNamespace(p, quietly = TRUE)) as.character(packageVersion(p)) else "NOT INSTALLED"))
