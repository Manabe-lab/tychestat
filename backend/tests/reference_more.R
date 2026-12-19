# Reference values for tests/test_reference_values.py (part B: R with fixed settings).
# Run: Rscript backend/tests/reference_more.R
# The printed numbers (17 significant digits) are hard-coded in the test file, so the tests
# themselves need R only where the app itself computes through R (mixed-effects models).
#
# Generated with: R 4.6.0 (2026-04-24); survival 3.8.6, lme4 2.0.6, lmerTest 3.2.1,
# pbkrtest 0.5.5 (packages loaded below). All data are public textbook data sets
# (R datasets sleep / women / InsectSprays, MASS::gehan, lme4::sleepstudy, the Spector & Mazzeo
# data shipped with statsmodels) or synthetic.
options(digits = 17)
p <- function(label, ...) cat(label, format(c(...), digits = 17), "\n")

cat("## R", R.version.string, "\n")
for (pk in c("survival", "lme4", "lmerTest", "pbkrtest")) cat("##", pk, as.character(packageVersion(pk)), "\n")

# ------------------------------------------------------------------ t tests: sleep (Cushny & Peebles)
g1 <- c(0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0)
g2 <- c(1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4)
r <- t.test(g1, g2, var.equal = TRUE); p("student", r$statistic, r$parameter, r$p.value, r$conf.int)
r <- t.test(g1, g2);                   p("welch", r$statistic, r$parameter, r$p.value, r$conf.int)
r <- t.test(g1, g2, paired = TRUE);    p("paired", r$statistic, r$parameter, r$p.value, r$conf.int)

# ------------------------------------------------------------------ rank tests with ties (sleep)
r <- wilcox.test(g1, g2, exact = FALSE, correct = TRUE); p("mw_normal_cc_ties", r$statistic, r$p.value)
r <- wilcox.test(g1, g2);                               p("mw_r46_default_exact_ties", r$statistic, r$p.value)
d <- g1 - g2; d <- d[d != 0]
r <- wilcox.test(d, exact = FALSE, correct = FALSE);    p("sr_normal_nocc_ties_zero_dropped", r$statistic, r$p.value)
r <- wilcox.test(d, exact = TRUE);                      p("sr_exact_ties_zero_dropped", r$statistic, r$p.value)
# >= 200 non-zero differences with ties: the app switches to the normal approximation (continuity corrected)
dl <- ((1:230 * 37) %% 23) - 9; cat("sr_large_n_nonzero", sum(dl != 0), "\n")
r <- wilcox.test(dl[dl != 0], exact = FALSE, correct = TRUE); p("sr_large_normal_cc", r$statistic, r$p.value)

# ------------------------------------------------------------------ Kruskal-Wallis with ties (InsectSprays)
r <- kruskal.test(count ~ spray, InsectSprays); p("kruskal_insectsprays", r$statistic, r$p.value)
# Hollander & Wolfe (example of ?kruskal.test), no ties: asymptotic
x <- c(2.9, 3.0, 2.5, 2.6, 3.2); y <- c(3.8, 2.7, 4.0, 2.4); z <- c(2.8, 3.4, 3.7, 2.2, 2.0)
r <- kruskal.test(list(x, y, z)); p("kruskal_hw", r$statistic, r$p.value)

# ------------------------------------------------------------------ Friedman with ties (synthetic, 8 blocks x 3)
FR <- matrix(c(5, 7, 7,  3, 4, 6,  6, 6, 8,  2, 5, 5,  4, 4, 4,  7, 9, 8,  1, 3, 2,  5, 6, 9), ncol = 3, byrow = TRUE)
r <- friedman.test(FR); p("friedman_ties", r$statistic, r$p.value)

# ------------------------------------------------------------------ Kolmogorov-Smirnov, exact (no ties)
kx <- c(0.61, 0.29, 0.06, 0.59, -1.73, -0.74, 0.51, -0.56)
ky <- c(1.39, 1.64, 0.05, 1.12, 0.64, 2.82, 0.37, 1.77, 1.09, 0.28)
r <- ks.test(kx, ky); p("ks_exact", r$statistic, r$p.value)

# ------------------------------------------------------------------ Shapiro-Wilk
r <- shapiro.test(women$weight); p("shapiro_women", r$statistic, r$p.value)
r <- shapiro.test(c(g1, g2));    p("shapiro_sleep20", r$statistic, r$p.value)

# ------------------------------------------------------------------ correlation
sx <- c(1, 2, 2, 3, 4, 5, 5, 6, 7, 8, 9, 10); sy <- c(2, 1, 3, 3, 5, 4, 6, 8, 7, 7, 10, 9)
r <- cor.test(sx, sy, method = "spearman", exact = FALSE); p("spearman_ties_t", r$estimate, r$p.value)
r <- cor.test(women$height, women$weight); p("pearson_women", r$estimate, r$p.value, r$conf.int)

# ------------------------------------------------------------------ p.adjust
pv <- c(0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216)
for (m in c("bonferroni", "BH", "BY", "holm", "hochberg", "hommel")) p(paste0("padj_", m), p.adjust(pv, m))

# ------------------------------------------------------------------ McNemar / binomial / prop.test
# discordant pairs b = 2, c = 11 (concordant 20 and 17)
r <- mcnemar.test(matrix(c(20, 11, 2, 17), 2));             p("mcnemar_cc", r$statistic, r$p.value)
r <- binom.test(2, 13, 0.5);                                p("binom_2_13", r$p.value)
r <- prop.test(c(15, 25), c(50, 50), correct = TRUE);       p("proptest_cc", r$statistic, r$p.value)
r <- prop.test(c(15, 25), c(50, 50), correct = FALSE);      p("proptest_nocc", r$statistic, r$p.value)

# ------------------------------------------------------------------ logistic regression: Spector & Mazzeo (1980)
sp <- data.frame(
  GPA = c(2.66, 2.89, 3.28, 2.92, 4.00, 2.86, 2.76, 2.87, 3.03, 3.92, 2.63, 3.32, 3.57, 3.26, 3.53, 2.74,
          2.75, 2.83, 3.12, 3.16, 2.06, 3.62, 2.89, 3.51, 3.54, 2.83, 3.39, 2.67, 3.65, 4.00, 3.10, 2.39),
  TUCE = c(20, 22, 24, 12, 21, 17, 17, 21, 25, 29, 20, 23, 23, 25, 26, 19, 25, 19, 23, 25, 22, 28, 14, 26, 24, 27, 17, 24, 21, 23, 21, 19),
  PSI = rep(c(0, 1), c(18, 14)),
  GRADE = c(0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1))
# a tight convergence tolerance, so that the SEs are those at the maximum (the default epsilon = 1e-8 stops
# one IRLS step early and its SEs differ from the converged ones in the 5th-6th digit)
f <- glm(GRADE ~ GPA + TUCE + PSI, binomial, sp, control = glm.control(epsilon = 1e-14, maxit = 100))
s <- summary(f)$coefficients
p("logit_coef", s[, 1]); p("logit_se", s[, 2]); p("logit_z", s[, 3]); p("logit_p", s[, 4])
p("logit_dev_null_aic_loglik", deviance(f), f$null.deviance, AIC(f), logLik(f))
p("logit_or", exp(coef(f)))
ci <- confint.default(f); p("logit_wald_ci_lo", ci[, 1]); p("logit_wald_ci_hi", ci[, 2])
ci <- suppressMessages(confint(f)); p("logit_profile_ci_lo", ci[, 1]); p("logit_profile_ci_hi", ci[, 2])
sep <- data.frame(x = 1:6, y = c(0, 0, 0, 1, 1, 1))
w <- NULL; fs <- withCallingHandlers(glm(y ~ x, binomial, sep), warning = function(e) { w <<- conditionMessage(e); invokeRestart("muffleWarning") })
cat("separation_warning:", w, "| coef", coef(fs), "\n")

# ------------------------------------------------------------------ survival: Freireich et al. (1963), MASS::gehan
suppressMessages(library(survival))
mp_t <- c(6, 6, 6, 6, 7, 9, 10, 10, 11, 13, 16, 17, 19, 20, 22, 23, 25, 32, 32, 34, 35)
mp_e <- c(1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0)
pl_t <- c(1, 1, 2, 2, 3, 4, 4, 5, 5, 8, 8, 8, 8, 11, 11, 12, 12, 15, 17, 22, 23)
L <- data.frame(t = c(mp_t, pl_t), e = c(mp_e, rep(1, 21)), trt = rep(c(1, 0), each = 21))
f <- survfit(Surv(t, e) ~ 1, L, subset = trt == 1, conf.type = "log-log")
p("km_6mp_time", f$time); p("km_6mp_surv", f$surv); p("km_6mp_lower", f$lower); p("km_6mp_upper", f$upper); p("km_6mp_se_greenwood", f$surv * f$std.err)
print(summary(survfit(Surv(t, e) ~ trt, L, conf.type = "log-log"))$table[, c("median", "0.95LCL", "0.95UCL")])
r <- survdiff(Surv(t, e) ~ trt, L); p("logrank_leuk", r$chisq, pchisq(r$chisq, 1, lower.tail = FALSE))
# Gehan-Breslow-Wilcoxon: weighted log-rank with weight = number at risk (Gehan 1965 / Breslow 1970);
# survival has no option for it (survdiff's rho = 1 is Peto-Peto), so the 2-group statistic is written out here.
tt <- sort(unique(L$t[L$e == 1])); U <- 0; V <- 0
for (s_ in tt) {
  n <- sum(L$t >= s_); n1 <- sum(L$t >= s_ & L$trt == 1); d <- sum(L$t == s_ & L$e == 1); d1 <- sum(L$t == s_ & L$e == 1 & L$trt == 1)
  U <- U + n * (d1 - n1 * d / n); if (n > 1) V <- V + n^2 * n1 * (n - n1) * d * (n - d) / (n^2 * (n - 1))
}
p("gehan_leuk", U^2 / V, pchisq(U^2 / V, 1, lower.tail = FALSE))
for (ti in c("efron", "breslow")) {
  cx <- coxph(Surv(t, e) ~ trt, L, ties = ti); s <- summary(cx)
  p(paste0("cox_leuk_", ti), s$coefficients[1, c(1, 3, 5)], s$conf.int[1, c(1, 3, 4)])
  p(paste0("cox_leuk_", ti, "_logtest_wald_loglik"), s$logtest[1], s$waldtest[1], cx$loglik)
}
# a group whose survival never drops below 50 %, and a curve that sits exactly at 50 %
f <- survfit(Surv(c(3, 5, 7, 9, 10, 12), c(1, 0, 1, 0, 0, 0)) ~ 1); p("median_not_reached", summary(f)$table["median"], min(f$surv))
f <- survfit(Surv(c(2, 4, 6, 8), c(1, 1, 1, 1)) ~ 1); p("median_flat_at_half", summary(f)$table["median"])

# ------------------------------------------------------------------ mixed model: lme4::sleepstudy days 0-3 (values rounded to 4 decimals)
suppressMessages({ library(lmerTest) })
W <- matrix(c(
  249.5600, 258.7047, 250.8006, 321.4398,  222.7339, 205.2658, 202.9778, 204.7070,  199.0539, 194.3322, 234.3200, 232.8416,
  321.5426, 300.4002, 283.8565, 285.1330,  287.6079, 285.0000, 301.8206, 320.1153,  234.8606, 242.8118, 272.9613, 309.7688,
  283.8424, 289.5550, 276.7693, 299.8097,  265.4731, 276.2012, 243.3647, 254.6723,  241.6083, 273.9472, 254.4907, 270.8021,
  312.3666, 313.8058, 291.6112, 346.1222,  236.1032, 230.3167, 238.9256, 254.9220,  256.2968, 243.4543, 256.2046, 255.5271,
  250.5265, 300.0576, 269.8939, 280.5891,  221.6771, 298.1939, 326.8785, 346.8555,  271.9235, 268.4369, 257.2424, 277.6566,
  225.2640, 234.5235, 238.9008, 240.4730,  269.8804, 272.4428, 277.8989, 281.7895,  269.4117, 273.4740, 297.5968, 310.6316), ncol = 4, byrow = TRUE)
W[2, 3] <- NA; W[5, 4] <- NA; W[9, 2] <- NA; W[14, 1] <- NA; W[14, 4] <- NA   # five values deleted
D <- data.frame(subject = factor(rep(1:18, each = 4)), cond = factor(rep(paste0("d", 0:3), 18)), value = as.vector(t(W)))
D <- D[!is.na(D$value), ]
m <- lmer(value ~ cond + (1 | subject), D, REML = TRUE)
for (dd in c("Satterthwaite", "Kenward-Roger")) { a <- anova(m, type = 3, ddf = dd); p(paste0("mixed_", dd), a$NumDF, a$DenDF, a$`F value`, a$`Pr(>F)`) }
vc <- as.data.frame(VarCorr(m)); p("mixed_varcorr_vcov_subject_resid", vc$vcov); p("mixed_varcorr_sd", vc$sdcor)
rn <- ranova(m); p("mixed_ranova_LRT_df_p", rn$LRT[2], rn$Df[2], rn$`Pr(>Chisq)`[2])
cat("nobs", nobs(m), "\n")
