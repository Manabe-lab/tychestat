# Reference values for tests/test_against_r.py.
# Run: Rscript backend/tests/reference.R   (needs multcomp, car, rstatix)
# The numbers printed here are pasted into the test file, so the tests
# themselves do not need R.
options(digits = 10)
pg <- PlantGrowth
ctrl <- pg$weight[pg$group == "ctrl"]; t1 <- pg$weight[pg$group == "trt1"]; t2 <- pg$weight[pg$group == "trt2"]

cat("## t tests (ctrl vs trt1)\n")
r <- t.test(ctrl, t1, var.equal = TRUE);  cat("student", r$statistic, r$parameter, r$p.value, r$conf.int, "\n")
r <- t.test(ctrl, t1);                    cat("welch", r$statistic, r$parameter, r$p.value, r$conf.int, "\n")
r <- t.test(ctrl, t1, paired = TRUE);     cat("paired", r$statistic, r$parameter, r$p.value, r$conf.int, "\n")
r <- suppressWarnings(wilcox.test(ctrl, t1, exact = FALSE, correct = TRUE)); cat("mannwhitney", r$statistic, r$p.value, "\n")
r <- wilcox.test(c(1.83,0.50,1.62,2.48,1.68,1.88,1.55,3.06,1.30), c(0.878,0.647,0.598,2.05,1.06,1.29,1.06,3.14,1.29), paired = TRUE)
cat("wilcoxon_signed", r$statistic, r$p.value, "\n")

cat("## one-way\n")
fit <- aov(weight ~ group, pg); s <- summary(fit)[[1]]
cat("anova", s$`Sum Sq`, s$Df, s$`F value`[1], s$`Pr(>F)`[1], "\n")
tk <- TukeyHSD(fit)$group; cat("tukey_diff", tk[, "diff"], "\ntukey_lwr", tk[, "lwr"], "\ntukey_upr", tk[, "upr"], "\ntukey_p", tk[, "p adj"], "\n")
library(multcomp)
set.seed(1); d <- summary(glht(fit, linfct = mcp(group = "Dunnett"))); cat("dunnett_p", d$test$pvalues, "\n")
cat("pooled_bonferroni", na.omit(as.vector(pairwise.t.test(pg$weight, pg$group, p.adjust.method = "bonferroni")$p.value)), "\n")
cat("pooled_holm", na.omit(as.vector(pairwise.t.test(pg$weight, pg$group, p.adjust.method = "holm")$p.value)), "\n")
cat("pooled_none", na.omit(as.vector(pairwise.t.test(pg$weight, pg$group, p.adjust.method = "none")$p.value)), "\n")
r <- oneway.test(weight ~ group, pg); cat("welch_anova", r$statistic, r$parameter, r$p.value, "\n")
gh <- rstatix::games_howell_test(pg, weight ~ group); cat("games_howell_p", gh$p.adj, "\n")
r <- kruskal.test(weight ~ group, pg); cat("kruskal", r$statistic, r$p.value, "\n")
dn <- rstatix::dunn_test(pg, weight ~ group, p.adjust.method = "bonferroni"); cat("dunn_p", dn$p, "\ndunn_bonf", dn$p.adj, "\n")
r <- car::leveneTest(weight ~ group, pg, center = median); cat("brown_forsythe", r$`F value`[1], r$`Pr(>F)`[1], "\n")
r <- bartlett.test(weight ~ group, pg); cat("bartlett", r$statistic, r$p.value, "\n")
r <- shapiro.test(ctrl); cat("shapiro", r$statistic, r$p.value, "\n")

cat("## two-way (unbalanced: one value removed)\n")
tg <- data.frame(
  len = c(15.2,21.5,17.6,9.7, 4.2,11.5,7.3,5.8, 19.7,23.3,23.6,26.4, 16.5,16.5,15.2,17.3, 25.5,26.4,22.4,24.5, 23.6,18.5,33.9,25.5),
  dose = factor(rep(c("0.5","1","2"), each = 8)), supp = factor(rep(rep(c("OJ","VC"), each = 4), 3)))
tg <- tg[-1, ]
options(contrasts = c("contr.sum", "contr.poly"))
m <- lm(len ~ dose * supp, tg)
a3 <- car::Anova(m, type = 3); cat("type3_ss", a3$`Sum Sq`[2:5], "\ntype3_F", a3$`F value`[2:4], "\ntype3_p", a3$`Pr(>F)`[2:4], "\n")
a2 <- car::Anova(m, type = 2); cat("type2_ss", a2$`Sum Sq`[1:4], "\ntype2_p", a2$`Pr(>F)`[1:3], "\n")
library(emmeans)
e <- as.data.frame(pairs(emmeans(m, ~ supp | dose), adjust = "none")); cat("simple_p", e$p.value, "\nsimple_est", e$estimate, "\n")

cat("## 4PL (nls)\n")
x <- rep(c(-9,-8.5,-8,-7.5,-7,-6.5,-6,-5.5,-5), each = 3)
y <- c(6.4,8.3,6.3, 11.1,7.3,9.1, 14.6,13.1,15.4, 32.3,35.3,34.1, 62.5,53.5,58.3, 80.3,94.1,86.9, 91.2,96.7,91.5, 97.1,95.4,99.0, 103.2,101.3,101.6)
n <- nls(y ~ Bottom + (Top - Bottom) / (1 + 10^((LogEC50 - x) * HillSlope)), start = list(Bottom = 6, Top = 103, LogEC50 = -7, HillSlope = 1))
cf <- summary(n)$coefficients; cat("nls_est", cf[, 1], "\nnls_se", cf[, 2], "\nnls_rss", deviance(n), "\n")
ci <- suppressMessages(confint(n)); cat("nls_ci_lo", ci[, 1], "\nnls_ci_hi", ci[, 2], "\n")
l <- lm(y ~ x); cat("lm", coef(l), summary(l)$coefficients[, 2], summary(l)$r.squared, "\n")

cat("## rank tests: exact vs asymptotic, zero differences (note: R >= 4.6 changed the defaults)\n")
a <- c(1.1,2.3,0.7,3.9,2.8,5.1,4.4,1.9,3.3,2.2,6.0,0.4); b <- c(3.6,5.5,4.9,7.2,6.1,2.9,8.3,5.8,7.7,4.1,6.6)
r <- wilcox.test(a, b); cat("mw_exact", r$statistic, r$p.value, "\n")
r <- wilcox.test(a, b, exact = FALSE); cat("mw_asymptotic", r$p.value, "\n")
a <- c(1.83,0.50,1.62,2.48,1.68,1.88,1.55,3.06,1.30,2.0,2.0); b <- c(0.878,0.647,0.598,2.05,1.06,1.29,1.06,3.14,1.29,1.5,2.0)
d <- (a - b)[a != b]; r <- wilcox.test(d); cat("signed_rank_zeros_dropped", r$statistic, r$p.value, "\n")
r <- wilcox.test(a, b, paired = TRUE); cat("signed_rank_r46_default", r$statistic, r$p.value, "\n")
cat("quantile_type6", quantile(ctrl, c(.25, .75), type = 6), "\nquantile_type7", quantile(ctrl, c(.25, .75), type = 7), "\n")

cat("## repeated measures (data: the RM1 / MIXED / BOTH tables in test_against_r.py)\n")
suppressMessages(library(rstatix))
W <- matrix(c(30,28,16,34, 14,18,10,22, 24,20,18,30, 38,34,20,44, 26,28,14,30, 22,25,17,29, 31,26,21,40), ncol = 4, byrow = TRUE)
d1 <- data.frame(s = factor(rep(1:7, each = 4)), cond = factor(rep(paste0("c", 0:3), 7)), y = as.vector(t(W)))
r <- anova_test(d1, dv = y, wid = s, within = cond, detailed = TRUE); print(r$ANOVA); print(r[[2]]); print(r[[3]])
print(friedman.test(y ~ cond | s, d1))
print(pairwise.t.test(d1$y, d1$cond, paired = TRUE, p.adjust.method = "holm")$p.value)
A <- matrix(c(11.53,15.5,15.51,16.63, 7.55,10.34,10.7,15.89, 10.1,11.17,11.78,12.4, 9.7,9.98,12.18,12.02, 11.59,11.59,11.54,12.87), ncol = 4, byrow = TRUE)
B <- matrix(c(13.02,13.31,15.84,19.58, 7.94,11.61,13.81,15.82, 8.51,14.86,15.38,17.17, 11.25,12.61,14.48,18.08), ncol = 4, byrow = TRUE)
d2 <- rbind(data.frame(s = rep(paste0("A", 0:4), each = 4), g = "A", time = rep(paste0("t", 0:3), 5), y = as.vector(t(A))),
            data.frame(s = rep(paste0("B", 0:3), each = 4), g = "B", time = rep(paste0("t", 0:3), 4), y = as.vector(t(B))))
for (v in c("s", "g", "time")) d2[[v]] <- factor(d2[[v]])
cat("unbalanced, type II (what pingouin reports)\n"); r <- anova_test(d2, dv = y, wid = s, within = time, between = g, detailed = TRUE, type = 2); print(r$ANOVA); print(r[[3]])
d2b <- droplevels(d2[d2$s != "A4", ])
cat("balanced, type III\n"); r <- anova_test(d2b, dv = y, wid = s, within = time, between = g, detailed = TRUE, type = 3); print(r$ANOVA); print(r[[3]])
for (t in c("t0", "t3")) { x <- d2[d2$time == t, ]; cat(t, t.test(y ~ g, x, var.equal = TRUE)$p.value, t.test(y ~ g, x)$p.value, "\n") }
a <- d2[d2$g == "A", ]; r <- t.test(a$y[a$time == "t0"], a$y[a$time == "t3"], paired = TRUE); cat("A t0-t3", r$statistic, r$p.value, "\n")

cat("## contingency (AZT example of the Prism guide: rows AZT / placebo, columns progress / no progress)\n")
m <- matrix(c(76, 129, 399, 332), 2)
cat("fisher", fisher.test(m)$p.value, fisher.test(m, alternative = "less")$p.value, "\n")
r <- chisq.test(m, correct = FALSE); cat("chisq", r$statistic, r$p.value, "\n")
r <- chisq.test(m, correct = TRUE); cat("yates", r$statistic, r$p.value, "\n")
or <- (76 * 332) / (399 * 129); se <- sqrt(1/76 + 1/399 + 1/129 + 1/332)
cat("woolf", or, exp(log(or) + c(-1, 1) * qnorm(0.975) * se), "\n")
cat("wilson_sens", prop.test(76, 475, correct = FALSE)$conf.int, "\n")
cat("clopper_6_85", binom.test(6, 85)$conf.int, "\n")
r <- prop.trend.test(c(15, 25, 32, 40), c(50, 50, 50, 50)); cat("trend_CA", r$statistic, r$p.value, "\n")
r <- chisq.test(matrix(c(15, 25, 32, 40, 35, 25, 18, 10), 4)); cat("chisq_4x2", r$statistic, r$p.value, "\n")
cat("binom_7_100", binom.test(7, 100, 0.2)$p.value, binom.test(7, 100, 0.2, alternative = "less")$p.value, "\n")
r <- chisq.test(c(315, 108, 101, 32), p = c(9, 3, 3, 1) / 16); cat("mendel", r$statistic, r$p.value, "\n")

cat("## survival\n")
suppressMessages(library(survival))
d <- data.frame(t = c(5, 8, 8, 12, 15, 20, 22, 30, 31, 40, 9, 14, 18, 25, 33, 36, 41, 45, 50, 60),
                e = c(1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0), g = rep(c("A", "B"), each = 10))
f <- survfit(Surv(t, e) ~ g, d, subset = g == "A", conf.type = "log-log")
cat("km_A_surv", f$surv, "\nkm_A_lower", f$lower, "\nkm_A_upper", f$upper, "\n")
r <- survdiff(Surv(t, e) ~ g, d); cat("logrank", r$chisq, 1 - pchisq(r$chisq, 1), "\n")
# a 0/1 indicator: the contrasts set above (contr.sum) would change the coding of a factor
cx <- survival::coxph(survival::Surv(t, e) ~ I(as.numeric(g == "B")), data = d, ties = "breslow"); cat("cox_B_vs_A", summary(cx)$conf.int[c(1, 3, 4)], "\n")
print(summary(survfit(Surv(t, e) ~ g, d))$table[, "median"])

cat("## more column analyses\n")
a <- c(4.2, 5.1, 3.9, 6.0, 5.5, 4.8, 5.9, 5.3); b <- c(6.1, 7.2, 5.8, 6.9, 8.0, 7.5, 6.6, 7.0)
r <- t.test(a, mu = 5); cat("onesample_t", r$statistic, r$parameter, r$p.value, r$conf.int - 5, "\n")
r <- wilcox.test(a, mu = 5, exact = TRUE); cat("onesample_wilcox", r$statistic, r$p.value, "\n")
r <- cor.test(a, b); cat("pearson", r$estimate, r$conf.int, r$p.value, "\n")
r <- cor.test(a[1:7], b[1:7], method = "spearman", exact = TRUE); cat("spearman_exact7", r$estimate, r$p.value, "\n")
x12 <- c(1, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 12); y12 <- c(2, 1, 4, 3, 6, 5, 8, 9, 7, 12, 10, 11)
r <- suppressWarnings(cor.test(x12, y12, method = "spearman", exact = FALSE)); cat("spearman_t12", r$estimate, r$p.value, "\n")
w <- data.frame(wt = c(62, 70, 58, 81, 66, 74, 55, 77, 69, 60, 85, 64), ht = c(165, 172, 160, 180, 170, 175, 158, 178, 168, 163, 183, 166),
                age = c(34, 45, 29, 52, 38, 41, 25, 48, 50, 31, 56, 36), sm = c(0, 1, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1))
f <- lm(wt ~ ht + age, w); cat("mlr_coef", coef(f), "\nmlr_se", summary(f)$coefficients[, 2], "\nmlr_r2", summary(f)$r.squared, "\n")
f <- glm(sm ~ age, binomial, w); cat("logit_coef", coef(f), "\nlogit_p", summary(f)$coefficients[, 4], "\n")

cat("## three-way ANOVA (2 x 2 x 3, unbalanced)\n")
v <- list(A = list(c(10, 12, 11), c(14, 15), c(18, 17, 19)), B = list(c(9, 8, 10), c(12, 13, 11), c(15, 16)),
          C = list(c(11, 13), c(16, 17, 15), c(22, 21, 23)), D = list(c(10, 9, 11), c(13, 12), c(17, 18, 16)))
d <- do.call(rbind, lapply(names(v), function(col) do.call(rbind, lapply(1:3, function(r) data.frame(y = v[[col]][[r]], row = paste0("r", r), col = col)))))
d$f2 <- factor(ifelse(d$col %in% c("A", "B"), 1, 2)); d$f3 <- factor(ifelse(d$col %in% c("A", "C"), 1, 2)); d$row <- factor(d$row)
options(contrasts = c("contr.sum", "contr.poly"))
a3 <- car::Anova(lm(y ~ row * f2 * f3, d), type = 3)
cat("threeway_F", a3$`F value`[2:8], "\nthreeway_p", a3$`Pr(>F)`[2:8], "\n")
