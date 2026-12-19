"""Shape of an analysis result, shared by every analysis."""
from __future__ import annotations

import math
from importlib.metadata import version

import numpy as np


def lib(name: str) -> str:
    return f"{name} {version(name)}"


def stars(p) -> str:
    """Significance summary (ns / * / ** / *** / ****)."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return ""
    if p < 0.0001:
        return "****"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def section(title: str, columns: list[str], rows: list[list]) -> dict:
    return {"title": title, "columns": columns, "rows": rows}


def clean(obj):
    """Make a result JSON-safe: numpy scalars -> python, NaN/inf -> None."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [clean(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    return obj


# Original papers for the methods, shown under each result.
REFERENCES = {
    "student": "Student (1908) The probable error of a mean. Biometrika 6:1-25.",
    "hedges_g": "Hedges LV (1981) Distribution theory for Glass's estimator of effect size and related estimators. J Educ Stat 6:107-128.",
    "welch_t": "Welch BL (1947) The generalization of 'Student's' problem when several different population variances are involved. Biometrika 34:28-35.",
    "mann_whitney": "Mann HB, Whitney DR (1947) On a test of whether one of two random variables is stochastically larger than the other. Ann Math Stat 18:50-60.",
    "wilcoxon": "Wilcoxon F (1945) Individual comparisons by ranking methods. Biometrics Bulletin 1:80-83.",
    "anova": "Fisher RA (1925) Statistical Methods for Research Workers. Oliver and Boyd, Edinburgh.",
    "type3": "Yates F (1934) The analysis of multiple classifications with unequal numbers in the different classes. J Am Stat Assoc 29:51-66.",
    "welch_anova": "Welch BL (1951) On the comparison of several mean values: an alternative approach. Biometrika 38:330-336.",
    "kruskal": "Kruskal WH, Wallis WA (1952) Use of ranks in one-criterion variance analysis. J Am Stat Assoc 47:583-621.",
    "tukey": "Tukey JW (1949) Comparing individual means in the analysis of variance. Biometrics 5:99-114.",
    "kramer": "Kramer CY (1956) Extension of multiple range tests to group means with unequal numbers of replications. Biometrics 12:307-310.",
    "dunnett": "Dunnett CW (1955) A multiple comparison procedure for comparing several treatments with a control. J Am Stat Assoc 50:1096-1121.",
    "bonferroni": "Dunn OJ (1961) Multiple comparisons among means. J Am Stat Assoc 56:52-64.",
    "holm": "Holm S (1979) A simple sequentially rejective multiple test procedure. Scand J Stat 6:65-70.",
    "sidak": "Sidak Z (1967) Rectangular confidence regions for the means of multivariate normal distributions. J Am Stat Assoc 62:626-633.",
    "games_howell": "Games PA, Howell JF (1976) Pairwise multiple comparison procedures with unequal n's and/or variances: a Monte Carlo study. J Educ Stat 1:113-125.",
    "dunn": "Dunn OJ (1964) Multiple comparisons using rank sums. Technometrics 6:241-252.",
    "shapiro": "Shapiro SS, Wilk MB (1965) An analysis of variance test for normality (complete samples). Biometrika 52:591-611.",
    "dagostino": "D'Agostino R, Pearson ES (1973) Tests for departure from normality. Biometrika 60:613-622.",
    "brown_forsythe": "Brown MB, Forsythe AB (1974) Robust tests for the equality of variances. J Am Stat Assoc 69:364-367.",
    "bartlett": "Bartlett MS (1937) Properties of sufficiency and statistical tests. Proc R Soc Lond A 160:268-282.",
    "greenhouse": "Greenhouse SW, Geisser S (1959) On methods in the analysis of profile data. Psychometrika 24:95-112.",
    "mauchly": "Mauchly JW (1940) Significance test for sphericity of a normal n-variate distribution. Ann Math Stat 11:204-209.",
    "friedman": "Friedman M (1937) The use of ranks to avoid the assumption of normality implicit in the analysis of variance. J Am Stat Assoc 32:675-701.",
    "pingouin": "Vallat R (2018) Pingouin: statistics in Python. J Open Source Softw 3(31):1026.",
    "lsd": "Fisher RA (1935) The Design of Experiments. Oliver and Boyd, Edinburgh.",
    "bh": "Benjamini Y, Hochberg Y (1995) Controlling the false discovery rate: a practical and powerful approach to multiple testing. J R Stat Soc B 57:289-300.",
    "bky": "Benjamini Y, Krieger AM, Yekutieli D (2006) Adaptive linear step-up procedures that control the false discovery rate. Biometrika 93:491-507.",
    "by": "Benjamini Y, Yekutieli D (2001) The control of the false discovery rate in multiple testing under dependency. Ann Stat 29:1165-1188.",
    "bf_anova": "Brown MB, Forsythe AB (1974) The small sample behavior of some statistics which test the equality of several means. Technometrics 16:129-132.",
    "dunnett_t3": "Dunnett CW (1980) Pairwise multiple comparisons in the unequal variance case. J Am Stat Assoc 75:796-800.",
    "tamhane": "Tamhane AC (1979) A comparison of procedures for multiple comparisons of means with unequal variances. J Am Stat Assoc 74:471-480.",
    "ad": "Anderson TW, Darling DA (1952) Asymptotic theory of certain goodness of fit criteria based on stochastic processes. Ann Math Stat 23:193-212.",
    "lilliefors": "Lilliefors HW (1967) On the Kolmogorov-Smirnov test for normality with mean and variance unknown. J Am Stat Assoc 62:399-402.",
    "ks2": "Smirnov N (1948) Table for estimating the goodness of fit of empirical distributions. Ann Math Stat 19:279-281.",
    "pratt": "Pratt JW (1959) Remarks on zeros and ties in the Wilcoxon signed rank procedures. J Am Stat Assoc 54:655-667.",
    "siegel": "Siegel S, Castellan NJ (1988) Nonparametric Statistics for the Behavioral Sciences, 2nd ed. McGraw-Hill, New York.",
    "logit": "Warton DI, Hui FKC (2011) The arcsine is asinine: the analysis of proportions in ecology. Ecology 92:3-10.",
    "betareg": "Ferrari SLP, Cribari-Neto F (2004) Beta regression for modelling rates and proportions. J Appl Stat 31:799-815.",
    "betareg_r": "Cribari-Neto F, Zeileis A (2010) Beta regression in R. J Stat Softw 34(2):1-24.",
    "emmeans": "Lenth RV. emmeans: Estimated Marginal Means, aka Least-Squares Means. R package.",
    "lme4": "Bates D, Maechler M, Bolker B, Walker S (2015) Fitting linear mixed-effects models using lme4. J Stat Softw 67(1):1-48.",
    "lmertest": "Kuznetsova A, Brockhoff PB, Christensen RHB (2017) lmerTest package: tests in linear mixed effects models. J Stat Softw 82(13):1-26.",
    "quantile": "Hyndman RJ, Fan Y (1996) Sample quantiles in statistical packages. Am Stat 50:361-365.",
    "marquardt": "Marquardt DW (1963) An algorithm for least-squares estimation of nonlinear parameters. J Soc Ind Appl Math 11:431-441.",
    "profile": "Bates DM, Watts DG (1988) Nonlinear Regression Analysis and Its Applications. Wiley, New York.",
}


def refs(*keys: str) -> list[str]:
    seen, out = set(), []
    for k in keys:
        if k in REFERENCES and k not in seen:
            seen.add(k)
            out.append(REFERENCES[k])
    return out
