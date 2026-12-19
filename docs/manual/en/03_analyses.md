# 3. Analyses: choosing, setting up, reading the results

[Contents](README.md) | Previous: [2. Data tables](02_tables.md) | Next: [4. Graphs and layouts](04_graphs.md)

Every analysis follows the same steps.

1. Open a data table and press "Analyze".
2. Choose the analysis and the data sets to analyze.
3. Set the options in the Parameters dialog and press "OK".
4. A results sheet is created.

## Not sure which analysis? The Analysis Advisor

"Advisor" helps you choose an analysis from the shape of your experiment. Narrow the list with "What do you want to learn?" on the left, then click a card to read its details.

![A card of the Analysis Advisor](img/guide_card.png)

A card tells you:

- **Situation**: the kind of experiment it is for.
- **Table and analysis**: which kind of table to enter the data in and which analysis to choose.
- **Steps**, **Assumptions**, **Report**.
- **Alternatives**: what to use when the assumptions do not hold.
- **Evidence**: the source the recommendation is based on.

"Open an example" creates sample data and the analysis. "Go to this analysis" starts the analysis on your own data table.

## Choosing an analysis

![Analyze Data](img/analyze.png)

The list on the left is grouped by kind of table. The group that fits the current table is open. On the right, choose the data sets (columns) to analyze.

## Setting the parameters

The Parameters dialog has tabs. For one-way ANOVA, for example, "Experimental Design" asks whether the data are matched, which distribution to assume, and whether to assume equal SDs. The line "Test:" at the bottom shows the test that your choices select.

![Experimental Design](img/params_design.png)

"Multiple Comparisons" sets which groups are compared. Decide the comparisons before you look at the data.

![Multiple Comparisons](img/params_multiple.png)

## Reading the results

![Results sheet](img/result.png)

- The tabs at the top switch between the tables of the results (ANOVA results, Multiple comparisons, and so on).
- **Analysis parameters** (toolbar): reopens the parameters. The results are recalculated when you change them.
- **Data analyzed**: changes which data sets are analyzed.
- **Copy results**: copies the tables as tab-separated text, ready to paste into Excel.
- **Methods paragraph**: drafts the "Statistical analysis" paragraph of a paper, in English or Japanese, with the tests used, the functions and their versions, and the references. It is written only from what the results show. (not in 0.1.0)
- **Functions used and original papers**: at the bottom of the results. It names the library functions that did the calculation and the original papers of the methods.

Results can carry notes: when an assumption may not hold, when a setting differs from the library's default, and so on. Read them before you use the results.

## The analyses

### Transform, Normalize... (any table)

Transform, Transform Concentrations (X), Normalize, Prune rows, Remove baseline and column math, Transpose X and Y, Fraction of total. The result is a new data table ([chapter 2](02_tables.md)).

### XY tables

| Analysis | What it does |
|---|---|
| Nonlinear regression (curve fit) | Dose-response (four parameters), Michaelis-Menten, exponential decay, exponential association and others. Parameters can be fixed. Comparison of two models (AIC / BIC, F test; the comparison is not in 0.1.0). |
| Linear regression | Slope and intercept with confidence intervals. |
| Fit spline/LOWESS | Draws a smooth curve. |
| Smooth, differentiate or integrate curve; Area under curve | |
| Deming (Model II) linear regression | A line when X also has error. |
| Interpolate a standard curve | Reads unknown samples from a standard curve. |
| Row means with SD or SEM; Correlation | |
| Robust regression | Regression resistant to outliers. (not in 0.1.0) |

### Column tables

| Analysis | What it does |
|---|---|
| t tests (and nonparametric tests) | Unpaired, Welch, paired, ratio paired, Mann-Whitney, Kolmogorov-Smirnov, Wilcoxon. |
| One-way ANOVA (and nonparametric) | Ordinary, Brown-Forsythe and Welch, repeated measures, Kruskal-Wallis, Friedman, with multiple comparisons. |
| One sample t and Wilcoxon test | Comparison with a theoretical value. |
| Descriptive Statistics; Normality and Lognormality Tests; Frequency distribution | |
| ROC Curve; Bland-Altman method comparison | Diagnostic accuracy; agreement of two methods. |
| Identify outliers | Grubbs' method. |
| Analyze a stack of P values | FDR, Holm-Šídák and others. |
| Correlation | Pearson, Spearman. |
| Beta regression | Comparing proportions. |
| Equivalence test (TOST); Estimation plot; Intraclass correlation (ICC); Fleiss' kappa | (not in 0.1.0) |

### Grouped tables

Two-way ANOVA (including repeated measures), Three-way ANOVA, Row means with SD or SEM, Multiple t tests (one per row), Beta regression. The volcano plot of multiple t tests is not in 0.1.0.

### Contingency tables

Chi-square and Fisher's exact test, chi-square test for trend, relative risk, odds ratio, difference between proportions and NNT, sensitivity and specificity, Fraction of total. Cohen's kappa is not in 0.1.0.

### Survival tables

Survival curve (Kaplan-Meier), log-rank test, Gehan-Breslow-Wilcoxon test, median survival, hazard ratio. Cumulative incidence with competing risks is not in 0.1.0.

### Parts of whole tables

Fraction of total, Compare observed distribution with expected (binomial test, chi-square goodness of fit).

### Multiple variables tables

Correlation matrix, Multiple linear regression, Multiple logistic regression, Poisson regression, Cox proportional hazards regression, Multifactor ANOVA, Principal Component Analysis (PCA), Hierarchical clustering, K-means clustering, Descriptive Statistics, Identify outliers. t tests, survival curves and nonlinear regression can also be run on chosen variables.

Robust regression, Negative binomial regression, Ordinal logistic regression, Partial correlation, Meta-analysis (forest plot), Intraclass correlation and Fleiss' kappa are not in 0.1.0.

### Nested tables

Nested t test, Nested one-way ANOVA. The Bayesian mixed-effects model needs additional libraries (see "Optional additions" below).

## Sample size and power

Press "Power" in the toolbar. No data table is used. (not in 0.1.0)

![Sample size and power](img/power.png)

Choose the test (unpaired t test, paired / one-sample t test, one-way ANOVA, comparison of two proportions, test of a correlation coefficient), choose which one of sample size, power, detectable effect size and significance level to solve for, and enter the others.

## How the statistics are calculated

- The calculations are done by functions of scipy, statsmodels, pingouin, scikit-posthocs, lmfit, scikit-learn and scikit-survival. TycheStat has no statistical formulas of its own.
- Where a setting differs from the library's default, there is an option to follow the library's default.
- A method that no Python library provides is either shown as unavailable, or replaced by another method with a note in the results that says so.

## Optional additions

- **R**: with R and the packages `emmeans`, `lme4` and `lmerTest`, you also get Tukey and Dunnett comparisons after repeated-measures and two-way ANOVA, the mixed-effects model for repeated measures with missing values, and more. Install R, run `Rscript tools/install_r_packages.R`, and restart the app. The Parameters dialogs show which features are available.
- **Bayesian mixed-effects model**: `pip install -r backend/requirements-bayes.txt` makes it available. (not in 0.1.0)

Everything else works without either of them.
