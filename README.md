<p align="center">
  <img src="docs/branding/tychestat-github-900.png" alt="TycheStat" width="560">
</p>

# TycheStat

English | [日本語](README.ja.md)

TycheStat is a desktop app for the statistics and graphs of laboratory data: enter a table, run an analysis, and get a publication-quality graph.
It needs only Python and runs the same code on Windows, macOS and Linux (a local computing engine, with the screen in your browser). The interface is in English and Japanese.

Manual: [English](docs/manual/en/README.md), [日本語](docs/manual/README.md). It also opens from the Manual button of the app.

Every analysis and graph of a project can be exported as a Jupyter notebook. Its code calls the statistics libraries (scipy, statsmodels, pingouin and others) directly, so the results can be re-run and checked without TycheStat.

> **About this package (version 0.1.0).** This README describes the current source. The 0.1.0 package for Windows and macOS does not include the following: equivalence test (TOST), Bayes factors, estimation plot, volcano plot, ICC, kappa, power analysis, the draft of the Methods text, robust / negative binomial / ordinal regression, partial correlation, meta-analysis, model comparison, SuperPlot, cumulative incidence, and the Bayesian mixed-effects model.

## Download

Packages for Windows and macOS (Apple silicon) are on the [Releases page](https://github.com/Manabe-lab/tychestat/releases/latest). They bring their own Python, so nothing else needs to be installed. The 0.1.0 packages are older than this source; the release page lists the analyses they do not include.

## Start

```bash
# once
python3 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements.txt      # Windows: .venv\Scripts\python.exe

./run.sh            # Windows: run.bat. Opens http://127.0.0.1:8770/
```

`--port 8771` changes the port; `--no-browser` starts without opening a browser.

## Installers

- **Windows**: `tools/windows/build_windows.sh` builds `dist/TycheStat-<version>-setup.exe` (and a portable zip) on Linux, from the official embeddable Python and the Windows wheels of the tested library versions. The installer needs no administrator rights and brings its own Python. It is not signed, so Windows SmartScreen warns on the first start.
- **macOS (Apple silicon)**: `tools/macos/build_macos.sh` builds `dist/TycheStat-<version>-macos-arm64.zip`. The app is not signed; see `tools/macos/README_macos.txt` for the first start.

Both are built on Linux and have had little testing on real Windows and macOS machines.

## The screen

- **Navigator** (left): data tables, info sheets, results, graphs and layouts. "Family" lists the sheets linked to the current one.
- **Data tables**: eight kinds (XY, Column, Grouped, Contingency, Survival, Parts of whole, Multiple variables, Nested). Y can also be entered as mean, SD and N. A new table gets a graph of the same name. Excluded values stay in the table but are left out of analyses and graphs.
- **Analyses**: Analyze → choose the analysis and data sets → a parameters dialog with tabs → a results sheet. Results and graphs follow changes of the data.
- **Graphs**: double-click a graph to format it, or an axis to format the axis. Lines with stars or P values can be drawn from the results. Export as SVG, PDF or PNG (text stays editable in SVG and PDF).
- **Layouts**: several graphs on one page (A4 or Letter), with panel labels, exported as PDF, SVG or PNG.
- **Analysis guide**: choose what you want to compare, and it proposes an analysis with an example to open.
- **Import**: Excel and CSV files, and Prism `.pzfx` files (data tables and info sheets only; analyses and graphs are not read).
- **Methods text**: a draft of the "Statistical analysis" paragraph (tests, functions with versions, references), in English or Japanese.
- **Notebook export**: every analysis as code that calls the libraries directly, runnable without TycheStat.

## Analyses

| Table | Analyses |
|---|---|
| Column | t tests (unpaired, Welch, paired, ratio paired), Mann-Whitney, Kolmogorov-Smirnov, Wilcoxon, one-way ANOVA, Brown-Forsythe and Welch ANOVA, Kruskal-Wallis, repeated-measures one-way ANOVA, Friedman, multiple comparisons, descriptive statistics, normality tests, one-sample tests, frequency distribution, ROC curve, Bland-Altman, outliers (Grubbs), analysis of a stack of P values, correlation, equivalence test (TOST), estimation plot, ICC, Fleiss' kappa, Bayes factors for t tests and Pearson correlation |
| XY | Nonlinear regression (dose-response, Michaelis-Menten, exponential models; parameters can be held constant), comparison of two models, linear regression, robust regression, Deming regression, spline / LOWESS, smoothing, derivative and integral, area under the curve, interpolation from a standard curve, correlation |
| Grouped | Two-way ANOVA, repeated-measures two-way ANOVA, simple main effects, three-way ANOVA (2×2×k), multiple t tests with a volcano plot, beta regression |
| Contingency | Chi-square test, Fisher's exact test, chi-square test for trend, relative risk, odds ratio, difference of proportions and NNT, sensitivity and specificity, Cohen's kappa |
| Survival | Kaplan-Meier, log-rank and Gehan-Breslow-Wilcoxon tests, median survival, hazard ratio (Cox), cumulative incidence with competing risks |
| Parts of whole | Fractions of the total with confidence intervals, observed against expected distribution, pie chart |
| Multiple variables | Correlation matrix, multiple linear and logistic regression, Cox regression, robust, negative binomial and ordinal regression, partial correlation, PCA, clustering, meta-analysis with a forest plot |
| Nested | Nested t test, nested one-way ANOVA (mixed-effects model, REML), SuperPlot |
| No table | Sample size and power |

## How the statistics are done

- Every calculation is a call of scipy, statsmodels, pingouin, scikit-posthocs, lmfit, scikit-learn or scikit-survival; TycheStat does not implement statistical formulas of its own. Each result shows the functions with their versions and the original papers of the methods.
- **R (optional)**: with R and `emmeans`, `lme4` and `lmerTest` installed, Tukey and Dunnett comparisons after repeated-measures and two-way ANOVA, mixed-effects models for repeated measures with missing values, and some other analyses become available (`Rscript tools/install_r_packages.R`). Everything else works without R.
- **Bayesian mixed-effects model (optional)**: `pip install -r backend/requirements-bayes.txt` (Bambi, PyMC, nutpie, ArviZ).
- The analyses are checked against R in `backend/tests/` (for example `test_against_r.py`) and against the NIST Statistical Reference Datasets.

## Development

```bash
.venv/bin/python -m pip install -r backend/requirements-dev.txt
cd backend && ../.venv/bin/python -m pytest -q
```

The display name is TycheStat (Tyche: the goddess of fortune and chance). The Python package and folder keep the working name `statbench`.
The server keeps no state: the project lives in the browser, which sends the tables with each request.

## About the name

TycheStat is named after Tyche, the Greek goddess of fortune and chance, known to the Romans as Fortuna. Tyche is shown with a mural crown, for the city she protects, and a horn of plenty, for abundance; Fortuna turns the wheel of fortune, on which luck rises and falls.

## License

TycheStat is released under the GNU General Public License, version 3 or later (GPL-3.0-or-later); see [LICENSE](LICENSE).
This license was chosen because two of the libraries it uses, pingouin and scikit-survival, are under GPL-3.0. There is no warranty.
