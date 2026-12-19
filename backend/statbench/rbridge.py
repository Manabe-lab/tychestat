"""Optional R back end.

TycheStat computes with Python libraries. A few analyses have no general
Python implementation; they are offered only when an Rscript and the packages below are found:

  * Tukey / Dunnett comparisons that use an ANOVA error term (after repeated-measures one-way
    ANOVA with sphericity assumed, and for simple effects after two-way ANOVA): emmeans
  * the mixed-effects model for repeated measures with missing values: lme4 + lmerTest + emmeans

  TYCHESTAT_RSCRIPT   path of Rscript to use ("" or "none" switches the R features off);
                      default: Rscript on PATH
  TYCHESTAT_R_LIBS    extra R library folder searched first

Every analysis is an R script written out in full (the same text goes into the notebook), run on
a CSV file of the data; the script writes its results as JSON.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from .lang import tr
from .tables import TableError

PACKAGES = ["jsonlite", "emmeans", "mvtnorm", "lme4", "lmerTest", "pbkrtest", "multcompView"]
_cache: dict | None = None


def bundled_rscript() -> str | None:
    """An R shipped next to the app (so a stand-alone copy needs no separate R installation):
    <app folder>/R/bin/Rscript, or an R-Portable folder on Windows."""
    root = Path(__file__).resolve().parents[2]
    exe = "Rscript.exe" if os.name == "nt" else "Rscript"
    for cand in (root / "R" / "bin" / exe, root / "R" / "bin" / "x64" / exe, root / "R-Portable" / "App" / "R-Portable" / "bin" / exe):
        if cand.is_file():
            return str(cand)
    return None


def installed_rscript() -> str | None:
    """R is often not on the PATH an app sees (Windows; macOS apps started from the Finder):
    look in the places the R installers use."""
    if os.name != "nt":
        for cand in ("/Library/Frameworks/R.framework/Resources/bin/Rscript", "/usr/local/bin/Rscript", "/opt/homebrew/bin/Rscript"):
            if Path(cand).is_file():
                return cand
        return None
    found = []
    for base in {os.environ.get("ProgramFiles"), os.environ.get("ProgramW6432"), os.environ.get("LOCALAPPDATA") and os.path.join(os.environ["LOCALAPPDATA"], "Programs")}:
        if not base:
            continue
        for exe in Path(base, "R").glob("R-*/bin/Rscript.exe"):
            try:
                version = tuple(int(x) for x in exe.parent.parent.name[2:].split("."))
            except ValueError:
                version = (0,)
            found.append((version, str(exe)))
    return max(found)[1] if found else None


def rscript() -> str | None:
    env = os.environ.get("TYCHESTAT_RSCRIPT")
    if env is not None:
        return env if env.strip() and env.strip().lower() != "none" and Path(env).is_file() else None
    return bundled_rscript() or shutil.which("Rscript") or installed_rscript()


def _env() -> dict:
    env = dict(os.environ)
    libs = os.environ.get("TYCHESTAT_R_LIBS")
    if libs:
        env["R_LIBS"] = libs + (os.pathsep + env["R_LIBS"] if env.get("R_LIBS") else "")
    return env


def capabilities(refresh: bool = False) -> dict:
    """{"available", "version", "packages": {name: version or None}, "emmeans", "mixed"}; asked of R once."""
    global _cache
    if _cache is not None and not refresh:
        return _cache
    exe = rscript()
    out = {"available": False, "version": None, "packages": {p: None for p in PACKAGES}, "emmeans": False, "mixed": False, "base": False,
           "bundled": bool(exe and exe == bundled_rscript())}
    if exe:
        code = ('cat(R.version.string, "\\n"); for (p in commandArgs(TRUE)) cat(p, "\\t", '
                'if (requireNamespace(p, quietly = TRUE)) as.character(packageVersion(p)) else "", "\\n", sep = "")')
        try:
            r = subprocess.run([exe, "-e", code, *PACKAGES], capture_output=True, text=True, timeout=60, env=_env())
            lines = r.stdout.strip().splitlines()
            if r.returncode == 0 and lines:
                out["available"] = True
                out["version"] = lines[0].strip()
                for line in lines[1:]:
                    name, _, ver = line.partition("\t")
                    if name in out["packages"]:
                        out["packages"][name] = ver.strip() or None
        except (OSError, subprocess.SubprocessError):
            pass
    have = out["packages"]
    out["base"] = bool(out["available"] and have["jsonlite"])
    out["emmeans"] = bool(out["available"] and have["jsonlite"] and have["emmeans"] and have["mvtnorm"])
    out["mixed"] = bool(out["emmeans"] and have["lme4"] and have["lmerTest"])
    out["kr"] = bool(out["mixed"] and have["pbkrtest"])  # Kenward-Roger degrees of freedom
    out["cld"] = bool(out["base"] and have["multcompView"])  # compact letter display
    _cache = out
    return out


def need(feature: str) -> None:
    if not capabilities()[feature]:
        pk = {"emmeans": "emmeans, mvtnorm, jsonlite", "base": "jsonlite"}.get(feature, "lme4, lmerTest, emmeans, mvtnorm, jsonlite")
        raise TableError(tr(f"この機能には R と R パッケージ({pk})が必要ですが、見つかりませんでした。",
                            f"This feature needs R with the packages {pk}, which were not found."))


def lib(*names: str) -> str:
    cap = capabilities()
    return ", ".join(f"{n} {cap['packages'].get(n) or '?'}" for n in names) + f" ({cap['version']})"


def run(code: str, data: pd.DataFrame, timeout: float = 300) -> dict | list:
    """Run an R script in a scratch folder holding data.csv; returns what it wrote to out.json."""
    exe = rscript()
    if not exe:
        raise TableError(tr("Rscript が見つかりません。", "Rscript was not found."))
    with tempfile.TemporaryDirectory(prefix="tychestat_r_") as tmp:
        data.to_csv(Path(tmp) / "data.csv", index=False)
        (Path(tmp) / "analysis.R").write_text(code, encoding="utf-8")
        try:
            r = subprocess.run([exe, "--vanilla", "analysis.R"], cwd=tmp, capture_output=True, text=True, timeout=timeout, env=_env())
        except subprocess.TimeoutExpired as e:
            raise TableError(tr("R の計算が時間内に終わりませんでした。", "The R computation timed out.")) from e
        out = Path(tmp) / "out.json"
        if r.returncode != 0 or not out.exists():
            tail = "\n".join((r.stderr or r.stdout or "").strip().splitlines()[-6:])
            raise TableError(tr(f"R の計算でエラーが起きました:\n{tail}", f"The R computation failed:\n{tail}"))
        return json.loads(out.read_text(encoding="utf-8"))


def _levels(name: str, codes: list[str]) -> str:
    return f'd${name} <- factor(d${name}, levels = c({", ".join(json.dumps(c) for c in codes)}))'


HEAD = 'suppressMessages({library(emmeans); library(jsonlite)})\nd <- read.csv("data.csv", stringsAsFactors = FALSE)\n'
SEED = "set.seed(20261205)  # Dunnett's P values integrate a multivariate t distribution numerically\n"


def contrast_code(emm: str, compare: str, method: str, control_index: int, conf: float) -> str:
    """R source for Tukey (all pairs) or Dunnett (versus control) on an emmeans object."""
    if method == "tukey":
        con = f'contrast({emm}, "pairwise")'
        adjust = "tukey"
    else:
        con = f'contrast({emm}, "trt.vs.ctrl", ref = {control_index + 1})'
        adjust = "mvt"  # exact Dunnett adjustment (multivariate t)
    return f's <- as.data.frame(summary({con}, adjust = "{adjust}", infer = TRUE, level = {conf!r}))\n'


def emmeans_rm_one_way(codes: list[str], compare: str, method: str, control_index: int, conf: float) -> str:
    """Comparisons after repeated-measures one-way ANOVA with sphericity assumed: every comparison
    uses the residual mean square of the model value ~ treatment + subject."""
    return (HEAD + _levels("cond", codes) + "\nd$subject <- factor(d$subject)\n"
            "m <- lm(value ~ cond + subject, d)\n" + SEED +
            "e <- emmeans(m, ~ cond)\n" + contrast_code("e", compare, method, control_index, conf) +
            'write_json(s, "out.json", digits = NA)\n')


def emmeans_two_way(rows: list[str], cols: list[str], compare: str, method: str, control_index: int, conf: float) -> str:
    """Simple effects after ordinary two-way ANOVA, one family per row (or column): the residual of
    the model with interaction is the error term."""
    spec = "~ colf | rowf" if compare == "within_rows" else "~ rowf | colf"
    return (HEAD + _levels("rowf", rows) + "\n" + _levels("colf", cols) + "\n"
            "m <- lm(value ~ rowf * colf, d)\n" + SEED +
            f"e <- emmeans(m, {spec})\n" + contrast_code("e", compare, method, control_index, conf) +
            'write_json(s, "out.json", digits = NA)\n')


MIXED_HEAD = 'suppressMessages({library(lmerTest); library(emmeans); library(jsonlite)})\nd <- read.csv("data.csv", stringsAsFactors = FALSE)\n'


def mixed_code(formula: str, factors: dict[str, list[str]], emm_spec: str | None, contrast: str | None,
               adjust: str, control_index: int, conf: float, ddf: str = "Satterthwaite") -> str:
    """Mixed-effects model for repeated measures with missing values: fixed treatment factors,
    random subjects (compound symmetry), fitted by REML; Type III tests with Satterthwaite's
    degrees of freedom. `contrast` is None, "pairwise" or "control"; `adjust` is "tukey", "mvt"
    (exact Dunnett) or "none" (the correction is then applied by the caller)."""
    if ddf not in ("Satterthwaite", "Kenward-Roger"):
        raise TableError(tr(f"未対応の自由度の方法です: {ddf}", f"Unknown method for degrees of freedom: {ddf}"))
    if ddf == "Kenward-Roger" and not capabilities()["kr"]:
        raise TableError(tr("Kenward-Roger 法には R の pbkrtest パッケージが必要ですが、見つかりません。pbkrtest を入れるか、"
                            "解析の設定で分母の自由度を Satterthwaite 法にしてください。",
                            "Kenward-Roger needs the R package pbkrtest, which was not found. Install pbkrtest, or choose "
                            "Satterthwaite for the denominator degrees of freedom in the analysis parameters."))
    code = MIXED_HEAD + "".join(_levels(k, v) + "\n" for k, v in factors.items()) + "d$subject <- factor(d$subject)\n"
    code += (f"m <- lmer({formula}, d, REML = TRUE)\n"
             f'a <- as.data.frame(anova(m, type = 3, ddf = "{ddf}"))\na$term <- rownames(a)\n'
             "v <- as.data.frame(VarCorr(m))\n"
             "ra <- as.data.frame(ranova(m))  # likelihood ratio test of the random subject effect\n"
             "out <- list(anova = a, varcorr = v, ranova = ra, nobs = nobs(m), nsubj = nlevels(d$subject), singular = isSingular(m))\n")
    if emm_spec and contrast:
        con = f'contrast(e, "trt.vs.ctrl", ref = {control_index + 1})' if contrast == "control" else 'contrast(e, "pairwise")'
        code += (SEED + f'e <- emmeans(m, {emm_spec}, lmer.df = "{ddf.lower()}")\n'
                 f'out$comparisons <- as.data.frame(summary({con}, adjust = "{adjust}", infer = TRUE, level = {conf!r}))\n')
    return code + 'write_json(out, "out.json", digits = NA, auto_unbox = TRUE, na = "null")\n'


def aov_both_code(rows: list[str], cols: list[str], emm_spec: str, contrast: str, adjust: str, control_index: int, conf: float) -> str:
    """Comparisons after two-way ANOVA with repeated measures by both factors (complete data):
    the classical model with the error strata of the ANOVA; emmeans combines the strata."""
    con = f'contrast(e, "trt.vs.ctrl", ref = {control_index + 1})' if contrast == "control" else 'contrast(e, "pairwise")'
    return (HEAD + _levels("rowf", rows) + "\n" + _levels("colf", cols) + "\nd$subject <- factor(d$subject)\n"
            "m <- aov(value ~ rowf * colf + Error(subject / (rowf * colf)), d)\n" + SEED +
            f"e <- suppressMessages(emmeans(m, {emm_spec}))\n"
            f'out <- list(comparisons = as.data.frame(summary({con}, adjust = "{adjust}", infer = TRUE, level = {conf!r})))\n'
            'write_json(out, "out.json", digits = NA, auto_unbox = TRUE, na = "null")\n')


FISHER_RXC = ('suppressMessages(library(jsonlite))\nd <- read.csv("data.csv")\n'
              'm <- matrix(d$n, nrow = max(d$r), ncol = max(d$c))  # counts, column by column\n'
              'r <- fisher.test(m, workspace = 2e8)  # exact test for an R x C table (network algorithm)\n'
              'write_json(list(p = r$p.value), "out.json", digits = NA, auto_unbox = TRUE)\n')
CLD = ('suppressMessages({library(multcompView); library(jsonlite)})\nd <- read.csv("data.csv", stringsAsFactors = FALSE)\n'
       'p <- setNames(d$p, paste(d$a, d$b, sep = "-"))  # adjusted P values of every pair (group names coded g1, g2, ...)\n'
       'l <- multcompLetters(p, threshold = d$alpha[1], Letters = LETTERS)$Letters  # insert-absorb (Piepho 2004)\n'
       'write_json(as.list(l), "out.json", auto_unbox = TRUE)\n')
VAR_TEST = ('suppressMessages(library(jsonlite))\nd <- read.csv("data.csv", stringsAsFactors = FALSE)\n'
            'r <- var.test(d$value[d$g == "a"], d$value[d$g == "b"])  # F test to compare two variances\n'
            'write_json(list(F = unname(r$statistic), dfn = unname(r$parameter[1]), dfd = unname(r$parameter[2]), p = r$p.value), '
            '"out.json", digits = NA, auto_unbox = TRUE)\n')
