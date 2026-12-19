"""Multiple-comparison corrections shared by the analyses.

The choices: Bonferroni, Šidák, Holm-Šidák (the only
"Holm" variant offered), Fisher's LSD (no correction), and three false-discovery-rate methods. The
arithmetic is done by statsmodels.stats.multitest.multipletests.
"""
from __future__ import annotations

from statsmodels.stats.multitest import multipletests

from .lang import tr
from .tables import TableError

# key -> (multipletests method or None, Japanese name, English name, reference keys)
CORRECTIONS = {
    "bonferroni": ("bonferroni", "Bonferroni", "Bonferroni", ["bonferroni"]),
    "sidak": ("sidak", "Šidák", "Šídák", ["sidak"]),
    "holm-sidak": ("holm-sidak", "Holm-Šidák", "Holm-Šídák", ["holm", "sidak"]),
    "lsd": (None, "Fisher の LSD(補正なし)", "Fisher's LSD (uncorrected)", ["lsd"]),
    "fdr_tsbky": ("fdr_tsbky", "FDR: Benjamini-Krieger-Yekutieli の二段階法", "FDR: two-stage step-up method of Benjamini, Krieger and Yekutieli", ["bky"]),
    "fdr_bh": ("fdr_bh", "FDR: Benjamini-Hochberg", "FDR: Benjamini and Hochberg", ["bh"]),
    "fdr_by": ("fdr_by", "FDR: Benjamini-Yekutieli", "FDR: Benjamini and Yekutieli", ["by"]),
}


def name(key: str) -> str:
    c = CORRECTIONS[key]
    return tr(c[1], c[2])


def references(key: str) -> list[str]:
    return CORRECTIONS[key][3]


def is_fdr(key: str) -> bool:
    return key.startswith("fdr_")


def adjust(pvalues: list[float], key: str, alpha: float = 0.05):
    """Returns (adjusted P or q values, alpha to use for each simultaneous CI or None)."""
    if key not in CORRECTIONS:
        raise TableError(tr(f"未対応の多重比較の方法です: {key}", f"Unknown multiple comparisons method: {key}"))
    k = len(pvalues)
    method = CORRECTIONS[key][0]
    if k == 0:
        return [], None
    if method is None:
        return [float(p) for p in pvalues], alpha
    adj = [float(p) for p in multipletests(pvalues, alpha=alpha, method=method)[1]]
    if key == "bonferroni":
        return adj, alpha / k
    if key == "sidak":
        return adj, 1 - (1 - alpha) ** (1 / k)
    return adj, None  # step-down and FDR methods have no matching confidence intervals


def p_header(key: str) -> str:
    if is_fdr(key):
        return tr("q 値", "q value")
    if key == "lsd":
        return tr("個別の P 値", "Individual P Value")
    return tr("補正後 P 値", "Adjusted P Value")
