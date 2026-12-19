"""Bayesian mixed-effects model: treatments fixed, subjects random (random intercept).

  * Nested tables: columns = treatments, subcolumns = subjects, values stacked down each subcolumn.
  * Column tables: columns = treatments, rows = subjects (repeated measures).

The model `value ~ treatment + (1 | subject)` is built and sampled by Bambi (PyMC, NUTS by nutpie);
nothing is computed here but summaries of the posterior draws (quantiles and proportions by numpy,
highest-density intervals, R-hat and effective sample sizes by ArviZ).

Defaults (decided 2026-12-16): Bambi's automatic weakly informative priors,
median and 95% equal-tailed interval, 4 chains x 2500 draws after 1000 tuning steps,
target_accept 0.99, a fixed seed, and a sensitivity analysis of the prior of the SD between
subjects (its scale x 0.5 and x 2).

The Bayesian libraries are optional: they are imported when the analysis runs.
"""
from __future__ import annotations

import logging
import warnings
from itertools import combinations

import numpy as np
import pandas as pd

from .column import conf_of, pct
from .lang import tr
from .nested import nested_long
from .result import lib, section
from .tables import TableError, to_long

REFS = [
    "Capretto T, Piho C, Kumar R, Westfall J, Yarkoni T, Martin OA (2022) Bambi: a simple interface for fitting Bayesian linear models in Python. J Stat Softw 103(15):1-29.",
    "Abril-Pla O, Andreani V, Carroll C, et al. (2023) PyMC: a modern, and comprehensive probabilistic programming framework in Python. PeerJ Comput Sci 9:e1516.",
    "Hoffman MD, Gelman A (2014) The No-U-Turn Sampler: adaptively setting path lengths in Hamiltonian Monte Carlo. J Mach Learn Res 15:1593-1623.",
    "Vehtari A, Gelman A, Simpson D, Carpenter B, Bürkner PC (2021) Rank-normalization, folding, and localization: an improved R-hat for assessing convergence of MCMC. Bayesian Anal 16(2):667-718.",
    "Kruschke JK (2021) Bayesian analysis reporting guidelines. Nat Hum Behav 5:1282-1291.",
]

CHAINS, TUNE = 4, 1000
DRAWS, TARGET_ACCEPT, SEED = 2500, 0.99, 1
RHAT_MAX, ESS_MIN = 1.01, 400  # Vehtari et al. 2021
SENSITIVITY = (0.5, 2.0)  # multipliers of the scale of the prior of the SD between subjects


def available() -> bool:
    from importlib.util import find_spec
    return all(find_spec(m) is not None for m in ("bambi", "pymc", "nutpie", "arviz"))


def _libs():
    try:
        import arviz as az
        import bambi as bmb
        import nutpie  # noqa: F401
        import pytensor
    except ImportError as e:
        raise TableError(tr("Bayes の混合効果モデルには、追加のライブラリ(bambi, pymc, nutpie, arviz)が必要です。この環境には入っていません。",
                            "The Bayesian mixed-effects model needs additional libraries (bambi, pymc, nutpie, arviz), which are not installed here.")) from e
    # no on-disk cache of the compiled model: the run that writes the cache gives (slightly) different draws from the
    # runs that read it, so that the same seed would not always give the same results (checked 2026-12-16)
    pytensor.config.numba__cache = False
    return bmb, az


def _num(opt: dict, key: str, default, lo, hi, integer=False):
    raw = opt.get(key)
    if raw is None or raw == "":
        return default
    try:
        v = float(raw)
    except (TypeError, ValueError):
        v = float("nan")
    if not (lo <= v <= hi) or (integer and v != int(v)):
        raise TableError(tr(f"{key} は {lo} から {hi} の{'整数' if integer else '値'}にしてください。", f"{key} must be {'an integer' if integer else 'a value'} from {lo} to {hi}."))
    return int(v) if integer else v


def _sample(bmb, d: pd.DataFrame, draws: int, seed: int, ta: float, sd_scale: float | None = None):
    priors = None if sd_scale is None else {"1|sub": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=sd_scale))}
    model = bmb.Model("y ~ trt + (1|sub)", d, priors=priors)
    model.build()
    logging.getLogger("pymc").setLevel(logging.ERROR)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        idata = model.fit(draws=draws, tune=TUNE, chains=CHAINS, random_seed=seed, progressbar=False, inference_method="nutpie", target_accept=ta)
    return model, idata


def _means(idata, names: list[str]) -> np.ndarray:
    """Posterior draws of the mean of each treatment: (draws, k). Treatment coding, first treatment = reference."""
    post, k = idata.posterior, len(names)
    if [str(v) for v in post["trt"].coords["trt_dim"].values] != names[1:]:
        raise TableError(tr("モデルの列の並びが想定と違います(内部エラー)。", "The order of the columns in the model is not the expected one (internal error)."))
    b0 = post["Intercept"].values.reshape(-1)
    eff = post["trt"].values.reshape(len(b0), -1)
    return np.column_stack([b0] + [b0 + eff[:, j] for j in range(k - 1)])


def _interval(az, x: np.ndarray, conf: float, kind: str):
    if kind == "hdi":
        lo, hi = np.asarray(az.hdi(x, prob=conf), float).ravel()[:2]
    else:
        lo, hi = np.quantile(x, [(1 - conf) / 2, (1 + conf) / 2])
    return float(lo), float(hi)


def _prob(hit: np.ndarray):
    """Share of the draws; none or all of n draws is shown as "< 1/n" or "> 1 − 1/n", not as 0 or 1."""
    n, m = len(hit), int(hit.sum())
    return f"< {1 / n:.2g}" if m == 0 else f"> {1 - 1 / n:.6g}" if m == n else m / n


def _prior_text(prior) -> str:
    def one(v):
        if hasattr(v, "name") and hasattr(v, "args"):
            return _prior_text(v)
        a = np.asarray(v, float)
        return f"{float(a.ravel()[0]):.4g}" if a.size and np.allclose(a, a.ravel()[0]) else str(np.round(a, 4).tolist())
    return f"{prior.name}({', '.join(f'{k} = {one(v)}' for k, v in prior.args.items())})"


def _pairs(names: list[str], opt: dict) -> list[tuple[str, str]]:
    """(a, b): the difference reported is a - b."""
    if len(names) == 2:
        return [(names[0], names[1])] if opt.get("swap") else [(names[1], names[0])]
    if opt.get("compare", "control") == "all":
        return [(b, a) for a, b in combinations(names, 2)]
    ctrl = opt.get("control") if opt.get("control") in names else names[0]
    return [(n, ctrl) for n in names if n != ctrl]


def _run(d: pd.DataFrame, names: list[str], opt: dict, title: str, who: tuple[str, str], data_rows: list[list]) -> dict:
    bmb, az = _libs()
    conf = conf_of(opt)
    kind = "hdi" if opt.get("interval") == "hdi" else "eti"
    draws = _num(opt, "draws", DRAWS, 500, 20000, True)
    seed = _num(opt, "seed", SEED, 0, 2**31 - 1, True)
    ta = _num(opt, "target_accept", TARGET_ACCEPT, 0.6, 0.999)
    # an ordered categorical: Bambi otherwise sorts the levels by name, and the reference would not be the first column
    d = d.assign(trt=pd.Categorical(d["trt"], categories=names, ordered=True), sub=d["sub"].astype(str))
    if d["y"].nunique() < 2:
        raise TableError(tr("値がすべて同じなので、モデルを当てはめられません。", "All values are the same, so the model cannot be fitted."))
    try:
        model, idata = _sample(bmb, d, draws, seed, ta)
    except TableError:
        raise
    except Exception as e:  # noqa: BLE001
        raise TableError(tr(f"サンプリングに失敗しました: {type(e).__name__}: {e}", f"Sampling failed: {type(e).__name__}: {e}")) from e
    k = len(names)
    mu = _means(idata, names)
    idx = {n: i for i, n in enumerate(names)}
    pairs = _pairs(names, opt)
    iv = tr(f"{pct(conf)} {'最高密度区間 (HDI)' if kind == 'hdi' else '等裾区間 (ETI)'}", f"{pct(conf)} {'highest-density interval (HDI)' if kind == 'hdi' else 'equal-tailed interval (ETI)'}")
    short = f"{pct(conf)} {'HDI' if kind == 'hdi' else 'ETI'}"
    lo_h, hi_h = tr(f"{short} 下限", f"{short}, lower"), tr(f"{short} 上限", f"{short}, upper")
    med = tr("中央値", "Median")

    def diff_row(m: np.ndarray, a: str, b: str) -> list:
        x = m[:, idx[a]] - m[:, idx[b]]
        lo, hi = _interval(az, x, conf, kind)
        return [f"{a} − {b}", float(np.median(x)), lo, hi, _prob(x > 0), _prob(x < 0)]

    p_pos, p_neg = tr("差 > 0 の事後確率", "Posterior probability difference > 0"), tr("差 < 0 の事後確率", "Posterior probability difference < 0")
    cmp_h = tr("比較", "Comparison")
    sections = [section(tr("平均の差の事後分布", "Posterior of the differences between means"), [cmp_h, med, lo_h, hi_h, p_pos, p_neg], [diff_row(mu, a, b) for a, b in pairs])]
    sections.append(section(tr("各列の平均の事後分布", "Posterior of the column means"), ["", med, lo_h, hi_h],
                            [[n, float(np.median(mu[:, i])), *_interval(az, mu[:, i], conf, kind)] for i, n in enumerate(names)]))
    post = idata.posterior
    sd_sub, sd_res = post["1|sub_sigma"].values.ravel(), post["sigma"].values.ravel()
    sections.append(section(tr("ばらつきの事後分布", "Posterior of the variation"), ["", med + " (SD)", lo_h, hi_h], [
        [tr(f"{who[0]}の間のばらつき", f"Variation among {who[1]}"), float(np.median(sd_sub)), *_interval(az, sd_sub, conf, kind)],
        [tr(f"{who[0]}の中のばらつき(残差)", f"Variation within {who[1]} (residual)"), float(np.median(sd_res)), *_interval(az, sd_res, conf, kind)]]))

    # convergence
    pars = ["Intercept", "trt", "1|sub_sigma", "sigma"]
    rhat, bulk, tail = az.rhat(idata, var_names=pars), az.ess(idata, var_names=pars, method="bulk"), az.ess(idata, var_names=pars, method="tail")
    label = {"Intercept": tr(f"切片({names[0]} の平均)", f"Intercept (mean of {names[0]})"), "1|sub_sigma": tr(f"{who[0]}の間の SD", f"SD among {who[1]}"), "sigma": tr("残差の SD", "Residual SD")}
    diag = []
    for p in pars:
        r, b, t = (np.asarray(x[p].values, float).ravel() for x in (rhat, bulk, tail))
        for j in range(len(r)):
            diag.append([label.get(p) or f"{names[j + 1]} − {names[0]}", float(r[j]), float(b[j]), float(t[j])])
    n_div = int(np.asarray(idata.sample_stats["diverging"].values).sum())
    max_rhat, min_ess = max(r[1] for r in diag), min(min(r[2], r[3]) for r in diag)
    ok = n_div == 0 and max_rhat < RHAT_MAX and min_ess > ESS_MIN
    item, val = tr("項目", "Item"), tr("値", "Value")
    s = section(tr("収束の診断", "Convergence diagnostics"), [item, val], [
        [tr("発散した遷移の数", "Number of divergent transitions"), n_div], [tr("R-hat の最大", "Largest R-hat"), f"{max_rhat:.3f}"],
        [tr("有効サンプルサイズ (ESS) の最小", "Smallest effective sample size (ESS)"), f"{min_ess:.0f}"],
        [tr(f"基準(発散 0、R-hat < {RHAT_MAX}、ESS > {ESS_MIN})を満たす?", f"Criteria met (no divergences, R-hat < {RHAT_MAX}, ESS > {ESS_MIN})?"), tr("はい", "Yes") if ok else tr("いいえ", "No")]])
    s2 = section(tr("パラメータごとの診断", "Diagnostics by parameter"), [tr("パラメータ", "Parameter"), "R-hat", tr("ESS(中心部)", "ESS (bulk)"), tr("ESS(裾)", "ESS (tail)")], diag)
    s["tab"] = s2["tab"] = tr("収束", "Convergence")
    sections += [s, s2]

    # priors actually used, and the sensitivity analysis of the prior of the SD among subjects
    comp = model.parameters["mu"]
    sub_prior = comp.group_specific_terms["1|sub"].prior
    sd_scale = float(np.asarray(sub_prior.args["sigma"].args["sigma"], float).ravel()[0])
    sp = section(tr("事前分布", "Priors"), [tr("パラメータ", "Parameter"), tr("事前分布", "Prior")], [
        [label["Intercept"], _prior_text(comp.intercept_term.prior)],
        [tr(f"{names[0]} との平均の差", f"Differences from the mean of {names[0]}"), _prior_text(comp.common_terms["trt"].prior)],
        [label["1|sub_sigma"], _prior_text(sub_prior.args["sigma"])],
        [label["sigma"], _prior_text(model.marginal_parameters["sigma"].prior)]])
    notes = []
    sens_done = False
    if opt.get("sensitivity", True):
        rows = [[tr("既定", "Default") + f": HalfNormal(sigma = {sd_scale:.4g})", *diff_row(mu, a, b), n_div] for a, b in pairs]
        for mult in SENSITIVITY:
            try:
                _m, alt = _sample(bmb, d, draws, seed, ta, sd_scale * mult)
            except Exception as e:  # noqa: BLE001
                raise TableError(tr(f"感度分析のサンプリングに失敗しました: {type(e).__name__}: {e}", f"Sampling for the sensitivity analysis failed: {type(e).__name__}: {e}")) from e
            am, adiv = _means(alt, names), int(np.asarray(alt.sample_stats["diverging"].values).sum())
            rows += [[tr(f"幅 × {mult:g}", f"Scale × {mult:g}") + f": HalfNormal(sigma = {sd_scale * mult:.4g})", *diff_row(am, a, b), adiv] for a, b in pairs]
        rows.sort(key=lambda r: [f"{a} − {b}" for a, b in pairs].index(r[1]))  # stable: the three priors stay together for each comparison
        ss = section(tr(f"感度分析: {who[0]}の間の SD の事前分布", f"Sensitivity analysis: prior of the SD among {who[1]}"),
                     [tr("事前分布", "Prior"), cmp_h, med, lo_h, hi_h, p_pos, p_neg, tr("発散の数", "Divergences")], rows)
        ss["tab"] = sp["tab"] = tr("事前分布", "Priors")
        sections += [sp, ss]
        sens_done = True
    else:
        sp["tab"] = tr("事前分布", "Priors")
        sections.append(sp)
    st = section(tr("サンプラーの設定", "Sampler settings"), [item, val], [
        [tr("連鎖の数", "Chains"), CHAINS], [tr("調整の回数(捨てる)", "Tuning steps (discarded)"), TUNE], [tr("連鎖ごとの抽出の回数", "Draws per chain"), draws],
        [tr("抽出の総数", "Total draws"), CHAINS * draws], ["target_accept", ta], [tr("乱数の種", "Random seed"), seed], [tr("区間", "Interval"), iv]])
    sd_ = section(tr("解析したデータ", "Data analyzed"), [item, val], data_rows)
    st["tab"] = sd_["tab"] = tr("設定とデータ", "Settings and data")
    sections += [st, sd_]

    notes.append(tr(f"Bayes の混合効果モデル: 列(処置)は固定効果、{who[0]}は変量効果(切片)。事後分布は NUTS で {CHAINS} 連鎖 × {draws} 回抽出しています。表の値は事後分布の中央値と{iv}です。",
                    f"Bayesian mixed-effects model: columns (treatments) fixed, {who[1]} random (intercepts). The posterior was sampled by NUTS, {CHAINS} chains × {draws} draws. Tables give the posterior median and the {iv}."))
    notes.append(tr("「差 > 0 の事後確率」は、このモデルと事前分布のもとで差が正である確率です。P 値ではありません。",
                    "The posterior probability that a difference is > 0 is the probability, under this model and these priors, that the difference is positive. It is not a P value."))
    notes.append(tr("事前分布はライブラリ (Bambi) の既定の弱情報事前分布で、幅はデータの尺度(値の SD)から自動で決まります(R の rstanarm と同様の規則)。",
                    "The priors are the default weakly informative priors of the library (Bambi); their scales are set automatically from the scale of the data (the SD of the values), by a rule similar to that of rstanarm in R."))
    if sens_done:
        notes.append(tr(f"感度分析: {who[0]}の間の SD の事前分布の幅を 0.5 倍と 2 倍にして、同じ設定で計算し直しています。{who[0]}の数が少ないと、区間の幅はこの事前分布に左右されます。結果が大きく変わる場合は、その旨を報告してください。",
                        f"Sensitivity analysis: the model was refitted with the scale of the prior of the SD among {who[1]} multiplied by 0.5 and by 2. With few {who[1]} the width of the interval depends on this prior; report it if the results change materially."))
    if len(pairs) > 1:
        notes.append(tr("複数の比較に対する補正はしていません(それぞれの差の事後分布をそのまま要約しています)。", "No adjustment is made for multiple comparisons (each difference is summarized from its own posterior)."))
    if k > 2:
        notes.append(tr(f"事前分布は「{names[0]} との差」に置かれます(最初の列が基準)。ほかの列どうしの差は、事後分布の抽出値の引き算で求めています。",
                        f"The priors are on the differences from {names[0]} (the first column is the reference); differences between other columns are computed from the posterior draws."))
    if not ok:
        why = []
        if n_div:
            why.append(tr(f"発散した遷移が {n_div} 回", f"{n_div} divergent transitions"))
        if max_rhat >= RHAT_MAX:
            why.append(tr(f"R-hat の最大が {max_rhat:.3f}", f"largest R-hat {max_rhat:.3f}"))
        if min_ess <= ESS_MIN:
            why.append(tr(f"ESS の最小が {min_ess:.0f}", f"smallest ESS {min_ess:.0f}"))
        notes.insert(0, tr(f"⚠ 収束の基準を満たしていません({'、'.join(why)})。結果は信頼できない可能性があります。抽出の回数を増やす、target_accept を上げる(例 0.995)、乱数の種を変えて結果が変わらないか確かめる、などを試してください。{who[0]}の数が少ないデータでは、発散が残ることがあります。",
                           f"⚠ The convergence criteria are not met ({', '.join(why)}). The results may be unreliable. Try more draws, a higher target_accept (e.g. 0.995), or another seed to see whether the results change. With few {who[1]}, some divergences can remain."))
    return {"title": title, "sections": sections, "notes": notes,
            "methods": [f"bambi.Model('value ~ treatment + (1 | subject)').fit(draws={draws}, tune={TUNE}, chains={CHAINS}, random_seed={seed}, inference_method='nutpie', target_accept={ta:g}) — "
                        f"{lib('bambi')}, {lib('pymc')}, {lib('nutpie')}; R-hat, ESS{', HDI' if kind == 'hdi' else ''}: {lib('arviz')}"],
            "references": REFS}


def bayes_nested(table: dict, opt: dict) -> dict:
    d = nested_long(table)
    names = [str(g) for g in table.get("groups", []) if (d["trt"] == str(g)).any()]
    if len(names) < 2:
        raise TableError(tr("2 つ以上の列(処置)が必要です。", "At least two columns (treatments) are needed."))
    per = d.groupby("trt")["sub"].nunique()
    if (per < 2).any():
        raise TableError(tr("各列に 2 つ以上の副列(個体)が必要です。", "Each column needs at least two subcolumns (subjects)."))
    rows = [[tr("処置(列)の数", "Number of treatments (columns)"), len(names)], [tr("個体(副列)の数", "Number of subjects (subcolumns)"), int(d["sub"].nunique())], [tr("値の総数", "Total number of values"), len(d)]]
    return _run(d[["y", "trt", "sub"]], names, opt, tr("Bayes の混合効果モデル(入れ子)", "Bayesian mixed-effects model (nested)"), (tr("副列", "subcolumns"), "subcolumns"), rows)


def bayes_rm(table: dict, opt: dict) -> dict:
    df = to_long(table)
    names = [g for g in map(str, table.get("groups", [])) if (df["group"] == g).any()]
    if len(names) < 2:
        raise TableError(tr("2 つ以上の条件(列)が必要です。", "At least two columns (conditions) are needed."))
    df = df[df["group"].isin(names)]
    if df.groupby(["row", "group"]).size().max() > 1:
        raise TableError(tr("各セルに値が 1 つの表で使ってください(行 = 個体、列 = 条件)。", "Use a table with one value per cell (rows = subjects, columns = conditions)."))
    n_sub = int(df["row"].nunique())
    if n_sub < 2 or len(df) <= n_sub:
        raise TableError(tr("2 つ以上の個体(行)と、同じ個体の複数の条件の値が必要です。", "At least two subjects (rows), with values in more than one condition, are needed."))
    d = pd.DataFrame({"y": df["value"].astype(float).to_numpy(), "trt": df["group"].to_numpy(), "sub": [f"s{r}" for r in df["row"]]})
    missing = len(names) * n_sub - len(d)
    rows = [[tr("条件(列)の数", "Number of conditions (columns)"), len(names)], [tr("個体(行)の数", "Number of subjects (rows)"), n_sub], [tr("値の総数", "Total number of values"), len(d)], [tr("欠損値の数", "Number of missing values"), int(missing)]]
    res = _run(d, names, opt, tr("Bayes の混合効果モデル(反復測定)", "Bayesian mixed-effects model (repeated measures)"), (tr("個体", "subjects"), "subjects"), rows)
    res["notes"].insert(0 if not res["notes"][0].startswith("⚠") else 1, tr("同じ行の値を同一個体の反復測定として扱っています。欠損値のある個体も、ある値はすべて使います。", "Values on the same row are treated as repeated measures of one subject. Subjects with missing values contribute the values they have."))
    return res
