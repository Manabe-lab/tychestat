"""Notebook source for the agreement analyses (ICC, Cohen's kappa, Fleiss' kappa) and for sample
size and power. As in nbcode.py: plain calls to pingouin and statsmodels, nothing from TycheStat."""
from __future__ import annotations

from .lang import tr
from .tables import _num


def _wide(var: str, table: dict) -> str:
    """Subjects x raters from the data cell (a Column table and a Multiple variables table are both wide)."""
    names = [str(g) for g in table.get("groups", [])]
    return f"ratings = {var}[{names!r}].dropna(how='all')  # " + tr("1 行 = 1 個体、1 列 = 1 評価者", "one row per subject, one column per rater")


def icc(var: str, table: dict, opt: dict) -> str:
    policy = "omit" if opt.get("missing") == "omit" else "raise"
    return "\n".join([
        "import pingouin as pg", "",
        _wide(var, table),
        'long = ratings.reset_index(names="subject").melt(id_vars="subject", var_name="rater", value_name="rating").dropna()',
        'pg.options["round.column.CI95"] = None  # ' + tr("信頼限界を丸めずに表示する(既定は小数 2 桁)", "show the confidence limits unrounded (the default is two decimals)"),
        f'icc = pg.intraclass_corr(data=long, targets="subject", raters="rater", ratings="rating", nan_policy={policy!r})',
        'pg.options["round.column.CI95"] = 2  # ' + tr("pingouin の既定に戻す(ほかのセルの表示を変えない)", "back to pingouin's default, so that other cells are shown as usual"),
        'icc[["CI95 lower", "CI95 upper"]] = np.vstack(icc["CI95"].to_numpy())',
        "icc"])


def cohen_kappa(var: str, table: dict, opt: dict) -> str:
    w = opt.get("weights") if opt.get("weights") in ("linear", "quadratic") else None
    call = f"cohens_kappa(counts, wt={w!r})" if w else "cohens_kappa(counts)"
    return "\n".join([
        "from statsmodels.stats.inter_rater import cohens_kappa", "",
        f"counts = {var}.to_numpy(int)  # " + tr("行 = 評価者 1、列 = 評価者 2", "rows = rater 1, columns = rater 2"),
        f"kappa = {call}",
        "print(kappa)",
        'pd.Series({"kappa": kappa.kappa, "SE": kappa.std_kappa, "95% CI lower": kappa.kappa_low, "95% CI upper": kappa.kappa_upp, "SE under H0": kappa.std_kappa0,',
        '           "z": kappa.z_value, "P (two-sided)": kappa.pvalue_two_sided, "P (one-sided)": kappa.pvalue_one_sided, "kappa max": kappa.kappa_max})'])


def fleiss_kappa(var: str, table: dict, opt: dict) -> str:
    method = "randolph" if opt.get("method") == "randolph" else "fleiss"
    lines = ["from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa", "", _wide(var, table)]
    if opt.get("missing") == "omit":
        lines.append("ratings = ratings.dropna()  # " + tr("判定の欠けている対象を除く", "leave out the subjects lacking a rating"))
    lines += [
        "codes = pd.factorize(ratings.to_numpy().ravel())[0].reshape(ratings.shape)  # " + tr("カテゴリを整数のコードにする", "the categories as whole-number codes"),
        "counts, categories = aggregate_raters(codes)  # " + tr("対象 × カテゴリ: 各カテゴリを選んだ評価者の数", "subjects x categories: how many raters chose each category"),
        f"kappa = fleiss_kappa(counts, method={method!r})",
        "kappa"]
    return "\n".join(lines)


def power(var: str, table: dict, opt: dict) -> str:  # noqa: ARG001 - no data table is used
    from . import power as app
    test = opt.get("test") or "ttest_ind"
    solve = opt.get("solve") if opt.get("solve") in app.SOLVE else "n"
    alt = opt.get("alternative") if opt.get("alternative") in app.ALT and test != "anova" else "two-sided"
    raw = (opt.get("effect_mode") or "standardized") == "raw" and solve != "effect"
    res = app.power({}, opt)  # the same checks and the same range of the power curve as the app
    ns = [int(r[0]) for r in res["sections"][1]["rows"]]
    step = ns[1] - ns[0] if len(ns) > 1 else 1
    num = lambda key, default=None: _num(opt.get(key)) if _num(opt.get(key)) is not None else default  # noqa: E731
    lines = []
    # ---- the effect size
    if solve == "effect":
        es = "None"
    elif test == "correlation" or not raw:
        es = repr(num("effect"))
    elif test == "ttest_ind":
        lines += [f"mean1, mean2, sd = {num('mean1')!r}, {num('mean2')!r}, {num('sd')!r}",
                  "effect = (mean1 - mean2) / sd  # " + tr("Cohen の d: 平均の差 ÷ 2 群に共通の SD", "Cohen's d: difference between the means / SD common to both groups")]
        es = "effect"
    elif test == "ttest_paired":
        lines += [f"mean_diff, sd_diff = {num('mean_diff')!r}, {num('sd_diff')!r}",
                  "effect = mean_diff / sd_diff  # " + tr("差の平均 ÷ 差の SD", "mean of the differences / SD of the differences")]
        es = "effect"
    elif test == "anova":
        means = [v for v in (_num(m) for m in (opt.get("means") or [])) if v is not None]
        lines += ["from statsmodels.stats.oneway import effectsize_oneway",
                  f"means, sd = {means!r}, {num('sd')!r}",
                  "effect = np.sqrt(effectsize_oneway(means, sd ** 2, 1, use_var='equal'))  # Cohen's f"]
        es = "effect"
    else:
        lines += ["from statsmodels.stats.proportion import proportion_effectsize",
                  f"effect = proportion_effectsize({num('p1')!r}, {num('p2')!r})  # Cohen's h"]
        es = "effect"
    n = "None" if solve == "n" else repr(num("n"))
    alpha = "None" if solve == "alpha" else repr(num("alpha"))
    pw = "None" if solve == "power" else repr(num("power"))
    ratio = num("ratio", 1.0)
    k = next((int(r[1]) for r in res["sections"][0]["rows"] if r[0] in ("群の数", "Number of groups")), 2)
    grid = f"range({ns[0]}, {ns[-1] + 1}, {step})"
    name = {"n": "n", "power": "achieved_power", "effect": "effect", "alpha": "alpha"}[solve]
    known = {"n": n, "alpha": alpha, "effect": es}
    known[{"n": "n", "power": None, "effect": "effect", "alpha": "alpha"}[solve] or "_"] = name  # the solved value feeds the power curve
    if test == "correlation":
        palt = {"two-sided": "two-sided", "larger": "greater", "smaller": "less"}[alt]
        lines = ["import pingouin as pg", ""] + lines + [
            f"{name} = pg.power_corr(r={es}, n={n}, power={pw}, alpha={alpha}, alternative={palt!r})",
            f"print({name!r}, '=', {name})",
            f"curve = pd.DataFrame({{'n': list({grid})}})",
            f"curve['power'] = [pg.power_corr(r={known['effect']}, n=m, power=None, alpha={known['alpha']}, alternative={palt!r}) for m in curve['n']]"]
    elif test == "anova":
        lines = ["from statsmodels.stats.power import FTestAnovaPower", ""] + lines + [
            f"k = {k}  # " + tr("群の数", "number of groups"),
            "# " + tr("statsmodels の nobs は全体の例数(1 群あたりの例数 × 群の数)", "nobs of statsmodels is the total sample size (size per group x number of groups)"),
            f"{name} = FTestAnovaPower().solve_power(effect_size={es}, nobs={'None' if solve == 'n' else n + ' * k'}, alpha={alpha}, power={pw}, k_groups=k)" + (" / k" if solve == "n" else ""),
            f"print({name!r}, '=', {name})" + ("  # " + tr("1 群あたり", "per group") if solve == "n" else ""),
            f"curve = pd.DataFrame({{'n per group': list({grid})}})",
            f"curve['power'] = [FTestAnovaPower().power({known['effect']}, m * k, {known['alpha']}, k_groups=k) for m in curve['n per group']]"]
    elif test == "ttest_paired":
        lines = ["from statsmodels.stats.power import TTestPower", ""] + lines + [
            f"{name} = TTestPower().solve_power(effect_size={es}, nobs={n}, alpha={alpha}, power={pw}, alternative={alt!r})",
            f"print({name!r}, '=', {name})",
            f"curve = pd.DataFrame({{'n': list({grid})}})",
            f"curve['power'] = [TTestPower().power({known['effect']}, m, {known['alpha']}, alternative={alt!r}) for m in curve['n']]"]
    else:
        cls = "TTestIndPower" if test == "ttest_ind" else "NormalIndPower"
        lines = [f"from statsmodels.stats.power import {cls}", ""] + lines + [
            f"{name} = {cls}().solve_power(effect_size={es}, nobs1={n}, alpha={alpha}, power={pw}, ratio={ratio!r}, alternative={alt!r})",
            f"print({name!r}, '=', {name})" + ("  # n1" if solve == "n" else ""),
            f"curve = pd.DataFrame({{'n1': list({grid})}})",
            f"curve['power'] = [{cls}().power({known['effect']}, m, {known['alpha']}, ratio={ratio!r}, alternative={alt!r}) for m in curve['n1']]"]
    if solve == "n":
        if test in ("ttest_ind", "proportions"):
            lines += ["n1 = int(np.ceil(n - 1e-9)); n2 = int(np.ceil(n1 * " + repr(ratio) + " - 1e-9))  # " + tr("切り上げ", "rounded up"),
                      f"power_rounded = {cls}().power({es}, n1, {alpha}, ratio=n2 / n1, alternative={alt!r})"]
        elif test == "anova":
            lines += ["n_up = int(np.ceil(n - 1e-9))  # " + tr("切り上げ", "rounded up"), f"power_rounded = FTestAnovaPower().power({es}, n_up * k, {alpha}, k_groups=k)"]
        elif test == "ttest_paired":
            lines += ["n_up = int(np.ceil(n - 1e-9))  # " + tr("切り上げ", "rounded up"), f"power_rounded = TTestPower().power({es}, n_up, {alpha}, alternative={alt!r})"]
        else:
            lines += ["n_up = int(np.ceil(n - 1e-9))  # " + tr("切り上げ", "rounded up"), f"power_rounded = pg.power_corr(r={es}, n=n_up, power=None, alpha={alpha}, alternative={palt!r})"]
        lines.append("print('power with the rounded-up sample size =', power_rounded)")
    lines += ["curve.plot(x=curve.columns[0], y='power', legend=False, ylabel='power', ylim=(0, 1))", "curve"]
    return "\n".join(lines)


GENERATORS = {"icc": icc, "cohen_kappa": cohen_kappa, "fleiss_kappa": fleiss_kappa, "power": power}
# analyses that use no data table (the notebook writes them even when no table is linked)
NO_TABLE = {"power"}
