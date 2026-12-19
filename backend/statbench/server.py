"""HTTP API + static UI. The server is stateless: the browser holds the project
and sends the table with every request."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
import time
from importlib.metadata import version
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import multivar
from . import cuminc, xycompare
from . import regmeta
from . import colmore, column, contingency, correlation, derive, summary, grouped, importer, notebook, plots, prismfile, rbridge, repeated, nested, rowwise, survival, xy, xymore
from .lang import LangMiddleware, tr
from .result import clean
from .tables import TableError, is_summary, long_csv, to_long as long_frame

__version__ = "0.1.0"

ANALYSES = {
    "descriptive": column.descriptive,
    "normality": column.normality,
    "two_group": column.two_group,
    "one_way": column.one_way,
    "linear_regression": xy.linear_regression,
    "nonlinear": xy.nonlinear,
    "nonlinear_compare": xycompare.nonlinear_compare,
    "two_way_anova": grouped.two_way_anova,
    "rm_one_way": repeated.rm_one_way,
    "rm_two_way": repeated.rm_two_way,
    "multiple_t": rowwise.multiple_t,
    "beta_regression": rowwise.beta_regression,
    "contingency": contingency.contingency,
    "fraction_of_total": contingency.fraction_of_total,
    "goodness_of_fit": contingency.goodness_of_fit,
    "survival": survival.survival,
    "cumulative_incidence": cuminc.cumulative_incidence,
    "one_sample": colmore.one_sample,
    "frequency": colmore.frequency,
    "roc": colmore.roc,
    "bland_altman": colmore.bland_altman,
    "outliers": colmore.outliers,
    "p_values": colmore.p_values,
    "correlation": correlation.correlation,
    "multiple_regression": correlation.multiple_regression,
    "logistic_regression": correlation.logistic_regression,
    "cox_regression": multivar.cox_regression,
    "pca": multivar.pca,
    "poisson_regression": multivar.poisson_regression,
    "hierarchical_clustering": multivar.hierarchical_clustering,
    "kmeans_clustering": multivar.kmeans_clustering,
    "multifactor_anova": multivar.multifactor_anova,
    "two_group_mv": multivar.two_group_mv,
    "survival_mv": multivar.survival_mv,
    "nonlinear_mv": multivar.nonlinear_mv,
    "nested": nested.nested,
    "three_way": nested.three_way,
    "auc": xymore.auc,
    "smooth": xymore.smooth,
    "spline": xymore.spline,
    "deming": xymore.deming,
    "interpolate": xymore.interpolate_curve,
    "row_means": xymore.row_means,
}
from . import estimation  # noqa: E402
ANALYSES["equivalence_test"] = estimation.equivalence_test
ANALYSES["estimation_plot"] = estimation.estimation_plot

# agreement between raters, and sample size / power (which uses no data table)
from . import agreement, power as power_analysis  # noqa: E402

ANALYSES.update({"icc": agreement.icc, "cohen_kappa": agreement.cohen_kappa, "fleiss_kappa": agreement.fleiss_kappa, "power": power_analysis.power})

ANALYSES.update({
    "robust_regression": regmeta.robust_regression,
    "negbin_regression": regmeta.negbin_regression,
    "ordinal_regression": regmeta.ordinal_regression,
    "partial_correlation": regmeta.partial_correlation,
    "meta_analysis": regmeta.meta_analysis,
})

# Bayesian mixed-effects model (optional libraries: bambi, pymc, nutpie, arviz)
from . import bayesmixed  # noqa: E402

ANALYSES.update({"bayes_nested": bayesmixed.bayes_nested, "bayes_rm": bayesmixed.bayes_rm})

app = FastAPI(title="TycheStat")
app.add_middleware(LangMiddleware)

# Optional idle shutdown, for launchers that start the server in the background (the macOS app):
# with TYCHESTAT_IDLE_EXIT=<seconds>, the server stops once no page has been in touch for that long.
# Open pages send /api/ping every 30 s.
IDLE_EXIT = float(os.environ.get("TYCHESTAT_IDLE_EXIT") or 0)
_last_seen = time.monotonic()


@app.middleware("http")
async def _touch(request, call_next):
    global _last_seen
    _last_seen = time.monotonic()
    return await call_next(request)


@app.on_event("startup")
async def _idle_watch():
    if IDLE_EXIT <= 0:
        return

    def watch():
        while True:
            time.sleep(10)
            if time.monotonic() - _last_seen > IDLE_EXIT:
                os._exit(0)  # nothing to save: projects live in the browser

    threading.Thread(target=watch, daemon=True).start()


@app.get("/api/ping")
def ping():
    return {"ok": True}


class AnalyzeReq(BaseModel):
    table: dict
    kind: str
    options: dict = {}


class PlotReq(BaseModel):
    table: dict
    spec: dict = {}
    format: str = "svg"


class TableReq(BaseModel):
    table: dict


class ProjectReq(BaseModel):
    project: dict


class ImportReq(BaseModel):
    name: str
    data: str  # base64


def _error(e: Exception, status: int = 400):
    return JSONResponse({"error": str(e)}, status_code=status)


@app.get("/api/meta")
def meta():
    libs = ["numpy", "scipy", "pandas", "statsmodels", "pingouin", "lmfit", "scikit-posthocs", "scikit-learn", "scikit-survival", "matplotlib"]
    return {"version": __version__, "libraries": {n: version(n) for n in libs},
            "models": xy.model_catalog(), "palettes": plots.PALETTES, "markers": plots.MARKERS, "fonts": plots.font_choices(), "r": rbridge.capabilities(), "downloads": bool(DOWNLOADS)}


@app.post("/api/analyze")
def analyze(req: AnalyzeReq):
    fn = ANALYSES.get(req.kind)
    if fn is None:
        return _error(ValueError(tr(f"未対応の解析です: {req.kind}", f"Unknown analysis: {req.kind}")))
    try:
        if is_summary(req.table):  # entered as mean and error ("error values calculated elsewhere")
            return clean(summary.run(fn, req.kind, req.table, req.options))
        return clean(_with_letters(req.kind, req.table, req.options, fn(req.table, req.options)))
    except TableError as e:
        return _error(e)
    except Exception as e:  # shown to the user rather than a bare 500
        return _error(RuntimeError(tr(f"計算中にエラーが起きました: {type(e).__name__}: {e}", f"The calculation failed: {type(e).__name__}: {e}")), 500)


def _with_letters(kind: str, table: dict, opt: dict, res: dict) -> dict:
    """A compact letter display after one-way ANOVA (any variant) comparing every pair."""
    if kind not in ("one_way", "rm_one_way", "nested") or opt.get("compare") != "all" or not res.get("comparisons"):
        return res
    try:
        d = long_frame(table)
        means = d.groupby("group")["value"].mean().to_dict()
        conf = float(opt.get("conf", 95) or 95)
        letters = multivar.compact_letters(res["comparisons"], means, 1 - conf / 100 if conf > 1 else 1 - conf)
    except Exception:  # noqa: BLE001  (the letters are an extra; never fail the analysis for them)
        letters = None
    if letters:
        from .result import section
        res = dict(res)
        res["letters"] = letters
        s = section(tr("Compact letter display", "Compact letter display"), [tr("群", "Group"), tr("文字", "Letters")], [[g, letters[g]] for g in letters])
        s["tab"] = tr("文字の表示", "Letters")
        res["sections"] = list(res["sections"]) + [s]
        res["notes"] = list(res.get("notes") or []) + [tr("文字を共有する群どうしは、補正後 P 値が有意水準以上(有意差なし)です。R の multcompView(Piepho 2004 の方法)、平均の大きい群から A。",
                                                              "Groups sharing a letter do not differ (adjusted P at or above alpha). R multcompView (Piepho 2004); letters start at A for the largest mean.")]
    return res


class DeriveReq(BaseModel):
    table: dict
    kind: str
    options: dict = {}


@app.post("/api/derive")
def derive_table(req: DeriveReq):
    """A data table computed from another (Transform, Normalize ...)."""
    try:
        return clean(derive.derive(req.table, req.kind, req.options))
    except TableError as e:
        return _error(e)
    except Exception as e:
        return _error(RuntimeError(tr(f"計算中にエラーが起きました: {type(e).__name__}: {e}", f"The calculation failed: {type(e).__name__}: {e}")), 500)


@app.post("/api/plot")
def plot(req: PlotReq):
    try:
        data, box = plots.render_with_layout(req.table, req.spec, req.format)
    except TableError as e:
        return _error(e)
    except Exception as e:
        return _error(RuntimeError(tr(f"作図中にエラーが起きました: {type(e).__name__}: {e}", f"The graph could not be drawn: {type(e).__name__}: {e}")), 500)
    media = {"svg": "image/svg+xml", "pdf": "application/pdf", "png": "image/png"}[req.format]
    return Response(data, media_type=media, headers={"X-Plot-Box": ",".join(map(str, box))})


class LayoutReq(BaseModel):
    page: dict = {}
    items: list = []
    format: str = "pdf"
    preview: bool = False


@app.post("/api/layout")
def layout(req: LayoutReq):
    try:
        data, boxes = plots.render_layout(req.page, req.items, req.format, req.preview)
    except TableError as e:
        return _error(e)
    except Exception as e:
        return _error(RuntimeError(tr(f"レイアウトを描けませんでした: {type(e).__name__}: {e}", f"The layout could not be drawn: {type(e).__name__}: {e}")), 500)
    media = {"svg": "image/svg+xml", "pdf": "application/pdf", "png": "image/png"}[req.format]
    return Response(data, media_type=media, headers={"X-Slot-Boxes": json.dumps(boxes)})


@app.post("/api/long_csv")
def export_long(req: TableReq):
    try:
        return PlainTextResponse(long_csv(req.table), media_type="text/csv")
    except TableError as e:
        return _error(e)


@app.post("/api/import")
def import_file(req: ImportReq):
    try:
        return clean({"sheets": importer.read(req.name, base64.b64decode(req.data))})
    except TableError as e:
        return _error(e)
    except Exception as e:
        return _error(RuntimeError(tr(f"読み込みに失敗しました: {type(e).__name__}: {e}", f"Import failed: {type(e).__name__}: {e}")), 500)


@app.post("/api/import_prism")
def import_prism(req: ImportReq):
    try:
        return clean(prismfile.read(base64.b64decode(req.data)))
    except TableError as e:
        return _error(e)
    except Exception as e:
        return _error(RuntimeError(tr(f"Prism のファイルを読めませんでした: {type(e).__name__}: {e}", f"The Prism file could not be read: {type(e).__name__}: {e}")), 500)


class MethodsReq(BaseModel):
    items: list = []


@app.post("/api/methods")
def methods_paragraph(req: MethodsReq):
    """A "Statistical analysis" paragraph written from results the browser already holds (nothing is computed)."""
    from . import methods_text
    try:
        return clean(methods_text.paragraph(req.items, __version__))
    except Exception as e:
        return _error(RuntimeError(tr(f"文章を作れませんでした: {type(e).__name__}: {e}", f"The paragraph could not be written: {type(e).__name__}: {e}")), 500)


@app.post("/api/notebook")
def export_notebook(req: ProjectReq):
    try:
        return JSONResponse(notebook.build(req.project, __version__))
    except Exception as e:
        return _error(RuntimeError(tr(f"ノートブックの作成に失敗しました: {type(e).__name__}: {e}", f"The notebook could not be written: {type(e).__name__}: {e}")), 500)


# Installers offered for download (server installs only): TYCHESTAT_DOWNLOADS=<folder>.
# Every file in the folder is listed; nothing else on the server can be reached through it.
DOWNLOADS = Path(os.environ["TYCHESTAT_DOWNLOADS"]) if os.environ.get("TYCHESTAT_DOWNLOADS") else None
if DOWNLOADS and not DOWNLOADS.is_dir():
    DOWNLOADS = None
_sha_cache: dict[str, tuple[float, str]] = {}


def _sha256(path: Path) -> str:
    key, mtime = str(path), path.stat().st_mtime
    if key in _sha_cache and _sha_cache[key][0] == mtime:
        return _sha_cache[key][1]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    _sha_cache[key] = (mtime, h.hexdigest())
    return _sha_cache[key][1]


def _platform(name: str) -> str:
    n = name.lower()
    if "macos" in n or n.endswith(".dmg"):
        return "macos"
    if n.endswith(".exe") or "windows" in n or "portable" in n:
        return "windows"
    return "other"


@app.get("/api/downloads")
def downloads():
    if not DOWNLOADS:
        return {"files": []}
    files = []
    for f in sorted(DOWNLOADS.iterdir()):
        if f.is_file() and not f.name.startswith("."):
            files.append({"name": f.name, "size": f.stat().st_size, "sha256": _sha256(f), "platform": _platform(f.name),
                          "kind": "installer" if f.name.endswith(".exe") else "portable" if "portable" in f.name else "app"})
    order = {"installer": 0, "portable": 1, "app": 2}
    files.sort(key=lambda f: (f["platform"], order.get(f["kind"], 9), f["name"]))
    return {"files": files}


if DOWNLOADS:
    app.mount("/downloads", StaticFiles(directory=DOWNLOADS), name="downloads")

_static = Path(__file__).parent / "static"


class _Revalidated(StaticFiles):
    """The screen's files, always checked against the server before the browser reuses its copy.

    Without a Cache-Control header a browser may keep using an old app.js for a while after an
    update. "no-cache" makes it ask each time; an unchanged file is answered with 304 (ETag).
    """

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/", _Revalidated(directory=_static, html=True), name="static")
