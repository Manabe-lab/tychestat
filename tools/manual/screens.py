#!/usr/bin/env python3
"""Take the screenshots of the manual from a running TycheStat: docs/manual/img (Japanese), docs/manual/en/img (English).

    python tools/manual/screens.py [--lang ja|en] [--url http://127.0.0.1:8770/] [--out folder] [--chrome /usr/bin/google-chrome]

Needs playwright (pip install playwright) and a Chrome or Chromium. It starts from an empty project in a
fresh browser profile, so the project you have open in your own browser is not touched.
"""
import argparse
import pathlib

from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parents[2]
CORE = "(async()=>{const u=new URL('core.js',document.querySelector('script[type=module]').src).href;return (await import(u))})()"


LABELS = {
    "ja": {"new": "新規 ▾", "new_table": "新しいデータ表とグラフ...", "guide": "解析ガイド", "anova": "一元配置分散分析", "ttest": "対応のない t 検定",
           "example": "例を開く", "multiple": "多重比較", "analyze": "解析 (Analyze)", "pairwise": "対比較の線 ✱", "format_graph": "グラフの書式",
           "format_axes": "軸の書式", "export": "エクスポート ▾", "new_layout": "新しいレイアウト...", "fill": "このグラフから順にグラフを置く", "power": "検出力"},
    "en": {"new": "New ▾", "new_table": "New Data Table With Graph...", "guide": "Advisor", "anova": "One-way ANOVA", "ttest": "Unpaired t test",
           "example": "Open an example", "multiple": "Multiple Comparisons", "analyze": "Analyze", "pairwise": "Pairwise Comparisons ✱", "format_graph": "Format Graph",
           "format_axes": "Format Axes", "export": "Export ▾", "new_layout": "New Layout...", "fill": "Fill the placeholders with graphs, starting with", "power": "Power"},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8770/")
    ap.add_argument("--lang", default="ja", choices=sorted(LABELS))
    ap.add_argument("--out", default=None, help="folder of the images (default: docs/manual/img, or docs/manual/en/img for English)")
    ap.add_argument("--chrome", default=None, help="path of the browser (default: playwright's own Chromium)")
    a = ap.parse_args()
    T = LABELS[a.lang]
    out = pathlib.Path(a.out) if a.out else ROOT / "docs" / "manual" / ("img" if a.lang == "ja" else f"{a.lang}/img")
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        br = p.chromium.launch(executable_path=a.chrome, headless=True) if a.chrome else p.chromium.launch(headless=True)
        width = 1560 if a.lang == "ja" else 1660  # the English toolbar is wider
        pg = br.new_page(viewport={"width": width, "height": 900}, locale="ja-JP" if a.lang == "ja" else "en-US")
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(a.url)
        pg.wait_for_timeout(1200)
        if a.lang == "en":
            pg.get_by_role("button", name="English", exact=True).click()
            pg.wait_for_timeout(1200)

        def dlg():
            return pg.locator("dialog[open]").last

        def page(name):
            pg.screenshot(path=str(out / f"{name}.png"))

        def box(name):
            dlg().screenshot(path=str(out / f"{name}.png"))

        def button(name):
            pg.get_by_role("button", name=name, exact=True).first.click()
            pg.wait_for_timeout(700)

        def ok():
            dlg().get_by_role("button", name="OK", exact=True).click()
            pg.wait_for_timeout(2500)

        def close():
            pg.keyboard.press("Escape")
            pg.wait_for_timeout(300)

        def select(kind, n=0):
            key = {"table": "tables", "analysis": "analyses", "graph": "graphs", "layout": "layouts"}[kind]
            pg.evaluate(f"async()=>{{const c=await {CORE};c.select('{kind}',c.S.project.{key}[{n}].id)}}")
            pg.wait_for_timeout(2000)

        def example(card):
            button(T["guide"])
            pg.locator(".guide-card", has=pg.locator(".guide-name", has_text=card)).first.click()
            pg.wait_for_timeout(400)

        # 1. the start: the dialog of a new table
        button(T["new"])
        pg.get_by_text(T["new_table"]).first.click()
        pg.wait_for_timeout(600)
        box("new_table")
        close()

        # 2. the analysis guide
        button(T["guide"])
        page("guide")
        pg.locator(".guide-card", has=pg.locator(".guide-name", has_text=T["anova"])).first.click()
        pg.wait_for_timeout(400)
        page("guide_card")
        pg.get_by_role("button", name=T["example"]).click()
        pg.wait_for_timeout(600)

        # 3. the parameters, with all pairs compared so that the graph can show the lines
        box("params_design")
        dlg().get_by_text(T["multiple"], exact=True).first.click()
        pg.wait_for_timeout(300)
        dlg().locator("input[type=radio]:visible").nth(1).check()
        pg.wait_for_timeout(300)
        box("params_multiple")
        ok()
        page("result")

        # 4. the data table and the Analyze dialog
        select("table")
        page("table")
        button(T["analyze"])
        box("analyze")
        close()

        # 5. the graph: the type at the first opening, the sheet, the dialogs
        select("graph")
        box("graph_type")
        ok()
        button(T["pairwise"])
        dlg().locator("select").first.select_option(index=1)
        pg.wait_for_timeout(300)
        box("pairwise")
        ok()
        page("graph")
        button(T["format_graph"])
        box("format_graph")
        close()
        button(T["format_axes"])
        box("format_axes")
        close()
        button(T["export"])
        pg.screenshot(path=str(out / "export_menu.png"), clip={"x": 0, "y": 0, "width": width, "height": 260})
        pg.keyboard.press("Escape")
        pg.mouse.click(900, 700)
        pg.wait_for_timeout(300)

        # 6. a second graph, then a layout of the two
        example(T["ttest"])
        pg.get_by_role("button", name=T["example"]).click()
        pg.wait_for_timeout(600)
        ok()
        select("graph", 1)
        ok()
        select("graph", 0)
        pg.locator("#nav").get_by_text(T["new_layout"]).click()
        pg.wait_for_timeout(800)
        dlg().get_by_text(T["fill"]).click()
        pg.wait_for_timeout(300)
        box("layout_new")
        ok()
        pg.wait_for_timeout(2500)
        page("layout")

        # 7. sample size and power
        button(T["power"])
        box("power")
        close()

        br.close()
    print(f"{len(list(out.glob('*.png')))} images in {out}")
    if errors:
        raise SystemExit("page errors: " + "; ".join(errors))


if __name__ == "__main__":
    main()
