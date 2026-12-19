#!/usr/bin/env python3
"""Take the screenshots of the manual (docs/manual/img) from a running TycheStat.

    python tools/manual/screens.py [--url http://127.0.0.1:8770/] [--out docs/manual/img] [--chrome /usr/bin/google-chrome]

Needs playwright (pip install playwright) and a Chrome or Chromium. It starts from an empty project in a
fresh browser profile, so the project you have open in your own browser is not touched.
"""
import argparse
import pathlib

from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parents[2]
CORE = "(async()=>{const u=new URL('core.js',document.querySelector('script[type=module]').src).href;return (await import(u))})()"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8770/")
    ap.add_argument("--out", default=str(ROOT / "docs" / "manual" / "img"))
    ap.add_argument("--chrome", default=None, help="path of the browser (default: playwright's own Chromium)")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        br = p.chromium.launch(executable_path=a.chrome, headless=True) if a.chrome else p.chromium.launch(headless=True)
        pg = br.new_page(viewport={"width": 1560, "height": 900}, locale="ja-JP")
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(a.url)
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
            button("解析ガイド")
            pg.locator(".guide-card", has=pg.locator(".guide-name", has_text=card)).first.click()
            pg.wait_for_timeout(400)

        # 1. the start: the dialog of a new table
        button("新規 ▾")
        pg.get_by_text("新しいデータ表とグラフ...").first.click()
        pg.wait_for_timeout(600)
        box("new_table")
        close()

        # 2. the analysis guide
        button("解析ガイド")
        page("guide")
        pg.locator(".guide-card", has=pg.locator(".guide-name", has_text="一元配置分散分析")).first.click()
        pg.wait_for_timeout(400)
        page("guide_card")
        pg.get_by_role("button", name="例を開く").click()
        pg.wait_for_timeout(600)

        # 3. the parameters, with all pairs compared so that the graph can show the lines
        box("params_design")
        dlg().get_by_text("多重比較", exact=True).first.click()
        pg.wait_for_timeout(300)
        dlg().get_by_text("各列の平均を、ほかのすべての列の平均と比べる。").click()
        pg.wait_for_timeout(300)
        box("params_multiple")
        ok()
        page("result")

        # 4. the data table and the Analyze dialog
        select("table")
        page("table")
        button("解析 (Analyze)")
        box("analyze")
        close()

        # 5. the graph: the type at the first opening, the sheet, the dialogs
        select("graph")
        box("graph_type")
        ok()
        button("対比較の線 ✱")
        dlg().locator("select").first.select_option(index=1)
        pg.wait_for_timeout(300)
        box("pairwise")
        ok()
        page("graph")
        button("グラフの書式")
        box("format_graph")
        close()
        button("軸の書式")
        box("format_axes")
        close()
        button("エクスポート ▾")
        pg.screenshot(path=str(out / "export_menu.png"), clip={"x": 0, "y": 0, "width": 1560, "height": 260})
        pg.keyboard.press("Escape")
        pg.mouse.click(900, 700)
        pg.wait_for_timeout(300)

        # 6. a second graph, then a layout of the two
        example("対応のない t 検定")
        pg.get_by_role("button", name="例を開く").click()
        pg.wait_for_timeout(600)
        ok()
        select("graph", 1)
        ok()
        select("graph", 0)
        pg.locator("#nav").get_by_text("新しいレイアウト...").click()
        pg.wait_for_timeout(800)
        dlg().get_by_text("このグラフから順にグラフを置く").click()
        pg.wait_for_timeout(300)
        box("layout_new")
        ok()
        pg.wait_for_timeout(2500)
        page("layout")

        # 7. sample size and power
        button("検出力")
        box("power")
        close()

        br.close()
    print(f"{len(list(out.glob('*.png')))} images in {out}")
    if errors:
        raise SystemExit("page errors: " + "; ".join(errors))


if __name__ == "__main__":
    main()
