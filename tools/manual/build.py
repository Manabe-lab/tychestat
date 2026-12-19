#!/usr/bin/env python3
"""Turn the manual (docs/manual/*.md in Japanese, docs/manual/en/*.md in English) into the pages the app serves (backend/statbench/static/manual).

    python tools/manual/build.py            # write the pages
    python tools/manual/build.py --check    # exit 1 if the pages are not up to date

Needs markdown-it-py (backend/requirements-dev.txt). The app itself needs nothing: it serves the built pages.
"""
import pathlib
import re
import shutil
import sys

from markdown_it import MarkdownIt

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "docs" / "manual"
OUT = ROOT / "backend" / "statbench" / "static" / "manual"

PAGE = """<!doctype html>
<html lang="{lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} — TycheStat</title>
<link rel="icon" type="image/png" href="{up}../favicon.png">
<link rel="stylesheet" href="{up}manual.css">
</head>
<body>
<main>
{body}
</main>
</body>
</html>
"""

CSS = """body { margin: 0; background: #f3f5f8; color: #1c2430; font: 16px/1.75 system-ui, -apple-system, "Segoe UI", "Hiragino Sans", "Noto Sans JP", "Yu Gothic UI", sans-serif; }
main { max-width: 860px; margin: 0 auto; padding: 28px 32px 64px; background: #fff; min-height: 100vh; box-sizing: border-box; }
h1 { font-size: 1.7em; margin: 0.2em 0 0.6em; }
h2 { font-size: 1.3em; margin: 2em 0 0.5em; padding-bottom: 0.2em; border-bottom: 1px solid #d9dee6; }
h3 { font-size: 1.08em; margin: 1.6em 0 0.4em; }
a { color: #1d5fc4; }
img { max-width: 100%; height: auto; border: 1px solid #d9dee6; border-radius: 6px; margin: 0.4em 0; }
table { border-collapse: collapse; margin: 0.8em 0; font-size: 0.95em; }
th, td { border: 1px solid #d9dee6; padding: 6px 10px; text-align: left; vertical-align: top; }
th { background: #eef1f5; }
code { background: #eef1f5; padding: 1px 5px; border-radius: 4px; font-size: 0.92em; }
pre { background: #eef1f5; padding: 12px 14px; border-radius: 6px; overflow-x: auto; }
pre code { background: none; padding: 0; }
li { margin: 0.2em 0; }
"""


LANGS = {"": "ja", "en/": "en"}  # folder under docs/manual (and under the built pages) -> language of the page


def page_name(md_name):
    return "index.html" if md_name == "README.md" else md_name[:-3] + ".html"


def _link(m):
    path, name, frag = m.group(1) or "", m.group(2), m.group(3) or ""
    return f'href="{path}{page_name(name + ".md")}{frag}"'


def pages():
    """{path under the built folder: text} of every built page, from the Markdown sources."""
    md = MarkdownIt("commonmark").enable("table")
    out = {"manual.css": CSS}
    for folder, lang in LANGS.items():
        up = "../" * folder.count("/")
        for src in sorted((SRC / folder).glob("*.md")):
            text = src.read_text(encoding="utf-8")
            body = re.sub(r'href="((?:\.\./|[\w-]+/)*)([\w-]+)\.md(#[^"]*)?"', _link, md.render(text))
            title = re.search(r"^# (.+)$", text, re.M).group(1)
            out[folder + page_name(src.name)] = PAGE.format(title=title, body=body, lang=lang, up=up)
    return out


def images():
    """{path under the built folder: source file} of every image."""
    return {f"{folder}img/{img.name}": img for folder in LANGS for img in sorted((SRC / folder / "img").glob("*.png"))}


def stale():
    """Paths of built files that differ from the sources, are missing, or should not be there."""
    want = pages()
    bad = [name for name, text in want.items() if not (OUT / name).exists() or (OUT / name).read_text(encoding="utf-8") != text]
    bad += [name for name, img in images().items() if not (OUT / name).exists() or (OUT / name).read_bytes() != img.read_bytes()]
    keep = set(want) | set(images())
    if OUT.exists():
        bad += [p.relative_to(OUT).as_posix() for p in OUT.rglob("*") if p.is_file() and p.relative_to(OUT).as_posix() not in keep]
    return bad


def build():
    want = pages()
    keep = set(want) | set(images())
    if OUT.exists():
        for old in [p for p in OUT.rglob("*") if p.is_file() and p.relative_to(OUT).as_posix() not in keep]:
            old.unlink()
    for name, text in want.items():
        (OUT / name).parent.mkdir(parents=True, exist_ok=True)
        (OUT / name).write_text(text, encoding="utf-8")
    for name, img in images().items():
        (OUT / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(img, OUT / name)


if __name__ == "__main__":
    if "--check" in sys.argv:
        bad = stale()
        if bad:
            sys.exit("the manual pages are not up to date (run tools/manual/build.py): " + ", ".join(bad))
        print("the manual pages are up to date")
    else:
        build()
        print(f"{len(pages())} files and the images written to {OUT}")
