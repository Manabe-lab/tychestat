"""The manual: its links and images exist, and the pages the app serves match the Markdown sources."""
import importlib.util
import pathlib
import re

import pytest
from fastapi.testclient import TestClient

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "docs" / "manual"


def test_links_and_images_of_the_manual_exist():
    files = sorted(SRC.glob("*.md"))
    assert len(files) >= 6
    for f in files:
        for target in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", f.read_text(encoding="utf-8")):
            if not target.startswith("http"):
                assert (SRC / target).exists(), f"{f.name}: {target}"


def test_every_image_of_the_manual_is_used():
    text = "".join(f.read_text(encoding="utf-8") for f in SRC.glob("*.md"))
    for img in (SRC / "img").glob("*.png"):
        assert f"img/{img.name}" in text, img.name


def test_built_pages_match_the_sources():
    pytest.importorskip("markdown_it")
    spec = importlib.util.spec_from_file_location("manual_build", ROOT / "tools" / "manual" / "build.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.stale() == []


def test_the_app_serves_the_manual():
    from statbench.server import app

    c = TestClient(app)
    r = c.get("/manual/index.html")
    assert r.status_code == 200 and "TycheStat マニュアル" in r.text
    assert 'href="01_start.html"' in r.text
    assert c.get("/manual/img/guide.png").status_code == 200
