"""The scoreboard page is built only from results.json and opens without a network."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path

import pytest

from pii_airlock import evaluate as ev
from pii_airlock import scoreboard

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "results.json"
PAGE = ROOT / "docs" / "index.html"


@pytest.fixture(scope="module")
def small_results(tmp_path_factory: pytest.TempPathFactory) -> dict:  # type: ignore[type-arg]
    out = tmp_path_factory.mktemp("sb") / "partial.json"
    args = argparse.Namespace(
        arms="rules", out=out.as_posix(), limit=12, gate=False, misses_arm="rules+model"
    )
    import os

    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        asyncio.run(ev.main_async(args))
    finally:
        os.chdir(cwd)
    return json.loads(out.read_text(encoding="utf-8"))


def test_page_is_self_contained(small_results: dict) -> None:  # type: ignore[type-arg]
    page = scoreboard.build(small_results)
    assert page.startswith("<!doctype html>")
    for banned in ("<script", "http://", "https://", "<link", "@import", "url("):
        assert banned not in page, banned


def test_page_shows_the_numbers_in_the_results_file(small_results: dict) -> None:  # type: ignore[type-arg]
    page = scoreboard.build(small_results)
    arm = small_results["arms"]["rules"]
    for view in ("test_all", "test_unseen_templates"):
        assert scoreboard.pct(arm[view]["leak"]["leak_rate"]) in page
        assert scoreboard.pct(arm[view]["route"]["accuracy"]) in page
    assert scoreboard.pct(arm["format_holdout"]["miss_rate"]) in page
    assert small_results["source_sha256"] in page
    assert "Partial run" in page  # a limited run is labelled as such
    assert "not a certified compliance product" in page


def test_page_escapes_text_from_the_results_file(small_results: dict) -> None:  # type: ignore[type-arg]
    hostile = json.loads(json.dumps(small_results))
    hostile["notes"] = ["<img src=x onerror=alert(1)>"]
    hostile["model_tag"] = "<b>tag</b>"
    page = scoreboard.build(hostile)
    assert "<img" not in page and "<b>tag</b>" not in page
    assert "&lt;img" in page


def test_formatting_helpers() -> None:
    assert scoreboard.pct(0.0375) == "3.8%"
    assert scoreboard.pct(None) == "n/a"
    assert scoreboard.num(0.98765) == "0.988"
    assert scoreboard.seconds(2036.15) == "2.04 s"
    assert scoreboard.seconds(None) == "n/a"
    assert scoreboard.seconds(0.587) == "0.6 ms"
    assert scoreboard.pct(0.0225) == "2.3%"  # half up, as a reader expects
    assert scoreboard.pct(0.3625) == "36.3%"
    assert scoreboard.type_label("SSN") == "SSN"
    assert scoreboard.type_label("DOB") == "Date of birth"
    assert scoreboard.type_label("CLAIM_ID") == "Claim ID"
    assert scoreboard.type_label("CREDIT_CARD") == "Credit card"


@pytest.mark.skipif(not RESULTS.exists(), reason="full evaluation has not been run yet")
def test_committed_page_is_exactly_what_the_committed_results_produce() -> None:
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    assert PAGE.read_text(encoding="utf-8") == scoreboard.build(results)
    assert "Partial run" not in PAGE.read_text(encoding="utf-8")
    assert not re.search(r"<script|https?://", PAGE.read_text(encoding="utf-8"))
