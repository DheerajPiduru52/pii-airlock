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
    for banned in ("<script", "http://", "https://", "<link", "@import", "<img", "<iframe"):
        assert banned not in page, banned
    # The only url() values are the three embedded font files.
    urls = re.findall(r"url\(([^)]{0,30})", page)
    assert len(urls) == 3 and all(u.startswith("data:font/woff2;base64,") for u in urls)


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
    misses = (ROOT / "results" / "misses.md").read_text(encoding="utf-8")
    assert PAGE.read_text(encoding="utf-8") == scoreboard.build(results, misses)
    assert "Partial run" not in PAGE.read_text(encoding="utf-8")
    assert not re.search(r"<script|https?://", PAGE.read_text(encoding="utf-8"))


@pytest.mark.skipif(not RESULTS.exists(), reason="full evaluation has not been run yet")
def test_opening_sentence_and_miss_marks_come_from_the_results() -> None:
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    misses = (ROOT / "results" / "misses.md").read_text(encoding="utf-8")
    page = scoreboard.build(results, misses)
    leak = results["arms"]["rules+model"]["test_all"]["leak"]
    n = leak["messages_leaking_incl_partial"]
    assert f'<span class="bad">{n}</span> of 400 test messages' in page
    worst = sum(leak["by_type"][t]["messages_leaking_incl_partial"] for t in ("SSN", "CREDIT_CARD"))
    assert ("None was an SSN or a card number." in page) == (worst == 0)
    # One mark per miss listed in misses.md.
    assert page.count('class="unit ') == misses.count("- **test-")


README = ROOT / "README.md"


@pytest.mark.skipif(not RESULTS.exists(), reason="full evaluation has not been run yet")
def test_readme_tables_are_exactly_what_the_results_files_produce() -> None:
    """No number in the README's result sections is typed by hand."""
    text = README.read_text(encoding="utf-8")
    assert scoreboard.apply_blocks(text, scoreboard.load_blocks(ROOT)) == text


def test_readme_has_the_required_sections() -> None:
    text = README.read_text(encoding="utf-8")
    for heading in (
        "## How it works",
        "```mermaid",
        "## Run it in under five minutes",
        "## Results",
        "## What the small model missed",
        "## Limitations",
    ):
        assert heading in text, heading
    assert "Non-streaming only" in text
    assert "not a certified compliance product" in text
    assert "synthetic data" in text.lower()


def test_apply_blocks_needs_its_markers() -> None:
    assert scoreboard.apply_blocks("a <!-- BEGIN:x -->old<!-- END:x --> b", {"x": "new"}) == (
        "a <!-- BEGIN:x -->" + chr(10) + "new" + chr(10) + "<!-- END:x --> b"
    )
    with pytest.raises(ValueError):
        scoreboard.apply_blocks("no markers", {"x": "new"})


def test_percentages_round_half_up_without_float_error() -> None:
    assert scoreboard.pct(0.6375) == "63.8%"
    assert scoreboard.pct(0.0225) == "2.3%"
    assert scoreboard.pct(1.0) == "100.0%"


@pytest.mark.skipif(not RESULTS.exists(), reason="full evaluation has not been run yet")
def test_misses_file_agrees_with_the_results_file() -> None:
    """misses.md and results.json come from the same run: their leak counts must match."""
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    leak = results["arms"]["rules+model"]["test_all"]["leak"]
    whole = sum(v["values_leaked"] for v in leak["by_type"].values())
    part = sum(v["values_partly_leaked"] for v in leak["by_type"].values())
    text = (ROOT / "results" / "misses.md").read_text(encoding="utf-8")
    assert f"{whole} whole-value leaks, {part} partial leaks" in text
    assert scoreboard.MISSES_FILE_CAP == ev.MISSES_LIMIT
    if whole + part < ev.MISSES_LIMIT:
        assert text.count("(leak,") == whole and text.count("(partial leak,") == part


def test_the_opening_sentence_changes_with_the_numbers(small_results: dict) -> None:  # type: ignore[type-arg]
    """The headline is written from the data, so a worse result cannot keep a good headline."""
    worse = json.loads(json.dumps(small_results))
    worse["arms"]["rules+model"] = worse["arms"]["rules"]
    leak = worse["arms"]["rules+model"]["test_all"]["leak"]
    leak["by_type"].setdefault("SSN", {"messages_with_type": 1})[
        "messages_leaking_incl_partial"
    ] = 2
    leak["messages_leaking_incl_partial"] = max(leak["messages_leaking_incl_partial"], 2)
    page = scoreboard.build(worse)
    assert "None was an SSN or a card number." not in page
    assert "involved an SSN or a card number." in page
    clean = json.loads(json.dumps(worse))
    block = clean["arms"]["rules+model"]["test_all"]["leak"]
    block["messages_leaking_incl_partial"] = 0
    for row in block["by_type"].values():
        row["messages_leaking_incl_partial"] = 0
    assert "No sensitive value got out" in scoreboard.build(clean)


def test_percentages_from_counts_are_not_rounded_twice() -> None:
    assert scoreboard.pct_of(3, 17) == "17.6%"  # 0.1765 re-rounded would give 17.7%
    assert scoreboard.pct_of(9, 400) == "2.3%"
    assert scoreboard.pct_of(0, 0) == "n/a"


def test_fonts_are_embedded_with_their_licences() -> None:
    fonts = ROOT / "src" / "pii_airlock" / "assets" / "fonts"
    for _family, name, _weight in scoreboard.FONTS:
        assert (fonts / name).read_bytes()[:4] == b"wOF2"
    assert len(list(fonts.glob("OFL-*.txt"))) == 3
    assert scoreboard._font_faces().count("@font-face") == 3


def test_page_has_landmarks_and_text_alternatives(small_results: dict) -> None:  # type: ignore[type-arg]
    page = scoreboard.build(small_results)
    for needed in ('<main id="main">', '<nav class="toc" aria-label="Contents">', 'class="skip"'):
        assert needed in page
    assert page.count("<h1>") == 1
    # Every chart bar carries its numbers as text for screen readers.
    assert page.count('class="stack" role="img" aria-label="') == page.count('class="stack"')
