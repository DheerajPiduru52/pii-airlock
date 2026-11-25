"""The format-holdout file is frozen. These tests check its integrity only.

They deliberately assert nothing about how well the rules do on it, and failure messages
carry case ids only, so the cases themselves are never shown while developing the rules.
"""

from __future__ import annotations

import json
from pathlib import Path

from pii_airlock.format_holdout import file_sha256, load_cases, score

ROOT = Path(__file__).resolve().parent.parent
HOLDOUT = ROOT / "data" / "format_holdout.jsonl"
MANIFEST = ROOT / "data" / "manifest.json"
RESULTS = ROOT / "results" / "format_holdout.json"


def test_file_is_well_formed() -> None:
    cases = load_cases(HOLDOUT)  # validates that every value matches its offsets
    assert len(cases) >= 120
    assert len({c.id for c in cases}) == len(cases)
    assert len({c.text for c in cases}) == len(cases)
    assert len({c.category for c in cases}) == 9


def test_manifest_records_the_frozen_hash() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert manifest["format_holdout"]["sha256"] == file_sha256(HOLDOUT)
    assert manifest["format_holdout"]["cases"] == len(load_cases(HOLDOUT))


def test_saved_results_were_produced_from_the_frozen_file_by_the_current_rules() -> None:
    saved = json.loads(RESULTS.read_text(encoding="utf-8"))
    assert saved["sha256"] == file_sha256(HOLDOUT)
    cases = load_cases(HOLDOUT)
    # The committed numbers must be what the current rules produce: no stale or edited results.
    assert saved["dates_dob_heuristic"] == score(cases)
    assert saved["dates_all"] == score(cases, all_dates=True)
