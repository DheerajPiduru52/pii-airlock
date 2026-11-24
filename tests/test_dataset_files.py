"""The committed data files must be exactly what the generator produces today."""

from __future__ import annotations

import json
from pathlib import Path

from pii_airlock.dataset import DEFAULT_SEED, generate, load_jsonl, write_jsonl

DATA = Path(__file__).resolve().parent.parent / "data"


def test_committed_files_match_the_generator(tmp_path: Path) -> None:
    dev, test = generate(seed=DEFAULT_SEED)
    assert load_jsonl(DATA / "dev.jsonl") == dev
    assert load_jsonl(DATA / "test.jsonl") == test


def test_manifest_hashes_match_the_files(tmp_path: Path) -> None:
    import hashlib

    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    for split in ("dev", "test"):
        digest = hashlib.sha256((DATA / f"{split}.jsonl").read_bytes()).hexdigest()
        assert manifest[split]["sha256"] == digest


def test_date_lookalike_in_no_pii_message_is_tagged() -> None:
    _, test = generate(seed=DEFAULT_SEED)
    lookalikes = [m for m in test if "2024-03-14" in m.text]
    assert all("hard_negative_date" in m.tags and not m.spans for m in lookalikes)


def test_seed_csv_value_is_not_reused_for_a_second_person(tmp_path: Path) -> None:
    csv_path = tmp_path / "claims_seed.csv"
    csv_path.write_text("name\nZed Testperson\n", encoding="utf-8")
    dev, test = generate(seed=3, seed_csv=csv_path)
    for m in dev + test:
        names = [s.text for s in m.spans if s.type.value == "PERSON"]
        # keyed repeats ({PERSON#a} twice) are fine; two different keyed people must differ
        if m.text.startswith("Fraud flag") and "long_paragraph" not in m.tags:
            assert len(set(names)) == 2


def test_write_then_load_is_stable(tmp_path: Path) -> None:
    dev, _ = generate(seed=DEFAULT_SEED)
    path = tmp_path / "x.jsonl"
    write_jsonl(path, dev)
    assert load_jsonl(path) == dev
