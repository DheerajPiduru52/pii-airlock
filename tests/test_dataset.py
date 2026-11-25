from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from pii_airlock.checksums import aba_valid, luhn_valid
from pii_airlock.dataset import (
    N_DEV,
    N_MESSAGES,
    generate,
    load_jsonl,
    unspell_digits,
    write_jsonl,
)
from pii_airlock.types import EntityType, LabeledMessage, Route, Span, expected_route

DEV, TEST = generate(seed=7)
ALL = DEV + TEST


def test_sizes_and_split() -> None:
    assert len(ALL) == N_MESSAGES
    assert len(DEV) == N_DEV
    assert len(TEST) == N_MESSAGES - N_DEV
    assert {m.split for m in DEV} == {"dev"}
    assert {m.split for m in TEST} == {"test"}
    assert len({m.id for m in ALL}) == len(ALL)


def test_dev_and_test_do_not_share_messages() -> None:
    assert not {m.text for m in DEV} & {m.text for m in TEST}


def test_no_pii_share_is_about_twenty_percent_in_each_split() -> None:
    for split in (DEV, TEST):
        share = sum(1 for m in split if not m.spans) / len(split)
        assert share == pytest.approx(0.20, abs=0.01)


def test_every_span_is_an_exact_substring() -> None:
    for m in ALL:
        for s in m.spans:
            assert m.text[s.start : s.end] == s.text


def test_spans_do_not_overlap() -> None:
    for m in ALL:
        ordered = sorted(m.spans, key=lambda s: s.start)
        for a, b in zip(ordered, ordered[1:], strict=False):
            assert a.end <= b.start, m.id


def test_generation_is_deterministic() -> None:
    again_dev, again_test = generate(seed=7)
    assert [m.model_dump() for m in again_dev] == [m.model_dump() for m in DEV]
    assert [m.model_dump() for m in again_test] == [m.model_dump() for m in TEST]


def test_different_seed_changes_output() -> None:
    other_dev, _ = generate(seed=8)
    assert [m.text for m in other_dev] != [m.text for m in DEV]


def test_generated_cards_and_routing_numbers_have_valid_checksums() -> None:
    cards = [s for m in ALL for s in m.spans if s.type is EntityType.CREDIT_CARD]
    routing = [s for m in ALL for s in m.spans if s.type is EntityType.ROUTING_NUMBER]
    assert cards and routing
    # Spelled-out values ("four one two ...") are converted back to digits before checking.
    assert all(luhn_valid(unspell_digits(s.text)) for s in cards)
    assert all(aba_valid(unspell_digits(s.text)) for s in routing)


def test_test_split_covers_every_entity_type() -> None:
    seen = {s.type for m in TEST for s in m.spans}
    assert seen == set(EntityType)


def test_hard_cases_are_present_in_test_split() -> None:
    tags = Counter(t for m in TEST for t in m.tags)
    for needed in (
        "ssn_no_separators",
        "ssn_spaced",
        "card_spaced",
        "word_name",
        "spelled_digits",
        "long_paragraph",
        "multi_entity",
        "no_pii",
    ):
        assert tags[needed] > 0, needed


def test_expected_route_follows_default_policy() -> None:
    for m in ALL:
        types = {s.type for s in m.spans}
        if EntityType.MEDICAL_CONDITION in types:
            assert m.expected_route is Route.LOCAL_ONLY
        elif types:
            assert m.expected_route is Route.MASK
        else:
            assert m.expected_route is Route.SAFE


def test_expected_route_helper() -> None:
    ssn = Span(start=0, end=3, type=EntityType.SSN, text="123")
    med = Span(start=0, end=3, type=EntityType.MEDICAL_CONDITION, text="flu")
    assert expected_route([]) is Route.SAFE
    assert expected_route([ssn]) is Route.MASK
    assert expected_route([ssn, med]) is Route.LOCAL_ONLY


def test_span_and_message_validation_reject_bad_offsets() -> None:
    with pytest.raises(ValueError):
        Span(start=5, end=5, type=EntityType.SSN, text="")
    bad = Span(start=0, end=3, type=EntityType.SSN, text="abc")
    with pytest.raises(ValueError):
        LabeledMessage(id="x", split="dev", text="xyz", spans=[bad], expected_route=Route.MASK)


def test_jsonl_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "dev.jsonl"
    write_jsonl(path, DEV)
    assert load_jsonl(path) == DEV


def test_seed_csv_values_are_used(tmp_path: Path) -> None:
    csv_path = tmp_path / "claims_seed.csv"
    csv_path.write_text("name,ssn\nZed Testperson,111-22-3333\n", encoding="utf-8")
    dev, test = generate(seed=7, seed_csv=csv_path)
    texts = " ".join(m.text for m in dev + test)
    assert "Zed Testperson" in texts
    assert "111-22-3333" in texts
