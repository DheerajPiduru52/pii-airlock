"""Dates of birth in 2010 or later with no birth word: the case the date heuristic skips."""

from __future__ import annotations

import re

from pii_airlock import _vocab as V
from pii_airlock.dataset import DEFAULT_SEED, draw_held_out, generate
from pii_airlock.detectors import RECENT_YEAR, detect
from pii_airlock.metrics import is_covered
from pii_airlock.types import EntityType as E

TAG = "dob_recent_no_birth_word"
DEV, TEST = generate(seed=DEFAULT_SEED)
BIRTH_WORD = re.compile(r"\b(dob|d\.o\.b|born|birth|birthday|birthdate)\b", re.IGNORECASE)


def tagged(messages):  # type: ignore[no-untyped-def]
    return [m for m in messages if TAG in m.tags]


def test_there_are_enough_recent_dob_messages_in_each_split() -> None:
    assert len(tagged(DEV)) >= 15
    assert len(tagged(TEST)) >= 40
    assert len([m for m in tagged(TEST) if m.unseen_template]) >= 15


def test_split_sizes_and_no_pii_share_are_unchanged() -> None:
    assert (len(DEV), len(TEST)) == (100, 400)
    assert sum(1 for m in DEV if not m.spans) == 20
    assert sum(1 for m in TEST if not m.spans) == 80


def test_recent_dob_templates_contain_no_birth_word() -> None:
    # Placeholders such as {DOB} are removed first: only the surrounding words matter.
    assert not any(BIRTH_WORD.search(re.sub(r"{[^}]*}", "", t)) for t in V.RECENT_DOB_TEMPLATES)
    for m in tagged(DEV) + tagged(TEST):
        assert not BIRTH_WORD.search(m.text), m.id


def test_recent_dobs_have_a_recent_year_and_are_labelled() -> None:
    for m in tagged(DEV) + tagged(TEST):
        dobs = [s for s in m.spans if s.type is E.DOB]
        assert dobs, m.id
        for s in dobs:
            year = int(re.findall(r"\d+", s.text)[-1] if not s.text[:4].isdigit() else s.text[:4])
            year = year + 2000 if year < 100 else year
            assert year >= RECENT_YEAR, m.id


def test_frozen_recent_hold_out_matches_the_seeded_draw() -> None:
    drawn, _ = draw_held_out(V.RECENT_DOB_TEMPLATES, DEFAULT_SEED, "recent", balanced=False)
    assert drawn == V.HELD_OUT_RECENT
    held = {f"recent-{i:02d}" for i in V.HELD_OUT_RECENT}
    assert not {t for m in DEV for t in m.template_ids} & held


def test_rules_leave_these_alone_by_default_and_catch_them_with_all_dates() -> None:
    """Dev split only. This is the design, not a tuning target: the heuristic skips these,
    the local model is responsible for them, and dates=all (the fail-closed mode) catches them."""
    dobs = [(m, s) for m in tagged(DEV) for s in m.spans if s.type is E.DOB]
    default_hits = sum(1 for m, s in dobs if is_covered(s, detect(m.text)))
    strict_hits = sum(1 for m, s in dobs if is_covered(s, detect(m.text, all_dates=True)))
    assert default_hits == 0
    assert strict_hits == len(dobs)
