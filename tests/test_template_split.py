"""The template-level split: a third of the templates never appears in dev."""

from __future__ import annotations

import pytest

from pii_airlock import _vocab as V
from pii_airlock.dataset import (
    DEFAULT_SEED,
    draw_held_out,
    generate,
    make_pools,
    overlap_report,
    skeleton,
    unspell_digits,
)
from pii_airlock.types import EntityType, Route

DEV, TEST = generate(seed=DEFAULT_SEED)
SEEN_TEST = [m for m in TEST if not m.unseen_template]
UNSEEN_TEST = [m for m in TEST if m.unseen_template]
SEEN_POOL, UNSEEN_POOL = make_pools()


def test_there_are_at_least_45_pii_templates() -> None:
    assert len(V.PII_TEMPLATES) >= 45
    assert len(set(V.PII_TEMPLATES)) == len(V.PII_TEMPLATES)


def test_about_a_third_of_templates_is_held_out() -> None:
    for items, label in (
        (V.PII_TEMPLATES, "pii"),
        (V.SAFE_TEMPLATES, "safe"),
        (V.FILLER_SENTENCES, "filler"),
    ):
        held, _ = draw_held_out(items, DEFAULT_SEED, label)
        assert len(held) == round(len(items) / 3)


def test_pools_are_disjoint() -> None:
    assert not {i for i, _ in SEEN_POOL.pii} & {i for i, _ in UNSEEN_POOL.pii}
    assert not {i for i, _ in SEEN_POOL.safe} & {i for i, _ in UNSEEN_POOL.safe}
    assert not set(SEEN_POOL.filler) & set(UNSEEN_POOL.filler)


def test_dev_never_uses_a_held_out_template() -> None:
    held = {
        i for pool in (UNSEEN_POOL.pii, UNSEEN_POOL.safe, UNSEEN_POOL.recent_dob) for i, _ in pool
    }
    assert not any(m.unseen_template for m in DEV)
    assert not {t for m in DEV for t in m.template_ids} & held
    for m in DEV:
        assert not any(f in m.text for f in UNSEEN_POOL.filler)


def test_unseen_subset_uses_only_held_out_templates() -> None:
    held = {
        i for pool in (UNSEEN_POOL.pii, UNSEEN_POOL.safe, UNSEEN_POOL.recent_dob) for i, _ in pool
    }
    for m in UNSEEN_TEST:
        assert m.template_ids and set(m.template_ids) <= held
        assert not any(f in m.text for f in SEEN_POOL.filler)
    for m in SEEN_TEST:
        assert not set(m.template_ids) & held


def test_unseen_subset_shares_no_skeleton_or_template_with_dev() -> None:
    report = overlap_report(DEV, TEST)
    assert report["unseen_sharing_skeleton_with_dev"] == 0
    assert report["unseen_sharing_template_with_dev"] == 0
    dev_skeletons = {skeleton(m) for m in DEV}
    assert not any(skeleton(m) in dev_skeletons for m in UNSEEN_TEST)


def test_subset_sizes_and_no_pii_share() -> None:
    assert len(DEV) == 100
    assert len(TEST) == 400
    assert len(UNSEEN_TEST) == 200
    for group in (DEV, SEEN_TEST, UNSEEN_TEST):
        share = sum(1 for m in group if not m.spans) / len(group)
        assert share == pytest.approx(0.20, abs=0.001)


def test_every_entity_type_appears_in_each_group() -> None:
    for group in (DEV, SEEN_TEST, UNSEEN_TEST):
        assert {s.type for m in group for s in m.spans} == set(EntityType)


def test_route_mix_is_similar_across_groups() -> None:
    for group in (DEV, SEEN_TEST, UNSEEN_TEST):
        local_only = sum(1 for m in group if m.expected_route is Route.LOCAL_ONLY) / len(group)
        assert 0.10 <= local_only <= 0.30


def test_spelled_digits_cover_card_account_and_routing_numbers() -> None:
    spelled = {s.type for m in DEV + TEST for s in m.spans if unspell_digits(s.text) != s.text}
    assert {
        EntityType.SSN,
        EntityType.PHONE,
        EntityType.CREDIT_CARD,
        EntityType.ACCOUNT_NUMBER,
        EntityType.ROUTING_NUMBER,
    } <= spelled


def test_skeleton_masks_values_only() -> None:
    m = next(m for m in DEV if m.spans)
    sk = skeleton(m)
    assert all(s.text not in sk or s.text in "{}" for s in m.spans)
    assert "{" + m.spans[0].type.value + "}" in sk


def test_frozen_hold_out_lists_still_match_the_seeded_draw() -> None:
    """Fails if a template is added, removed or moved without re-freezing the hold-out."""
    assert draw_held_out(V.PII_TEMPLATES, DEFAULT_SEED, "pii")[0] == V.HELD_OUT_PII
    assert draw_held_out(V.SAFE_TEMPLATES, DEFAULT_SEED, "safe")[0] == V.HELD_OUT_SAFE
    assert draw_held_out(V.FILLER_SENTENCES, DEFAULT_SEED, "filler")[0] == V.HELD_OUT_FILLER


def test_hold_out_does_not_depend_on_the_data_seed() -> None:
    dev, test = generate(seed=99)
    held = (
        {f"pii-{i:02d}" for i in V.HELD_OUT_PII}
        | {f"safe-{i:02d}" for i in V.HELD_OUT_SAFE}
        | {f"recent-{i:02d}" for i in V.HELD_OUT_RECENT}
    )
    assert not {t for m in dev for t in m.template_ids} & held
    assert all(set(m.template_ids) <= held for m in test if m.unseen_template)


def test_near_duplicate_overlap_is_zero_for_the_unseen_subset() -> None:
    report = overlap_report(DEV, TEST)
    assert report["unseen_sharing_near_duplicate_skeleton_with_dev"] == 0
