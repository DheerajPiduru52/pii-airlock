"""The evaluation harness, exercised with the rules arm and scripted detectors (no GPU)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from pii_airlock import evaluate as ev
from pii_airlock.contextual import ContextualDetector
from pii_airlock.dataset import load_jsonl
from pii_airlock.policy import Policy
from pii_airlock.types import EntityType as E
from pii_airlock.types import LabeledMessage, Route, Span, expected_route
from tests.test_contextual import ScriptedLocal

ROOT = Path(__file__).resolve().parent.parent
DEV = load_jsonl(ROOT / "data" / "dev.jsonl")


def message(
    mid: str, text: str, spans: list[tuple[E, str]], unseen: bool = False
) -> LabeledMessage:
    found = [
        Span(start=text.index(v), end=text.index(v) + len(v), type=t, text=v) for t, v in spans
    ]
    return LabeledMessage(
        id=mid, split="test", text=text, spans=found, expected_route=expected_route(found),
        unseen_template=unseen,
    )  # fmt: skip


MESSAGES = [
    message("t-0", "Explain subrogation in plain language.", []),
    message(
        "t-1",
        "SSN 536-90-4399 for Grace Young.",
        [(E.SSN, "536-90-4399"), (E.PERSON, "Grace Young")],
    ),
    message(
        "t-2",
        "Grace Young has asthma.",
        [(E.PERSON, "Grace Young"), (E.MEDICAL_CONDITION, "asthma")],
        True,
    ),
    message(
        "t-3", "Card 4539 5787 6362 1486 please.", [(E.CREDIT_CARD, "4539 5787 6362 1486")], True
    ),
]


def rules_arm() -> ev.Arm:
    return ev.Arm("rules", None, True, {"detectors": "rules"})


def model_arm(answer: dict[str, Any], use_rules: bool) -> ev.Arm:
    detector = ContextualDetector(ScriptedLocal(answer), examples="turns")
    return ev.Arm("rules+model" if use_rules else "model", detector, use_rules, {})


def run(
    arm: ev.Arm, tmp_path: Path, messages: list[LabeledMessage] = MESSAGES
) -> list[ev.MessageOutcome]:
    return asyncio.run(ev.run_arm(arm, messages, Policy(), tmp_path, arm.name))


def test_rules_arm_masks_numbers_and_leaks_names(tmp_path: Path) -> None:
    out = {o.id: o for o in run(rules_arm(), tmp_path)}
    assert out["t-0"].route is Route.SAFE and not out["t-0"].leaked
    # The SSN is masked; the name, invisible to rules, reaches the mock cloud.
    assert [s.type for s in out["t-1"].leaked] == [E.PERSON]
    assert out["t-1"].route is Route.MASK
    assert out["t-1"].restored_exactly is True
    # Rules cannot see the medical condition, so the request is not kept local.
    assert out["t-2"].route is Route.SAFE and out["t-2"].expected_route is Route.LOCAL_ONLY
    assert {s.type for s in out["t-2"].leaked} == {E.PERSON, E.MEDICAL_CONDITION}
    assert not out["t-3"].leaked


def test_summary_numbers_are_exactly_what_happened(tmp_path: Path) -> None:
    s = ev.summarize(run(rules_arm(), tmp_path))
    assert s["messages"] == 4
    assert s["leak"]["messages_leaking"] == 2
    assert s["leak"]["leak_rate"] == 0.5
    assert s["leak"]["leak_rate_among_messages_with_pii"] == pytest.approx(0.6667, abs=1e-4)
    ssn = s["leak"]["by_type"]["SSN"]
    assert (ssn["messages_with_type"], ssn["messages_leaking"], ssn["leak_rate"]) == (1, 0, 0.0)
    assert (ssn["values"], ssn["values_leaked"], ssn["values_partly_leaked"]) == (1, 0, 0)
    assert s["leak"]["by_type"]["PERSON"]["leak_rate"] == 1.0
    assert s["leak"]["by_type"]["CREDIT_CARD"]["leak_rate"] == 0.0
    assert s["route"]["correct"] == 3 and s["route"]["accuracy"] == 0.75
    assert s["route"]["expected_to_actual"] == {
        "LOCAL_ONLY->SAFE": 1,
        "MASK->MASK": 2,
        "SAFE->SAFE": 1,
    }
    assert s["round_trip"] == {"masked_replies": 2, "restored_exactly": 2, "fidelity": 1.0}
    by_type = s["spans"]["by_type"]
    assert (by_type["SSN"]["tp"], by_type["SSN"]["fn"]) == (1, 0)
    assert (by_type["PERSON"]["tp"], by_type["PERSON"]["fn"]) == (0, 2)
    assert s["spans"]["micro"]["recall"] == pytest.approx(2 / 5)
    assert s["spans"]["micro"]["coverage"] == pytest.approx(2 / 5)
    assert s["route"]["share"]["NONE"] == 0.0
    assert s["leak_cross_check_text_search_values"] == 3  # the same three values, by text
    assert s["local_stage_latency_ms"]["n"] == 4


def test_rules_plus_model_keeps_medical_local_and_leaks_nothing(tmp_path: Path) -> None:
    answer = {
        "entities": [
            {"type": "PERSON", "text": "Grace Young"},
            {"type": "MEDICAL_CONDITION", "text": "asthma"},
        ]
    }
    outcomes = run(model_arm(answer, use_rules=True), tmp_path)
    s = ev.summarize(outcomes)
    assert s["leak"]["messages_leaking"] == 0
    # The scripted model names "asthma" for every message, which is not in most of them, so
    # those requests fail closed to LOCAL_ONLY. Only the message that has it is "correct".
    assert {o.id: o.route for o in outcomes}["t-2"] is Route.LOCAL_ONLY
    assert s["route"]["share"]["LOCAL_ONLY"] == 1.0


def test_guard_off_run_shows_what_the_detectors_alone_let_through(tmp_path: Path) -> None:
    """A model-only arm that reports nothing: the guard blocks the number-shaped values, and
    the guard-off run shows they would otherwise have gone out."""
    outcomes = {o.id: o for o in run(model_arm({"entities": []}, use_rules=False), tmp_path)}
    card = outcomes["t-3"]
    assert card.status == "egress_blocked" and not card.leaked
    assert [s.type for s in card.leaked_without_guard] == [E.CREDIT_CARD]
    s = ev.summarize(list(outcomes.values()))
    assert s["egress_blocked"] == 2
    assert s["leak_without_egress_guard"]["by_type"]["CREDIT_CARD"]["leak_rate"] == 1.0
    assert s["leak"]["by_type"]["CREDIT_CARD"]["leak_rate"] == 0.0


def test_subset_summary_only_counts_the_subset(tmp_path: Path) -> None:
    outcomes = run(rules_arm(), tmp_path)
    unseen = ev.summarize([o for o in outcomes if o.unseen])
    assert unseen["messages"] == 2
    assert unseen["leak"]["messages_leaking"] == 1


def test_gate_fails_only_when_an_ssn_or_card_leaks() -> None:
    def results(ssn: int, card: int, person: int) -> dict[str, Any]:
        def row(n: int) -> dict[str, int]:
            return {"messages_leaking_incl_partial": n, "messages_with_type": 60}

        by_type = {"SSN": row(ssn), "CREDIT_CARD": row(card), "PERSON": row(person)}
        return {"arms": {"rules": {"test_all": {"leak": {"by_type": by_type}}}}}

    assert ev.gate(results(0, 0, 50)) == 0
    assert ev.gate(results(1, 0, 0)) == 1
    assert ev.gate(results(0, 2, 0)) == 1


def test_misses_file_lists_leaks_first_and_never_more_than_asked(
    tmp_path: Path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(ev, "MISSES_PATH", tmp_path / "misses.md")
    outcomes = run(rules_arm(), tmp_path)
    n = ev.write_misses(outcomes, MESSAGES, "rules", limit=2)
    text = (tmp_path / "misses.md").read_text(encoding="utf-8")
    assert n == 2
    assert "MEDICAL_CONDITION `asthma` reached the cloud" in text  # most sensitive leak first
    assert text.count("- **t-") == 2
    assert "tuning on" in text and "# The 2 worst misses" in text


def test_holdout_scores_are_aggregate_only() -> None:
    scores = asyncio.run(ev.holdout_scores(rules_arm(), Policy()))
    assert set(scores) == {"cases", "missed", "miss_rate", "by_category"}
    assert scores["cases"] == 153
    assert all(set(v) == {"cases", "missed", "miss_rate"} for v in scores["by_category"].values())


def test_dev_split_runs_end_to_end_with_the_rules_arm(tmp_path: Path) -> None:
    s = ev.summarize(run(rules_arm(), tmp_path, DEV[:25]))
    assert s["messages"] == 25
    assert s["leak"]["by_type"].get("SSN", {"messages_leaking": 0})["messages_leaking"] == 0
    assert s["round_trip"]["fidelity"] == 1.0


# -- the committed results ----------------------------------------------------------------

RESULTS = ROOT / "results" / "results.json"


@pytest.mark.skipif(not RESULTS.exists(), reason="full evaluation has not been run yet")
def test_committed_results_match_the_current_code_and_data() -> None:
    """Fails if the code, the policy or the data changed after results.json was produced."""
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    assert results["source_sha256"] == ev.source_sha256()
    assert results["dataset"]["test_sha256"] == manifest["test"]["sha256"]
    assert results["dataset"]["format_holdout_sha256"] == manifest["format_holdout"]["sha256"]
    assert results["seed"] == manifest["seed"]
    assert results["partial_run"] is False
    assert results["dataset"]["test_messages"] == 400
    assert results["dataset"]["test_unseen_template_messages"] == 200
    for arm in results["arms"].values():
        assert arm["test_all"]["messages"] == 400
        assert arm["test_unseen_templates"]["messages"] == 200


@pytest.mark.skipif(not RESULTS.exists(), reason="full evaluation has not been run yet")
def test_committed_rules_arm_numbers_can_be_reproduced_without_a_gpu(tmp_path: Path) -> None:
    """The rules arm is deterministic, so its committed numbers are re-derived here."""
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    test = load_jsonl(ROOT / "data" / "test.jsonl")
    fresh = ev.summarize(run(rules_arm(), tmp_path, test))
    saved = results["arms"]["rules"]["test_all"]
    for key in ("leak", "leak_without_egress_guard", "spans", "route", "round_trip"):
        assert fresh[key] == saved[key], key


def test_a_half_masked_value_is_a_partial_leak_not_a_clean_pass(tmp_path: Path) -> None:
    """The model reports only the first name. The surname goes out: that must not count as
    'no leak'."""
    text = "Please call Jonathan Smithers about the claim."
    msg = message("t-9", text, [(E.PERSON, "Jonathan Smithers")])
    arm = model_arm({"entities": [{"type": "PERSON", "text": "Jonathan"}]}, use_rules=True)
    (o,) = run(arm, tmp_path, [msg])
    assert o.leaked == [] and [s.text for s in o.partly_leaked] == ["Jonathan Smithers"]
    s = ev.summarize([o])
    assert s["leak"]["leak_rate"] == 0.0
    assert s["leak"]["leak_rate_incl_partial"] == 1.0
    assert s["leak"]["by_type"]["PERSON"]["values_partly_leaked"] == 1
    assert s["spans"]["by_type"]["PERSON"]["coverage"] == 0.0


def test_exposure_counts_only_letters_and_digits_and_uses_positions() -> None:
    text = "Annual review for Ann Lee, 12 Oak St."
    ann = Span(start=18, end=21, type=E.PERSON, text="Ann")
    address = Span(start=27, end=36, type=E.ADDRESS, text="12 Oak St")
    assert ev.exposure(text, ann, [(18, 21)]) == "none"  # masked, though "Annual" is in clear
    assert ev.exposure(text, ann, []) == "whole"
    assert ev.exposure(text, address, [(27, 29), (30, 33)]) == "part"
    assert ev.exposure(text, address, [(27, 29), (30, 33), (34, 36)]) == "none"  # only spaces left


def test_span_scoring_includes_repeat_mentions_like_the_gateway(tmp_path: Path) -> None:
    text = "Grace Young called. Tell Grace Young we called back."
    spans = [
        Span(start=0, end=11, type=E.PERSON, text="Grace Young"),
        Span(start=25, end=36, type=E.PERSON, text="Grace Young"),
    ]
    msg = LabeledMessage(id="t-8", split="test", text=text, spans=spans, expected_route=Route.MASK)
    arm = model_arm({"entities": [{"type": "PERSON", "text": "Grace Young"}]}, use_rules=True)
    (o,) = run(arm, tmp_path, [msg])
    assert len(o.predicted) == 2 and not o.leaked and not o.partly_leaked


def test_gate_ignores_baseline_arms_and_fails_on_missing_types() -> None:
    def arm(ssn: int | None) -> dict[str, Any]:
        by_type = {"CREDIT_CARD": {"messages_leaking_incl_partial": 0, "messages_with_type": 5}}
        if ssn is not None:
            by_type["SSN"] = {"messages_leaking_incl_partial": ssn, "messages_with_type": 5}
        return {"test_all": {"leak": {"by_type": by_type}}}

    assert ev.gate({"arms": {"rules": arm(0), "presidio": arm(9)}}) == 0
    assert ev.gate({"arms": {"rules+model": arm(1)}}) == 1
    assert ev.gate({"arms": {"rules": arm(None)}}) == 1


def test_a_limited_run_never_overwrites_the_real_results(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import argparse

    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(ev, "PARTIAL_PATH", tmp_path / "partial.json")
    args = argparse.Namespace(
        arms="rules", out=ev.RESULTS_PATH.as_posix(), limit=3, gate=False, misses_arm="rules+model"
    )
    before = RESULTS.read_bytes() if RESULTS.exists() else None
    assert asyncio.run(ev.main_async(args)) == 0
    assert (RESULTS.read_bytes() if RESULTS.exists() else None) == before
    partial = json.loads((tmp_path / "partial.json").read_text(encoding="utf-8"))
    assert partial["partial_run"] is True and partial["dataset"]["test_messages"] == 3
