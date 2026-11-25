from __future__ import annotations

from pathlib import Path

import pytest

from pii_airlock.detectors import detect
from pii_airlock.policy import Policy, load_policy
from pii_airlock.types import EntityType as E

ROOT = Path(__file__).resolve().parent.parent
CHILD = "Add dependent Emma Stone, 4/2/2019, to the policy."


def test_shipped_policy_loads_with_the_documented_defaults() -> None:
    policy = load_policy(ROOT / "policy.yaml")
    assert policy.dates == "dob_heuristic"
    assert policy.local_only == {E.MEDICAL_CONDITION}
    assert policy.local_only | policy.mask == set(E)
    assert policy.max_entities_per_message == 25


def test_dates_setting_controls_the_rule_detectors() -> None:
    heuristic = Policy(dates="dob_heuristic")
    everything = Policy(dates="all")
    assert detect(CHILD, all_dates=heuristic.mask_all_dates(local_model_available=True)) == []
    found = detect(CHILD, all_dates=everything.mask_all_dates(local_model_available=True))
    assert [(s.type, s.text) for s in found] == [(E.DOB, "4/2/2019")]


def test_fail_closed_every_date_is_masked_when_the_local_model_is_down() -> None:
    policy = Policy(dates="dob_heuristic")
    assert policy.mask_all_dates(local_model_available=True) is False
    assert policy.mask_all_dates(local_model_available=False) is True
    found = detect(CHILD, all_dates=policy.mask_all_dates(local_model_available=False))
    assert [s.type for s in found] == [E.DOB]


def test_policy_rejects_a_type_with_no_rule(tmp_path: Path) -> None:
    path = tmp_path / "policy.yaml"
    path.write_text("local_only: [MEDICAL_CONDITION]\nmask: [SSN]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no rule"):
        load_policy(path)


def test_policy_rejects_a_type_listed_twice() -> None:
    with pytest.raises(ValueError, match="both"):
        Policy(local_only={E.SSN}, mask=set(E))


def test_policy_rejects_unknown_settings() -> None:
    with pytest.raises(ValueError):
        Policy.model_validate({"dates": "sometimes"})
    with pytest.raises(ValueError):
        Policy.model_validate({"datez": "all"})
