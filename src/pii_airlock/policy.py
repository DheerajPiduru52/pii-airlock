"""Routing policy, loaded from a YAML file (policy.yaml by default)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .types import EntityType

DEFAULT_POLICY_PATH = Path("policy.yaml")


class Policy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    dates: Literal["dob_heuristic", "all"] = "dob_heuristic"
    local_only: frozenset[EntityType] = frozenset({EntityType.MEDICAL_CONDITION})
    mask: frozenset[EntityType] = frozenset(EntityType) - {EntityType.MEDICAL_CONDITION}
    max_entities_per_message: int = Field(default=25, ge=1)
    # What to do when the local model names a value that cannot be found in the message
    # (it altered or invented it). Such a value cannot be masked.
    unlocated_values: Literal["local_only", "drop"] = "local_only"

    @model_validator(mode="after")
    def _every_type_has_exactly_one_rule(self) -> Policy:
        both = self.local_only & self.mask
        if both:
            raise ValueError(f"types listed as both local_only and mask: {sorted(both)}")
        missing = frozenset(EntityType) - self.local_only - self.mask
        if missing:
            # A type with no rule would be forwarded in clear text, so it is a config error.
            raise ValueError(f"types with no rule: {sorted(missing)}")
        return self

    def mask_all_dates(self, local_model_available: bool) -> bool:
        """Whether the rule detectors should treat every date as sensitive right now.

        Fail closed: under `dob_heuristic` the local model is what catches the dates the
        heuristic leaves alone, so when it is unavailable every date is masked.
        """
        return self.dates == "all" or not local_model_available


def load_policy(path: Path = DEFAULT_POLICY_PATH) -> Policy:
    with path.open(encoding="utf-8") as fh:
        return Policy.model_validate(yaml.safe_load(fh) or {})
