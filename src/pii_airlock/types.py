"""Core types shared by the detectors, router, evaluation and dataset generator."""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class EntityType(StrEnum):
    """Kinds of sensitive values the gateway knows about."""

    # Found by deterministic rules.
    SSN = "SSN"
    CREDIT_CARD = "CREDIT_CARD"
    ROUTING_NUMBER = "ROUTING_NUMBER"
    ACCOUNT_NUMBER = "ACCOUNT_NUMBER"
    EMAIL = "EMAIL"
    PHONE = "PHONE"
    DOB = "DOB"
    CLAIM_ID = "CLAIM_ID"
    POLICY_ID = "POLICY_ID"
    # Found by the local model (rules cannot reliably do these).
    PERSON = "PERSON"
    ADDRESS = "ADDRESS"
    MEDICAL_CONDITION = "MEDICAL_CONDITION"
    EMPLOYER = "EMPLOYER"


RULE_TYPES: frozenset[EntityType] = frozenset(
    {
        EntityType.SSN,
        EntityType.CREDIT_CARD,
        EntityType.ROUTING_NUMBER,
        EntityType.ACCOUNT_NUMBER,
        EntityType.EMAIL,
        EntityType.PHONE,
        EntityType.DOB,
        EntityType.CLAIM_ID,
        EntityType.POLICY_ID,
    }
)
CONTEXTUAL_TYPES: frozenset[EntityType] = frozenset(EntityType) - RULE_TYPES


class Route(StrEnum):
    SAFE = "SAFE"
    MASK = "MASK"
    LOCAL_ONLY = "LOCAL_ONLY"


class Span(BaseModel):
    """A sensitive value located in a text. `text` is always `source[start:end]`."""

    model_config = ConfigDict(frozen=True)

    start: int
    end: int
    type: EntityType
    text: str

    @model_validator(mode="after")
    def _check_bounds(self) -> Span:
        if self.start < 0 or self.end <= self.start:
            raise ValueError(f"invalid span bounds: {self.start}..{self.end}")
        if len(self.text) != self.end - self.start:
            raise ValueError("span text length does not match its bounds")
        return self


class LabeledMessage(BaseModel):
    """One synthetic chat message with ground truth, used for tuning and evaluation."""

    id: str
    split: Literal["dev", "test", "pending"]
    text: str
    spans: list[Span]
    expected_route: Route
    tags: list[str] = Field(default_factory=list)
    # Which templates built this message, and whether they are held out from dev entirely.
    # Every metric is reported twice: on all test messages and on the unseen-template subset.
    template_ids: list[str] = Field(default_factory=list)
    unseen_template: bool = False

    @model_validator(mode="after")
    def _check_spans(self) -> LabeledMessage:
        previous_end = 0
        for s in sorted(self.spans, key=lambda x: x.start):
            if self.text[s.start : s.end] != s.text:
                raise ValueError(f"{self.id}: span {s.type} does not match the text")
            if s.start < previous_end:
                raise ValueError(f"{self.id}: overlapping spans")
            previous_end = s.end
        return self


# Default policy used to label ground truth. The live policy is a YAML file (phase 4).
DEFAULT_LOCAL_ONLY_TYPES: frozenset[EntityType] = frozenset({EntityType.MEDICAL_CONDITION})


def expected_route(
    spans: Iterable[Span],
    local_only: frozenset[EntityType] = DEFAULT_LOCAL_ONLY_TYPES,
) -> Route:
    """Route a message should take given its true spans."""
    types = {s.type for s in spans}
    if types & local_only:
        return Route.LOCAL_ONLY
    return Route.MASK if types else Route.SAFE
