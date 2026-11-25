"""Egress guard: the last check before anything leaves the machine.

It re-runs the deterministic detectors on the exact bytes about to be sent, and also checks
that no value masked earlier in this request is still present in clear text. If anything
matches, the call is blocked. This does not depend on the local model, the router or the
masker being right: it is the hard guarantee.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from .cloud import payload_strings
from .detectors import detect
from .masking import occurrences
from .types import EntityType


@dataclass(frozen=True)
class EgressVerdict:
    allowed: bool
    # What tripped the guard, by entity type. Counts only: never the values themselves.
    findings: dict[str, int] = field(default_factory=dict)
    known_values_found: int = 0


def check_egress(
    body: bytes, *, all_dates: bool, known_values: Iterable[str] = ()
) -> EgressVerdict:
    """Inspect an outgoing request body.

    `all_dates` must be the same date setting that was used to mask this request.
    `known_values` are the raw values this request replaced with tokens.
    """
    strings = payload_strings(body)
    findings: Counter[EntityType] = Counter()
    for text in strings:
        for span in detect(text, all_dates=all_dates):
            findings[span.type] += 1
    known = sum(1 for value in set(known_values) if any(occurrences(s, value) for s in strings))
    return EgressVerdict(
        allowed=not findings and not known,
        findings={t.value: n for t, n in sorted(findings.items())},
        known_values_found=known,
    )
