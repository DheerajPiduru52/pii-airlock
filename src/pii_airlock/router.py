"""Decide where a request may go: SAFE, MASK or LOCAL_ONLY."""

from __future__ import annotations

from collections.abc import Sequence

from .policy import Policy
from .types import Route, Span


def decide_route(
    spans_per_message: Sequence[Sequence[Span]],
    policy: Policy,
    *,
    model_ok: bool = True,
    unlocated_values: int = 0,
) -> Route:
    """Route for a request, given everything detected in each of its messages.

    LOCAL_ONLY if:
      - the local model was needed and did not give a usable answer (fail closed: without it
        nobody has looked for names, addresses, employers or medical conditions, so the
        request must not leave the machine, masked or not); or
      - the model named values that could not be found in the text, and the policy says such
        a request stays local (a value that cannot be located cannot be masked); or
      - any value is of a type the policy keeps on the machine; or
      - any single message holds more distinct sensitive values than the policy allows.
    MASK if anything else was detected. SAFE only when nothing was.
    """
    if not model_ok:
        return Route.LOCAL_ONLY
    if unlocated_values and policy.unlocated_values == "local_only":
        return Route.LOCAL_ONLY
    found = [s for spans in spans_per_message for s in spans]
    if any(s.type in policy.local_only for s in found):
        return Route.LOCAL_ONLY
    for spans in spans_per_message:
        if len({(s.type, s.text) for s in spans}) > policy.max_entities_per_message:
            return Route.LOCAL_ONLY
    return Route.MASK if found else Route.SAFE
