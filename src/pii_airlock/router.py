"""Decide where a request may go: SAFE, MASK or LOCAL_ONLY."""

from __future__ import annotations

from collections.abc import Iterable

from .policy import Policy
from .types import Route, Span


def decide_route(spans: Iterable[Span], policy: Policy) -> Route:
    """Route for a request, given everything detected in it.

    LOCAL_ONLY if any value is of a type the policy keeps on the machine, or if there are more
    distinct sensitive values than the policy allows in one request. MASK if anything else was
    detected. SAFE only when nothing was.
    """
    found = list(spans)
    if any(s.type in policy.local_only for s in found):
        return Route.LOCAL_ONLY
    if len({(s.type, s.text) for s in found}) > policy.max_entities_per_message:
        return Route.LOCAL_ONLY
    return Route.MASK if found else Route.SAFE
