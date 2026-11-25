"""Placeholder tokens that stand in for sensitive values, e.g. `<SSN_7f3a9c>`."""

from __future__ import annotations

import re
import secrets

from .types import EntityType

_TYPE_NAMES = "|".join(sorted((t.value for t in EntityType), key=len, reverse=True))

# Exact form produced by the gateway.
TOKEN_RE = re.compile(rf"<({_TYPE_NAMES})_([0-9a-f]{{6}})>")

# Forgiving form, for tokens a cloud model has mangled: case changes, stray spaces, a space or
# dash in place of the underscore, or missing angle brackets.
_LOOSE_BODY = rf"(?:{_TYPE_NAMES.replace('_', '[_ -]')})[_ -][0-9a-fA-F]{{6}}"
# Either still inside its angle brackets, or bare with nothing word-like touching it. Stray
# brackets and surrounding spaces are never consumed, so ordinary text and markup survive.
LOOSE_TOKEN_RE = re.compile(
    rf"<\s{{0,2}}(?P<bracketed>{_LOOSE_BODY})\s{{0,2}}>|(?<![\w<])(?P<bare>{_LOOSE_BODY})(?![\w>])",
    re.IGNORECASE,
)
_LOOSE_PARTS = re.compile(r"^(.*)[_ -]([0-9a-fA-F]{6})$", re.DOTALL)


def canonical_from_match(match: re.Match[str]) -> str:
    """The exact token a loose match refers to."""
    body = match.group("bracketed") or match.group("bare")
    parts = _LOOSE_PARTS.match(body)
    assert parts is not None  # guaranteed by LOOSE_TOKEN_RE
    return canonical(parts.group(1), parts.group(2))


def new_token(entity_type: EntityType) -> str:
    """A fresh random token for a value of this type."""
    return f"<{entity_type.value}_{secrets.token_hex(3)}>"


def canonical(type_text: str, hex_text: str) -> str:
    """Rebuild the exact token from the loosely matched pieces."""
    return f"<{re.sub(r'[ -]', '_', type_text).upper()}_{hex_text.lower()}>"


def token_type(token: str) -> EntityType | None:
    m = TOKEN_RE.fullmatch(token)
    return EntityType(m.group(1)) if m else None
