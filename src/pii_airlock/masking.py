"""Swap sensitive values for tokens before a cloud call, and swap them back afterwards."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from .tokens import LOOSE_TOKEN_RE, TOKEN_RE, canonical_from_match
from .types import EntityType, Span
from .vault import Vault

# Sent to the cloud model with every masked request.
TOKEN_INSTRUCTION = (
    "Some values in this conversation have been replaced by placeholders such as "
    "<SSN_7f3a9c> or <PERSON_02be41>. Treat each placeholder as the value it stands for. "
    "When you refer to one, copy it exactly as written, including the angle brackets. "
    "Never change, translate, split, re-case or invent a placeholder."
)


@dataclass(frozen=True)
class MaskedText:
    text: str
    tokens: tuple[str, ...]  # distinct tokens used, in order of first appearance
    counts: dict[EntityType, int] = field(default_factory=dict)  # values masked per type


@dataclass(frozen=True)
class UnmaskedText:
    text: str
    restored: tuple[str, ...]  # tokens found exactly as written and restored
    repaired: tuple[str, ...]  # tokens the model mangled that could still be restored
    dropped: tuple[str, ...]  # expected tokens that do not appear in the reply at all
    unknown: tuple[str, ...]  # token-shaped strings with no entry in this conversation

    @property
    def clean(self) -> bool:
        """True if every expected token came back exactly as it was sent."""
        return not (self.repaired or self.dropped or self.unknown)


def merge_spans(spans: Iterable[Span], text: str) -> list[Span]:
    """Sort spans and fuse any that overlap into one span covering both.

    Detectors can disagree about where a value ends. Masking only one of two overlapping spans
    would leave part of the other in clear text, so the union is masked instead. The fused
    span takes the type of the longer original.
    """
    merged: list[Span] = []
    for span in sorted(spans, key=lambda s: (s.start, -(s.end - s.start))):
        if merged and span.start < merged[-1].end:
            last = merged[-1]
            if span.end <= last.end:
                continue
            longer = last if (last.end - last.start) >= (span.end - span.start) else span
            merged[-1] = Span(
                start=last.start, end=span.end, type=longer.type, text=text[last.start : span.end]
            )
        else:
            merged.append(span)
    return merged


def occurrences(text: str, value: str) -> list[tuple[int, int]]:
    """Every place `value` appears in `text` as a whole item, not inside a longer word."""
    if not value:
        return []
    pattern = rf"(?<![A-Za-z0-9]){re.escape(value)}(?![A-Za-z0-9])"
    return [(m.start(), m.end()) for m in re.finditer(pattern, text)]


def propagate(
    text: str, spans: Iterable[Span], values: Iterable[tuple[EntityType, str]]
) -> list[Span]:
    """Add a span for every other occurrence of an already detected value.

    A detector may flag a name once and miss its second mention, or flag it in one message of
    a conversation and not in another. Once a value is known to be sensitive, every copy of it
    is masked.
    """
    out = list(spans)
    for etype, value in sorted(set(values), key=lambda v: -len(v[1])):
        for start, end in occurrences(text, value):
            out.append(Span(start=start, end=end, type=etype, text=value))
    return merge_spans(out, text)


def mask(text: str, spans: Iterable[Span], conversation_id: str, vault: Vault) -> MaskedText:
    """Replace every span with its token. The same value always gets the same token within a
    conversation, so the cloud model can still tell that two mentions are the same thing."""
    merged = merge_spans(spans, text)
    for span in merged:
        if text[span.start : span.end] != span.text:
            raise ValueError("span does not match the text it claims to cover")

    pieces: list[str] = []
    tokens: list[str] = []
    counts: dict[EntityType, int] = {}
    cursor = 0
    for span in merged:
        token = vault.token_for(conversation_id, span.type, span.text)
        pieces.append(text[cursor : span.start])
        pieces.append(token)
        cursor = span.end
        counts[span.type] = counts.get(span.type, 0) + 1
        if token not in tokens:
            tokens.append(token)
    pieces.append(text[cursor:])
    return MaskedText(text="".join(pieces), tokens=tuple(tokens), counts=counts)


def unmask(
    text: str, conversation_id: str, vault: Vault, expected: Iterable[str] = ()
) -> UnmaskedText:
    """Put real values back into a cloud reply and report what the model did to the tokens."""
    restored: list[str] = []
    repaired: list[str] = []
    unknown: list[str] = []

    def note(bucket: list[str], token: str) -> None:
        if token not in bucket:
            bucket.append(token)

    def replace(match: re.Match[str]) -> str:
        written = match.group(0)
        token = canonical_from_match(match)
        value = vault.value_for(conversation_id, token)
        exact = TOKEN_RE.fullmatch(written) is not None
        if value is None:
            # Only an exact token shape is reported: ordinary words can loosely resemble one.
            if exact:
                note(unknown, token)
            return written
        note(restored if exact else repaired, token)
        return value

    out = LOOSE_TOKEN_RE.sub(replace, text)
    seen = set(restored) | set(repaired)
    dropped = tuple(t for t in dict.fromkeys(expected) if t not in seen)
    # A token restored exactly in one place and mangled in another counts as repaired.
    restored_only = tuple(t for t in restored if t not in repaired)
    return UnmaskedText(
        text=out,
        restored=restored_only,
        repaired=tuple(repaired),
        dropped=dropped,
        unknown=tuple(unknown),
    )
