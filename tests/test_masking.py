from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from pii_airlock.dataset import load_jsonl
from pii_airlock.detectors import detect
from pii_airlock.masking import TOKEN_INSTRUCTION, mask, merge_spans, unmask
from pii_airlock.tokens import TOKEN_RE
from pii_airlock.types import EntityType as E
from pii_airlock.types import Span
from pii_airlock.vault import Vault

DEV_PATH = Path(__file__).resolve().parent.parent / "data" / "dev.jsonl"

TEXT = "SSN 536-90-4399, card 4539 5787 6362 1486, email jane@example.com. Again: 536-90-4399."


@pytest.fixture
def vault() -> Iterator[Vault]:
    with Vault(":memory:") as v:
        yield v


def test_mask_removes_every_value_and_unmask_restores_exactly(vault: Vault) -> None:
    masked = mask(TEXT, detect(TEXT), "c1", vault)
    for value in ("536-90-4399", "4539 5787 6362 1486", "jane@example.com"):
        assert value not in masked.text
    result = unmask(masked.text, "c1", vault, expected=masked.tokens)
    assert result.text == TEXT
    assert result.clean
    assert set(result.restored) == set(masked.tokens)


def test_tokens_have_the_documented_shape(vault: Vault) -> None:
    masked = mask(TEXT, detect(TEXT), "c1", vault)
    assert len(masked.tokens) == 3
    assert all(TOKEN_RE.fullmatch(t) for t in masked.tokens)
    assert masked.tokens[0].startswith("<SSN_")
    assert masked.tokens[1].startswith("<CREDIT_CARD_")
    assert masked.counts == {E.SSN: 2, E.CREDIT_CARD: 1, E.EMAIL: 1}


def test_same_value_gets_the_same_token_within_a_conversation(vault: Vault) -> None:
    masked = mask(TEXT, detect(TEXT), "c1", vault)
    ssn_token = masked.tokens[0]
    assert masked.text.count(ssn_token) == 2
    later = mask("Is 536-90-4399 verified?", detect("Is 536-90-4399 verified?"), "c1", vault)
    assert later.tokens == (ssn_token,)


def test_other_conversations_get_other_tokens_and_cannot_unmask(vault: Vault) -> None:
    first = mask(TEXT, detect(TEXT), "c1", vault)
    second = mask(TEXT, detect(TEXT), "c2", vault)
    assert not set(first.tokens) & set(second.tokens)
    stolen = unmask(first.text, "c2", vault)
    assert "536-90-4399" not in stolen.text
    assert set(stolen.unknown) == set(first.tokens)


def test_dropped_tokens_are_reported(vault: Vault) -> None:
    masked = mask(TEXT, detect(TEXT), "c1", vault)
    reply = f"The SSN is {masked.tokens[0]}."
    result = unmask(reply, "c1", vault, expected=masked.tokens)
    assert result.text == "The SSN is 536-90-4399."
    assert set(result.dropped) == set(masked.tokens[1:])
    assert not result.clean


@pytest.mark.parametrize(
    "mangle",
    [
        lambda t: t.lower(),
        lambda t: t.replace("<", "< ").replace(">", " >"),
        lambda t: t.strip("<>"),
        lambda t: t.replace("_", " "),
        lambda t: t.replace("_", "-"),
        lambda t: t.replace("CREDIT_CARD", "Credit_Card"),
    ],
)
def test_mangled_tokens_are_repaired_and_reported(vault: Vault, mangle) -> None:  # type: ignore[no-untyped-def]
    masked = mask(TEXT, detect(TEXT), "c1", vault)
    card = masked.tokens[1]
    result = unmask(f"Charge {mangle(card)} now.", "c1", vault, expected=[card])
    assert result.text == "Charge 4539 5787 6362 1486 now."
    assert result.repaired == (card,)
    assert not result.dropped
    assert not result.clean


def test_altered_token_id_is_reported_as_unknown_and_dropped(vault: Vault) -> None:
    masked = mask(TEXT, detect(TEXT), "c1", vault)
    ssn = masked.tokens[0]
    flipped = ssn[:-2] + ("0" if ssn[-2] != "0" else "1") + ">"
    result = unmask(f"SSN {flipped}", "c1", vault, expected=[ssn])
    assert result.text == f"SSN {flipped}"
    assert result.unknown == (flipped,)
    assert result.dropped == (ssn,)


def test_ordinary_words_that_resemble_tokens_are_ignored(vault: Vault) -> None:
    text = "That person decade ago left; phone 123456 is the extension. Email facade now."
    result = unmask(text, "c1", vault)
    assert result.text == text
    assert result.clean


def test_overlapping_spans_are_fused_so_nothing_is_left_in_clear(vault: Vault) -> None:
    text = "Lives at 12 Oak St, Dayton, OH 45402 today"
    spans = [
        Span(start=9, end=18, type=E.ADDRESS, text="12 Oak St"),
        Span(start=12, end=36, type=E.ADDRESS, text="Oak St, Dayton, OH 45402"),
        Span(start=20, end=26, type=E.PERSON, text="Dayton"),
    ]
    merged = merge_spans(spans, text)
    assert [(s.start, s.end, s.type) for s in merged] == [(9, 36, E.ADDRESS)]
    masked = mask(text, spans, "c1", vault)
    assert masked.text.startswith("Lives at <ADDRESS_") and masked.text.endswith("> today")
    assert unmask(masked.text, "c1", vault).text == text


def test_mask_rejects_a_span_that_does_not_match_the_text(vault: Vault) -> None:
    with pytest.raises(ValueError):
        mask("hello world", [Span(start=0, end=5, type=E.PERSON, text="howdy")], "c1", vault)


def test_text_without_spans_is_unchanged(vault: Vault) -> None:
    masked = mask("What is subrogation?", [], "c1", vault)
    assert masked.text == "What is subrogation?"
    assert masked.tokens == ()


def test_instruction_mentions_the_token_shape() -> None:
    assert TOKEN_RE.search(TOKEN_INSTRUCTION)


def test_round_trip_on_every_dev_message_with_true_spans(vault: Vault) -> None:
    for m in load_jsonl(DEV_PATH):
        masked = mask(m.text, m.spans, m.id, vault)
        for s in m.spans:
            assert s.text not in masked.text
        result = unmask(masked.text, m.id, vault, expected=masked.tokens)
        assert result.text == m.text
        assert result.clean
