"""Variants a real person might type, collected by an adversarial review of the first rules.

`covered` means the whole value sits inside detected spans (so it would be masked), whatever
type the rules gave it. Cases the rules still miss are listed at the bottom as expected
failures, so the gaps stay visible instead of being forgotten.
"""

from __future__ import annotations

import time

import pytest

from pii_airlock.detectors import detect, normalize
from pii_airlock.metrics import is_covered
from pii_airlock.types import EntityType as E
from pii_airlock.types import Span


def covered(text: str, value: str) -> bool:
    start = text.index(value)
    gold = Span(start=start, end=start + len(value), type=E.SSN, text=value)
    return is_covered(gold, detect(text))


COVERED = [
    # SSN separators
    ("ssn 123/45/6789 ok", "123/45/6789"),
    ("ssn 123–45–6789 ok", "123–45–6789"),  # en dash
    ("ssn 123−45−6789 ok", "123−45−6789"),  # minus sign
    ("ssn 123 45 6789 ok", "123 45 6789"),  # non-breaking space
    ("ssn 123  45  6789 ok", "123  45  6789"),
    ("ssn 123 - 45 - 6789 ok", "123 - 45 - 6789"),
    ("ssn 123_45_6789 ok", "123_45_6789"),
    ("ssn 1 2 3 4 5 6 7 8 9 ok", "1 2 3 4 5 6 7 8 9"),
    ("ssn 1-2-3-4-5-6-7-8-9 ok", "1-2-3-4-5-6-7-8-9"),
    ("ssn 12​3456789 ok", "12​3456789"),  # zero-width space inside
    ("ssn １２３４５６７８９ ok", "１２３４５６７８９"),
    ("SSN# 123456789", "123456789"),
    ("last four of the SSN 6789 please", "6789"),
    # spelled or mixed digits
    ("social five 3 six 9 zero 4 three 9 nine", "five 3 six 9 zero 4 three 9 nine"),
    (
        "social five three six double nine zero four three nine",
        "five three six double nine zero four three nine",
    ),
    (
        "social five three six niner zero four three niner niner",
        "five three six niner zero four three niner niner",
    ),
    (
        "social one/two/three/four/five/six/seven/eight/nine",
        "one/two/three/four/five/six/seven/eight/nine",
    ),
    # cards
    ("card 4111  1111  1111  1111 ok", "4111  1111  1111  1111"),
    ("card 4111.1111.1111.1111 ok", "4111.1111.1111.1111"),
    ("card 4111 1111 1111 1111 ok", "4111 1111 1111 1111"),
    ("card 4111 1111-1111 1111 ok", "4111 1111-1111 1111"),
    ("card 4111/1111/1111/1111 ok", "4111/1111/1111/1111"),
    ("card 4111_1111_1111_1111 ok", "4111_1111_1111_1111"),
    ("card 41111 111111 11111 ok", "41111 111111 11111"),
    ("card 4111111111111111111 ok", "4111111111111111111"),
    ("card ending 1486", "1486"),
    ("card 4111 1111 1111 1111 123 ok", "4111 1111 1111 1111 123"),  # number then CVV
    ("see CLM-2024- 123456 ok", "CLM-2024- 123456"),
    ("dob May the 5th, 1985 ok", "May the 5th, 1985"),
    ("write john (at) example.com ok", "john (at) example.com"),
    # phones
    ("call 415-5550134 ok", "415-5550134"),
    ("call 415–555–0134 ok", "415–555–0134"),
    ("call 415 - 555 - 0134 ok", "415 - 555 - 0134"),
    ("call 415/555/0134 ok", "415/555/0134"),
    ("call (415)  555-0134 ok", "(415)  555-0134"),
    ("call +1(415)555-0134 ok", "+1(415)555-0134"),
    ("call 555-0134 ok", "555-0134"),
    ("call +44 20 7946 0958 ok", "+44 20 7946 0958"),
    ("call 415-555-0134 x123 ok", "415-555-0134 x123"),
    ("call 415-555-0134 ext. 22 ok", "415-555-0134 ext. 22"),
    # emails
    ("write josé@example.com ok", "josé@example.com"),
    ("write o'brien@example.com ok", "o'brien@example.com"),
    ("write first!last@example.com ok", "first!last@example.com"),
    ("write <jane@example.museum> ok", "jane@example.museum"),
    ("write jane.roe\uff20example.com ok", "jane.roe\uff20example.com"),  # full-width @
    ("write jane.doe at example dot com ok", "jane.doe at example dot com"),
    ("write jane(at)example(dot)org ok", "jane(at)example(dot)org"),
    # dates of birth
    ("born 14.03.1985 ok", "14.03.1985"),
    ("born 3.14.85 ok", "3.14.85"),
    ("born 1985/03/14 ok", "1985/03/14"),
    ("born 1985.03.14 ok", "1985.03.14"),
    ("born 3-14-85 ok", "3-14-85"),
    ("born 3 14 1985 ok", "3 14 1985"),
    ("born 14-Mar-1985 ok", "14-Mar-1985"),
    ("born 14 Mar 85 ok", "14 Mar 85"),
    ("born Mar 14 '85 ok", "Mar 14 '85"),
    ("born 5th of May 1985 ok", "5th of May 1985"),
    ("born 1985 March 14 ok", "1985 March 14"),
    ("born March 14th 1985 ok", "March 14th 1985"),
    ("born March 1985 ok", "March 1985"),
    ("she was born in 1985 ok", "1985"),
    # claim and policy IDs
    ("see clm_2024_123456 ok", "clm_2024_123456"),
    ("see CLM–2024–123456 ok", "CLM–2024–123456"),
    ("see CLM/2024/123456 ok", "CLM/2024/123456"),
    ("see CLM-24-123456 ok", "CLM-24-123456"),
    ("see POL1234567 ok", "POL1234567"),
    ("see POL_AB1234567 ok", "POL_AB1234567"),
    ("see POL-ABCD1234567 ok", "POL-ABCD1234567"),
    ("my policy AB1234567 lapsed", "AB1234567"),
    ("policy# AB-1234567 lapsed", "AB-1234567"),
    ("policy number 1234567 lapsed", "1234567"),
    ("claim no. 20241234 is open", "20241234"),
    # accounts and routing
    ("acct 1234-5678-9012 ok", "1234-5678-9012"),
    ("acct 123 456 789 012 ok", "123 456 789 012"),
    ("acct 4521 ok", "4521"),
    ("routing 021 000 021 ok", "021 000 021"),
    ("routing 0210-0002-1 ok", "0210-0002-1"),
    # glued to other characters
    ("id:x123456789y", "123456789"),
    ("ssn=536904399;", "536904399"),
    ("line one\n536904399\nline three", "536904399"),
]


@pytest.mark.parametrize("text, value", COVERED)
def test_realistic_variants_are_covered(text: str, value: str) -> None:
    assert covered(text, value), detect(text)


# Things the rules do NOT catch today. Each is a real gap, kept here on purpose.
KNOWN_GAPS = [
    ("ssn 123,45,6789 ok", "123,45,6789"),  # commas are left alone because of money
    ("one two three, then four five six seven eight nine", "four five six seven eight nine"),
    ("Emma, 4/2/2019", "4/2/2019"),  # recent date with no birth word
    ("acct 123 ok", "123"),  # three digits or fewer
    ("ssn 123\n45\n6789 ok", "123\n45\n6789"),  # groups split across lines
    ("social won too tree fower fife six seven ate nine", "won too tree fower fife"),
    ("claim CLM-2024-123 456 ok", "CLM-2024-123 456"),  # space inside the last group
    ('write "john doe"@example.com ok', '"john doe"@example.com'),
    ("write jane at example dot co dot uk ok", "jane at example dot co dot uk"),
]


@pytest.mark.parametrize("text, value", KNOWN_GAPS)
@pytest.mark.xfail(strict=True, reason="known gap in the rule detectors")
def test_known_gaps(text: str, value: str) -> None:
    assert covered(text, value)


def test_all_dates_option_catches_recent_dates_without_a_birth_word() -> None:
    assert [s.type for s in detect("Emma, 4/2/2019", all_dates=True)] == [E.DOB]
    assert detect("Emma, 4/2/2019") == []


@pytest.mark.parametrize(
    "text",
    [
        "poll 12345 respondents",
        "police 12345678 report",
        "<b>bold</b> and 3 > 2",
        "Version 2.4.1 of the form, page 12 of 30.",
        "It cost $1,240,000,000 in total.",
        "Rated 4.5 out of 5 by 1,200 users in 2024.",
    ],
)
def test_some_lookalikes_are_left_alone(text: str) -> None:
    kinds = {s.type for s in detect(text)}
    assert E.POLICY_ID not in kinds
    assert E.SSN not in kinds and E.CREDIT_CARD not in kinds and E.DOB not in kinds


def test_normalize_keeps_length_and_folds_lookalikes() -> None:
    raw = "123–45 6789 １​2"
    assert len(normalize(raw)) == len(raw)
    assert normalize(raw) == "123-45 6789 1 2"


@pytest.mark.parametrize(
    "blob",
    [
        "1" * 50_000,
        "a." * 25_000,
        "a" * 50_000,
        "one " * 12_500,
        "1 " * 25_000,
        "12-" * 16_000,
        "x@" * 25_000,
        "(" * 50_000,
        "born " * 10_000,
    ],
)
def test_long_hostile_input_is_fast(blob: str) -> None:
    """The guard runs on every payload, so the rules must not blow up on long input."""
    started = time.perf_counter()
    detect(blob)
    assert time.perf_counter() - started < 2.0
