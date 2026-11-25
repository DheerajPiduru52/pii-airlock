"""Hand-written cases for the rule detectors. None of these come from the dataset generator."""

from __future__ import annotations

from pathlib import Path

import pytest

from pii_airlock.dataset import load_jsonl
from pii_airlock.detectors import classify_digits, detect
from pii_airlock.types import EntityType as E

DEV_PATH = Path(__file__).resolve().parent.parent / "data" / "dev.jsonl"


def found(text: str) -> list[tuple[E, str]]:
    return [(s.type, s.text) for s in detect(text)]


@pytest.mark.parametrize(
    "text, value",
    [
        ("My SSN is 536-90-4399.", "536-90-4399"),
        ("ssn 536 90 4399 on file", "536 90 4399"),
        ("SSN: 536.90.4399", "536.90.4399"),
        ("social 536904399, thanks", "536904399"),
        ("Jane Roe, 536904399", "536904399"),  # no keyword: nine digits default to SSN
        ("(536-90-4399)", "536-90-4399"),
    ],
)
def test_ssn_shapes(text: str, value: str) -> None:
    assert (E.SSN, value) in found(text)


@pytest.mark.parametrize(
    "text, value",
    [
        ("card 4539 5787 6362 1486 please", "4539 5787 6362 1486"),
        ("card 4539-5787-6362-1486", "4539-5787-6362-1486"),
        ("pay with 4539578763621486.", "4539578763621486"),
        ("amex 3782 822463 10005", "3782 822463 10005"),
        ("amex 378282246310005", "378282246310005"),
        # Grouped like a card but failing the Luhn check: still treated as a card.
        ("card 4539 5787 6362 1487", "4539 5787 6362 1487"),
    ],
)
def test_credit_card_shapes(text: str, value: str) -> None:
    assert (E.CREDIT_CARD, value) in found(text)


def test_long_digit_run_failing_luhn_is_still_masked_as_an_account() -> None:
    assert found("ref 4539578763621487") == [(E.ACCOUNT_NUMBER, "4539578763621487")]


def test_routing_and_account_use_nearby_keywords() -> None:
    text = "Send it to routing 021000021, account 000123456789."
    assert found(text) == [
        (E.ROUTING_NUMBER, "021000021"),
        (E.ACCOUNT_NUMBER, "000123456789"),
    ]
    assert (E.ACCOUNT_NUMBER, "123456789") in found("my checking account is 123456789")
    assert (E.ROUTING_NUMBER, "021000021") in found("ABA 021000021")
    assert (E.ROUTING_NUMBER, "021000021") in found("021000021 is the routing number")


def test_nearest_keyword_wins() -> None:
    text = "ACH return on 55512345. Confirm the routing number 021000021 by phone at 4155550134."
    assert found(text) == [
        (E.ACCOUNT_NUMBER, "55512345"),
        (E.ROUTING_NUMBER, "021000021"),
        (E.PHONE, "4155550134"),
    ]


@pytest.mark.parametrize(
    "value",
    [
        "jane.doe@example.com",
        "j_doe+claims@mail.example.co.uk",
        "JANE99@EXAMPLE.ORG",
    ],
)
def test_email(value: str) -> None:
    assert found(f"Write to {value}.") == [(E.EMAIL, value)]


@pytest.mark.parametrize(
    "value",
    [
        "(415) 555-0134",
        "415-555-0134",
        "415.555.0134",
        "415 555 0134",
        "+1 415 555 0134",
        "1-415-555-0134",
        "4155550134",
    ],
)
def test_phone_shapes(value: str) -> None:
    assert found(f"Call me on {value} tomorrow") == [(E.PHONE, value)]


@pytest.mark.parametrize(
    "text, value",
    [
        ("DOB 03/14/1985", "03/14/1985"),
        ("born 1985-03-14 in Ohio", "1985-03-14"),
        ("born March 14, 1985", "March 14, 1985"),
        ("birthday: 14 March 1985", "14 March 1985"),
        ("Jane Roe, 3/4/62", "3/4/62"),  # old date, no keyword
        ("date of birth 2019-06-01", "2019-06-01"),  # recent date, birth keyword
        ("Her birthdate is Sept. 3rd, 2001.", "Sept. 3rd, 2001"),
    ],
)
def test_date_of_birth(text: str, value: str) -> None:
    assert (E.DOB, value) in found(text)


@pytest.mark.parametrize(
    "text",
    [
        "Loss occurred on 2024-03-14 at about 3 pm.",
        "The policy renews on 12/01/2025.",
        "A storm on 9/5/23 produced 30 new claims.",
        "Invoice dated June 2, 2025.",
    ],
)
def test_recent_dates_without_a_birth_word_are_not_dates_of_birth(text: str) -> None:
    assert found(text) == []


def test_claim_and_policy_ids() -> None:
    assert found("claim CLM-2024-123456 on policy POL-AB1234567") == [
        (E.CLAIM_ID, "CLM-2024-123456"),
        (E.POLICY_ID, "POL-AB1234567"),
    ]
    assert found("clm 2024 123456 / pol-ab1234567") == [
        (E.CLAIM_ID, "clm 2024 123456"),
        (E.POLICY_ID, "pol-ab1234567"),
    ]


def test_spelled_out_digits() -> None:
    ssn = "five three six nine zero four three nine nine"
    assert found(f"my social is {ssn}") == [(E.SSN, ssn)]
    phone = "four one five, five five five, oh one three four"
    assert found(f"call {phone}") == [(E.PHONE, phone)]
    card = "four five three nine five seven eight seven six three six two one four eight six"
    assert found(f"card number {card}.") == [(E.CREDIT_CARD, card)]
    routing = "zero two one zero zero zero zero two one"
    assert found(f"routing {routing}") == [(E.ROUTING_NUMBER, routing)]


def test_short_runs_of_number_words_are_left_alone() -> None:
    assert found("I have one two three four five six reasons and one car.") == []


@pytest.mark.parametrize(
    "text",
    [
        "Limits: $100,000 per person, $300,000 per accident, $50,000 property damage.",
        "Our team handled 1,240 claims last quarter and 18 percent involved hail.",
        "Internal ticket INC-204417: is theft covered under liability?",
        "The repair estimate came to $12,500 and the deductible is $850.",
        "Explain subrogation to a new adjuster in under 100 words.",
        "The grace period is 30 days. Mark the account as active once paid.",
    ],
)
def test_harmless_text_has_no_detections(text: str) -> None:
    assert found(text) == []


@pytest.mark.parametrize("etype", list(E))
def test_gateway_tokens_are_never_detected(etype: E) -> None:
    """The egress guard runs these rules on masked text, so tokens must not trip them."""
    for hex_id in ("7f3a9c", "123456", "000000", "abcdef"):
        assert found(f"Please review <{etype.value}_{hex_id}> today.") == []


def test_values_next_to_punctuation_and_each_other() -> None:
    text = "536-90-4399;4539 5787 6362 1486,jane@example.com(415) 555-0134"
    assert {t for t, _ in found(text)} == {E.SSN, E.CREDIT_CARD, E.EMAIL, E.PHONE}


def test_spans_are_exact_sorted_and_never_overlap() -> None:
    for message in load_jsonl(DEV_PATH):
        spans = detect(message.text)
        for s in spans:
            assert message.text[s.start : s.end] == s.text
        for a, b in zip(spans, spans[1:], strict=False):
            assert a.end <= b.start


def test_classify_digits_defaults() -> None:
    assert classify_digits("536904399", None) is E.SSN
    assert classify_digits("536904399", E.ROUTING_NUMBER) is E.ROUTING_NUMBER
    assert classify_digits("4155550134", None) is E.PHONE
    assert classify_digits("0155550134", None) is E.ACCOUNT_NUMBER
    assert classify_digits("4155550134", E.ACCOUNT_NUMBER) is E.ACCOUNT_NUMBER
    assert classify_digits("12345678", None) is E.ACCOUNT_NUMBER
    assert classify_digits("4539578763621486", None) is E.CREDIT_CARD


def test_token_digits_are_ignored_even_next_to_a_telling_word() -> None:
    """Regression: "SSN <SSN_123456>" once looked like a short account number after "SSN"."""
    for etype in E:
        for hex_id in ("123456", "a12345", "9876ab", "000000"):
            text = f"SSN account card routing <{etype.value}_{hex_id}> ok"
            assert found(text) == [], text
