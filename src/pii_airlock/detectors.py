"""Deterministic (rule-based) detectors.

These match on shape and lean toward over-matching: a false positive costs a little utility,
a miss is a leak. They are also what the egress guard runs on every outgoing payload, so they
are the hard guarantee that does not depend on any model.

What they cover: SSN, credit card, bank routing number, bank account number, email, US phone,
date of birth, and this project's claim and policy IDs, including digits spelled out as words.
What they cannot cover: names, addresses, employers, medical conditions (see the local model).

How it works, in order. Each rule can only claim text no earlier rule has claimed:
  1. emails, claim IDs, policy IDs
  2. numbers in a recognisable shape: cards, phones, SSNs (any common separator)
  3. dates (reported as a date of birth, or reserved and left alone)
  4. digits spelled out as words
  5. every remaining run of seven or more digits, typed by length, grouping and nearby words
  6. short numbers (4-6 digits) that directly follow a word such as "account" or "SSN"

Known gaps are listed in the README ("Limitations") and exercised in tests/test_detectors.py.
"""

from __future__ import annotations

import re
import unicodedata

from .checksums import luhn_valid
from .tokens import TOKEN_RE
from .types import EntityType, Span

# A date with no birth-related word nearby counts as a date of birth only if its year is
# before this. Recent dates (loss dates, renewal dates) are then left alone. Pass
# `all_dates=True` to `detect` to treat every date as sensitive instead.
RECENT_YEAR = 2010
_CONTEXT_BEFORE = 48  # characters searched before a number for a keyword such as "routing"
_CONTEXT_AFTER = 24
_SHORT_CONTEXT = 24  # a short number must sit this close after its keyword

_DASHES = "‐‑‒–—―−﹘﹣－"
_ZERO_WIDTH = "​‌‍⁠﻿"


def normalize(text: str) -> str:
    """Same-length copy with look-alike characters folded to plain ASCII.

    Every dash becomes "-", every space-like or zero-width character becomes " ", and digits
    from other scripts (for example full-width digits) become 0-9. Offsets are unchanged, so
    a match on the normalized text maps straight back onto the original.
    """
    out: list[str] = []
    for ch in text:
        if ch in _DASHES:
            out.append("-")
        elif ch in _ZERO_WIDTH or (ch not in "\n\r\t" and unicodedata.category(ch) == "Zs"):
            out.append(" ")
        elif ch in "\uff20\ufe6b":  # full-width and small "at" signs
            out.append("@")
        elif not ch.isascii() and ch.isdigit():
            digit = unicodedata.digit(ch, None)
            out.append(str(digit) if digit is not None else ch)
        else:
            out.append(ch)
    return "".join(out)


_SEP = r"[ \-./_]{1,3}"  # what people put between groups of digits
_SEP0 = r"[ \-./_]{0,3}"
_ID_SEP = r"[-_/ ]"

_EMAIL = re.compile(
    r"(?<![\w.%+'!-])[\w.%+'!-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63}){1,8}", re.UNICODE
)
_EMAIL_WORDS = re.compile(
    r"\b[\w.]{1,64}\s*(?:\(at\)|\[at\]|\sat\s)\s*[\w-]{1,63}\s*(?:\(dot\)|\[dot\]|\sdot\s)\s*"
    r"(?:com|org|net|edu|gov|io|co|us)\b"
    # "john (at) example.com": a bracketed "at" with an ordinary dotted domain.
    r"|\b[\w.]{1,64}\s?(?:\(at\)|\[at\])\s?[\w-]{1,63}(?:\.[\w-]{1,63}){1,8}",
    re.IGNORECASE,
)
_CLAIM = re.compile(
    rf"\bCLM{_ID_SEP}{{0,2}}(?:\d{{4}}|\d{{2}}){_ID_SEP}{{0,2}}\d{{4,8}}\b", re.IGNORECASE
)
_POLICY = re.compile(rf"\bPOL{_ID_SEP}?[A-Z]{{0,4}}[-_/]?\d{{5,10}}\b", re.IGNORECASE)
# "policy AB1234567", "policy # AB-1234567", "claim no. 20241234": the ID is group 1.
_ID_AFTER_WORD = re.compile(
    r"\b(policy|claim)\b(?:\s*(?:number|num|no\.?|id|#))?[\s:#]{0,3}"
    r"((?=[A-Z0-9-]*\d{4})[A-Z]{0,4}[-_]?\d[\d-]{3,15}\d)\b",
    re.IGNORECASE,
)

# Numbers in a recognisable shape. Cards are matched on shape alone: a mistyped card is
# still a card.
_CARD = re.compile(
    rf"(?<!\d)(?:\d{{4}}{_SEP}\d{{4}}{_SEP}\d{{4}}{_SEP}\d{{1,7}}|\d{{4}}{_SEP}\d{{6}}{_SEP}\d{{5}})"
    # A short group typed straight after the number (a CVV) is masked with it.
    rf"(?:{_SEP}\d{{1,4}})?(?!\d)"
)
_PHONE = re.compile(
    rf"(?<![\d+])(?:\+?1{_SEP0})?(?:\(\d{{3}}\)\s{{0,2}}|\d{{3}}{_SEP})\d{{3}}{_SEP}\d{{4}}(?!\d)"
    r"(?:\s{0,2}(?:x|ext\.?|extension)\s{0,2}\d{1,6})?",
    re.IGNORECASE,
)
_SSN = re.compile(rf"(?<!\d)\d{{3}}{_SEP}\d{{2}}{_SEP}\d{{4}}(?!\d)")

# Any run of digit groups joined by separators or brackets.
_NUMBER_RUN = re.compile(r"(?<![\d$€£])\+?\(?\d+(?:[ \-./_()]{1,3}\d+)*")
_SHORT_NUMBER = re.compile(r"(?<![\d$€£.,])\d{4,6}(?![\d.,]\d)(?!\d)")

_MONTHS = (
    "jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
    "sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)
_ORD = r"(?:st|nd|rd|th)?"
_YEAR = r"'?(\d{4}|\d{2})"
_DSEP = r"[./-]"
# Each pattern captures exactly one group: the year.
_DATE_PATTERNS = (
    re.compile(rf"(?<![\d/-])(?<!\d\.)(\d{{4}}){_DSEP}\d{{1,2}}{_DSEP}\d{{1,2}}(?![\d/-]|\.\d)"),
    re.compile(
        rf"(?<![\d/-])(?<!\d\.)\d{{1,2}}{_DSEP}\d{{1,2}}{_DSEP}(\d{{4}}|\d{{2}})(?![\d/-]|\.\d)"
    ),
    re.compile(rf"\b(?:{_MONTHS})\.?[ -](?:the )?\d{{1,2}}{_ORD},?[ -]{_YEAR}\b", re.IGNORECASE),
    re.compile(rf"\b\d{{1,2}}{_ORD}[ -](?:of )?(?:{_MONTHS})\.?,?[ -]{_YEAR}\b", re.IGNORECASE),
    re.compile(rf"\b(\d{{4}})[ -](?:{_MONTHS})\.?[ -]\d{{1,2}}{_ORD}\b", re.IGNORECASE),
)
# Looser shapes that only count when a birth word comes just before them.
_MONTH_YEAR = re.compile(rf"\b(?:{_MONTHS})\.?,?\s+(\d{{4}})\b", re.IGNORECASE)
_BARE_YEAR = re.compile(r"\b((?:19|20)\d{2})\b")
_BIRTH_WORDS = re.compile(r"\b(?:dob|d\.o\.b\.?|born|birth|birthday|birthdate)\b", re.IGNORECASE)

_DIGIT_WORDS = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "niner": "9",
}  # fmt: skip
_WORD = "|".join(sorted(_DIGIT_WORDS, key=len, reverse=True))
_ELEMENT = rf"(?:(?:double|triple)\s+)?(?:{_WORD}|\d)"
# Seven or more digits where at least some are words: "four one five five ...", "five 3 six".
_SPELLED_RUN = re.compile(
    rf"(?<![\w])(?:{_ELEMENT})(?:[\s,/-]{{1,3}}(?:{_ELEMENT})){{3,}}(?![\w])", re.IGNORECASE
)
_SPELLED_PART = re.compile(rf"(double|triple)?\s*({_WORD}|\d)", re.IGNORECASE)

_KEYWORDS: tuple[tuple[EntityType, re.Pattern[str]], ...] = (
    (EntityType.SSN, re.compile(r"\bssn\b|\bsocial\b|\btax\s?id\b|\btin\b|ss#", re.IGNORECASE)),
    (EntityType.ROUTING_NUMBER, re.compile(r"\brouting\b|\baba\b|\brtn\b", re.IGNORECASE)),
    (
        EntityType.ACCOUNT_NUMBER,
        re.compile(r"\baccount\b|\bacct\b|\bchecking\b|\bsavings\b|\bach\b|\biban\b", re.I),
    ),
    (
        EntityType.PHONE,
        re.compile(r"\bphone\b|\bcall\w*|\bcell\b|\bmobile\b|\btel\b|\bfax\b|\bnumber is\b", re.I),
    ),
    (EntityType.CREDIT_CARD, re.compile(r"\bcard\b|\bvisa\b|\bamex\b|\bmastercard\b", re.I)),
)
_SHORT_NUMBER_TYPES = frozenset(
    {
        EntityType.SSN,
        EntityType.ROUTING_NUMBER,
        EntityType.ACCOUNT_NUMBER,
        EntityType.CREDIT_CARD,
    }
)


def _keyword_before(text: str, start: int, window: int) -> EntityType | None:
    before = text[max(0, start - window) : start]
    best: tuple[int, EntityType] | None = None
    for etype, pattern in _KEYWORDS:
        for m in pattern.finditer(before):
            if best is None or m.end() > best[0]:
                best = (m.end(), etype)
    return best[1] if best else None


def _nearest_keyword(text: str, start: int, end: int) -> EntityType | None:
    """Type suggested by the closest keyword before the number, else just after it."""
    found = _keyword_before(text, start, _CONTEXT_BEFORE)
    if found:
        return found
    after = text[end : end + _CONTEXT_AFTER]
    first: tuple[int, EntityType] | None = None
    for etype, pattern in _KEYWORDS:
        m = pattern.search(after)
        if m and (first is None or m.start() < first[0]):
            first = (m.start(), etype)
    return first[1] if first else None


def classify_digits(
    digits: str, hint: EntityType | None, groups: tuple[int, ...] = ()
) -> EntityType:
    """Decide what a run of digits is, from its length, grouping, checksum and nearby keyword.

    `groups` holds the size of each digit group as written, e.g. (3, 2, 4) for 123-45-6789.
    When nothing disambiguates, the more sensitive reading wins: nine digits are an SSN.
    """
    n = len(digits)
    if 13 <= n <= 19:
        card_shape = groups in ((4, 4, 4, 4), (4, 6, 5))
        if luhn_valid(digits) or card_shape or hint is EntityType.CREDIT_CARD:
            return EntityType.CREDIT_CARD
        return EntityType.ACCOUNT_NUMBER
    if groups == (3, 2, 4):
        return EntityType.SSN
    if (
        groups in ((3, 3, 4), (1, 3, 3, 4), (3, 7), (3, 4))
        and hint is not EntityType.ACCOUNT_NUMBER
    ):
        return EntityType.PHONE
    if n == 9:
        if hint in (EntityType.SSN, EntityType.ROUTING_NUMBER, EntityType.ACCOUNT_NUMBER):
            return hint
        return EntityType.SSN
    if n == 10:
        if hint in (EntityType.ACCOUNT_NUMBER, EntityType.PHONE):
            return hint
        looks_like_phone = digits[0] in "23456789" and digits[3] in "23456789"
        return EntityType.PHONE if looks_like_phone else EntityType.ACCOUNT_NUMBER
    if n == 11 and digits[0] == "1" and hint is not EntityType.ACCOUNT_NUMBER:
        return EntityType.PHONE
    if hint is EntityType.PHONE:
        return EntityType.PHONE
    return EntityType.ACCOUNT_NUMBER


def _year_of(raw: str) -> int:
    year = int(raw)
    if len(raw) == 2:
        return 2000 + year if year <= 30 else 1900 + year
    return year


def _looks_like_a_date(m: re.Match[str]) -> bool:
    """Reject shapes whose numbers cannot be a day, a month and a year."""
    year = _year_of(m.group(1))
    if not 1900 <= year <= 2099:
        return False
    numbers = [int(x) for x in re.findall(r"\d+", m.group(0))]
    numbers.remove(int(m.group(1)))
    if not all(1 <= x <= 31 for x in numbers):
        return False
    # With a month name there is one number (the day); otherwise one of the two is a month.
    return len(numbers) < 2 or any(x <= 12 for x in numbers)


class _Collector:
    """Collects spans, refusing any that overlap text already claimed by an earlier rule."""

    def __init__(self, text: str, normalized: str) -> None:
        self.text = text
        self.spans: list[Span] = []
        self._free = list(normalized)  # claimed characters are blanked out

    def claim(self, start: int, end: int, etype: EntityType | None) -> bool:
        """Reserve text[start:end]. With `etype` None the text is reserved but not reported."""
        if end <= start or "\x00" in self._free[start:end]:
            return False
        self._free[start:end] = "\x00" * (end - start)
        if etype is not None:
            self.spans.append(Span(start=start, end=end, type=etype, text=self.text[start:end]))
        return True

    @property
    def unclaimed(self) -> str:
        """The normalized text with everything already claimed blanked out."""
        return "".join(self._free)


def _spelled_digits(run: str) -> str:
    digits: list[str] = []
    for repeat, element in _SPELLED_PART.findall(run):
        digit = _DIGIT_WORDS.get(element.lower(), element)
        digits.append(digit * {"": 1, "double": 2, "triple": 3}[repeat.lower()])
    return "".join(digits)


def detect(text: str, *, all_dates: bool = False) -> list[Span]:
    """All rule-based detections in `text`, sorted by position and never overlapping.

    With `all_dates=True` every date is reported as a date of birth, not only dates that have
    a birth word nearby or a year before RECENT_YEAR.
    """
    norm = normalize(text)
    c = _Collector(text, norm)

    # 0. The gateway's own tokens are never data. Reserving them first means the egress guard
    #    can run these rules on masked text without tripping over a token's hex digits.
    for m in TOKEN_RE.finditer(text):
        c.claim(m.start(), m.end(), None)

    # 1. Emails and IDs.
    for pattern, etype in (
        (_EMAIL, EntityType.EMAIL),
        (_EMAIL_WORDS, EntityType.EMAIL),
        (_CLAIM, EntityType.CLAIM_ID),
        (_POLICY, EntityType.POLICY_ID),
    ):
        for m in pattern.finditer(norm):
            c.claim(m.start(), m.end(), etype)
    for m in _ID_AFTER_WORD.finditer(norm):
        etype = EntityType.POLICY_ID if m.group(1).lower() == "policy" else EntityType.CLAIM_ID
        c.claim(m.start(2), m.end(2), etype)

    # 2. Numbers in a recognisable shape.
    for pattern, etype in (
        (_CARD, EntityType.CREDIT_CARD),
        (_PHONE, EntityType.PHONE),
        (_SSN, EntityType.SSN),
    ):
        for m in pattern.finditer(norm):
            c.claim(m.start(), m.end(), etype)

    # 3. Dates.
    for pattern in _DATE_PATTERNS:
        for m in pattern.finditer(norm):
            if not _looks_like_a_date(m):
                continue
            birth_word = _BIRTH_WORDS.search(norm[max(0, m.start() - _CONTEXT_BEFORE) : m.start()])
            is_dob = all_dates or bool(birth_word) or _year_of(m.group(1)) < RECENT_YEAR
            # A date that is not a date of birth is reserved, so no later rule grabs its digits.
            c.claim(m.start(), m.end(), EntityType.DOB if is_dob else None)
    # 4. Digits spelled out as words (possibly mixed with numerals).
    for m in _SPELLED_RUN.finditer(c.unclaimed):
        if not re.search(_WORD, m.group(0), re.IGNORECASE):
            continue  # numerals only: left to the next rule
        digits = _spelled_digits(m.group(0))
        if len(digits) >= 7:
            hint = _nearest_keyword(norm, m.start(), m.end())
            c.claim(m.start(), m.end(), classify_digits(digits, hint))

    # 5. Every remaining run of seven or more digits.
    for m in _NUMBER_RUN.finditer(c.unclaimed):
        run = m.group(0)
        start = m.start() + (1 if run.startswith("(") and ")" not in run else 0)
        run = norm[start : m.end()]
        groups = tuple(len(g) for g in re.findall(r"\d+", run))
        digits = "".join(re.findall(r"\d", run))
        if len(digits) < 7:
            continue
        hint = _nearest_keyword(norm, start, m.end())
        etype = EntityType.PHONE if run.startswith("+") else classify_digits(digits, hint, groups)
        c.claim(start, m.end(), etype)

    # A birth word followed by a loose date: "born March 1985", "born in 1985".
    for m in _BIRTH_WORDS.finditer(norm):
        window = norm[m.end() : m.end() + 24]
        loose = _MONTH_YEAR.search(window) or _BARE_YEAR.search(window)
        if loose:
            c.claim(m.end() + loose.start(), m.end() + loose.end(), EntityType.DOB)

    # 6. Short numbers right after a telling word: "account 4521", "last four of SSN 6789".
    for m in _SHORT_NUMBER.finditer(c.unclaimed):
        hint = _keyword_before(norm, m.start(), _SHORT_CONTEXT)
        if hint in _SHORT_NUMBER_TYPES:
            c.claim(m.start(), m.end(), hint)

    return sorted(c.spans, key=lambda s: s.start)
