"""Seeded generator for synthetic insurance-claims messages with ground-truth spans.

Everything is invented. If `data/claims_seed.csv` exists, its columns are used in place of
Faker values (see `SEED_COLUMNS`); otherwise every value is generated.

Split design: a seeded third of the templates (PII, no-PII and filler sentences) is held out
and never used for dev. Half of the test split is built only from those held-out templates
(`unseen_template=True`); the other half uses the templates dev also sees. Every metric is
reported on all test messages and again on the unseen-template subset.

Usage:
    uv run airlock-data                 # write data/dev.jsonl, data/test.jsonl, data/manifest.json
    uv run airlock-data --show 5        # also print five sample messages with their spans
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from faker import Faker

from . import _vocab as V
from .checksums import aba_check_digit, luhn_check_digit
from .types import EntityType, LabeledMessage, Span, expected_route

DEFAULT_SEED = 20260101
N_MESSAGES = 500
N_DEV = 100
NO_PII_RATE = 0.20
LONG_PARAGRAPH_RATE = 0.12
HOLD_OUT_FRACTION = 1 / 3  # share of templates reserved for the test split only
UNSEEN_TEST_SHARE = 0.5  # share of test messages built only from held-out templates
SPELLED_RATE = 0.08  # share of card, account and routing numbers written as digit words
# Share of each group built from RECENT_DOB_TEMPLATES (a date of birth in 2010 or later with
# no birth word): 16 of 100 dev messages, 22 of each 200-message half of test.
RECENT_DOB_SHARE_DEV = 0.16
RECENT_DOB_SHARE_TEST = 0.11

_DATE_SHAPE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b")
_PLACEHOLDER = re.compile(r"\{([A-Z_]+)(?:#(\w+))?\}|\[([a-z_]+)\]")
_DIGIT_WORDS = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
]  # fmt: skip

# Column names (lowercase) accepted in data/claims_seed.csv for each entity type.
SEED_COLUMNS: dict[EntityType, tuple[str, ...]] = {
    EntityType.PERSON: ("name", "person", "full_name", "claimant"),
    EntityType.SSN: ("ssn",),
    EntityType.EMAIL: ("email",),
    EntityType.PHONE: ("phone",),
    EntityType.ADDRESS: ("address",),
    EntityType.DOB: ("dob", "date_of_birth"),
    EntityType.CLAIM_ID: ("claim_id", "claim_number"),
    EntityType.POLICY_ID: ("policy_id", "policy_number"),
    EntityType.EMPLOYER: ("employer",),
    EntityType.MEDICAL_CONDITION: ("condition", "medical_condition", "diagnosis"),
    EntityType.CREDIT_CARD: ("credit_card", "card"),
    EntityType.ROUTING_NUMBER: ("routing_number", "routing"),
    EntityType.ACCOUNT_NUMBER: ("account_number", "account"),
}


def _spell(digits: str) -> str:
    return " ".join(_DIGIT_WORDS[int(c)] for c in digits if c.isdigit())


def unspell_digits(text: str) -> str:
    """Turn 'four one two' back into '412'. Text that is not digit words is returned as is."""
    words = text.split()
    if words and all(w in _DIGIT_WORDS for w in words):
        return "".join(str(_DIGIT_WORDS.index(w)) for w in words)
    return text


def _types_in(template: str) -> set[str]:
    return {m.group(1) for m in _PLACEHOLDER.finditer(template) if m.group(1)}


def _is_balanced(items: list[str], held: frozenset[int]) -> bool:
    """True if every entity type has 25-45% of its templates held out (and at least two)."""
    for etype in EntityType:
        using = [i for i, t in enumerate(items) if etype.value in _types_in(t)]
        if not using:
            continue
        n_held = sum(1 for i in using if i in held)
        if n_held < 2 or not 0.25 <= n_held / len(using) <= 0.45:
            return False
    return True


def draw_held_out(
    items: list[str], seed: int, label: str, balanced: bool = True
) -> tuple[frozenset[int], int]:
    """Draw the templates to reserve for test only. Returns (indices, attempts rejected).

    A seeded random third. The draw is repeated (attempt 0, 1, 2, ...) until every entity
    type has a similar share of its templates in both pools, so the unseen subset can measure
    every type. That is selection for balance, not for difficulty, but it is selection: the
    number of rejected draws is returned so it can be reported. Balance is counted in
    templates, not in spans, so span counts per type still differ between dev and test.

    The generator does not call this. It uses the frozen lists in _vocab.py (HELD_OUT_*),
    which were produced by this function once; a test checks they still match.
    """
    k = round(len(items) * HOLD_OUT_FRACTION)
    for attempt in range(10_000):
        rng = random.Random(f"{seed}:{label}:holdout:{attempt}")
        held = frozenset(rng.sample(range(len(items)), k))
        if not balanced or _is_balanced(items, held):
            return held, attempt
    raise RuntimeError(f"no balanced hold-out found for {label}; add more templates")


@dataclass(frozen=True)
class _Pool:
    pii: list[tuple[str, str]]  # (template id, template)
    safe: list[tuple[str, str]]
    filler: list[str]
    recent_dob: list[tuple[str, str]]


def make_pools() -> tuple[_Pool, _Pool]:
    """Return (seen, unseen) template pools. They share no template and no filler sentence."""

    def split(
        items: list[str], held: frozenset[int], label: str
    ) -> tuple[list[tuple[str, str]], ...]:
        tagged = [(f"{label}-{i:02d}", t) for i, t in enumerate(items)]
        return (
            [t for i, t in enumerate(tagged) if i not in held],
            [t for i, t in enumerate(tagged) if i in held],
        )

    pii_seen, pii_unseen = split(V.PII_TEMPLATES, V.HELD_OUT_PII, "pii")
    safe_seen, safe_unseen = split(V.SAFE_TEMPLATES, V.HELD_OUT_SAFE, "safe")
    fill_seen, fill_unseen = split(V.FILLER_SENTENCES, V.HELD_OUT_FILLER, "filler")
    recent_seen, recent_unseen = split(V.RECENT_DOB_TEMPLATES, V.HELD_OUT_RECENT, "recent")
    return (
        _Pool(pii_seen, safe_seen, [t for _, t in fill_seen], recent_seen),
        _Pool(pii_unseen, safe_unseen, [t for _, t in fill_unseen], recent_unseen),
    )


class _Context:
    """Per-message value factory. Remembers keyed values and the hard-case tags it triggered."""

    def __init__(
        self,
        rng: random.Random,
        fake: Faker,
        seed_row: dict[str, str] | None,
        recent_dob: bool = False,
    ):
        self.rng = rng
        self.recent_dob = recent_dob  # dates of birth get a year of 2010 or later
        self.fake = fake
        self.seed_row = seed_row
        self.tags: set[str] = set()
        self._keyed: dict[tuple[EntityType, str], str] = {}
        self._seed_used: set[EntityType] = set()

    def value(self, etype: EntityType, key: str | None) -> str:
        if key is None:
            return self._make(etype)
        slot = (etype, key)
        if slot not in self._keyed:
            self._keyed[slot] = self._make(etype)
        return self._keyed[slot]

    def plain(self, name: str) -> str:
        return self.rng.choice(V.PLAIN[name])

    # -- value factories -------------------------------------------------------------------

    def _make(self, etype: EntityType) -> str:
        # A seed-row value is used once per type per message; further values are generated,
        # so two different people in one message never collapse into the same name.
        from_seed = not (self.recent_dob and etype is EntityType.DOB)
        if self.seed_row and from_seed and etype not in self._seed_used:
            for column in SEED_COLUMNS[etype]:
                if self.seed_row.get(column):
                    self._seed_used.add(etype)
                    self.tags.add("from_seed")
                    return self.seed_row[column]
        return getattr(self, f"_gen_{etype.value.lower()}")()

    def _digits(self, n: int) -> str:
        return "".join(self.rng.choice("0123456789") for _ in range(n))

    def _gen_person(self) -> str:
        if self.rng.random() < 0.18:
            self.tags.add("word_name")
            return f"{self.rng.choice(V.WORD_FIRST_NAMES)} {self.rng.choice(V.WORD_LAST_NAMES)}"
        return f"{self.fake.first_name()} {self.fake.last_name()}"

    def _gen_ssn(self) -> str:
        area = self.rng.choice([a for a in range(1, 900) if a != 666])
        digits = f"{area:03d}{self.rng.randint(1, 99):02d}{self.rng.randint(1, 9999):04d}"
        roll = self.rng.random()
        if roll < 0.50:
            return f"{digits[:3]}-{digits[3:5]}-{digits[5:]}"
        if roll < 0.72:
            self.tags.add("ssn_no_separators")
            return digits
        if roll < 0.92:
            self.tags.add("ssn_spaced")
            return f"{digits[:3]} {digits[3:5]} {digits[5:]}"
        self.tags.add("spelled_digits")
        return _spell(digits)

    def _gen_credit_card(self) -> str:
        brand = self.rng.choice(["visa", "visa", "mastercard", "amex", "discover"])
        if brand == "visa":
            body = "4" + self._digits(14)
        elif brand == "mastercard":
            body = str(self.rng.randint(51, 55)) + self._digits(13)
        elif brand == "discover":
            body = "6011" + self._digits(11)
        else:
            body = str(self.rng.choice([34, 37])) + self._digits(12)
        number = body + luhn_check_digit(body)
        groups = (
            [number[:4], number[4:10], number[10:]]
            if brand == "amex"
            else [number[i : i + 4] for i in range(0, 16, 4)]
        )
        roll = self.rng.random()
        if roll < SPELLED_RATE:
            self.tags.add("spelled_digits")
            return _spell(number)
        if roll < 0.44:
            self.tags.add("card_spaced")
            return " ".join(groups)
        if roll < 0.62:
            return "-".join(groups)
        self.tags.add("card_unformatted")
        return number

    def _maybe_spelled(self, digits: str) -> str:
        if self.rng.random() < SPELLED_RATE:
            self.tags.add("spelled_digits")
            return _spell(digits)
        return digits

    def _gen_routing_number(self) -> str:
        first_eight = self.rng.choice("0123") + self._digits(7)
        return self._maybe_spelled(first_eight + aba_check_digit(first_eight))

    def _gen_account_number(self) -> str:
        return self._maybe_spelled(self._digits(self.rng.randint(8, 12)))

    def _gen_email(self) -> str:
        first = self.fake.first_name().lower()
        last = self.fake.last_name().lower().replace("'", "")
        sep = self.rng.choice([".", "_", ""])
        return f"{first}{sep}{last}{self.rng.randint(1, 99)}@{self.rng.choice(V.EMAIL_DOMAINS)}"

    def _gen_phone(self) -> str:
        area, exch, line = (
            f"{self.rng.randint(2, 9)}{self._digits(2)}",
            f"{self.rng.randint(2, 9)}{self._digits(2)}",
            self._digits(4),
        )
        roll = self.rng.random()
        if roll < 0.25:
            return f"({area}) {exch}-{line}"
        if roll < 0.50:
            return f"{area}-{exch}-{line}"
        if roll < 0.65:
            return f"{area}.{exch}.{line}"
        if roll < 0.80:
            return f"+1 {area} {exch} {line}"
        if roll < 0.93:
            self.tags.add("phone_unformatted")
            return f"{area}{exch}{line}"
        self.tags.add("spelled_digits")
        return _spell(f"{area}{exch}{line}")

    def _gen_dob(self) -> str:
        if self.recent_dob:
            year = self.rng.randint(2010, 2024)
            self.tags.add("dob_recent_no_birth_word")
        else:
            year = self.rng.randint(1935, 2006)
        month, day = self.rng.randint(1, 12), self.rng.randint(1, 28)
        names = [
            "January", "February", "March", "April", "May", "June", "July", "August",
            "September", "October", "November", "December",
        ]  # fmt: skip
        style = self.rng.choice(["us", "us", "iso", "long", "short_year"])
        if style == "us":
            return f"{month:02d}/{day:02d}/{year}"
        if style == "iso":
            return f"{year}-{month:02d}-{day:02d}"
        if style == "long":
            return f"{names[month - 1]} {day}, {year}"
        self.tags.add("dob_two_digit_year")
        return f"{month}/{day}/{year % 100:02d}"

    def _gen_claim_id(self) -> str:
        return f"CLM-{self.rng.randint(2019, 2026)}-{self._digits(6)}"

    def _gen_policy_id(self) -> str:
        letters = "".join(self.rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(2))
        return f"POL-{letters}{self._digits(7)}"

    def _gen_address(self) -> str:
        number = self.rng.randint(10, 9899)
        street = self.fake.last_name()
        suffix = self.rng.choice(V.STREET_SUFFIXES)
        city = self.fake.city()
        state = self.rng.choice(V.STATES)
        return f"{number} {street} {suffix}, {city}, {state} {self._digits(5)}"

    def _gen_employer(self) -> str:
        return f"{self.rng.choice(V.EMPLOYER_STEMS)} {self.rng.choice(V.EMPLOYER_SUFFIXES)}"

    def _gen_medical_condition(self) -> str:
        return self.rng.choice(V.MEDICAL_CONDITIONS)


def render(template: str, ctx: _Context) -> tuple[str, list[Span]]:
    """Fill a template, returning the text and exact spans of every sensitive value."""
    out: list[str] = []
    spans: list[Span] = []
    length = 0
    last = 0
    for m in _PLACEHOLDER.finditer(template):
        literal = template[last : m.start()]
        out.append(literal)
        length += len(literal)
        if m.group(1):
            etype = EntityType(m.group(1))
            value = ctx.value(etype, m.group(2))
            spans.append(Span(start=length, end=length + len(value), type=etype, text=value))
        else:
            value = ctx.plain(m.group(3))
        out.append(value)
        length += len(value)
        last = m.end()
    out.append(template[last:])
    return "".join(out), spans


def _build_pii_template(rng: random.Random, pool: _Pool) -> tuple[str, list[str], list[str]]:
    """Pick a PII template from one pool, sometimes stretched into a long paragraph.

    Returns (template text, tags, template ids). A long paragraph never mixes pools.
    """
    if rng.random() >= LONG_PARAGRAPH_RATE:
        tid, template = rng.choice(pool.pii)
        return template, [], [tid]
    parts: list[str] = []
    ids: list[str] = []
    while sum(len(p) for p in parts) < 600:
        parts.append(rng.choice(pool.filler))
        tid, template = rng.choice(pool.pii)
        parts.append(template)
        ids.append(tid)
    parts.append(rng.choice(pool.filler))
    return " ".join(parts), ["long_paragraph"], ids


def _load_seed_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return [
            {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()} for row in reader
        ]


def generate(
    seed: int = DEFAULT_SEED,
    n: int = N_MESSAGES,
    n_dev: int = N_DEV,
    seed_csv: Path | None = None,
) -> tuple[list[LabeledMessage], list[LabeledMessage]]:
    """Return (dev, test). Same seed in, same messages out."""
    rng = random.Random(seed)
    fake = Faker("en_US")
    fake.seed_instance(seed)
    seed_rows = _load_seed_rows(seed_csv) if seed_csv and seed_csv.exists() else []

    seen_pool, unseen_pool = make_pools()

    # Plan every message up front: which split, which template pool, PII or not. Each of the
    # three groups (dev, test-seen, test-unseen) gets the same share of no-PII messages.
    n_test = n - n_dev
    n_unseen = round(n_test * UNSEEN_TEST_SHARE)
    plan: list[tuple[str, bool, str]] = []
    for split, unseen, count in (
        ("dev", False, n_dev),
        ("test", False, n_test - n_unseen),
        ("test", True, n_unseen),
    ):
        n_safe = round(count * NO_PII_RATE)
        share = RECENT_DOB_SHARE_DEV if split == "dev" else RECENT_DOB_SHARE_TEST
        n_recent = round(count * share)
        plan += [(split, unseen, "safe")] * n_safe
        plan += [(split, unseen, "recent")] * n_recent
        plan += [(split, unseen, "pii")] * (count - n_safe - n_recent)
    rng.shuffle(plan)

    drafts: list[tuple[str, LabeledMessage]] = []
    seen_texts: set[str] = set()
    for i, (split, unseen, kind) in enumerate(plan):
        row = seed_rows[i % len(seed_rows)] if seed_rows else None
        pool = unseen_pool if unseen else seen_pool
        for _attempt in range(50):  # reject duplicate texts so dev and test never overlap
            ctx = _Context(rng, fake, row, recent_dob=kind == "recent")
            if kind == "recent":
                tid, template = rng.choice(pool.recent_dob)
                extra, ids = [], [tid]
            elif kind == "safe":
                tid, template = rng.choice(pool.safe)
                extra, ids = [], [tid]
            else:
                template, extra, ids = _build_pii_template(rng, pool)
            text, spans = render(template, ctx)
            if row is not None or text not in seen_texts:
                break
        else:
            raise RuntimeError("could not generate a unique message; add more templates")
        seen_texts.add(text)
        tags = sorted(ctx.tags | set(extra))
        if kind == "safe" and _DATE_SHAPE.search(text):
            tags.append("hard_negative_date")  # looks like a date but is not a date of birth
        if len(spans) >= 3:
            tags.append("multi_entity")
        if kind == "safe":
            tags.append("no_pii")
        drafts.append(
            (
                split,
                LabeledMessage(
                    id="pending",
                    split="pending",
                    text=text,
                    spans=spans,
                    expected_route=expected_route(spans),
                    tags=sorted(set(tags)),
                    template_ids=sorted(set(ids)),
                    unseen_template=unseen,
                ),
            )
        )

    dev_raw = [m for s, m in drafts if s == "dev"]
    test_raw = [m for s, m in drafts if s == "test"]

    def finalize(items: list[LabeledMessage], split: str) -> list[LabeledMessage]:
        return [
            m.model_copy(update={"id": f"{split}-{i:03d}", "split": split})
            for i, m in enumerate(items)
        ]

    return finalize(dev_raw, "dev"), finalize(test_raw, "test")


def write_jsonl(path: Path, messages: list[LabeledMessage]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for m in messages:
            fh.write(m.model_dump_json() + "\n")


def load_jsonl(path: Path) -> list[LabeledMessage]:
    with path.open(encoding="utf-8") as fh:
        return [LabeledMessage.model_validate_json(line) for line in fh if line.strip()]


def summarize(messages: list[LabeledMessage]) -> dict[str, object]:
    types = Counter(s.type.value for m in messages for s in m.spans)
    routes = Counter(m.expected_route.value for m in messages)
    tags = Counter(t for m in messages for t in m.tags)
    return {
        "messages": len(messages),
        "no_pii": sum(1 for m in messages if not m.spans),
        "spans_by_type": dict(sorted(types.items())),
        "expected_routes": dict(sorted(routes.items())),
        "tags": dict(sorted(tags.items())),
    }


def skeleton(message: LabeledMessage) -> str:
    """The message with every sensitive value replaced by its type, e.g. 'My SSN is {SSN}'."""
    text = message.text
    for s in sorted(message.spans, key=lambda x: x.start, reverse=True):
        text = f"{text[: s.start]}{{{s.type.value}}}{text[s.end :]}"
    return text


_PLAIN_WORDS = sorted({w for words in V.PLAIN.values() for w in words if w}, key=len, reverse=True)
_PLAIN_RE = re.compile("|".join(re.escape(w) for w in _PLAIN_WORDS))


def loose_skeleton(message: LabeledMessage) -> str:
    """Skeleton with the plain vocabulary and every digit masked too, to catch near-duplicates."""
    return re.sub(r"\d", "#", _PLAIN_RE.sub("[]", skeleton(message)))


def overlap_report(dev: list[LabeledMessage], test: list[LabeledMessage]) -> dict[str, object]:
    """How much of the test split looks like something dev has already shown."""
    dev_skeletons = {skeleton(m) for m in dev}
    dev_templates = {t for m in dev for t in m.template_ids}
    unseen = [m for m in test if m.unseen_template]

    dev_loose = {loose_skeleton(m) for m in dev}

    def count_skeleton(msgs: list[LabeledMessage]) -> int:
        return sum(1 for m in msgs if skeleton(m) in dev_skeletons)

    def count_loose(msgs: list[LabeledMessage]) -> int:
        return sum(1 for m in msgs if loose_skeleton(m) in dev_loose)

    def count_template(msgs: list[LabeledMessage]) -> int:
        return sum(1 for m in msgs if dev_templates & set(m.template_ids))

    return {
        "test_messages": len(test),
        "test_sharing_skeleton_with_dev": count_skeleton(test),
        "test_sharing_near_duplicate_skeleton_with_dev": count_loose(test),
        "test_sharing_template_with_dev": count_template(test),
        "unseen_subset_messages": len(unseen),
        "unseen_sharing_skeleton_with_dev": count_skeleton(unseen),
        "unseen_sharing_near_duplicate_skeleton_with_dev": count_loose(unseen),
        "unseen_sharing_template_with_dev": count_template(unseen),
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate the synthetic claims dataset.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--show", type=int, default=0, help="print N sample test messages")
    args = parser.parse_args(argv)

    seed_csv = args.out / "claims_seed.csv"
    dev, test = generate(seed=args.seed, seed_csv=seed_csv)
    write_jsonl(args.out / "dev.jsonl", dev)
    write_jsonl(args.out / "test.jsonl", test)
    manifest = {
        "seed": args.seed,
        "faker_version": importlib.metadata.version("faker"),
        "source": "claims_seed.csv + Faker" if seed_csv.exists() else "Faker (synthetic)",
        "seed_csv_sha256": _sha256(seed_csv) if seed_csv.exists() else None,
        "dev": {"file": "dev.jsonl", "sha256": _sha256(args.out / "dev.jsonl"), **summarize(dev)},
        "test": {
            "file": "test.jsonl",
            "sha256": _sha256(args.out / "test.jsonl"),
            **summarize(test),
        },
        "test_unseen_template_subset": summarize([m for m in test if m.unseen_template]),
        "templates": {
            "pii_total": len(V.PII_TEMPLATES),
            "safe_total": len(V.SAFE_TEMPLATES),
            "filler_total": len(V.FILLER_SENTENCES),
            "pii_held_out": sorted(V.HELD_OUT_PII),
            "safe_held_out": sorted(V.HELD_OUT_SAFE),
            "held_out_drawn_with_seed": DEFAULT_SEED,
            "pii_balanced_draws_rejected": draw_held_out(V.PII_TEMPLATES, DEFAULT_SEED, "pii")[1],
            "filler_held_out": sorted(V.HELD_OUT_FILLER),
            "recent_dob_total": len(V.RECENT_DOB_TEMPLATES),
            "recent_dob_held_out": sorted(V.HELD_OUT_RECENT),
        },
        "overlap": overlap_report(dev, test),
    }
    holdout = args.out / "format_holdout.jsonl"
    if holdout.exists():
        # Frozen format variants written by a separate reviewer; see format_holdout.py.
        from .format_holdout import category_counts, file_sha256

        counts = category_counts(holdout)
        manifest["format_holdout"] = {
            "file": holdout.name,
            "sha256": file_sha256(holdout),
            "cases": sum(counts.values()),
            "by_category": counts,
        }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    print(f"seed={args.seed}  source={manifest['source']}")
    for name, msgs in (("dev", dev), ("test", test)):
        s = summarize(msgs)
        print(f"{name}: {s['messages']} messages, {s['no_pii']} without PII")
        print(f"  spans by type: {s['spans_by_type']}")
        print(f"  expected routes: {s['expected_routes']}")
    unseen = summarize([m for m in test if m.unseen_template])
    print(f"test, unseen-template subset: {unseen['messages']} messages")
    print(f"  spans by type: {unseen['spans_by_type']}")
    print(f"  expected routes: {unseen['expected_routes']}")
    o = manifest["overlap"]
    print(
        f"skeleton overlap with dev: {o['test_sharing_skeleton_with_dev']}/{o['test_messages']} "
        f"of all test, {o['unseen_sharing_skeleton_with_dev']}/{o['unseen_subset_messages']} "
        "of the unseen-template subset"
    )
    print(
        "near-duplicate skeleton overlap (digits and vocabulary masked too): "
        f"{o['test_sharing_near_duplicate_skeleton_with_dev']}/{o['test_messages']} of all "
        f"test, {o['unseen_sharing_near_duplicate_skeleton_with_dev']}/"
        f"{o['unseen_subset_messages']} of the unseen-template subset"
    )
    print(
        f"template overlap with dev: {o['test_sharing_template_with_dev']}/{o['test_messages']} "
        f"of all test, {o['unseen_sharing_template_with_dev']}/{o['unseen_subset_messages']} "
        "of the unseen-template subset"
    )
    for m in test[: args.show]:
        print(f"\n[{m.id}] route={m.expected_route.value} unseen={m.unseen_template}", end=" ")
        print(f"tags={m.tags}")
        print(f"  {m.text}")
        for sp in m.spans:
            print(f"    {sp.type.value:<17} [{sp.start}:{sp.end}] {sp.text!r}")


if __name__ == "__main__":
    main()
