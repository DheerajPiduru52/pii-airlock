"""Seeded generator for synthetic insurance-claims messages with ground-truth spans.

Everything is invented. If `data/claims_seed.csv` exists, its columns are used in place of
Faker values (see `SEED_COLUMNS`); otherwise every value is generated.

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


class _Context:
    """Per-message value factory. Remembers keyed values and the hard-case tags it triggered."""

    def __init__(self, rng: random.Random, fake: Faker, seed_row: dict[str, str] | None):
        self.rng = rng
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
        if self.seed_row and etype not in self._seed_used:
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
        if roll < 0.40:
            self.tags.add("card_spaced")
            return " ".join(groups)
        if roll < 0.60:
            return "-".join(groups)
        self.tags.add("card_unformatted")
        return number

    def _gen_routing_number(self) -> str:
        first_eight = self.rng.choice("0123") + self._digits(7)
        return first_eight + aba_check_digit(first_eight)

    def _gen_account_number(self) -> str:
        return self._digits(self.rng.randint(8, 12))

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


def _build_pii_template(rng: random.Random) -> tuple[str, list[str]]:
    """Pick a PII template, sometimes stretched into a long multi-entity paragraph."""
    tags: list[str] = []
    if rng.random() >= LONG_PARAGRAPH_RATE:
        return rng.choice(V.PII_TEMPLATES), tags
    tags.append("long_paragraph")
    parts: list[str] = []
    while sum(len(p) for p in parts) < 600:
        parts.append(rng.choice(V.FILLER_SENTENCES))
        parts.append(rng.choice(V.PII_TEMPLATES))
    parts.append(rng.choice(V.FILLER_SENTENCES))
    return " ".join(parts), tags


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

    n_safe = round(n * NO_PII_RATE)
    kinds = ["safe"] * n_safe + ["pii"] * (n - n_safe)
    rng.shuffle(kinds)

    drafts: list[tuple[str, LabeledMessage]] = []
    seen_texts: set[str] = set()
    for i, kind in enumerate(kinds):
        row = seed_rows[i % len(seed_rows)] if seed_rows else None
        for _attempt in range(50):  # reject duplicate texts so dev and test never overlap
            ctx = _Context(rng, fake, row)
            if kind == "safe":
                pool = V.SAFE_COMPOSED if rng.random() < 0.65 else V.SAFE_TEMPLATES
                template, extra = rng.choice(pool), []
            else:
                template, extra = _build_pii_template(rng)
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
                kind,
                LabeledMessage(
                    id="pending",
                    split="pending",
                    text=text,
                    spans=spans,
                    expected_route=expected_route(spans),
                    tags=sorted(set(tags)),
                ),
            )
        )

    # Split so dev and test both hold the same share of no-PII messages.
    dev_safe = round(n_dev * NO_PII_RATE)
    safe = [m for k, m in drafts if k == "safe"]
    pii = [m for k, m in drafts if k == "pii"]
    dev_raw = safe[:dev_safe] + pii[: n_dev - dev_safe]
    test_raw = safe[dev_safe:] + pii[n_dev - dev_safe :]
    rng.shuffle(dev_raw)
    rng.shuffle(test_raw)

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
    for m in test[: args.show]:
        print(f"\n[{m.id}] route={m.expected_route.value} tags={m.tags}")
        print(f"  {m.text}")
        for sp in m.spans:
            print(f"    {sp.type.value:<17} [{sp.start}:{sp.end}] {sp.text!r}")


if __name__ == "__main__":
    main()
