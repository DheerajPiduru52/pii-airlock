"""Small command-line demo of the rule detectors and the mask / unmask round trip.

    uv run airlock-demo                      # three dev messages + rule scores on the dev split
    uv run airlock-demo "My SSN is 123-45-6789, call 415-555-0134"

Scores printed here are for the DEV split only. They are for tuning, never for reporting.
"""

from __future__ import annotations

import sys
from pathlib import Path

from .dataset import load_jsonl
from .detectors import detect
from .masking import mask, unmask
from .metrics import is_covered, score_spans
from .types import RULE_TYPES, LabeledMessage
from .vault import Vault

DEV_PATH = Path("data/dev.jsonl")


def show_round_trip(text: str, vault: Vault, conversation_id: str) -> None:
    spans = detect(text)
    masked = mask(text, spans, conversation_id, vault)
    # Stand-in for a cloud model that repeats the tokens it was given.
    reply = f"Noted. Here is what I received: {masked.text}"
    result = unmask(reply, conversation_id, vault, expected=masked.tokens)
    print(f"  original : {text}")
    for s in spans:
        print(f"    {s.type.value:<15} [{s.start}:{s.end}] {s.text!r}")
    print(f"  to cloud : {masked.text}")
    print(f"  restored : {result.text}")
    print(f"  tokens clean: {result.clean}  dropped: {len(result.dropped)}")


def dev_scores(messages: list[LabeledMessage]) -> None:
    pairs = [([s for s in m.spans if s.type in RULE_TYPES], detect(m.text)) for m in messages]
    scores = score_spans(pairs, RULE_TYPES)
    print(f"\nRule detectors on the DEV split ({len(messages)} messages, tuning only):")
    print(f"  {'type':<15} {'precision':>9} {'recall':>7} {'f1':>6}   tp  fp  fn  uncovered")
    for etype, prf in scores.items():
        uncovered = sum(
            1 for gold, pred in pairs for g in gold if g.type is etype and not is_covered(g, pred)
        )

        def fmt(x: float | None) -> str:
            return "  n/a" if x is None else f"{x:5.3f}"

        print(
            f"  {etype.value:<15} {fmt(prf.precision):>9} {fmt(prf.recall):>7} {fmt(prf.f1):>6}"
            f"  {prf.tp:>3} {prf.fp:>3} {prf.fn:>3}  {uncovered:>9}"
        )
    print("  uncovered = true values not inside any detected span (these would leak).")


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    with Vault(":memory:") as vault:
        if args:
            show_round_trip(" ".join(args), vault, "demo")
            return
        messages = load_jsonl(DEV_PATH)
        for m in [m for m in messages if any(s.type in RULE_TYPES for s in m.spans)][:3]:
            print(f"[{m.id}]")
            show_round_trip(m.text, vault, m.id)
            print()
        dev_scores(messages)


if __name__ == "__main__":
    main()
