"""Small command-line demo of the rule detectors and the mask / unmask round trip.

    uv run airlock-demo                      # three dev messages + rule scores on the dev split
    uv run airlock-demo "My SSN is 123-45-6789, call 415-555-0134"
    uv run airlock-demo api                  # the HTTP API end to end, against the mock cloud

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


def api_demo() -> None:
    """Run the real API in-process against the mock cloud, in a throwaway folder."""
    import json
    import tempfile

    from fastapi.testclient import TestClient

    from .app import create_app
    from .audit import AuditLog
    from .cloud import MockCloud
    from .config import Settings
    from .policy import load_policy

    with tempfile.TemporaryDirectory() as tmp, Vault(":memory:") as vault:
        audit = AuditLog(Path(tmp) / "audit.jsonl", b"demo-key")
        cloud = MockCloud()
        app = create_app(
            Settings(_env_file=None),  # type: ignore[call-arg]
            cloud=cloud,
            vault=vault,
            audit=audit,
            policy=load_policy(),
        )
        client = TestClient(app)
        texts = [
            "Explain subrogation to a new adjuster in plain language.",
            "Verify SSN 536-90-4399 for jane.roe@example.com on claim CLM-2024-123456.",
            "Refund $850 to card 4539 5787 6362 1486 and call 415-555-0134.",
        ]
        for text in texts:
            reply = client.post(
                "/v1/chat/completions", json={"messages": [{"role": "user", "content": text}]}
            )
            sent = json.loads(cloud.received[-1])["messages"][-1]["content"]
            print(f"request   : {text}")
            print(f"route     : {reply.headers['x-airlock-route']}")
            print(f"cloud saw : {sent}")
            print(f"reply     : {reply.json()['choices'][0]['message']['content']}\n")

        record = json.loads(audit.path.read_text(encoding="utf-8").splitlines()[3])
        shown = {k: record[k] for k in ("seq", "route", "entities", "tokens", "outcome")}
        print(f"audit record 4, the result of request 2 (no raw values): {json.dumps(shown)}")
        print(f"GET /audit/verify -> {client.get('/audit/verify').json()}")
        lines = audit.path.read_bytes().split(b"\n")
        lines[3] = lines[3].replace(b'"route":"MASK"', b'"route":"SAFE"')
        audit.path.write_bytes(b"\n".join(lines))
        print("...after editing record 4 on disk to say the route was SAFE:")
        print(f"GET /audit/verify -> {client.get('/audit/verify').json()}")
        stats = client.get("/stats").json()
        routes = {k: v["count"] for k, v in stats["routes"].items()}
        print(f"GET /stats  -> routes {routes}, local stages {stats['latency_ms']['local_stages']}")
        print(f"GET /health -> {client.get('/health').json()}")


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if args == ["api"]:
        api_demo()
        return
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
