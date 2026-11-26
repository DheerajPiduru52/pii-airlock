"""Tune the contextual detector on the DEV split: thinking on vs off, a few temperatures.

    uv run airlock-tune                 # all six settings, writes results/tuning_dev.json
    uv run airlock-tune --limit 10      # quick look at the first ten dev messages

Dev split only. Nothing here touches the test split or the format holdout.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import httpx

from .config import get_settings
from .contextual import _EXAMPLES, SYSTEM_PROMPT, ContextualDetector, ContextualError
from .dataset import load_jsonl
from .detectors import detect
from .gateway import percentile
from .local import LocalModel
from .masking import merge_spans
from .metrics import is_covered
from .types import CONTEXTUAL_TYPES, EntityType, LabeledMessage

DEV_PATH = Path("data/dev.jsonl")
OUT_PATH = Path("results/tuning_dev.json")
# (examples layout, thinking, temperature). With examples given as chat turns the model
# never reasons, so thinking can only be compared in the inline layout.
SETTINGS = [
    (examples, thinking, temp)
    for examples, thinking in (("turns", False), ("inline", False), ("inline", True))
    for temp in (0.0, 0.4, 0.8)
]
RECENT_TAG = "dob_recent_no_birth_word"


def _rate(hit: int, total: int) -> float | None:
    return round(hit / total, 4) if total else None


async def run_setting(
    local: LocalModel,
    messages: list[LabeledMessage],
    examples: str,
    thinking: bool,
    temperature: float,
) -> dict[str, Any]:
    detector = ContextualDetector(
        local,
        thinking=thinking,
        temperature=temperature,
        examples=examples,  # type: ignore[arg-type]
        cache_size=0,
    )
    latencies: list[float] = []
    failures = hallucinated = false_alarm_messages = 0
    total: dict[str, int] = {}
    model_hit: dict[str, int] = {}
    union_hit: dict[str, int] = {}
    recent_total = recent_model = 0
    for m in messages:
        try:
            result = await detector.detect(m.text)
        except ContextualError:
            failures += 1
            continue
        latencies.append(result.latency_ms)
        hallucinated += result.hallucinated
        union = merge_spans([*detect(m.text), *result.spans], m.text)
        if not m.spans and result.spans:
            false_alarm_messages += 1
        for gold in m.spans:
            name = gold.type.value
            total[name] = total.get(name, 0) + 1
            by_model = is_covered(gold, result.spans)
            model_hit[name] = model_hit.get(name, 0) + by_model
            union_hit[name] = union_hit.get(name, 0) + is_covered(gold, union)
            if gold.type is EntityType.DOB and RECENT_TAG in m.tags:
                recent_total += 1
                recent_model += by_model
    contextual = [t.value for t in sorted(CONTEXTUAL_TYPES)]
    ctx_total = sum(total.get(t, 0) for t in contextual)
    return {
        "examples": examples,
        "thinking": thinking,
        "temperature": temperature,
        "messages": len(messages),
        "failures": failures,
        "hallucinated_spans": hallucinated,
        "no_pii_messages_flagged": false_alarm_messages,
        "latency_ms": {"p50": percentile(latencies, 50), "p95": percentile(latencies, 95)},
        # Share of true values fully covered by the model alone.
        "model_recall_contextual_types": _rate(
            sum(model_hit.get(t, 0) for t in contextual), ctx_total
        ),
        "model_recall_recent_dob": _rate(recent_model, recent_total),
        "model_recall_by_type": {
            t: _rate(model_hit.get(t, 0), n) for t, n in sorted(total.items())
        },
        # Share covered by rules and model together (what the gateway uses).
        "union_recall_all_types": _rate(sum(union_hit.values()), sum(total.values())),
        "union_recall_by_type": {
            t: _rate(union_hit.get(t, 0), n) for t, n in sorted(total.items())
        },
    }


def pick(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Choose by measured recall first, then latency.

    1. Recall is what only the model can supply: the contextual types plus the recent dates
       of birth the rules leave alone (the mean of the two). A setting with failed calls is
       never chosen over one without.
    2. Settings within one percentage point of the best recall are tied on recall.
    3. Among those, settings that returned a value not present in the message are passed
       over if any setting returned none (such a value keeps the request local by default).
    4. Among those, settings whose median latency is within 10% of the fastest are tied on
       latency: each setting is run once, so smaller gaps are noise.
    5. The lowest temperature of what is left wins, because it is the most repeatable.

    Steps 3 to 5 were added after the first full dev run, when the original rule (fastest of
    the recall ties) picked temperature 0.4 over 0.0 on a 5% latency gap and one hallucinated
    value. The rule was changed on dev data only.
    """

    def recall(row: dict[str, Any]) -> float:
        return (
            (row["model_recall_contextual_types"] or 0) + (row["model_recall_recent_dob"] or 0)
        ) / 2

    def p50(row: dict[str, Any]) -> float:
        return row["latency_ms"]["p50"] or float("inf")

    pool = [r for r in rows if r["failures"] == 0] or rows
    best = max(recall(r) for r in pool)
    pool = [r for r in pool if best - recall(r) <= 0.01]
    pool = [r for r in pool if r["hallucinated_spans"] == 0] or pool
    fastest = min(p50(r) for r in pool)
    pool = [r for r in pool if p50(r) <= fastest * 1.10]
    return min(pool, key=lambda r: (r["temperature"], p50(r)))


def repick() -> None:
    """Re-apply the selection rule to the saved runs, without calling the model again."""
    out = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    chosen = pick(out["settings"])
    out["selection_rule"] = pick.__doc__
    out["chosen"] = {k: chosen[k] for k in ("examples", "thinking", "temperature")}
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"chosen: {out['chosen']}")


async def _ollama_version(base_url: str) -> str:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            reply = await client.get(base_url.rstrip("/").removesuffix("/v1") + "/api/version")
            return str(reply.json().get("version", "unknown"))
    except (httpx.HTTPError, ValueError):
        return "unknown"


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


async def main_async(limit: int | None) -> None:
    settings = get_settings()
    local = LocalModel(
        settings.local_base_url, settings.local_model, settings.local_timeout_seconds
    )
    status = await local.status()
    if not status["model_present"]:
        raise SystemExit(f"local model not available: {status}")
    messages = load_jsonl(DEV_PATH)[:limit]
    # Warm-up, so the first setting does not pay for loading the model.
    await ContextualDetector(local, cache_size=0).detect("Warm-up message with nothing in it.")
    rows = []
    for examples, thinking, temperature in SETTINGS:
        row = await run_setting(local, messages, examples, thinking, temperature)
        rows.append(row)
        print(
            f"examples={examples:<6} thinking={'on ' if thinking else 'off'} "
            f"temp={temperature:<3}  "
            f"contextual recall {row['model_recall_contextual_types']}  "
            f"recent DOB {row['model_recall_recent_dob']}  union {row['union_recall_all_types']}  "
            f"halluc {row['hallucinated_spans']}  fail {row['failures']}  "
            f"no-PII flagged {row['no_pii_messages_flagged']}  "
            f"p50 {row['latency_ms']['p50']} ms  p95 {row['latency_ms']['p95']} ms",
            flush=True,
        )
    chosen = pick(rows)
    print(
        f"chosen: examples={chosen['examples']} thinking={chosen['thinking']} "
        f"temperature={chosen['temperature']}"
    )
    if limit is None:
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        out = {
            "split": "dev",
            "model": settings.local_model,
            "git_commit": _git_commit(),
            "ollama_version": await _ollama_version(settings.local_base_url),
            "dev_sha256": hashlib.sha256(DEV_PATH.read_bytes()).hexdigest(),
            "prompt_sha256": hashlib.sha256(
                (SYSTEM_PROMPT + json.dumps(_EXAMPLES)).encode("utf-8")
            ).hexdigest(),
            "max_tokens": 2048,
            "seed": 0,
            "runs_per_setting": 1,
            "note": "One run per setting. Settings with temperature above 0 are single "
            "samples, so small differences between them are within noise.",
            "selection_rule": pick.__doc__,
            "chosen": {
                "examples": chosen["examples"],
                "thinking": chosen["thinking"],
                "temperature": chosen["temperature"],
            },
            "settings": rows,
        }
        OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"saved {OUT_PATH.as_posix()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="only the first N dev messages")
    parser.add_argument(
        "--repick", action="store_true", help="re-apply the selection rule to saved runs"
    )
    args = parser.parse_args()
    if args.repick:
        repick()
        return
    asyncio.run(main_async(args.limit))


if __name__ == "__main__":
    main()
