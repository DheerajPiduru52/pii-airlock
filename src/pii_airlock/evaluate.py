"""Evaluation harness: run every arm on the held-out test split and write results.json.

    uv run --extra baseline airlock-eval            # all four arms, needs the local model
    uv run airlock-eval --arms rules                # rules only, no GPU (what CI runs)
    uv run airlock-eval --arms rules --limit 20     # quick look, written to results/partial.json

Arms (ablations):
    rules        deterministic detectors only
    model        local model only
    rules+model  both: the real gateway
    presidio     Microsoft Presidio as an outside baseline (optional extra "baseline")

Every request goes through the real gateway against the mock cloud. Each metric is reported
twice: on all test messages and on the unseen-template subset. The dev split and the frozen
format holdout are reported separately and labelled as such. Nothing here tunes anything.

How a leak is measured. The gateway reports the character positions it masked. A true value
is LEAKED when none of its characters was masked and the request was forwarded: the whole
value reached the mock cloud. It is PARTLY LEAKED when some of its letters or digits were
masked and some were not ("John" masked, "Smith" sent). Both are reported. A request that was
kept local, blocked by the egress guard or refused leaks nothing.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import format_holdout
from .audit import AuditLog
from .cloud import MockCloud, payload_strings
from .config import Settings, get_settings
from .contextual import ContextualDetector, ContextualError, ContextualResult
from .dataset import load_jsonl
from .detectors import detect
from .gateway import ChatMessage, ChatRequest, Gateway, GatewayError, percentile
from .local import LocalModel
from .masking import propagate
from .metrics import is_covered, score_spans
from .policy import Policy, load_policy
from .types import EntityType, LabeledMessage, Route, Span
from .vault import Vault

RESULTS_PATH = Path("results/results.json")
PARTIAL_PATH = Path("results/partial.json")
MISSES_PATH = Path("results/misses.md")
ALL_ARMS = ("rules", "model", "rules+model", "presidio")
OWN_ARMS = ("rules", "rules+model")  # the arms the leak gate applies to
PRESENTATION_MODULES = frozenset({"demo.py", "scoreboard.py", "tune.py"})
MISSES_LIMIT = 20


class StubLocal(LocalModel):
    """Answers LOCAL_ONLY requests instantly. The evaluation measures routing and leaks, not
    the quality of local answers, so the answering model is stubbed. Detection is not."""

    def __init__(self) -> None:
        super().__init__("http://stub.invalid/v1", "stub")

    async def chat(self, messages: list[dict[str, Any]], **params: Any) -> dict[str, Any]:
        return {"choices": [{"index": 0, "message": {"role": "assistant", "content": "(local)"}}]}


@dataclass
class Arm:
    name: str
    contextual: Any | None  # anything with `async detect(text) -> ContextualResult`
    use_rules: bool
    describe: dict[str, Any]

    def gateway(self, policy: Policy, cloud: MockCloud, audit: AuditLog, guard: bool) -> Gateway:
        return Gateway(
            policy=policy,
            vault=Vault(":memory:"),
            audit=audit,
            cloud=cloud,
            cloud_model="mock",
            local=StubLocal(),
            contextual=self.contextual,
            use_rules=self.use_rules,
            guard_enabled=guard,
        )

    def is_cached(self, text: str) -> bool:
        check = getattr(self.contextual, "is_cached", None)
        return bool(check(text)) if check else False

    async def spans(self, text: str, policy: Policy) -> tuple[list[Span], bool]:
        """What this arm masks in `text`, built the way the gateway builds it: detections from
        each detector, every other occurrence of a detected value, overlaps fused.
        Returns (spans, model_ok)."""
        model_spans: list[Span] = []
        ok = True
        if self.contextual is not None:
            try:
                result: ContextualResult = await self.contextual.detect(text)
                model_spans = [s for s in result.spans if len(s.text) >= 2]
            except ContextualError:
                ok = False
        all_dates = policy.mask_all_dates(self.contextual is not None and ok)
        rule_spans = detect(text, all_dates=all_dates) if self.use_rules else []
        raw = [*rule_spans, *model_spans]
        return propagate(text, raw, {(s.type, s.text) for s in raw}), ok


def build_arms(names: list[str], settings: Settings) -> list[Arm]:
    unknown = sorted(set(names) - set(ALL_ARMS))
    if unknown:
        raise SystemExit(f"unknown arm(s): {', '.join(unknown)}. Choose from {', '.join(ALL_ARMS)}")
    presidio = None
    if "presidio" in names:
        try:
            from .presidio_arm import PresidioDetector

            presidio = PresidioDetector()
        except ImportError as exc:
            raise SystemExit(
                "The presidio arm needs the optional extra: run with `uv run --extra baseline "
                "airlock-eval`, or leave it out with `--arms rules,model,rules+model`."
            ) from exc
    shared: ContextualDetector | None = None
    if {"model", "rules+model"} & set(names):
        shared = ContextualDetector(
            LocalModel(
                settings.local_base_url, settings.local_model, settings.contextual_timeout_seconds
            ),
            thinking=settings.contextual_thinking,
            temperature=settings.contextual_temperature,
            examples=settings.contextual_examples,
            cache_size=100_000,
        )
    arms: list[Arm] = []
    for name in names:
        if name == "rules":
            # No model in this arm, so the gateway masks every date (the fail-closed rule).
            arms.append(Arm(name, None, True, {"detectors": "rules", "dates_mode": "all"}))
        elif name == "rules+model":
            assert shared is not None
            describe = {"detectors": name, "dates_mode": "policy", **shared.describe()}
            arms.append(Arm(name, shared, True, describe))
        elif name == "model":
            assert shared is not None
            describe = {"detectors": name, "dates_mode": "n/a (rules off)", **shared.describe()}
            arms.append(Arm(name, shared, False, describe))
        else:
            assert presidio is not None
            describe = {"detectors": name, "dates_mode": "n/a (rules off)", **presidio.describe()}
            arms.append(Arm(name, presidio, False, describe))
    # The real gateway runs first so its latency is measured with a cold detector cache. The
    # model-only arm then reuses the same model answers.
    arms.sort(key=lambda a: a.name != "rules+model")
    return arms


@dataclass
class MessageOutcome:
    """Everything recorded about one message under one arm."""

    id: str
    unseen: bool
    tags: list[str]
    expected_route: Route
    route: Route | None = None
    status: str = ""
    model_ok: bool = True
    local_stage_ms: float | None = None
    contextual_cached: bool = False
    leaked: list[Span] = field(default_factory=list)  # whole value sent, guard on
    partly_leaked: list[Span] = field(default_factory=list)  # some of the value sent
    leaked_without_guard: list[Span] = field(default_factory=list)
    partly_leaked_without_guard: list[Span] = field(default_factory=list)
    text_search_hits: int = 0  # gold values found by plain text search in what was sent
    restored_exactly: bool | None = None  # only for MASK requests that were forwarded
    gold: list[Span] = field(default_factory=list)
    predicted: list[Span] = field(default_factory=list)


def exposure(text: str, gold: Span, masked: list[tuple[int, int]]) -> str:
    """How much of a true value went out: "none", "part" or "whole".

    Only letters and digits count, so a value is not "partly leaked" because a comma or a
    space inside it was left unmasked.
    """
    hidden = [False] * len(text)
    for start, end in masked:
        hidden[start:end] = [True] * (end - start)
    significant = [i for i in range(gold.start, gold.end) if text[i].isalnum()]
    if not significant:
        return "none"
    exposed = sum(1 for i in significant if not hidden[i])
    if exposed == 0:
        return "none"
    return "whole" if exposed == len(significant) else "part"


@dataclass
class Sent:
    route: Route | None
    status: str
    reply: str | None
    masked: list[tuple[int, int]] | None  # None: nothing left the machine
    strings: list[str]


async def _send(gateway: Gateway, cloud: MockCloud, text: str) -> Sent:
    before = len(cloud.received)
    request = ChatRequest(messages=[ChatMessage(role="user", content=text)])
    masked: list[tuple[int, int]] | None = None
    try:
        result = await gateway.handle(request)
        route: Route | None = result.route
        status = "ok"
        reply = result.body["choices"][0]["message"].get("content")
        if result.masked_spans is not None:
            masked = result.masked_spans[0]
    except GatewayError as exc:
        route, status, reply = exc.route, exc.code, None
    strings = [s for body in cloud.received[before:] for s in payload_strings(body)]
    if not strings:
        masked = None  # nothing was actually sent
    return Sent(route, status, reply, masked, strings)


def _leaks(m: LabeledMessage, sent: Sent) -> tuple[list[Span], list[Span]]:
    if sent.masked is None:
        return [], []
    kinds = [(s, exposure(m.text, s, sent.masked)) for s in m.spans]
    return [s for s, k in kinds if k == "whole"], [s for s, k in kinds if k == "part"]


async def run_arm(
    arm: Arm, messages: list[LabeledMessage], policy: Policy, workdir: Path, label: str
) -> list[MessageOutcome]:
    cloud, cloud_ng = MockCloud("mirror"), MockCloud("mirror")
    key = b"evaluation-only-key"
    gateway = arm.gateway(policy, cloud, AuditLog(workdir / f"{label}-guard.jsonl", key), True)
    gateway_ng = arm.gateway(
        policy, cloud_ng, AuditLog(workdir / f"{label}-noguard.jsonl", key), False
    )
    outcomes: list[MessageOutcome] = []
    started = time.perf_counter()
    for i, m in enumerate(messages):
        out = MessageOutcome(
            m.id, m.unseen_template, list(m.tags), m.expected_route, gold=list(m.spans)
        )
        out.contextual_cached = arm.is_cached(m.text)
        sent = await _send(gateway, cloud, m.text)
        out.route, out.status = sent.route, sent.status
        out.local_stage_ms = gateway.stats.latencies_ms["local_stages"][-1]
        out.leaked, out.partly_leaked = _leaks(m, sent)
        out.text_search_hits = sum(1 for s in m.spans if any(s.text in t for t in sent.strings))
        if sent.status == "ok" and sent.route is Route.MASK:
            out.restored_exactly = sent.reply == m.text
        # Same message with the guard off: what the detectors alone would have let out.
        sent_ng = await _send(gateway_ng, cloud_ng, m.text)
        out.leaked_without_guard, out.partly_leaked_without_guard = _leaks(m, sent_ng)
        out.predicted, out.model_ok = await arm.spans(m.text, policy)
        outcomes.append(out)
        if (i + 1) % 50 == 0 or i + 1 == len(messages):
            elapsed = time.perf_counter() - started
            print(f"  {label}: {i + 1}/{len(messages)}  {elapsed:6.1f}s", flush=True)
    return outcomes


def _rate(hit: int, total: int) -> float | None:
    return round(hit / total, 4) if total else None


def _round(x: float | None) -> float | None:
    return None if x is None else round(x, 4)


def _f1(p: float | None, r: float | None) -> float | None:
    if p is None or r is None or p + r == 0:
        return None
    return round(2 * p * r / (p + r), 4)


def _leak_block(outcomes: list[MessageOutcome], whole: str, part: str) -> dict[str, Any]:
    n = len(outcomes)
    types = sorted({s.type for o in outcomes for s in o.gold}, key=lambda t: t.value)
    by_type = {}
    for t in types:
        holding = [o for o in outcomes if any(s.type is t for s in o.gold)]
        leaking = [o for o in holding if any(s.type is t for s in getattr(o, whole))]
        either = [
            o for o in holding if any(s.type is t for s in [*getattr(o, whole), *getattr(o, part)])
        ]
        by_type[t.value] = {
            "messages_with_type": len(holding),
            "messages_leaking": len(leaking),
            "leak_rate": _rate(len(leaking), len(holding)),
            "messages_leaking_incl_partial": len(either),
            "leak_rate_incl_partial": _rate(len(either), len(holding)),
            "values": sum(1 for o in outcomes for s in o.gold if s.type is t),
            "values_leaked": sum(1 for o in outcomes for s in getattr(o, whole) if s.type is t),
            "values_partly_leaked": sum(
                1 for o in outcomes for s in getattr(o, part) if s.type is t
            ),
        }
    with_pii = [o for o in outcomes if o.gold]
    leaking_any = [o for o in outcomes if getattr(o, whole)]
    either_any = [o for o in outcomes if getattr(o, whole) or getattr(o, part)]
    return {
        "messages": n,
        "messages_leaking": len(leaking_any),
        "leak_rate": _rate(len(leaking_any), n),
        "messages_leaking_incl_partial": len(either_any),
        "leak_rate_incl_partial": _rate(len(either_any), n),
        "messages_with_pii": len(with_pii),
        "leak_rate_among_messages_with_pii": _rate(len(leaking_any), len(with_pii)),
        "by_type": by_type,
    }


def summarize(outcomes: list[MessageOutcome]) -> dict[str, Any]:
    """All metrics for one arm on one set of messages."""
    n = len(outcomes)
    prf = score_spans([(o.gold, o.predicted) for o in outcomes])
    tp = sum(p.tp for p in prf.values())
    fp = sum(p.fp for p in prf.values())
    fn = sum(p.fn for p in prf.values())
    micro_p, micro_r = _rate(tp, tp + fp), _rate(tp, tp + fn)
    gold_total = sum(len(o.gold) for o in outcomes)
    covered_total = sum(1 for o in outcomes for g in o.gold if is_covered(g, o.predicted))
    spans = {
        t.value: {
            "precision": _round(p.precision),
            "recall": _round(p.recall),
            "f1": _round(p.f1),
            "tp": p.tp,
            "fp": p.fp,
            "fn": p.fn,
            "gold": sum(1 for o in outcomes for g in o.gold if g.type is t),
            # Covered: the whole value sits inside detected spans of any type, so it is masked
            # even if its type or exact boundaries were wrong.
            "covered": sum(
                1 for o in outcomes for g in o.gold if g.type is t and is_covered(g, o.predicted)
            ),
        }
        for t, p in prf.items()
        if p.tp + p.fp + p.fn
    }
    for row in spans.values():
        row["coverage"] = _rate(row["covered"], row["gold"])
    correct = sum(1 for o in outcomes if o.route is o.expected_route)
    confusion: Counter[str] = Counter(
        f"{o.expected_route.value}->{o.route.value if o.route else 'NONE'}" for o in outcomes
    )
    share = {r.value: _rate(sum(1 for o in outcomes if o.route is r), n) for r in Route}
    share["NONE"] = _rate(sum(1 for o in outcomes if o.route is None), n)
    masked = [o for o in outcomes if o.restored_exactly is not None]
    cold = [
        o.local_stage_ms
        for o in outcomes
        if o.local_stage_ms is not None and not o.contextual_cached
    ]
    return {
        "messages": n,
        "leak": _leak_block(outcomes, "leaked", "partly_leaked"),
        "leak_without_egress_guard": _leak_block(
            outcomes, "leaked_without_guard", "partly_leaked_without_guard"
        ),
        "leak_cross_check_text_search_values": sum(o.text_search_hits for o in outcomes),
        "spans": {
            "micro": {
                "precision": micro_p,
                "recall": micro_r,
                "f1": _f1(micro_p, micro_r),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "gold": gold_total,
                "covered": covered_total,
                "coverage": _rate(covered_total, gold_total),
            },
            "by_type": spans,
        },
        "route": {
            "accuracy": _rate(correct, n),
            "correct": correct,
            "expected_to_actual": dict(sorted(confusion.items())),
            "share": share,
        },
        "round_trip": {
            "masked_replies": len(masked),
            "restored_exactly": sum(1 for o in masked if o.restored_exactly),
            "fidelity": _rate(sum(1 for o in masked if o.restored_exactly), len(masked)),
        },
        "outcomes": dict(sorted(Counter(o.status for o in outcomes).items())),
        "egress_blocked": sum(1 for o in outcomes if o.status == "egress_blocked"),
        "model_failures": sum(1 for o in outcomes if not o.model_ok),
        "local_stage_latency_ms": {
            "p50": percentile(cold, 50),
            "p95": percentile(cold, 95),
            "n": len(cold),
            "excluded_as_cached": n - len(cold),
        },
    }


async def holdout_scores(arm: Arm, policy: Policy) -> dict[str, Any]:
    """Aggregate miss rates on the frozen format holdout. Never shows a case."""
    total: Counter[str] = Counter()
    missed: Counter[str] = Counter()
    for case in format_holdout.load_cases():
        gold = Span(start=case.start, end=case.end, type=case.category, text=case.value)
        found, _ = await arm.spans(case.text, policy)
        total[case.category.value] += 1
        if not is_covered(gold, found):
            missed[case.category.value] += 1
    n, m = sum(total.values()), sum(missed.values())
    return {
        "cases": n,
        "missed": m,
        "miss_rate": _rate(m, n),
        "by_category": {
            k: {"cases": total[k], "missed": missed[k], "miss_rate": _rate(missed[k], total[k])}
            for k in sorted(total)
        },
    }


def source_sha256(policy_path: Path = Path("policy.yaml")) -> str:
    """One hash over the code and policy that decide the results, so stale results show up.

    Modules that only present or tune (the demo, the scoreboard builder, the dev tuning
    script) are left out: changing them cannot change a number in results.json.
    """
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parent
    for path in sorted(root.glob("*.py")):
        if path.name in PRESENTATION_MODULES:
            continue
        digest.update(path.name.encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    if policy_path.exists():
        digest.update(policy_path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def _git(*args: str) -> str:
    try:
        done = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
        return done.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


SEVERITY = {
    EntityType.SSN: 0, EntityType.CREDIT_CARD: 0, EntityType.MEDICAL_CONDITION: 1,
    EntityType.ROUTING_NUMBER: 1, EntityType.ACCOUNT_NUMBER: 1, EntityType.DOB: 2,
    EntityType.PERSON: 3, EntityType.ADDRESS: 3, EntityType.PHONE: 3, EntityType.EMAIL: 3,
    EntityType.EMPLOYER: 4, EntityType.CLAIM_ID: 5, EntityType.POLICY_ID: 5,
}  # fmt: skip
_DIGIT_TYPES = frozenset(
    {
        EntityType.SSN,
        EntityType.CREDIT_CARD,
        EntityType.ROUTING_NUMBER,
        EntityType.ACCOUNT_NUMBER,
        EntityType.PHONE,
    }
)


def _cause(o: MessageOutcome, s: Span) -> str:
    """A short reason, taken from what is known about this value, not about the message."""
    if s.type is EntityType.DOB and "dob_recent_no_birth_word" in o.tags:
        return "A recent date of birth with no birth word (left to the model)"
    if s.type in _DIGIT_TYPES and not any(c.isdigit() for c in s.text):
        return "Digits spelled out as words"
    if s.type is EntityType.PERSON and "word_name" in o.tags:
        return "A name that is an ordinary word"
    if "long_paragraph" in o.tags:
        return "Buried in a long paragraph"
    return f"The detectors did not report this {s.type.value.lower().replace('_', ' ')}"


def _route_cause(o: MessageOutcome) -> str:
    if o.expected_route is Route.SAFE:
        return "Nothing sensitive, but something was flagged (over-masking)"
    if o.expected_route is Route.LOCAL_ONLY:
        return "A medical condition was missed, so the request was not kept local"
    if o.route is Route.SAFE:
        return "Every sensitive value was missed, so the message was treated as safe"
    return "Kept local although masking would have been enough"


def write_misses(
    outcomes: list[MessageOutcome],
    messages: list[LabeledMessage],
    arm: str,
    limit: int = MISSES_LIMIT,
) -> int:
    """Save the worst misses of one arm on the test split, grouped by cause.

    Ranked: whole-value leaks first (most sensitive type first), then partial leaks, then
    wrong routes, then values that were not covered but did not leak because the request was
    kept local or blocked. Fewer than `limit` entries are written if there are fewer misses.
    """
    text_of = {m.id: m.text for m in messages}
    rows: list[tuple[tuple[int, int, str], str, str, MessageOutcome, str]] = []
    for o in outcomes:
        for s in o.leaked:
            detail = f"{s.type.value} `{s.text}` reached the cloud"
            rows.append(((0, SEVERITY[s.type], o.id), "leak", _cause(o, s), o, detail))
        for s in o.partly_leaked:
            detail = f"part of {s.type.value} `{s.text}` reached the cloud"
            rows.append(((1, SEVERITY[s.type], o.id), "partial leak", _cause(o, s), o, detail))
    leaking = {o.id for o in outcomes if o.leaked or o.partly_leaked}
    for o in outcomes:
        if o.id in leaking:
            continue
        if o.route is not o.expected_route:
            got = o.route.value if o.route else "NONE"
            detail = f"routed {got}, expected {o.expected_route.value}"
            rows.append(((2, 0, o.id), "wrong route", _route_cause(o), o, detail))
            continue
        for s in o.gold:
            if not is_covered(s, o.predicted):
                detail = f"{s.type.value} `{s.text}` was not detected (the request did not leave)"
                rows.append(((3, SEVERITY[s.type], o.id), "not detected", _cause(o, s), o, detail))
    rows.sort(key=lambda r: r[0])
    picked = rows[:limit]
    groups: dict[str, list[tuple[str, MessageOutcome, str]]] = {}
    for _, kind, cause, o, detail in picked:
        groups.setdefault(cause, []).append((kind, o, detail))
    counts = Counter(kind for _, kind, *_ in picked)
    totals = Counter(kind for _, kind, *_ in rows)
    summary = ", ".join(
        f"{counts[k]} {k}"
        for k in ("leak", "partial leak", "wrong route", "not detected")
        if counts[k]
    )
    lines = [
        f"# The {len(picked)} worst misses",
        "",
        f"Arm: `{arm}`, held-out test split, synthetic data. Generated by `airlock-eval`; do "
        "not edit by hand.",
        "",
        "**These are test-split messages. They are shown to explain the results, not to be "
        "fixed one by one: changing a rule or the prompt to make these pass would be tuning on "
        "the test set.**",
        "",
        f"Shown here: {summary or 'nothing'}. In the whole test split this arm had "
        f"{totals['leak']} whole-value leaks, {totals['partial leak']} partial leaks, "
        f"{totals['wrong route']} wrong routes on messages without a leak, and "
        f"{totals['not detected']} undetected values on requests that did not leave the machine.",
        "",
    ]
    for cause, items in groups.items():
        lines += [f"## {cause} ({len(items)})", ""]
        for kind, o, detail in items:
            subset = "unseen template" if o.unseen else "seen template"
            lines += [
                f"- **{o.id}** ({kind}, {subset}): {detail}",
                f"  - Message: {text_of[o.id]!r}",
                f"  - Route: {o.route.value if o.route else 'NONE'}; "
                f"tags: {', '.join(o.tags) or 'none'}",
            ]
        lines.append("")
    MISSES_PATH.parent.mkdir(parents=True, exist_ok=True)
    MISSES_PATH.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return len(picked)


NOTES = [
    "Synthetic data only. Not a certified compliance product.",
    "Every metric is given for all test messages and for the unseen-template subset (test "
    "messages built only from templates the dev split never uses).",
    "Dev numbers are the tuning split and are not headline numbers.",
    "The format holdout was written by a separate reviewer and is never tuned against.",
    "Leak: none of a true value's letters or digits was masked and the request was forwarded. "
    "Partial leak: some were masked and some were not. Measured from the positions the gateway "
    "masked; leak_cross_check_text_search_values counts true values found by plain text search "
    "in what the mock cloud received.",
    "A request that was kept local, blocked by the egress guard or refused leaks nothing. Such "
    "requests cost usefulness instead: see outcomes and egress_blocked.",
    "leak_without_egress_guard repeats the run with the guard off, to show what the detectors "
    "alone let through. The guard is never off in the real gateway.",
    "Span precision, recall and F1 are strict: start, end and type must all match. They are "
    "scored on what the gateway masks, after overlapping detections are fused into one span "
    "(which takes the longer span's type). A value masked under the wrong type or with wider "
    "boundaries counts as a miss here; `coverage` says whether it was masked at all.",
    "The rules arm masks every date, because that is what the gateway does when no model is "
    "present. The rules+model arm uses the dates setting in the policy.",
    "The model and presidio arms run with the rules off but with the egress guard (which uses "
    "the rules) on. Presidio runs with default recognizers; DATE_TIME is mapped to DOB, "
    "LOCATION to ADDRESS and ORGANIZATION to EMPLOYER, which is generous to it on coverage "
    "and harsh on strict span scores.",
    "Round-trip fidelity uses a mock cloud that sends the masked message straight back, and "
    "counts only MASK requests that were forwarded. A real model may drop or alter tokens.",
    "A request blocked by the egress guard still counts as correctly routed if its route was "
    "right.",
    "Local-stage latency is detection, masking, guard and unmasking: everything except the "
    "cloud call. The model arm reuses the model answers of the rules+model arm, so its latency "
    "is not measured separately. LOCAL_ONLY answers are stubbed; detection is real.",
]


async def main_async(args: argparse.Namespace) -> int:
    settings = get_settings()
    policy = load_policy(settings.policy_path)
    names = [a.strip() for a in args.arms.split(",") if a.strip()]
    partial = args.limit is not None
    if partial and args.gate:
        raise SystemExit("--gate needs the full test split; do not combine it with --limit")
    out = Path(args.out)
    if partial and out == RESULTS_PATH:
        out = PARTIAL_PATH  # a partial run never overwrites the real results
    arms = build_arms(names, settings)
    test = load_jsonl(Path("data/test.jsonl"))[: args.limit]
    dev = load_jsonl(Path("data/dev.jsonl"))[: args.limit]
    manifest = json.loads(Path("data/manifest.json").read_text(encoding="utf-8"))

    results: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "partial_run": partial,
        "command": {"arms": names, "limit": args.limit, "gate": args.gate},
        "seed": manifest["seed"],
        "model_tag": settings.local_model,
        "git_commit": _git("rev-parse", "HEAD"),
        # True if tracked code, data or policy differed from that commit when this ran.
        "git_dirty": bool(
            _git(
                "status",
                "--porcelain",
                "--untracked-files=no",
                "--",
                "src",
                "data",
                "policy.yaml",
                "pyproject.toml",
                "uv.lock",
            )
        ),
        "source_sha256": source_sha256(settings.policy_path),
        "dataset": {
            "dev_sha256": manifest["dev"]["sha256"],
            "test_sha256": manifest["test"]["sha256"],
            "format_holdout_sha256": manifest["format_holdout"]["sha256"],
            "test_messages": len(test),
            "test_unseen_template_messages": sum(1 for m in test if m.unseen_template),
            "dev_messages": len(dev),
        },
        "policy": json.loads(policy.model_dump_json()),
        "notes": NOTES,
        "arms": {},
    }

    with tempfile.TemporaryDirectory() as tmp:
        for arm in arms:
            print(f"arm: {arm.name}", flush=True)
            test_out = await run_arm(arm, test, policy, Path(tmp), f"{arm.name}-test")
            dev_out = await run_arm(arm, dev, policy, Path(tmp), f"{arm.name}-dev")
            results["arms"][arm.name] = {
                "settings": arm.describe,
                "test_all": summarize(test_out),
                "test_unseen_templates": summarize([o for o in test_out if o.unseen]),
                "dev_tuning_split": summarize(dev_out),
                "format_holdout": await holdout_scores(arm, policy),
            }
            if arm.name == args.misses_arm and not partial:
                n = write_misses(test_out, test, arm.name)
                print(f"  saved {MISSES_PATH.as_posix()} ({n} entries)")
    if args.misses_arm not in names and not partial:
        print(f"note: {MISSES_PATH.as_posix()} was NOT refreshed ({args.misses_arm} did not run)")
    results["arms"] = {k: results["arms"][k] for k in ALL_ARMS if k in results["arms"]}

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"saved {out.as_posix()}")
    print_summary(results)
    return gate(results) if args.gate else 0


def print_summary(results: dict[str, Any]) -> None:
    print(
        f"\n{'arm':<12} {'set':<7} {'leak':>7} {'+partial':>9} {'no guard':>9} {'F1':>6} "
        f"{'cover':>6} {'route':>6} {'fidelity':>8} {'p50 ms':>8} {'p95 ms':>8}"
    )
    for name, arm in results["arms"].items():
        for label, key in (("all", "test_all"), ("unseen", "test_unseen_templates")):
            s = arm[key]
            print(
                f"{name:<12} {label:<7} {_pct(s['leak']['leak_rate']):>7} "
                f"{_pct(s['leak']['leak_rate_incl_partial']):>9} "
                f"{_pct(s['leak_without_egress_guard']['leak_rate']):>9} "
                f"{_num(s['spans']['micro']['f1']):>6} "
                f"{_pct(s['spans']['micro']['coverage']):>6} {_pct(s['route']['accuracy']):>6} "
                f"{_pct(s['round_trip']['fidelity']):>8} "
                f"{_num(s['local_stage_latency_ms']['p50'], 1):>8} "
                f"{_num(s['local_stage_latency_ms']['p95'], 1):>8}"
            )
        h = arm["format_holdout"]
        print(
            f"{name:<12} {'holdout':<7} miss rate {_pct(h['miss_rate'])} "
            f"({h['missed']}/{h['cases']})"
        )


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def _num(x: float | None, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def gate(results: dict[str, Any]) -> int:
    """Exit code for the check script: 1 if an SSN or a card number leaked, whole or in part,
    on the test split in one of this project's own arms. Baseline arms are not gated."""
    failed = False
    for name, arm in results["arms"].items():
        if name not in OWN_ARMS:
            continue
        for kind in ("SSN", "CREDIT_CARD"):
            row = arm["test_all"]["leak"]["by_type"].get(kind)
            if row is None:
                print(f"gate: {name} has no {kind} values in this run: FAILED")
                failed = True
                continue
            leaking = row["messages_leaking_incl_partial"]
            print(f"gate: {name} {kind}: {leaking} of {row['messages_with_type']} messages leak")
            failed = failed or leaking > 0
    print("gate: FAILED" if failed else "gate: passed")
    return 1 if failed else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the gateway on the test split.")
    parser.add_argument("--arms", default=",".join(ALL_ARMS), help=",".join(ALL_ARMS))
    parser.add_argument("--out", default=RESULTS_PATH.as_posix())
    parser.add_argument("--limit", type=int, default=None, help="only the first N messages")
    parser.add_argument("--gate", action="store_true", help="exit 1 if an SSN or card leaks")
    parser.add_argument("--misses-arm", default="rules+model")
    raise SystemExit(asyncio.run(main_async(parser.parse_args())))


if __name__ == "__main__":
    main()
