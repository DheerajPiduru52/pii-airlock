"""The request pipeline: detect, route, mask, guard, call, unmask, audit.

Nothing in this module logs or raises message content. Audit records hold entity types,
counts, tokens and HMACs only.

Every request that gets as far as a routing decision writes two audit records:
  decision  written BEFORE anything is sent or answered. If it cannot be written, the request
            is refused. Nothing leaves the machine without an audit record already on disk.
  result    written afterwards, with the outcome and the stage latencies.
A request rejected before routing (bad input) writes a single result record.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
import uuid
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator

from .audit import AuditLog
from .cloud import CloudClient, CloudError
from .contextual import ContextualDetector, ContextualError
from .detectors import detect
from .egress import check_egress
from .local import LocalModel, LocalModelError
from .masking import TOKEN_INSTRUCTION, mask, propagate, unmask
from .policy import Policy
from .router import decide_route
from .types import EntityType, Route, Span
from .vault import Vault

# Request fields passed on to the model, each with a strict type and range. Everything else
# is dropped, because free-form fields such as `user` or `metadata` could carry sensitive
# values around the masker.
_FLOAT_PARAMS = {
    "temperature": (0.0, 2.0),
    "top_p": (0.0, 1.0),
    "presence_penalty": (-2.0, 2.0),
    "frequency_penalty": (-2.0, 2.0),
}
_INT_PARAMS = {"max_tokens": (1, 999_999), "max_completion_tokens": (1, 999_999), "n": (1, 16)}
FORWARDED_PARAMS = (*_FLOAT_PARAMS, *_INT_PARAMS, "stop")
UNSUPPORTED_FIELDS = ("tools", "tool_choice", "functions", "function_call", "response_format")
ALLOWED_ROLES = ("system", "developer", "user", "assistant")
_CONVERSATION_ID = re.compile(r"[A-Za-z0-9._:-]{1,128}")


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: str
    content: str

    @field_validator("content", mode="before")
    @classmethod
    def _text_only(cls, value: Any) -> Any:
        """Accept OpenAI's list-of-parts form when every part is text. Anything else (images,
        audio, files) is refused, because it cannot be inspected for sensitive data."""
        if value is None:
            return ""
        if isinstance(value, list):
            parts: list[str] = []
            for part in value:
                if not (isinstance(part, dict) and part.get("type") == "text"):
                    raise ValueError("only text content is supported")
                if not isinstance(part.get("text"), str):
                    raise ValueError("text part without text")
                parts.append(part["text"])
            return "\n".join(parts)
        return value


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = None
    messages: list[ChatMessage]
    stream: bool = False


class GatewayError(Exception):
    """An error returned to the caller in OpenAI's error shape. Never contains user text."""

    def __init__(self, status: int, code: str, message: str, route: Route | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.route = route


@dataclass
class Stats:
    """Route counts and stage latencies since the process started."""

    routes: Counter[str] = field(default_factory=Counter)
    outcomes: Counter[str] = field(default_factory=Counter)
    latencies_ms: dict[str, deque[float]] = field(default_factory=dict)

    def record(self, route: str, outcome: str, latencies: dict[str, float]) -> None:
        self.routes[route] += 1
        self.outcomes[outcome] += 1
        for stage, ms in latencies.items():
            self.latencies_ms.setdefault(stage, deque(maxlen=10_000)).append(ms)

    def snapshot(self) -> dict[str, Any]:
        total = sum(self.routes.values())
        names = [r.value for r in Route] + ["NONE"]  # NONE: rejected before a route was chosen
        return {
            "requests": total,
            "routes": {
                name: {
                    "count": self.routes[name],
                    "share": round(self.routes[name] / total, 4) if total else None,
                }
                for name in names
            },
            "outcomes": dict(sorted(self.outcomes.items())),
            "latency_ms": {
                stage: {"p50": percentile(list(v), 50), "p95": percentile(list(v), 95), "n": len(v)}
                for stage, v in sorted(self.latencies_ms.items())
            },
        }


def percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(len(ordered) * pct / 100))
    return round(ordered[rank - 1], 3)


def clean_params(extra: dict[str, Any]) -> dict[str, Any]:
    """Pick and validate the model parameters that may be forwarded."""
    out: dict[str, Any] = {}
    for name, (low, high) in _FLOAT_PARAMS.items():
        value = extra.get(name)
        if value is None:
            continue
        ok = isinstance(value, int | float) and not isinstance(value, bool)
        if not ok or not math.isfinite(value) or not low <= value <= high:
            raise GatewayError(400, "invalid_param", f"invalid value for {name}")
        out[name] = value
    for name, (low, high) in _INT_PARAMS.items():
        value = extra.get(name)
        if value is None:
            continue
        if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
            raise GatewayError(400, "invalid_param", f"invalid value for {name}")
        out[name] = value
    stop = extra.get("stop")
    if stop is not None:
        items = [stop] if isinstance(stop, str) else stop
        valid = (
            isinstance(items, list)
            and 1 <= len(items) <= 4
            and all(isinstance(s, str) and 0 < len(s) <= 64 for s in items)
        )
        if not valid:
            raise GatewayError(400, "invalid_param", "invalid value for stop")
        out["stop"] = stop
    return out


@dataclass(frozen=True)
class GatewayResult:
    body: dict[str, Any]
    route: Route
    request_id: str
    # For a forwarded request: the (start, end) of everything that was masked, per message.
    # Positions only, no text. None when nothing left the machine (LOCAL_ONLY).
    masked_spans: list[list[tuple[int, int]]] | None = None


class Gateway:
    def __init__(
        self,
        *,
        policy: Policy,
        vault: Vault,
        audit: AuditLog,
        cloud: CloudClient,
        cloud_model: str,
        local: LocalModel | None = None,
        contextual: ContextualDetector | None = None,
        use_rules: bool = True,
        guard_enabled: bool = True,
    ) -> None:
        """`contextual` is the local-model detector. With it, the gateway runs rules plus
        model (the normal mode). Without it, rules only: used by CI and the rules-only
        ablation, where names and other contextual values are knowingly not detected.
        `use_rules=False` gives the model-only ablation arm. The egress guard always runs
        the rules, whatever these are set to."""
        if contextual is None and not use_rules:
            raise ValueError("at least one detector is required")
        self.policy = policy
        self.vault = vault
        self.audit = audit
        self.cloud = cloud
        self.cloud_model = cloud_model
        self.local = local
        self.contextual = contextual
        self.use_rules = use_rules
        # Only the evaluation harness turns the guard off, to measure what the detectors
        # alone would have let through. No setting or environment variable does.
        self.guard_enabled = guard_enabled
        self.stats = Stats()

    @property
    def detectors(self) -> str:
        if self.contextual is None:
            return "rules"
        return "rules+model" if self.use_rules else "model"

    async def _detect(
        self, texts: list[str], record: dict[str, Any], latency: dict[str, float]
    ) -> tuple[list[list[Span]], bool, bool, int]:
        """Run the detectors on every message.

        Returns (spans per message, model_ok, all_dates, unlocated). `model_ok` is False
        when the local model was needed and failed on any message: the caller must then
        fail closed. `unlocated` counts values the model named that are not in the text.
        """
        model_spans: list[list[Span]] = [[] for _ in texts]
        model_ok = True
        hallucinated = cached = 0
        if self.contextual is not None:
            t = time.perf_counter()
            try:
                # One message at a time: the local model serves one request at a time anyway.
                for i, text in enumerate(texts):
                    result = await self.contextual.detect(text)
                    model_spans[i] = [s for s in result.spans if len(s.text) >= 2]
                    hallucinated += result.hallucinated
                    cached += result.cached
            except ContextualError:
                model_ok = False
                model_spans = [[] for _ in texts]
            latency["contextual"] = _ms(t)
            record["contextual"] = {
                "ok": model_ok,
                "hallucinated_spans": hallucinated,
                "cached_messages": cached,
                **self.contextual.describe(),
            }
        # Without a working model nothing catches the dates the heuristic leaves alone, so
        # every date is masked (fail closed).
        all_dates = self.policy.mask_all_dates(self.contextual is not None and model_ok)
        t = time.perf_counter()
        rule_spans = [detect(text, all_dates=all_dates) if self.use_rules else [] for text in texts]
        latency["detect"] = _ms(t)
        found = [[*r, *m] for r, m in zip(rule_spans, model_spans, strict=True)]
        return found, model_ok, all_dates, hallucinated

    async def _audit(self, record: dict[str, Any]) -> None:
        """Append an audit record off the event loop. Failure is turned into a refusal."""
        try:
            await asyncio.to_thread(self.audit.append, record)
        except Exception as exc:
            raise GatewayError(
                503, "audit_unavailable", "the audit log could not be written, so the request "
                "was refused",
            ) from exc  # fmt: skip

    async def handle(
        self, request: ChatRequest, conversation_id: str | None = None
    ) -> GatewayResult:
        request_id = uuid.uuid4().hex
        started = time.perf_counter()
        latency: dict[str, float] = {}
        record: dict[str, Any] = {"request_id": request_id}
        route: Route | None = None
        outcome = "internal_error"
        error: GatewayError | None = None
        body: dict[str, Any] = {}
        try:
            conversation = self._conversation_key(conversation_id, request_id)
            # A caller-chosen id is stored as an HMAC: it must never be a place to hide a value.
            record["conversation"] = conversation
            self._validate(request)
            params = clean_params(request.model_extra or {})
            record["detectors"] = self.detectors

            # 1. Detect, in every message of the conversation.
            texts = [m.content for m in request.messages]
            found, model_ok, all_dates, unlocated = await self._detect(texts, record, latency)
            record["dates_mode"] = "all" if all_dates else "dob_heuristic"
            t = time.perf_counter()
            raw_spans = [s for spans in found for s in spans]
            values = {(s.type, s.text) for s in raw_spans}
            spans_per_message = [
                propagate(text, spans, values) for text, spans in zip(texts, found, strict=True)
            ]
            latency["mask_prepare"] = _ms(t)
            all_spans = [s for spans in spans_per_message for s in spans]
            record["entities"] = _counts(all_spans)
            record["value_hmacs"] = sorted(
                ({"type": t_.value, "hmac": self.audit.value_hmac(v)} for t_, v in values),
                key=lambda item: (item["type"], item["hmac"]),
            )

            # 2. Route. Types are taken from the detections as made, before overlapping spans
            #    are fused, so a medical condition inside a longer span still counts.
            route = decide_route(found, self.policy, model_ok=model_ok, unlocated_values=unlocated)
            record["route"] = route.value
            if not model_ok:
                record["fail_closed"] = "local model unavailable or returned invalid output"
            elif unlocated and self.policy.unlocated_values == "local_only":
                record["fail_closed"] = "local model named a value that is not in the message"

            if route is Route.LOCAL_ONLY:
                await self._audit({**record, "event": "decision"})
                body = await self._answer_locally(request, params, latency)
                outcome = "answered_locally"
            else:
                body = await self._forward(
                    request, params, route, spans_per_message, values, conversation, all_dates,
                    record, latency,
                )  # fmt: skip
                outcome = "forwarded"
        except GatewayError as exc:
            outcome, error = exc.code, exc
        except Exception:
            # Unexpected failure: refuse, and say nothing about the request in the error.
            error = GatewayError(500, "internal_error", "internal error; nothing was sent")

        latency["total"] = _ms(started)
        latency["local_stages"] = round(
            sum(
                v
                for k, v in latency.items()
                if k in ("contextual", "detect", "mask_prepare", "mask", "guard", "unmask")
            ),
            3,
        )
        record.update(event="result", outcome=outcome, latency_ms=latency)
        record.setdefault("route", "NONE")
        try:
            await self._audit(record)
        except GatewayError as exc:
            # Even a finished answer is withheld if its audit record cannot be written.
            error = error or exc
            outcome = f"{outcome}+audit_unavailable"
        self.stats.record(record["route"], outcome, latency)
        if error is not None:
            error.route = route
            raise error
        assert route is not None
        body["airlock"] = {
            "request_id": request_id,
            "route": route.value,
            "entities": record["entities"],
            "tokens_dropped": record.get("unmask", {}).get("dropped", 0),
            "tokens_repaired": record.get("unmask", {}).get("repaired", 0),
        }
        masked = None
        if route is not Route.LOCAL_ONLY:
            masked = [[(s.start, s.end) for s in spans] for spans in spans_per_message]
        return GatewayResult(body=body, route=route, request_id=request_id, masked_spans=masked)

    # -- steps -----------------------------------------------------------------------------

    def _conversation_key(self, conversation_id: str | None, request_id: str) -> str:
        if conversation_id is None:
            return request_id
        if not _CONVERSATION_ID.fullmatch(conversation_id):
            raise GatewayError(
                400, "invalid_conversation_id", "X-Conversation-Id must be 1-128 characters "
                "from A-Z a-z 0-9 . _ : -",
            )  # fmt: skip
        # The prefix keeps this HMAC distinct from the HMAC of a sensitive value, so an id that
        # happens to equal a value cannot be matched against the value_hmacs in the log.
        return "c_" + self.audit.value_hmac("conversation-id:" + conversation_id)[:32]

    @staticmethod
    def _validate(request: ChatRequest) -> None:
        if request.stream:
            raise GatewayError(400, "streaming_not_supported", "stream=true is not supported")
        extra = request.model_extra or {}
        used = [f for f in UNSUPPORTED_FIELDS if extra.get(f) is not None]
        if used:
            raise GatewayError(400, "unsupported_field", f"not supported: {', '.join(used)}")
        if not request.messages:
            raise GatewayError(400, "invalid_request", "messages must not be empty")
        if {m.role for m in request.messages} - set(ALLOWED_ROLES):
            raise GatewayError(400, "unsupported_role", "only system, user and assistant roles")
        for message in request.messages:
            try:
                message.content.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise GatewayError(400, "invalid_request", "message is not valid text") from exc

    async def _answer_locally(
        self, request: ChatRequest, params: dict[str, Any], latency: dict[str, float]
    ) -> dict[str, Any]:
        """LOCAL_ONLY: the request never leaves the machine. No fallback to the cloud."""
        if self.local is None:
            raise GatewayError(
                503, "local_model_unavailable", "this request must stay local, and no local "
                "model is configured; it was not forwarded",
            )  # fmt: skip
        t = time.perf_counter()
        try:
            messages = [{"role": m.role, "content": m.content} for m in request.messages]
            reply = await self.local.chat(messages, **params)
        except LocalModelError as exc:
            raise GatewayError(
                503, "local_model_unavailable", "this request must stay local, and the local "
                "model did not answer; it was not forwarded",
            ) from exc  # fmt: skip
        finally:
            latency["local_model"] = _ms(t)
        return reply

    async def _forward(
        self,
        request: ChatRequest,
        params: dict[str, Any],
        route: Route,
        spans_per_message: list[list[Span]],
        values: set[tuple[EntityType, str]],
        conversation: str,
        all_dates: bool,
        record: dict[str, Any],
        latency: dict[str, float],
    ) -> dict[str, Any]:
        # 3. Mask.
        t = time.perf_counter()
        messages: list[dict[str, str]] = []
        tokens: list[str] = []
        for message, spans in zip(request.messages, spans_per_message, strict=True):
            masked = mask(message.content, spans, conversation, self.vault)
            messages.append({"role": message.role, "content": masked.text})
            tokens.extend(tok for tok in masked.tokens if tok not in tokens)
        if route is Route.MASK:
            messages.insert(0, {"role": "system", "content": TOKEN_INSTRUCTION})
        latency["mask"] = _ms(t)
        record["tokens"] = tokens

        # 4. Egress guard, on the exact bytes that will be sent.
        t = time.perf_counter()
        body = json.dumps(
            {"model": self.cloud_model, "messages": messages, **params},
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
        verdict = check_egress(body, all_dates=all_dates, known_values=[v for _, v in values])
        latency["guard"] = _ms(t)
        record["egress"] = {
            "allowed": verdict.allowed,
            "findings": verdict.findings,
            "known_values_found": verdict.known_values_found,
        }
        if not verdict.allowed and self.guard_enabled:
            raise GatewayError(
                403, "egress_blocked", "blocked by the egress guard: the outgoing request still "
                "contained sensitive data, so nothing was sent",
            )  # fmt: skip

        # The decision is on disk before a single byte leaves. No audit record, no call.
        await self._audit({**record, "event": "decision"})

        # 5. Cloud call.
        t = time.perf_counter()
        try:
            reply = await self.cloud.chat(body)
            choices = reply.get("choices") if isinstance(reply, dict) else None
            if not isinstance(choices, list) or not all(
                isinstance(c, dict) and isinstance(c.get("message"), dict) for c in choices
            ):
                raise CloudError("cloud reply is malformed")
        except CloudError as exc:
            raise GatewayError(502, "cloud_error", "the cloud model call failed") from exc
        finally:
            latency["cloud"] = _ms(t)
        record["cloud"] = self.cloud.name

        # 6. Unmask every choice.
        t = time.perf_counter()
        totals: Counter[str] = Counter()
        for choice in choices:
            msg = choice["message"]
            if isinstance(msg.get("content"), str):
                result = unmask(msg["content"], conversation, self.vault, expected=tokens)
                msg["content"] = result.text
                for name in ("restored", "repaired", "dropped", "unknown"):
                    totals[name] += len(getattr(result, name))
        latency["unmask"] = _ms(t)
        record["unmask"] = {k: totals[k] for k in ("restored", "repaired", "dropped", "unknown")}
        return reply


def _ms(since: float) -> float:
    return round((time.perf_counter() - since) * 1000, 3)


def _counts(spans: list[Span]) -> dict[str, int]:
    return dict(sorted(Counter(s.type.value for s in spans).items()))
