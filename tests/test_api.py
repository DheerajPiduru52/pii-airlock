"""End-to-end tests of the HTTP API against the mock cloud. No network, no API key."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from pii_airlock import gateway as gateway_module
from pii_airlock.app import create_app
from pii_airlock.audit import AuditLog
from pii_airlock.cloud import CloudError, MockCloud
from pii_airlock.config import Settings
from pii_airlock.local import LocalModel, LocalModelError
from pii_airlock.masking import TOKEN_INSTRUCTION
from pii_airlock.policy import Policy
from pii_airlock.tokens import TOKEN_RE
from pii_airlock.types import EntityType as E
from pii_airlock.vault import Vault

SSN = "536-90-4399"
CARD = "4539 5787 6362 1486"
EMAIL = "jane.roe@example.com"
PII_TEXT = f"Verify SSN {SSN}, card {CARD}, and write to {EMAIL}."
SAFE_TEXT = "Explain subrogation to a new adjuster in plain language."


class FakeLocal(LocalModel):
    """A local model that answers without a network, or fails on demand."""

    def __init__(self, up: bool = True) -> None:
        super().__init__("http://local.invalid/v1", "fake-local")
        self.up = up
        self.calls: list[list[dict[str, Any]]] = []

    async def status(self) -> dict[str, Any]:
        return {"reachable": self.up, "model": self.model, "model_present": self.up}

    async def chat(self, messages: list[dict[str, Any]], **params: Any) -> dict[str, Any]:
        if not self.up:
            raise LocalModelError("local model call failed: ConnectError")
        self.calls.append(messages)
        return {
            "id": "local-1",
            "object": "chat.completion",
            "model": self.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "local answer"}}],
        }


class Harness:
    def __init__(
        self, tmp_path: Path, cloud: Any = None, policy: Policy | None = None, local_up: bool = True
    ):
        self.cloud = cloud or MockCloud()
        self.local = FakeLocal(up=local_up)
        self.audit = AuditLog(tmp_path / "audit.jsonl", b"test-key")
        self.vault = Vault(":memory:")
        self.app = create_app(
            Settings(_env_file=None, cloud_model="test-model", detectors="rules"),  # type: ignore[call-arg]
            cloud=self.cloud,
            vault=self.vault,
            audit=self.audit,
            policy=policy or Policy(),
            local=self.local,
        )
        self.client = TestClient(self.app)

    def chat(self, content: str | list[dict[str, str]], **extra: Any):  # type: ignore[no-untyped-def]
        messages = content if isinstance(content, list) else [{"role": "user", "content": content}]
        return self.client.post(
            "/v1/chat/completions", json={"model": "gpt-x", "messages": messages, **extra}
        )

    def audit_records(self) -> list[dict[str, Any]]:
        """The `result` record of every request (see all_records for decisions too)."""
        return [r for r in self.all_records() if r["event"] == "result"]

    def all_records(self) -> list[dict[str, Any]]:
        lines = self.audit.path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]

    def sent(self) -> list[dict[str, Any]]:
        return [json.loads(b) for b in self.cloud.received]


@pytest.fixture
def h(tmp_path: Path) -> Harness:
    return Harness(tmp_path)


# -- routes -------------------------------------------------------------------------------


def test_safe_message_is_forwarded_unchanged(h: Harness) -> None:
    r = h.chat(SAFE_TEXT)
    assert r.status_code == 200
    assert r.headers["x-airlock-route"] == "SAFE"
    assert h.sent()[0]["messages"] == [{"role": "user", "content": SAFE_TEXT}]
    assert h.sent()[0]["model"] == "test-model"
    assert r.json()["airlock"]["route"] == "SAFE"


def test_masked_message_never_shows_values_to_the_cloud_and_reply_is_restored(h: Harness) -> None:
    r = h.chat(PII_TEXT)
    assert r.status_code == 200
    assert r.headers["x-airlock-route"] == "MASK"
    raw = b"".join(h.cloud.received).decode("utf-8")
    for value in (SSN, CARD, EMAIL):
        assert value not in raw
    sent = h.sent()[0]["messages"]
    assert sent[0] == {"role": "system", "content": TOKEN_INSTRUCTION}
    assert len(TOKEN_RE.findall(sent[1]["content"])) == 3
    reply = r.json()["choices"][0]["message"]["content"]
    for value in (SSN, CARD, EMAIL):
        assert value in reply
    assert not TOKEN_RE.search(reply)
    assert r.json()["airlock"]["entities"] == {"CREDIT_CARD": 1, "EMAIL": 1, "SSN": 1}


def test_response_keeps_the_openai_shape(h: Harness) -> None:
    body = h.chat(PII_TEXT).json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["choices"][0]["finish_reason"] == "stop"
    assert "usage" in body


def test_values_in_earlier_turns_and_system_messages_are_masked_too(h: Harness) -> None:
    messages = [
        {"role": "system", "content": f"The customer's SSN is {SSN}."},
        {"role": "user", "content": "What is on file?"},
        {"role": "assistant", "content": f"The SSN on file is {SSN}."},
        {"role": "user", "content": "Thanks, anything else?"},
    ]
    r = h.chat(messages)
    assert r.status_code == 200
    raw = b"".join(h.cloud.received).decode("utf-8")
    assert SSN not in raw
    contents = [m["content"] for m in h.sent()[0]["messages"]]
    tokens = {t for c in contents for t in TOKEN_RE.findall(c) if c != TOKEN_INSTRUCTION}
    assert len(tokens) == 1  # the same value gets the same token in every message


def test_a_value_detected_once_is_masked_everywhere_it_appears(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A detector may catch one mention of a value and miss another."""
    h = Harness(tmp_path)
    real_detect = gateway_module.detect

    def first_mention_only(text: str, *, all_dates: bool = False):  # type: ignore[no-untyped-def]
        return real_detect(text, all_dates=all_dates)[:1]

    monkeypatch.setattr(gateway_module, "detect", first_mention_only)
    r = h.chat(f"SSN {SSN}. I repeat, {SSN}. Once more: {SSN}")
    assert r.status_code == 200
    assert SSN not in b"".join(h.cloud.received).decode("utf-8")


def test_conversation_header_keeps_tokens_stable_across_requests(h: Harness) -> None:
    headers = {"X-Conversation-Id": "conv-42"}
    body = {"messages": [{"role": "user", "content": f"SSN {SSN}"}]}
    h.client.post("/v1/chat/completions", json=body, headers=headers)
    h.client.post("/v1/chat/completions", json=body, headers=headers)
    h.client.post("/v1/chat/completions", json=body)  # no header: its own conversation
    tokens = [TOKEN_RE.findall(p["messages"][1]["content"])[0] for p in h.sent()]
    assert tokens[0] == tokens[1] != tokens[2]


def test_tokens_the_cloud_drops_or_mangles_are_reported(tmp_path: Path) -> None:
    dropped = Harness(tmp_path / "a", cloud=MockCloud("drop")).chat(PII_TEXT).json()
    assert dropped["airlock"]["tokens_dropped"] == 3
    mangled = Harness(tmp_path / "b", cloud=MockCloud("mangle")).chat(PII_TEXT).json()
    assert mangled["airlock"]["tokens_repaired"] == 3
    assert SSN in mangled["choices"][0]["message"]["content"]


# -- LOCAL_ONLY and fail-closed -------------------------------------------------------------


def test_local_only_request_never_reaches_the_cloud(tmp_path: Path) -> None:
    policy = Policy(local_only={E.SSN}, mask=set(E) - {E.SSN})
    h = Harness(tmp_path, policy=policy)
    r = h.chat(PII_TEXT)
    assert r.status_code == 200
    assert r.headers["x-airlock-route"] == "LOCAL_ONLY"
    assert h.cloud.received == []
    assert r.json()["choices"][0]["message"]["content"] == "local answer"
    assert SSN in h.local.calls[0][0]["content"]  # the local model gets the real text


def test_local_only_with_local_model_down_is_refused_not_forwarded(tmp_path: Path) -> None:
    policy = Policy(local_only={E.SSN}, mask=set(E) - {E.SSN})
    h = Harness(tmp_path, policy=policy, local_up=False)
    r = h.chat(PII_TEXT)
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "local_model_unavailable"
    assert h.cloud.received == []
    assert SSN not in r.text


def test_too_many_entities_keeps_the_request_local(tmp_path: Path) -> None:
    h = Harness(tmp_path, policy=Policy(max_entities_per_message=2))
    assert h.chat(PII_TEXT).headers["x-airlock-route"] == "LOCAL_ONLY"
    assert h.cloud.received == []


def test_every_date_is_masked_while_the_contextual_detector_is_unavailable(h: Harness) -> None:
    """Phase 3 has no local-model detector yet, so the dates policy fails closed."""
    r = h.chat("Add dependent Emma Stone, 4/2/2019, to the policy.")
    assert r.headers["x-airlock-route"] == "MASK"
    assert "4/2/2019" not in b"".join(h.cloud.received).decode("utf-8")
    assert h.audit_records()[0]["dates_mode"] == "all"


# -- egress guard ---------------------------------------------------------------------------


def test_egress_guard_blocks_when_detection_is_broken(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """If the pipeline's detector finds nothing, the guard still stops the request."""
    h = Harness(tmp_path)
    monkeypatch.setattr(gateway_module, "detect", lambda text, **_: [])
    r = h.chat(PII_TEXT)
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "egress_blocked"
    assert h.cloud.received == []
    record = h.audit_records()[0]
    assert record["outcome"] == "egress_blocked"
    assert record["egress"]["allowed"] is False
    assert record["egress"]["findings"] == {"CREDIT_CARD": 1, "EMAIL": 1, "SSN": 1}
    for value in (SSN, CARD, EMAIL):
        assert value not in r.text


def test_egress_guard_blocks_when_masking_is_broken(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """If the masker leaves the text untouched, the guard still stops the request."""
    h = Harness(tmp_path)
    real_mask = gateway_module.mask

    def broken_mask(text, spans, conversation_id, vault):  # type: ignore[no-untyped-def]
        return real_mask(text, [], conversation_id, vault)

    monkeypatch.setattr(gateway_module, "mask", broken_mask)
    assert h.chat(PII_TEXT).status_code == 403
    assert h.cloud.received == []


def test_egress_guard_catches_a_known_value_the_rules_cannot_see(
    tmp_path: Path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    """A name is invisible to the rules. If it was detected (say by the model) but one copy
    was left unmasked, the guard's known-value check still blocks the request."""
    from pii_airlock.types import Span

    h = Harness(tmp_path)
    text = "Bradley Evans called. Call Bradley Evans back."
    monkeypatch.setattr(
        gateway_module,
        "detect",
        lambda t, **_: [Span(start=0, end=13, type=E.PERSON, text="Bradley Evans")],
    )
    monkeypatch.setattr(gateway_module, "propagate", lambda t, spans, values: list(spans))
    r = h.chat(text)
    assert r.status_code == 403
    assert h.audit_records()[0]["egress"]["known_values_found"] == 1
    assert h.cloud.received == []


def test_model_name_with_a_date_does_not_trip_the_guard(tmp_path: Path) -> None:
    h = Harness(tmp_path)
    h.app.state.gateway.cloud_model = "some-model-2024-08-06"
    assert h.chat(SAFE_TEXT).status_code == 200


# -- request handling -----------------------------------------------------------------------


def test_streaming_is_rejected(h: Harness) -> None:
    r = h.chat(SAFE_TEXT, stream=True)
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "streaming_not_supported"
    assert h.cloud.received == []


def test_unknown_request_fields_are_not_forwarded(h: Harness) -> None:
    h.chat(SAFE_TEXT, temperature=0.2, user=f"staff with ssn {SSN}", metadata={"note": SSN})
    sent = h.sent()[0]
    assert sent["temperature"] == 0.2
    assert "user" not in sent and "metadata" not in sent
    assert SSN not in json.dumps(sent)


def test_tools_and_non_text_content_are_refused(h: Harness) -> None:
    assert h.chat(SAFE_TEXT, tools=[{"type": "function"}]).status_code == 400
    image = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]
    assert h.chat(image).status_code == 400  # type: ignore[arg-type]
    assert h.chat([{"role": "tool", "content": "x"}]).status_code == 400
    assert h.cloud.received == []


def test_invalid_bodies_get_a_400_that_does_not_echo_the_input(h: Harness) -> None:
    r = h.client.post("/v1/chat/completions", content=b"{not json")
    assert r.status_code == 400
    r = h.client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": 5}]})
    assert r.status_code == 400
    r = h.client.post("/v1/chat/completions", json={"messages": SSN})
    assert r.status_code == 400
    assert SSN not in r.text


def test_cloud_failure_returns_502_and_is_audited(tmp_path: Path) -> None:
    class Broken(MockCloud):
        async def chat(self, body: bytes) -> dict[str, Any]:
            raise CloudError("cloud call failed: ConnectError")

    h = Harness(tmp_path, cloud=Broken())
    r = h.chat(PII_TEXT)
    assert r.status_code == 502
    assert r.json()["error"]["code"] == "cloud_error"
    assert h.audit_records()[0]["outcome"] == "cloud_error"


# -- audit, stats, health -------------------------------------------------------------------


def test_audit_record_has_what_the_spec_asks_for_and_no_raw_values(h: Harness) -> None:
    h.chat(PII_TEXT)
    record = h.audit_records()[0]
    for key in (
        "ts",
        "request_id",
        "route",
        "entities",
        "tokens",
        "value_hmacs",
        "latency_ms",
        "prev_hash",
        "mac",
    ):
        assert key in record
    assert record["route"] == "MASK"
    assert record["entities"] == {"CREDIT_CARD": 1, "EMAIL": 1, "SSN": 1}
    assert len(record["tokens"]) == 3
    assert {v["type"] for v in record["value_hmacs"]} == {"CREDIT_CARD", "EMAIL", "SSN"}
    assert h.audit.value_hmac(SSN) in {v["hmac"] for v in record["value_hmacs"]}
    for stage in ("detect", "mask", "guard", "cloud", "unmask", "total", "local_stages"):
        assert stage in record["latency_ms"]
    text = h.audit.path.read_text(encoding="utf-8")
    for value in (SSN, CARD, EMAIL, "536904399"):
        assert value not in text


def test_every_request_is_audited_and_the_chain_verifies(h: Harness) -> None:
    h.chat(SAFE_TEXT)
    h.chat(PII_TEXT)
    h.chat(SAFE_TEXT, stream=True)
    assert [r["outcome"] for r in h.audit_records()] == [
        "forwarded",
        "forwarded",
        "streaming_not_supported",
    ]
    # Two forwarded requests write a decision and a result each; the rejected one, a result.
    assert [r["event"] for r in h.all_records()] == [
        "decision",
        "result",
        "decision",
        "result",
        "result",
    ]
    assert h.client.get("/audit/verify").json() == {
        "ok": True,
        "records": 5,
        "first_bad_line": None,
        "reason": None,
    }


def test_audit_verify_endpoint_reports_the_first_tampered_record(h: Harness) -> None:
    for _ in range(3):
        h.chat(PII_TEXT)
    lines = h.audit.path.read_bytes().split(b"\n")
    lines[3] = lines[3].replace(b'"route":"MASK"', b'"route":"SAFE"')
    h.audit.path.write_bytes(b"\n".join(lines))
    result = h.client.get("/audit/verify").json()
    assert result["ok"] is False
    assert result["first_bad_line"] == 4


def test_stats_reports_route_counts_and_latency_percentiles(h: Harness) -> None:
    h.chat(SAFE_TEXT)
    h.chat(PII_TEXT)
    h.chat(PII_TEXT)
    stats = h.client.get("/stats").json()
    assert stats["requests"] == 3
    assert stats["routes"]["MASK"]["count"] == 2
    assert stats["routes"]["SAFE"]["share"] == pytest.approx(1 / 3, abs=1e-3)
    assert stats["latency_ms"]["total"]["n"] == 3
    assert stats["latency_ms"]["local_stages"]["p50"] <= stats["latency_ms"]["local_stages"]["p95"]


def test_health_reports_local_model_status(tmp_path: Path) -> None:
    up = Harness(tmp_path / "a").client.get("/health").json()
    assert up["status"] == "ok"
    assert up["local_model"] == {"reachable": True, "model": "fake-local", "model_present": True}
    assert up["cloud"] == "mock"
    down = Harness(tmp_path / "b", local_up=False).client.get("/health").json()
    assert down["local_model"]["reachable"] is False


def test_mock_received_endpoint_shows_what_the_cloud_got(h: Harness) -> None:
    h.chat(PII_TEXT)
    seen = h.client.get("/mock/received").json()
    assert seen["count"] == 1
    assert SSN not in json.dumps(seen)


# -- hardening found in review ----------------------------------------------------------------


def _refuse(record):  # type: ignore[no-untyped-def]
    raise OSError("disk full")


def test_nothing_is_forwarded_when_the_audit_log_cannot_be_written(
    tmp_path: Path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    h = Harness(tmp_path)
    monkeypatch.setattr(h.audit, "append", _refuse)
    for text in (SAFE_TEXT, PII_TEXT):
        r = h.chat(text)
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "audit_unavailable"
    assert h.cloud.received == []


def test_local_only_is_not_answered_when_the_audit_log_cannot_be_written(
    tmp_path: Path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    h = Harness(tmp_path, policy=Policy(local_only={E.SSN}, mask=set(E) - {E.SSN}))
    monkeypatch.setattr(h.audit, "append", _refuse)
    assert h.chat(PII_TEXT).status_code == 503
    assert h.local.calls == []


def test_decision_record_is_on_disk_before_the_cloud_is_called(tmp_path: Path) -> None:
    seen: list[list[str]] = []

    class Spy(MockCloud):
        async def chat(self, body: bytes) -> dict[str, Any]:
            lines = audit_path.read_text(encoding="utf-8").splitlines()
            seen.append([json.loads(line)["event"] for line in lines])
            return await super().chat(body)

    h = Harness(tmp_path, cloud=Spy())
    audit_path = h.audit.path
    h.chat(PII_TEXT)
    assert seen == [["decision"]]


def test_conversation_header_is_never_stored_in_clear(h: Harness) -> None:
    body = {"messages": [{"role": "user", "content": SAFE_TEXT}]}
    r = h.client.post("/v1/chat/completions", json=body, headers={"X-Conversation-Id": SSN})
    assert r.status_code == 200
    assert SSN not in h.audit.path.read_text(encoding="utf-8")
    assert h.audit_records()[0]["conversation"].startswith("c_")


@pytest.mark.parametrize("bad", ["has space", "x" * 129, "semi;colon", "café"])
def test_bad_conversation_header_is_rejected(h: Harness, bad: str) -> None:
    body = {"messages": [{"role": "user", "content": SAFE_TEXT}]}
    r = h.client.post(
        "/v1/chat/completions", json=body, headers={"X-Conversation-Id": bad.encode("utf-8")}
    )
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "invalid_conversation_id"
    assert h.cloud.received == []


def test_a_token_from_another_conversation_is_not_restored(h: Harness) -> None:
    first = {"messages": [{"role": "user", "content": f"SSN {SSN}"}]}
    h.client.post("/v1/chat/completions", json=first, headers={"X-Conversation-Id": "alice"})
    token = TOKEN_RE.findall(h.sent()[0]["messages"][1]["content"])[0]
    probe = {"messages": [{"role": "user", "content": f"What is {token}?"}]}
    r = h.client.post("/v1/chat/completions", json=probe, headers={"X-Conversation-Id": "bob"})
    assert SSN not in r.text


@pytest.mark.parametrize(
    "extra",
    [
        {"temperature": "hot"},
        {"temperature": 9},
        {"max_tokens": 536904399},
        {"max_tokens": "abc"},
        {"n": 100000},
        {"n": True},
        {"stop": [SSN] * 5},
        {"stop": 5},
    ],
)
def test_bad_model_parameters_are_rejected_by_name_only(h: Harness, extra: dict[str, Any]) -> None:
    r = h.chat(SAFE_TEXT, **extra)
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "invalid_param"
    assert SSN not in r.text
    assert h.cloud.received == []


def test_nan_parameter_is_rejected(h: Harness) -> None:
    raw = b'{"messages":[{"role":"user","content":"hi"}],"temperature":NaN}'
    r = h.client.post("/v1/chat/completions", content=raw)
    assert r.status_code == 400
    assert h.cloud.received == []


def test_valid_model_parameters_are_forwarded(h: Harness) -> None:
    h.chat(SAFE_TEXT, temperature=0, top_p=1, max_tokens=4096, n=1, stop=["END"])
    sent = h.sent()[0]
    assert sent["temperature"] == 0
    assert sent["max_tokens"] == 4096
    assert sent["stop"] == ["END"]


def test_text_parts_are_accepted_and_masked(h: Harness) -> None:
    parts = [{"type": "text", "text": f"SSN {SSN}"}, {"type": "text", "text": "thanks"}]
    r = h.chat([{"role": "user", "content": parts}])  # type: ignore[list-item]
    assert r.status_code == 200
    assert SSN not in b"".join(h.cloud.received).decode("utf-8")


def test_broken_text_and_deep_json_get_a_400_not_a_500(h: Harness) -> None:
    lone = b'{"messages":[{"role":"user","content":"\\ud800"}]}'
    assert h.client.post("/v1/chat/completions", content=lone).status_code == 400
    deep = b"[" * 100_000
    assert h.client.post("/v1/chat/completions", content=deep).status_code == 400
    assert h.cloud.received == []


def test_malformed_cloud_reply_is_a_502(tmp_path: Path) -> None:
    class Odd(MockCloud):
        async def chat(self, body: bytes) -> dict[str, Any]:
            return {"choices": [{"message": None}, "x"]}

    r = Harness(tmp_path, cloud=Odd()).chat(PII_TEXT)
    assert r.status_code == 502
    assert SSN not in r.text


def test_unexpected_failure_is_a_plain_500_and_nothing_is_sent(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    h = Harness(tmp_path)

    def explode(text, **_):  # type: ignore[no-untyped-def]
        raise RuntimeError(f"boom while reading {text}")

    monkeypatch.setattr(gateway_module, "detect", explode)
    r = h.chat(PII_TEXT)
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "internal_error"
    assert SSN not in r.text
    assert h.cloud.received == []
    assert h.audit_records()[0]["outcome"] == "internal_error"


def test_framework_errors_use_the_error_shape_and_do_not_echo_input(h: Harness) -> None:
    assert h.client.get("/nope").json()["error"]["code"] == "not_found"
    assert h.client.get("/v1/chat/completions").json()["error"]["code"] == "method_not_allowed"
    r = h.client.get(f"/mock/received?limit={SSN}x")
    assert r.status_code == 400
    assert SSN not in r.text


def test_rejected_requests_are_counted_in_stats(h: Harness) -> None:
    h.chat(SAFE_TEXT, stream=True)
    h.chat(SAFE_TEXT)
    routes = h.client.get("/stats").json()["routes"]
    assert routes["NONE"]["count"] == 1
    assert sum(v["share"] for v in routes.values()) == pytest.approx(1.0)


def test_conversation_key_cannot_be_matched_to_a_value_hmac(h: Harness) -> None:
    """A conversation id equal to a sensitive value must not share that value's HMAC."""
    body = {"messages": [{"role": "user", "content": f"SSN {SSN}"}]}
    h.client.post("/v1/chat/completions", json=body, headers={"X-Conversation-Id": SSN})
    record = h.audit_records()[0]
    key = record["conversation"].removeprefix("c_")
    assert not any(v["hmac"].startswith(key) for v in record["value_hmacs"])


def test_stats_reflect_a_reply_withheld_because_the_result_record_failed(
    tmp_path: Path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    h = Harness(tmp_path)
    real = h.audit.append

    def fail_on_result(record):  # type: ignore[no-untyped-def]
        if record.get("event") == "result":
            raise OSError("disk full")
        return real(record)

    monkeypatch.setattr(h.audit, "append", fail_on_result)
    r = h.chat(PII_TEXT)
    assert r.status_code == 503
    assert SSN not in r.text
    outcomes = h.client.get("/stats").json()["outcomes"]
    assert outcomes == {"forwarded+audit_unavailable": 1}
