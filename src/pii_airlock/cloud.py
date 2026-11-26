"""Cloud model clients: a real OpenAI-compatible one and a built-in mock.

Both take the exact request body as bytes. The egress guard inspects those same bytes just
before the call, so what is checked is what is sent.
"""

from __future__ import annotations

import json
import time
from typing import Any, Literal, Protocol

import httpx

from .tokens import TOKEN_RE


class CloudError(RuntimeError):
    """The cloud model could not be reached or returned an unusable answer."""


class CloudClient(Protocol):
    name: str

    async def chat(self, body: bytes) -> dict[str, Any]: ...


class HttpCloudClient:
    """Any OpenAI-compatible chat API. Switching provider only means changing .env."""

    name = "http"

    def __init__(self, base_url: str, api_key: str, timeout: float = 60.0) -> None:
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        self._timeout = timeout

    async def chat(self, body: bytes) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(self._url, content=body, headers=self._headers)
                response.raise_for_status()
                data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            # Never include the request body in the error: it may hold masked user text.
            raise CloudError(f"cloud call failed: {type(exc).__name__}") from exc
        if not isinstance(data, dict) or not data.get("choices"):
            raise CloudError("cloud reply has no choices")
        return data


class MockCloud:
    """Stands in for the cloud. Records exactly what it receives and answers with a canned
    reply that repeats the tokens it was sent. Used by tests, the check script and the leak
    measurement, so none of them needs an API key.

    `behaviour` simulates a cloud model that mishandles tokens:
      echo    repeats every token exactly (default)
      drop    leaves the tokens out of its reply
      mangle  lower-cases the tokens
      mirror  sends the last user message straight back, tokens and all (used to check
              that a masked message is restored exactly)
    """

    name = "mock"

    def __init__(self, behaviour: Literal["echo", "drop", "mangle", "mirror"] = "echo") -> None:
        self.behaviour = behaviour
        self.received: list[bytes] = []

    async def chat(self, body: bytes) -> dict[str, Any]:
        self.received.append(body)
        payload = json.loads(body)
        tokens: list[str] = []
        for message in payload.get("messages", []):
            if message.get("role") == "system":
                continue  # the token instruction contains example tokens; they are not data
            for match in TOKEN_RE.finditer(str(message.get("content", ""))):
                if match.group(0) not in tokens:
                    tokens.append(match.group(0))
        if self.behaviour == "mirror":
            users = [m for m in payload.get("messages", []) if m.get("role") == "user"]
            content = str(users[-1].get("content", "")) if users else ""
        elif self.behaviour == "drop" or not tokens:
            content = "Mock cloud reply. No placeholders to repeat."
        else:
            shown = [t.lower() for t in tokens] if self.behaviour == "mangle" else tokens
            content = "Mock cloud reply. Placeholders received: " + ", ".join(shown) + "."
        return {
            "id": f"mock-{len(self.received):06d}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": payload.get("model", "mock"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    def received_text(self) -> list[str]:
        """Every string the mock has been sent, decoded, for leak checks."""
        out: list[str] = []
        for body in self.received:
            out.extend(_strings(json.loads(body)))
        return out


def _strings(node: Any) -> list[str]:
    if isinstance(node, str):
        return [node]
    if isinstance(node, dict):
        return [s for k, v in node.items() for s in ([str(k)] + _strings(v))]
    if isinstance(node, list):
        return [s for item in node for s in _strings(item)]
    if isinstance(node, bool) or node is None:
        return []
    return [str(node)]  # numbers: a bare 9-digit number is still a leak


def payload_strings(body: bytes) -> list[str]:
    """Every key, string and number in a JSON request body, for the egress guard.

    The top-level "model" value is skipped: it comes from the gateway's own configuration,
    never from the user, and model names often contain dates (for example "...-2024-08-06").
    """
    payload = json.loads(body)
    if isinstance(payload, dict):
        payload = {k: v for k, v in payload.items() if k != "model"}
    return _strings(payload)
