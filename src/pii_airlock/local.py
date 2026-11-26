"""Client for the local model, served by Ollama through its OpenAI-compatible endpoint."""

from __future__ import annotations

from typing import Any

import httpx


class LocalModelError(RuntimeError):
    """The local model is down, timed out, or returned something unusable."""


class LocalModel:
    def __init__(self, base_url: str, model: str, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    async def status(self) -> dict[str, Any]:
        """Whether the server answers and whether the configured model is installed."""
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                response = await client.get(f"{self.base_url}/models")
                response.raise_for_status()
                names = [m.get("id") for m in response.json().get("data", [])]
        except (httpx.HTTPError, ValueError):
            return {"reachable": False, "model": self.model, "model_present": False}
        return {"reachable": True, "model": self.model, "model_present": self.model in names}

    async def chat(self, messages: list[dict[str, Any]], **params: Any) -> dict[str, Any]:
        body = {"model": self.model, "messages": messages, "stream": False, **params}
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(f"{self.base_url}/chat/completions", json=body)
                response.raise_for_status()
                data = response.json()
        except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
            raise LocalModelError(f"local model call failed: {type(exc).__name__}") from exc
        if not isinstance(data, dict) or not data.get("choices"):
            raise LocalModelError("local model reply has no choices")
        return data
