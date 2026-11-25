"""The HTTP API. OpenAI-compatible, so a client adopts the gateway by changing one base URL.

    uv run airlock-serve          # http://127.0.0.1:8088

Non-streaming only.
"""

from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from .audit import AuditLog, load_or_create_key
from .cloud import CloudClient, HttpCloudClient, MockCloud
from .config import Settings, get_settings
from .gateway import ChatRequest, Gateway, GatewayError
from .local import LocalModel
from .policy import Policy, load_policy
from .vault import Vault


def _error(
    status: int, code: str, message: str, headers: dict[str, str] | None = None
) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "type": "airlock_error", "code": code}},
        headers=headers,
    )


def create_app(
    settings: Settings | None = None,
    *,
    cloud: CloudClient | None = None,
    vault: Vault | None = None,
    audit: AuditLog | None = None,
    policy: Policy | None = None,
    local: LocalModel | None = None,
) -> FastAPI:
    """Build the app. Every dependency can be injected, which is how the tests run it."""
    settings = settings or get_settings()
    audit = audit or AuditLog(settings.audit_path, load_or_create_key(settings))
    if cloud is None:
        cloud = (
            HttpCloudClient(
                settings.cloud_base_url, settings.cloud_api_key, settings.cloud_timeout_seconds
            )
            if settings.cloud_base_url
            else MockCloud()
        )
    local = local or LocalModel(
        settings.local_base_url, settings.local_model, settings.local_timeout_seconds
    )
    gateway = Gateway(
        policy=policy or load_policy(settings.policy_path),
        vault=vault or Vault(settings.vault_path, settings.vault_ttl_seconds),
        audit=audit,
        cloud=cloud,
        cloud_model=settings.cloud_model or "mock",
        local=local,
    )

    app = FastAPI(title="PII Airlock", version="0.1.0", docs_url=None, redoc_url=None)
    app.state.gateway = gateway

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> JSONResponse:
        try:
            chat = ChatRequest.model_validate(json.loads(await request.body()))
        except ValidationError as exc:
            # Report where the problem is, never the offending input (it may be sensitive).
            where = sorted({".".join(str(p) for p in e["loc"]) for e in exc.errors()})
            return _error(400, "invalid_request", f"invalid request body at: {', '.join(where)}")
        except (ValueError, UnicodeDecodeError, RecursionError):
            return _error(400, "invalid_request", "request body is not valid JSON")
        try:
            result = await gateway.handle(chat, request.headers.get("x-conversation-id"))
        except GatewayError as exc:
            headers = {"X-Airlock-Route": exc.route.value} if exc.route else None
            return _error(exc.status, exc.code, exc.message, headers)
        return JSONResponse(
            content=result.body,
            headers={
                "X-Airlock-Route": result.route.value,
                "X-Airlock-Request-Id": result.request_id,
            },
        )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "local_model": await local.status(),
            "cloud": cloud.name,
            "dates_policy": gateway.policy.dates,
        }

    @app.get("/audit/verify")
    def audit_verify() -> dict[str, Any]:  # sync on purpose: runs in the thread pool
        result = audit.verify()
        return {
            "ok": result.ok,
            "records": result.records,
            "first_bad_line": result.first_bad_line,
            "reason": result.reason,
        }

    @app.get("/stats")
    async def stats() -> dict[str, Any]:
        return gateway.stats.snapshot()

    if isinstance(cloud, MockCloud):
        mock = cloud

        @app.get("/mock/received")
        async def mock_received(limit: int = 5) -> dict[str, Any]:
            """What the mock cloud was actually sent (most recent last). Demo aid only."""
            recent = mock.received[-max(1, min(limit, 50)) :]
            return {"count": len(mock.received), "recent": [json.loads(b) for b in recent]}

    # Framework errors use the same error shape and never echo the caller's input.
    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        codes = {404: "not_found", 405: "method_not_allowed"}
        code = codes.get(exc.status_code, "http_error")
        return _error(exc.status_code, code, code.replace("_", " "))

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        where = sorted({".".join(str(p) for p in e["loc"]) for e in exc.errors()})
        return _error(400, "invalid_request", f"invalid request at: {', '.join(where)}")

    return app


def serve() -> None:
    import uvicorn

    settings = get_settings()
    if not settings.cloud_base_url:
        print(
            "WARNING: CLOUD_BASE_URL is not set, so the built-in MOCK cloud is answering. "
            "Set CLOUD_BASE_URL, CLOUD_API_KEY and CLOUD_MODEL in .env to use a real provider."
        )
    print("NOTE: this API has no authentication. Keep it bound to a trusted interface.")
    uvicorn.run("pii_airlock.app:create_app", factory=True, host=settings.host, port=settings.port)
