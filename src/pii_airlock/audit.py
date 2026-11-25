"""Tamper-evident, append-only JSONL audit log.

Each line carries a sequence number, a timestamp, the SHA-256 of the previous line and an
HMAC over the record. Raw sensitive values are never written; callers pass HMACs
(see `AuditLog.value_hmac`).

Limits
------
- Single process only: two `AuditLog` instances on one file produce a sequence gap.
- Truncating the tail, or deleting or emptying the whole file, is not detectable without an
  external anchor (for example periodically publishing the latest line hash elsewhere).
- Anyone holding the key can forge the log, and can brute-force the HMACs of low-entropy
  values such as SSNs. Keep the key away from the log: set AUDIT_HMAC_KEY from a secret store
  rather than relying on the key file next to the log.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import secrets
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pii_airlock.config import Settings, get_settings

GENESIS = "0" * 64
_RESERVED = ("seq", "ts", "prev_hash", "mac")


def canonical(record: dict[str, Any]) -> str:
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(line: str) -> str:
    return hashlib.sha256(line.encode("utf-8")).hexdigest()


def _mac(record: dict[str, Any], key: bytes) -> str:
    body = {k: v for k, v in record.items() if k != "mac"}
    return hmac.new(key, canonical(body).encode("utf-8"), hashlib.sha256).hexdigest()


class AuditError(RuntimeError):
    """The audit log or its key is unusable; fail closed rather than write a bad chain."""


class AuditLog:
    def __init__(self, path: Path, key: bytes, clock: Callable[[], float] = time.time) -> None:
        if not key:
            raise AuditError("audit key is empty")
        self.path = path
        self._key = key
        self._clock = clock
        self._lock = threading.Lock()
        self._seq = 0
        self._last_hash = GENESIS
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            last_raw: str | None = None
            count = 0
            with path.open("r", encoding="utf-8", newline="\n") as fh:
                for raw in fh:
                    last_raw = raw
                    count += 1
            if last_raw is not None:
                last = last_raw.rstrip("\n")
                partial = not last_raw.endswith("\n")
                if not partial:
                    try:
                        json.loads(last)
                    except ValueError:
                        partial = True
                if partial:
                    raise AuditError(
                        "audit log ends with a partial record; repair it before appending"
                    )
                self._seq = count
                self._last_hash = _sha256(last)

    def __repr__(self) -> str:
        return f"AuditLog(path={self.path!r})"

    def verify(self) -> VerifyResult:
        """Check this log's whole chain with its own key."""
        return verify_chain(self.path, self._key)

    def value_hmac(self, value: str) -> str:
        return hmac.new(self._key, value.encode("utf-8"), hashlib.sha256).hexdigest()

    def append(self, record: dict[str, Any]) -> dict[str, Any]:
        clash = [k for k in _RESERVED if k in record]
        if clash:
            raise ValueError(f"reserved keys not allowed: {', '.join(clash)}")
        with self._lock:
            ts = datetime.fromtimestamp(self._clock(), tz=UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")
            full: dict[str, Any] = dict(record)
            full["seq"] = self._seq + 1
            full["ts"] = ts[:-3] + "Z"
            full["prev_hash"] = self._last_hash
            full["mac"] = _mac(full, self._key)
            line = canonical(full)
            try:
                with self.path.open("ab") as fh:
                    fh.write((line + "\n").encode("utf-8"))
                    fh.flush()
                    os.fsync(fh.fileno())
            except OSError as exc:
                raise AuditError(f"failed to write audit record: {exc}") from exc
            self._seq += 1
            self._last_hash = _sha256(line)
            return full


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    records: int
    first_bad_line: int | None
    reason: str | None


def verify_chain(path: Path, key: bytes) -> VerifyResult:
    if not path.exists():
        return VerifyResult(True, 0, None, None)
    prev = GENESIS
    n = 0

    def bad(reason: str) -> VerifyResult:
        return VerifyResult(False, n - 1, n, reason)

    with path.open("r", encoding="utf-8", newline="\n") as fh:
        for raw in fh:
            n += 1
            line = raw.rstrip("\n")
            try:
                rec = json.loads(line)
            except ValueError:
                return bad("invalid JSON")
            if not isinstance(rec, dict):
                return bad("invalid JSON")
            if rec.get("seq") != n:
                return bad("sequence gap")
            if rec.get("prev_hash") != prev:
                return bad("prev_hash mismatch")
            mac = rec.get("mac")
            if not isinstance(mac, str) or not hmac.compare_digest(
                mac.encode("utf-8"), _mac(rec, key).encode("utf-8")
            ):
                return bad("mac mismatch")
            if canonical(rec) != line:
                return bad("not canonical")
            prev = _sha256(line)
    return VerifyResult(True, n, None, None)


def load_or_create_key(settings: Settings) -> bytes:
    if settings.audit_hmac_key:
        return settings.audit_hmac_key.encode("utf-8")
    key_path = settings.audit_path.with_suffix(".key")
    if key_path.exists():
        existing = key_path.read_text(encoding="utf-8").strip()
        if not existing:
            raise AuditError("audit key file is empty")
        return existing.encode("utf-8")
    log_path = settings.audit_path
    if log_path.exists() and log_path.stat().st_size > 0:
        raise AuditError("audit key is missing for an existing log")
    key_path.parent.mkdir(parents=True, exist_ok=True)
    text = secrets.token_bytes(32).hex()
    fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    return text.encode("utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="airlock-audit")
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser("verify", help="verify the audit log hash chain")
    verify.add_argument("--path", type=Path, default=None)
    args = parser.parse_args(argv)

    settings = get_settings()
    path: Path = args.path if args.path is not None else settings.audit_path
    result = verify_chain(path, load_or_create_key(settings))
    if result.ok:
        print(f"OK: {result.records} records, chain intact")
        return 0
    print(
        f"TAMPERED at line {result.first_bad_line}: {result.reason} "
        f"({result.records} records verified before it)"
    )
    return 1


def cli() -> None:
    sys.exit(main())


if __name__ == "__main__":
    sys.exit(main())
