"""SQLite-backed map from placeholder tokens to the raw values they replace.

Raw values are only ever written to the database and returned from `value_for`. They are never
logged and never appear in `repr` or in exception messages.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import TracebackType

from .tokens import new_token
from .types import EntityType

_MAX_TOKEN_ATTEMPTS = 20

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tokens (
    conversation_id TEXT NOT NULL,
    token TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    value TEXT NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    PRIMARY KEY (conversation_id, token),
    UNIQUE (conversation_id, entity_type, value)
)
"""


class Vault:
    def __init__(
        self,
        path: str | Path = ":memory:",
        ttl_seconds: int = 86400,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._ttl = ttl_seconds
        self._clock = clock
        self._lock = threading.Lock()
        in_memory = str(path) == ":memory:"
        if not in_memory:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._path = str(path)
        self._conn = sqlite3.connect(
            self._path, check_same_thread=False, timeout=30, isolation_level=None
        )
        with self._lock:
            self._conn.execute("PRAGMA secure_delete=ON")
            if not in_memory:
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(_SCHEMA)

    def __repr__(self) -> str:
        return f"Vault(path={self._path!r}, ttl_seconds={self._ttl})"

    def __enter__(self) -> Vault:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        """Hold the lock and run one immediate (write-locking) transaction."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")

    def token_for(self, conversation_id: str, entity_type: EntityType, value: str) -> str:
        """The token for this value in this conversation, creating one if needed."""
        select = (
            "SELECT token FROM tokens WHERE conversation_id = ? AND entity_type = ? AND value = ?"
        )
        key = (conversation_id, entity_type.value, value)
        with self._write() as conn:
            now = self._clock()
            expires_at = now + self._ttl
            # Expired raw values must not linger on disk, in any conversation.
            conn.execute("DELETE FROM tokens WHERE expires_at <= ?", (now,))
            for _ in range(_MAX_TOKEN_ATTEMPTS):
                row = conn.execute(select, key).fetchone()
                if row is not None:
                    conn.execute(
                        "UPDATE tokens SET expires_at = ? WHERE conversation_id = ? AND token = ?",
                        (expires_at, conversation_id, row[0]),
                    )
                    return str(row[0])
                token = new_token(entity_type)
                try:
                    conn.execute(
                        "INSERT INTO tokens "
                        "(conversation_id, token, entity_type, value, created_at, expires_at) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (conversation_id, token, entity_type.value, value, now, expires_at),
                    )
                except sqlite3.IntegrityError:
                    # Token collision: retry. A value conflict is caught by the re-select.
                    continue
                return token
        raise RuntimeError("could not allocate a unique token")

    def value_for(self, conversation_id: str, token: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM tokens "
                "WHERE conversation_id = ? AND token = ? AND expires_at > ?",
                (conversation_id, token, self._clock()),
            ).fetchone()
        return None if row is None else str(row[0])

    def tokens(self, conversation_id: str) -> list[str]:
        """Unexpired tokens for a conversation. Never returns the values."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT token FROM tokens WHERE conversation_id = ? AND expires_at > ? "
                "ORDER BY created_at, token",
                (conversation_id, self._clock()),
            ).fetchall()
        return [str(r[0]) for r in rows]

    def purge_expired(self) -> int:
        with self._write() as conn:
            return conn.execute(
                "DELETE FROM tokens WHERE expires_at <= ?", (self._clock(),)
            ).rowcount

    def delete_conversation(self, conversation_id: str) -> int:
        with self._write() as conn:
            return conn.execute(
                "DELETE FROM tokens WHERE conversation_id = ?", (conversation_id,)
            ).rowcount

    def close(self) -> None:
        with self._lock:
            self._conn.close()
