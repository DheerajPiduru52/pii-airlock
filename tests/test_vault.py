from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

import pytest

from pii_airlock import vault as vault_module
from pii_airlock.tokens import TOKEN_RE
from pii_airlock.types import EntityType
from pii_airlock.vault import Vault

SSN = "123-45-6789"


class FakeClock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def vault(clock: FakeClock) -> Vault:
    with Vault(ttl_seconds=100, clock=clock) as v:
        yield v


def test_same_value_same_token(vault: Vault) -> None:
    a = vault.token_for("c1", EntityType.SSN, SSN)
    b = vault.token_for("c1", EntityType.SSN, SSN)
    assert a == b
    assert vault.value_for("c1", a) == SSN


def test_different_conversations_isolated(vault: Vault) -> None:
    a = vault.token_for("c1", EntityType.SSN, SSN)
    b = vault.token_for("c2", EntityType.SSN, SSN)
    assert a != b
    assert vault.value_for("c2", a) is None
    assert vault.value_for("c1", b) is None
    assert vault.value_for("c1", a) == SSN


def test_token_format(vault: Vault) -> None:
    token = vault.token_for("c1", EntityType.EMAIL, "a@example.com")
    assert TOKEN_RE.fullmatch(token)


def test_unknown_token(vault: Vault) -> None:
    assert vault.value_for("c1", "<SSN_000000>") is None


def test_expiry_and_new_token(vault: Vault, clock: FakeClock) -> None:
    token = vault.token_for("c1", EntityType.SSN, SSN)
    clock.now += 101
    assert vault.value_for("c1", token) is None
    assert vault.tokens("c1") == []
    assert vault.purge_expired() == 1
    assert vault.purge_expired() == 0
    new = vault.token_for("c1", EntityType.SSN, SSN)
    assert vault.value_for("c1", new) == SSN


def test_expired_row_replaced_without_purge(vault: Vault, clock: FakeClock) -> None:
    vault.token_for("c1", EntityType.SSN, SSN)
    clock.now += 101
    new = vault.token_for("c1", EntityType.SSN, SSN)
    assert vault.tokens("c1") == [new]
    assert vault.value_for("c1", new) == SSN


def test_expiry_refreshed_on_reuse(vault: Vault, clock: FakeClock) -> None:
    token = vault.token_for("c1", EntityType.SSN, SSN)
    clock.now += 60
    assert vault.token_for("c1", EntityType.SSN, SSN) == token
    clock.now += 60  # 120 after creation, 60 after refresh
    assert vault.value_for("c1", token) == SSN
    clock.now += 41
    assert vault.value_for("c1", token) is None


def test_delete_conversation(vault: Vault) -> None:
    vault.token_for("c1", EntityType.SSN, SSN)
    vault.token_for("c1", EntityType.EMAIL, "a@example.com")
    other = vault.token_for("c2", EntityType.SSN, SSN)
    assert vault.delete_conversation("c1") == 2
    assert vault.tokens("c1") == []
    assert vault.delete_conversation("c1") == 0
    assert vault.value_for("c2", other) == SSN


def test_persistence_across_reopen(tmp_path: Path, clock: FakeClock) -> None:
    path = tmp_path / "sub" / "vault.db"
    with Vault(path, ttl_seconds=100, clock=clock) as v:
        token = v.token_for("c1", EntityType.SSN, SSN)
    with Vault(path, ttl_seconds=100, clock=clock) as v:
        assert v.value_for("c1", token) == SSN
        assert v.token_for("c1", EntityType.SSN, SSN) == token


def test_collision_retry(vault: Vault, monkeypatch: pytest.MonkeyPatch) -> None:
    first = vault.token_for("c1", EntityType.SSN, SSN)
    candidates = iter([first, first, "<SSN_abcdef>"])
    monkeypatch.setattr(vault_module, "new_token", lambda _t: next(candidates))
    second = vault.token_for("c1", EntityType.SSN, "987-65-4321")
    assert second == "<SSN_abcdef>"
    assert vault.value_for("c1", first) == SSN
    assert vault.value_for("c1", second) == "987-65-4321"


def test_tokens_returns_no_values(vault: Vault) -> None:
    token = vault.token_for("c1", EntityType.SSN, SSN)
    result = vault.tokens("c1")
    assert result == [token]
    assert all(SSN not in t for t in result)
    assert vault.tokens("other") == []


def test_repr_has_no_values(vault: Vault) -> None:
    vault.token_for("c1", EntityType.SSN, SSN)
    assert SSN not in repr(vault)
    assert SSN not in str(vault)


def test_expired_rows_of_other_conversations_physically_removed(
    tmp_path: Path, clock: FakeClock
) -> None:
    path = tmp_path / "vault.db"
    with Vault(path, ttl_seconds=100, clock=clock) as v:
        v.token_for("old", EntityType.SSN, SSN)
        clock.now += 101
        v.token_for("new", EntityType.EMAIL, "a@example.com")
        raw = sqlite3.connect(path)
        try:
            rows = raw.execute("SELECT conversation_id FROM tokens").fetchall()
        finally:
            raw.close()
        assert rows == [("new",)]


def test_concurrent_instances_share_one_file(tmp_path: Path) -> None:
    path = tmp_path / "vault.db"
    vaults = [Vault(path), Vault(path)]
    shared: list[set[str]] = [set() for _ in range(4)]
    errors: list[BaseException] = []

    def work(i: int) -> None:
        v = vaults[i % 2]
        try:
            for n in range(40):
                shared[i].add(v.token_for("c1", EntityType.SSN, SSN))
                v.token_for("c1", EntityType.EMAIL, f"user{i}-{n}@example.com")
                v.token_for("c1", EntityType.EMAIL, f"common{n}@example.com")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    try:
        assert not errors
        assert len(set().union(*shared)) == 1
        assert len(vaults[0].tokens("c1")) == 1 + 4 * 40 + 40
    finally:
        for v in vaults:
            v.close()
