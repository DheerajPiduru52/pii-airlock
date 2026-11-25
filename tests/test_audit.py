from __future__ import annotations

import threading
from pathlib import Path

import pytest

from pii_airlock import audit
from pii_airlock.audit import (
    GENESIS,
    AuditError,
    AuditLog,
    canonical,
    load_or_create_key,
    verify_chain,
)
from pii_airlock.config import Settings

KEY = b"test-key"


def make_log(tmp_path: Path, n: int = 5) -> tuple[AuditLog, Path]:
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path, KEY, clock=lambda: 1_700_000_000.123)
    for i in range(n):
        log.append({"event": "mask", "i": i})
    return log, path


def read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def write_lines(path: Path, lines: list[str]) -> None:
    path.write_bytes("".join(line + "\n" for line in lines).encode("utf-8"))


def test_chain_verifies(tmp_path: Path) -> None:
    _, path = make_log(tmp_path)
    result = verify_chain(path, KEY)
    assert result.ok
    assert result.records == 5
    assert result.first_bad_line is None


def test_record_fields(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "a.jsonl", KEY, clock=lambda: 1_700_000_000.123)
    first = log.append({"event": "x"})
    second = log.append({"event": "y"})
    assert first["seq"] == 1
    assert second["seq"] == 2
    assert first["ts"] == "2023-11-14T22:13:20.123Z"
    assert first["prev_hash"] == GENESIS
    assert second["prev_hash"] != GENESIS
    assert len(first["mac"]) == 64


def test_edit_middle_line_detected(tmp_path: Path) -> None:
    _, path = make_log(tmp_path)
    lines = read_lines(path)
    lines[2] = lines[2].replace('"i":2', '"i":99')
    write_lines(path, lines)
    result = verify_chain(path, KEY)
    assert not result.ok
    assert result.first_bad_line == 3
    assert result.reason == "mac mismatch"
    assert result.records == 2


def test_deleting_middle_line_detected(tmp_path: Path) -> None:
    _, path = make_log(tmp_path)
    lines = read_lines(path)
    del lines[1]
    write_lines(path, lines)
    result = verify_chain(path, KEY)
    assert not result.ok
    assert result.first_bad_line == 2
    assert result.reason == "sequence gap"


def test_swapping_lines_detected(tmp_path: Path) -> None:
    _, path = make_log(tmp_path)
    lines = read_lines(path)
    lines[1], lines[2] = lines[2], lines[1]
    write_lines(path, lines)
    result = verify_chain(path, KEY)
    assert not result.ok
    assert result.first_bad_line == 2


def test_forged_line_without_valid_mac_detected(tmp_path: Path) -> None:
    _, path = make_log(tmp_path, 3)
    lines = read_lines(path)
    forged = {
        "event": "forged",
        "seq": 4,
        "ts": "2023-11-14T22:13:20.123Z",
        "prev_hash": audit._sha256(lines[-1]),
        "mac": "0" * 64,
    }
    write_lines(path, [*lines, canonical(forged)])
    result = verify_chain(path, KEY)
    assert not result.ok
    assert result.first_bad_line == 4
    assert result.reason == "mac mismatch"


def test_wrong_key_fails_at_line_one(tmp_path: Path) -> None:
    _, path = make_log(tmp_path)
    result = verify_chain(path, b"other-key")
    assert not result.ok
    assert result.first_bad_line == 1
    assert result.records == 0


def test_reopen_continues_chain(tmp_path: Path) -> None:
    _, path = make_log(tmp_path, 3)
    reopened = AuditLog(path, KEY)
    rec = reopened.append({"event": "after-restart"})
    assert rec["seq"] == 4
    result = verify_chain(path, KEY)
    assert result.ok
    assert result.records == 4


def test_concurrent_appends(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path, KEY)

    def work(t: int) -> None:
        for i in range(25):
            log.append({"thread": t, "i": i})

    threads = [threading.Thread(target=work, args=(t,)) for t in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    result = verify_chain(path, KEY)
    assert result.ok
    assert result.records == 200


def test_garbage_line_reports_invalid_json(tmp_path: Path) -> None:
    _, path = make_log(tmp_path, 2)
    write_lines(path, [*read_lines(path), "not json at all"])
    result = verify_chain(path, KEY)
    assert not result.ok
    assert result.first_bad_line == 3
    assert result.reason == "invalid JSON"
    assert result.records == 2


def test_empty_or_missing_file_is_ok(tmp_path: Path) -> None:
    missing = verify_chain(tmp_path / "nope.jsonl", KEY)
    assert missing.ok
    assert missing.records == 0
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    assert verify_chain(empty, KEY).ok


@pytest.mark.parametrize("reserved", ["seq", "ts", "prev_hash", "mac"])
def test_append_rejects_reserved_keys(tmp_path: Path, reserved: str) -> None:
    log = AuditLog(tmp_path / "a.jsonl", KEY)
    with pytest.raises(ValueError):
        log.append({reserved: "x"})


def test_value_hmac(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "a.jsonl", KEY)
    other = AuditLog(tmp_path / "b.jsonl", b"different")
    assert log.value_hmac("secret") == log.value_hmac("secret")
    assert log.value_hmac("secret") != other.value_hmac("secret")
    assert log.value_hmac("secret") != "secret"
    assert "test-key" not in repr(log)


def test_main_verify(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit, "load_or_create_key", lambda settings: KEY)
    _, path = make_log(tmp_path)
    assert audit.main(["verify", "--path", str(path)]) == 0
    lines = read_lines(path)
    lines[1] = lines[1].replace('"i":1', '"i":7')
    write_lines(path, lines)
    assert audit.main(["verify", "--path", str(path)]) == 1


def test_truncating_the_tail_is_not_detected_known_limitation(tmp_path: Path) -> None:
    _, path = make_log(tmp_path, 4)
    write_lines(path, read_lines(path)[:-1])
    result = verify_chain(path, KEY)
    assert result.ok
    assert result.records == 3


def test_emptying_the_whole_file_is_not_detected_known_limitation(tmp_path: Path) -> None:
    _, path = make_log(tmp_path, 4)
    path.write_bytes(b"")
    result = verify_chain(path, KEY)
    assert result.ok
    assert result.records == 0


def test_two_instances_on_one_file_break_the_chain_known_limitation(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    first = AuditLog(path, KEY)
    second = AuditLog(path, KEY)
    first.append({"event": "a"})
    second.append({"event": "b"})
    result = verify_chain(path, KEY)
    assert not result.ok
    assert result.first_bad_line == 2
    assert result.reason == "sequence gap"


def test_empty_key_rejected(tmp_path: Path) -> None:
    with pytest.raises(AuditError):
        AuditLog(tmp_path / "a.jsonl", b"")


def test_key_file_empty_raises(tmp_path: Path) -> None:
    settings = Settings(audit_path=tmp_path / "audit.jsonl", audit_hmac_key="")
    (tmp_path / "audit.key").write_text("  \n", encoding="utf-8")
    with pytest.raises(AuditError, match="audit key file is empty"):
        load_or_create_key(settings)


def test_missing_key_for_existing_log_raises(tmp_path: Path) -> None:
    _, path = make_log(tmp_path, 2)
    settings = Settings(audit_path=path, audit_hmac_key="")
    with pytest.raises(AuditError, match="audit key is missing for an existing log"):
        load_or_create_key(settings)
    assert not path.with_suffix(".key").exists()


def test_key_is_created_once_and_reused(tmp_path: Path) -> None:
    settings = Settings(audit_path=tmp_path / "sub" / "audit.jsonl", audit_hmac_key="")
    key = load_or_create_key(settings)
    assert len(key) == 64
    assert load_or_create_key(settings) == key


def test_explicit_key_wins(tmp_path: Path) -> None:
    settings = Settings(audit_path=tmp_path / "audit.jsonl", audit_hmac_key="explicit")
    assert load_or_create_key(settings) == b"explicit"
    assert not (tmp_path / "audit.key").exists()


@pytest.mark.parametrize("tail", [b'{"seq":3,"ev', b'{"seq":3}'])
def test_partial_last_record_rejected_on_open(tmp_path: Path, tail: bytes) -> None:
    _, path = make_log(tmp_path, 2)
    with path.open("ab") as fh:
        fh.write(tail)
    with pytest.raises(AuditError, match="partial record"):
        AuditLog(path, KEY)


def test_unparseable_terminated_last_line_rejected_on_open(tmp_path: Path) -> None:
    _, path = make_log(tmp_path, 2)
    with path.open("ab") as fh:
        fh.write(b"garbage\n")
    with pytest.raises(AuditError, match="partial record"):
        AuditLog(path, KEY)


def test_failed_write_does_not_advance_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log, path = make_log(tmp_path, 2)
    real_open = Path.open
    calls = {"n": 0}

    def flaky(self: Path, *args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        if self == path and args and args[0] == "ab" and calls["n"] == 0:
            calls["n"] += 1
            raise OSError("disk full")
        return real_open(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "open", flaky)
    with pytest.raises(AuditError) as info:
        log.append({"event": "lost"})
    assert isinstance(info.value.__cause__, OSError)
    rec = log.append({"event": "kept"})
    assert rec["seq"] == 3
    result = log.verify()
    assert result.ok
    assert result.records == 3
