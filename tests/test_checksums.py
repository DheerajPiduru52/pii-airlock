from pii_airlock.checksums import aba_check_digit, aba_valid, luhn_check_digit, luhn_valid


def test_luhn_known_values() -> None:
    assert luhn_valid("4539578763621486")
    assert luhn_valid("4539 5787 6362 1486")
    assert not luhn_valid("4539578763621487")
    assert not luhn_valid("1")


def test_luhn_check_digit_round_trip() -> None:
    assert luhn_check_digit("453957876362148") == "6"


def test_aba_known_values() -> None:
    assert aba_valid("021000021")  # a published, valid routing number format example
    assert not aba_valid("021000022")
    assert not aba_valid("12345")


def test_aba_check_digit_round_trip() -> None:
    assert aba_check_digit("02100002") == "1"
