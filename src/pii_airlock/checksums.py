"""Checksum helpers shared by the dataset generator and the detectors."""

from __future__ import annotations


def luhn_valid(number: str) -> bool:
    """True if the digit string passes the Luhn check."""
    digits = [int(c) for c in number if c.isdigit()]
    if len(digits) < 2:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def luhn_check_digit(partial: str) -> str:
    """Digit to append to `partial` so the result passes the Luhn check."""
    for d in "0123456789":
        if luhn_valid(partial + d):
            return d
    raise ValueError("unreachable: a Luhn check digit always exists")


_ABA_WEIGHTS = (3, 7, 1, 3, 7, 1, 3, 7, 1)


def aba_valid(number: str) -> bool:
    """True if a 9-digit string passes the ABA routing number checksum."""
    if len(number) != 9 or not number.isdigit():
        return False
    return sum(int(d) * w for d, w in zip(number, _ABA_WEIGHTS, strict=True)) % 10 == 0


def aba_check_digit(first_eight: str) -> str:
    """Ninth digit that makes `first_eight` a valid ABA routing number."""
    if len(first_eight) != 8 or not first_eight.isdigit():
        raise ValueError("need exactly eight digits")
    partial = sum(int(d) * w for d, w in zip(first_eight, _ABA_WEIGHTS, strict=False))
    return str((10 - partial % 10) % 10)
