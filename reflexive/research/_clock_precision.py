"""Precision gate for research clocks stored in Python datetime.

Native event streams can carry nanoseconds. These legacy modeled ledgers
use microseconds; never silently truncate a source clock or imply native
execution evidence. A nanosecond-capable ledger requires a separate contract.
"""
from __future__ import annotations

import re

_FRACTIONAL_OFFSET = re.compile(r"[+-][0-9]{2}(?::?[0-9]{2}){0,2}[.,][0-9]+\Z")


def require_microsecond_clock(value: object) -> None:
    """Reject nonliteral strings and unsupported clock or offset precision."""
    if type(value) is not str:
        raise ValueError("clock requires a literal offset-aware string")
    if "Z" in value[:-1]:
        raise ValueError("clock contains embedded Z")
    time_part = value.split("T", 1)[-1]
    for separator in (".", ","):
        if separator not in time_part:
            continue
        fraction = time_part.split(separator, 1)[1]
        digits = []
        for character in fraction:
            if not character.isdigit():
                break
            digits.append(character)
        if len(digits) > 6:
            raise ValueError("clock precision exceeds supported microseconds")
    if _FRACTIONAL_OFFSET.search(value):
        raise ValueError("fractional UTC offset precision is unsupported")
