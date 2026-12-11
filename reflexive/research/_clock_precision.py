"""Precision gate for research clocks stored in Python datetime.

Native event streams can carry nanoseconds. These legacy modeled ledgers
use microseconds; never silently truncate a source clock or imply native
execution evidence. A nanosecond-capable ledger requires a separate contract.
"""
from __future__ import annotations

import re

_SUBMICROSECOND = re.compile(r"[.,][0-9]{7,}")
_FRACTIONAL_OFFSET = re.compile(r"[+-][0-9]{2}(?::?[0-9]{2}){0,2}[.,][0-9]+\Z")


def require_microsecond_clock(value: object) -> None:
    """Reject nonliteral strings and unsupported clock or offset precision."""
    if type(value) is not str:
        raise ValueError("clock requires a literal offset-aware string")
    if _SUBMICROSECOND.search(value):
        raise ValueError("clock precision exceeds supported microseconds")
    if _FRACTIONAL_OFFSET.search(value):
        raise ValueError("fractional UTC offset precision is unsupported")
