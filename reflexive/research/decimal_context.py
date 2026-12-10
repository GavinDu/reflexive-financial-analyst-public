"""Deterministic Decimal arithmetic for model-only research ledgers."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from decimal import ROUND_HALF_EVEN, Context, localcontext


@contextmanager
def decimal_context(*, precision: int = 128) -> Iterator[Context]:
    """Run arithmetic independently of the caller's Decimal context."""
    with localcontext() as ctx:
        ctx.prec = precision
        ctx.Emax = 999999
        ctx.Emin = -999999
        ctx.rounding = ROUND_HALF_EVEN
        for signal in ctx.traps:
            ctx.traps[signal] = False
        yield ctx
