"""Single canonical, fail-closed prior-book exposure contract for RFA/1.

Only known, fully reconciled portfolio weights may seed allocation, turnover
and risk screens. Never invent all-cash exposure by assigning the last risky
asset 100% when previous holdings are missing. Does not attest to a broker.
"""
from __future__ import annotations

import math


def validated_prior_weights(book: dict, assets: list[str]) -> list[float]:
    """Return the exact asset-ordered prior weights or reject incomplete data.

    Explicit cash is a named CASH position, not a default final column.
    Missing/duplicate holding IDs, nonfinite numbers, incomplete portfolio
    totals, or a positive holding outside the proposed scenario universe
    block allocation. A zero-weight historical row outside the universe
    is allowed, but cannot contribute exposure.
    """
    if (not isinstance(assets, list) or not assets
            or any(not isinstance(a, str) or not a for a in assets)
            or len(set(assets)) != len(assets)):
        raise TypeError("invalid or duplicated allocation assets")
    if not isinstance(book, dict) or not isinstance(book.get("positions"), list):
        raise TypeError("missing prior book positions")
    positions = book["positions"]
    if not positions:
        raise ValueError("empty prior book positions")
    observed: dict[str, float] = {}
    for position in positions:
        if not isinstance(position, dict):
            raise TypeError("malformed prior book holding")
        symbol = position.get("ticker")
        amount = position.get("weight")
        if (not isinstance(symbol, str) or not symbol
                or symbol in observed):
            raise ValueError("missing or duplicated prior book asset")
        if (isinstance(amount, bool)
                or not isinstance(amount, (int, float))):
            raise TypeError("prior book has missing or untyped weights")
        weight = float(amount)
        if not math.isfinite(weight) or weight < 0 or weight > 1:
            raise ValueError("prior book has nonfinite or negative weights")
        observed[symbol] = weight
    if not math.isclose(math.fsum(observed.values()), 1.0, abs_tol=1e-6,
                        rel_tol=0.0):
        raise ValueError("incomplete prior book weights")
    omitted = {symbol for symbol, weight in observed.items()
               if symbol not in assets and weight > 1e-12}
    if omitted:
        raise ValueError("positive prior holding omitted from scenario universe")
    return [observed.get(asset, 0.0) for asset in assets]
