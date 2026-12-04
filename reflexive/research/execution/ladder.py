"""Price-conditioned paper limit ladders.

Empirical scenarios are a *touch model*, not an execution/fill model. No
level claims a calibrated fill probability and none is sent to a broker.
"""
from __future__ import annotations

import math
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

import numpy as np

WINDOW_HOURS = (4, 24, 72)
FRACTIONS = (0.5, 0.3, 0.2)


def _tick(price: float, tick: float, side: str) -> float:
    q = Decimal(str(price)) / Decimal(str(tick))
    mode = ROUND_FLOOR if side == "BUY" else ROUND_CEILING
    return float(q.to_integral_value(rounding=mode) * Decimal(str(tick)))


def propose_levels(*, symbol: str, side: str, quantity: float,
                   bid: float, ask: float, tick_size: float = 0.01,
                   lot_size: float = 1.0, historical_returns=None,
                   bars_per_window=(12, 39, 78), seed: int = 7) -> tuple[list[dict], str]:
    """Return a paper-only multi-window ladder and its estimation method.

    Returns are completed, chronological return observations at a uniform
    sampling frequency supplied by the caller. The model samples them iid;
    no inferred touch probability should be mistaken for fill probability.
    """
    numeric = (quantity, tick_size, lot_size, bid, ask)
    if (side not in ("BUY", "SELL")
            or any(isinstance(x, bool) or not isinstance(x, (int, float))
                   for x in numeric)
            or any(not math.isfinite(float(x)) for x in numeric)
            or quantity <= 0 or tick_size <= 0 or lot_size <= 0):
        raise ValueError("invalid ladder configuration")
    if not 0 < bid <= ask:
        raise ValueError("invalid bid / ask")
    if (not isinstance(bars_per_window, (tuple, list))
            or len(bars_per_window) != 3
            or any(type(x) is not int or not 1 <= x <= 500
                   for x in bars_per_window)):
        raise ValueError("invalid forward bar horizons")
    anchor = ask if side == "BUY" else bid
    history = np.asarray(historical_returns if historical_returns is not None else [], dtype=float)
    history = history[np.isfinite(history)]
    model_based = len(history) >= 60 and np.all(history > -1)
    method = "empirical_touch_scenarios_uncalibrated" if model_based else "heuristic_offsets_uncalibrated"
    offsets = (0.0025, 0.01, 0.02)
    prices, touches = [], []
    if model_based:
        rng = np.random.default_rng(seed)
        for i, steps in enumerate(bars_per_window):
            paths = np.cumprod(1 + rng.choice(history, size=(3000, int(steps)), replace=True), axis=1)
            extremum = np.minimum(1, paths.min(axis=1)) if side == "BUY" else np.maximum(1, paths.max(axis=1))
            q = (0.75, 0.5, 0.25)[i] if side == "BUY" else (0.25, 0.5, 0.75)[i]
            value = float(np.quantile(extremum, q)) * anchor
            level = min(value, bid) if side == "BUY" else max(value, ask)
            prices.append(level)
            touches.append(None)  # derive after monotonic/tick adjustments
    else:
        prices = [anchor * (1 - p if side == "BUY" else 1 + p) for p in offsets]
    levels = []
    # An additive 1e-10 float tolerance can turn a partial lot into a
    # forbidden full lot. Decimal floor preserves the requested bound.
    lot_decimal = Decimal(str(lot_size))
    units_total = int((Decimal(str(quantity)) / lot_decimal).to_integral_value(
        rounding=ROUND_FLOOR))
    allocated = 0
    last_price = None
    for i, fraction in enumerate(FRACTIONS):
        units = math.floor(units_total * fraction) if i < 2 else units_total - allocated
        allocated += units
        if units <= 0:
            continue
        proposed = prices[i]
        if last_price is not None:
            proposed = min(proposed, last_price - tick_size) if side == "BUY" else max(proposed, last_price + tick_size)
        price = _tick(max(tick_size, proposed), tick_size, side)
        if price < tick_size:
            continue
        last_price = price
        touch = None
        if model_based:
            # Reproducible probability of a simulated price-path extremum
            # reaching this limit; NOT probability of execution at the venue.
            rng = np.random.default_rng(seed + 100 + i)
            paths = np.cumprod(1 + rng.choice(history, size=(3000, int(bars_per_window[i])), replace=True), axis=1)
            extreme = paths.min(axis=1) if side == "BUY" else paths.max(axis=1)
            touch = float(np.mean((anchor * extreme <= price) if side == "BUY" else (anchor * extreme >= price)))
        actual_quantity = float(Decimal(units) * lot_decimal)
        max_notional = float(Decimal(str(price)) * Decimal(str(actual_quantity)))
        if (not math.isfinite(actual_quantity) or not math.isfinite(max_notional)
                or actual_quantity <= 0 or max_notional <= 0
                or actual_quantity > quantity):
            raise ValueError("ladder quantity or notional exceeds finite bound")
        levels.append({"symbol": symbol, "side": side, "type": "LIMIT",
                       "time_in_force": "DAY", "level": i + 1,
                       "window_hours": WINDOW_HOURS[i], "quantity": actual_quantity,
                       "limit_price": price, "max_notional": max_notional,
                       "estimated_touch_probability": round(touch, 4) if touch is not None else None,
                       "estimated_fill_probability": None,
                       "status": "PROPOSED_PAPER_ONLY"})
    return levels, method
