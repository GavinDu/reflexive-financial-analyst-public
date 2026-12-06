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
MAX_TOUCH_HISTORY_SAMPLES = 100_000
# Explicit scope of the iid touch simulation, not a statement about
# all possible market outcomes. Extremes beyond 1000% per bar require
# a separately calibrated event/price model; do not silently truncate them.
MAX_TOUCH_SIMPLE_RETURN = 10.0


class InvalidTouchHistoryError(ValueError):
    """Caller supplied malformed or unsupported empirical touch inputs."""


def _validated_touch_history(observations) -> np.ndarray:
    """Never drop inconvenient nonfinite observations from an 'empirical' run."""
    if observations is None:
        return np.empty(0, dtype=float)
    if (
        not isinstance(observations, (list, tuple, np.ndarray))
        or (isinstance(observations, np.ndarray) and observations.ndim != 1)
        or len(observations) > MAX_TOUCH_HISTORY_SAMPLES
    ):
        raise InvalidTouchHistoryError("invalid historical return inventory")
    values: list[float] = []
    for value in observations:
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise InvalidTouchHistoryError("invalid historical return type")
        try:
            number = float(value)
        except (ValueError, TypeError, OverflowError) as exc:
            raise InvalidTouchHistoryError("invalid historical return numeric") from exc
        if not math.isfinite(number) or not -1 <= number <= MAX_TOUCH_SIMPLE_RETURN:
            raise InvalidTouchHistoryError("invalid historical return model range")
        values.append(number)
    return np.asarray(values, dtype=float)


def _finite_simulated_paths(
    rng: np.random.Generator, history: np.ndarray, steps: int
) -> np.ndarray:
    """Reject unsupported compounding; never clip missing/overflowed paths."""
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            drawn = rng.choice(history, size=(3000, steps), replace=True)
            paths = np.cumprod(1.0 + drawn, axis=1)
    except FloatingPointError as exc:
        raise InvalidTouchHistoryError("historical return simulation overflow") from exc
    if not np.isfinite(paths).all():
        raise InvalidTouchHistoryError("historical return simulation nonfinite")
    return paths


def _tick(price: float, tick: float, side: str) -> float:
    q = Decimal(str(price)) / Decimal(str(tick))
    mode = ROUND_FLOOR if side == "BUY" else ROUND_CEILING
    return float(q.to_integral_value(rounding=mode) * Decimal(str(tick)))


def propose_levels(
    *,
    symbol: str,
    side: str,
    quantity: float,
    bid: float,
    ask: float,
    tick_size: float = 0.01,
    lot_size: float = 1.0,
    historical_returns=None,
    bars_per_window=(12, 39, 78),
    seed: int = 7,
) -> tuple[list[dict], str]:
    """Return a paper-only multi-window ladder and its estimation method.

    Returns are completed, chronological return observations at a uniform
    sampling frequency supplied by the caller. The model samples them iid;
    no inferred touch probability should be mistaken for fill probability.
    """
    # Model inputs are not an excuse to accept coercive bool/string venue
    # settings or truncating fractional horizons to an earlier event clock.
    raw = (quantity, bid, ask, tick_size, lot_size)
    if side not in ("BUY", "SELL") or any(
        type(value) not in (int, float) for value in raw
    ):
        raise ValueError("invalid ladder configuration")
    try:
        qty, bid, ask, tick_size, lot_size = (float(value) for value in raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid ladder configuration") from exc
    if (
        not all(
            math.isfinite(value) and value > 0
            for value in (qty, bid, ask, tick_size, lot_size)
        )
        or bid > ask
        or not math.isfinite(qty / lot_size)
        or not math.isfinite(qty * ask)
    ):
        raise ValueError("invalid ladder configuration")
    quantity = qty
    if (
        not isinstance(bars_per_window, (tuple, list))
        or len(bars_per_window) != 3
        or any(
            type(window) is not int or not 1 <= window <= 500
            for window in bars_per_window
        )
    ):
        raise ValueError("invalid forward bar horizons")
    anchor = ask if side == "BUY" else bid
    history = _validated_touch_history(historical_returns)
    model_based = len(history) >= 60 and np.all(history > -1)
    method = (
        "empirical_touch_scenarios_uncalibrated"
        if model_based
        else "heuristic_offsets_uncalibrated"
    )
    offsets = (0.0025, 0.01, 0.02)
    prices, touches = [], []
    if model_based:
        rng = np.random.default_rng(seed)
        for i, steps in enumerate(bars_per_window):
            paths = _finite_simulated_paths(rng, history, steps)
            extremum = (
                np.minimum(1, paths.min(axis=1))
                if side == "BUY"
                else np.maximum(1, paths.max(axis=1))
            )
            q = (0.75, 0.5, 0.25)[i] if side == "BUY" else (0.25, 0.5, 0.75)[i]
            value = float(np.quantile(extremum, q)) * anchor
            if not math.isfinite(value):
                raise InvalidTouchHistoryError(
                    "historical return projected level overflow"
                )
            level = min(value, bid) if side == "BUY" else max(value, ask)
            prices.append(level)
            touches.append(None)  # derive after monotonic/tick adjustments
    else:
        prices = [anchor * (1 - p if side == "BUY" else 1 + p) for p in offsets]
    levels = []
    units_total = math.floor((quantity + 1e-10) / lot_size)
    allocated = 0
    last_price = None
    for i, fraction in enumerate(FRACTIONS):
        units = math.floor(units_total * fraction) if i < 2 else units_total - allocated
        allocated += units
        if units <= 0:
            continue
        proposed = prices[i]
        if last_price is not None:
            proposed = (
                min(proposed, last_price - tick_size)
                if side == "BUY"
                else max(proposed, last_price + tick_size)
            )
        if not math.isfinite(proposed):
            raise InvalidTouchHistoryError("historical return modeled level nonfinite")
        price = _tick(max(tick_size, proposed), tick_size, side)
        if not math.isfinite(price):
            raise InvalidTouchHistoryError("historical return modeled price nonfinite")
        if price < tick_size:
            continue
        last_price = price
        touch = None
        if model_based:
            # Reproducible probability of a simulated price-path extremum
            # reaching this limit; NOT probability of execution at the venue.
            rng = np.random.default_rng(seed + 100 + i)
            paths = _finite_simulated_paths(rng, history, bars_per_window[i])
            extreme = paths.min(axis=1) if side == "BUY" else paths.max(axis=1)
            touch = float(
                np.mean(
                    (anchor * extreme <= price)
                    if side == "BUY"
                    else (anchor * extreme >= price)
                )
            )
        levels.append(
            {
                "symbol": symbol,
                "side": side,
                "type": "LIMIT",
                "time_in_force": "DAY",
                "level": i + 1,
                "window_hours": WINDOW_HOURS[i],
                "quantity": round(units * lot_size, 8),
                "limit_price": price,
                "max_notional": round(price * units * lot_size, 2),
                "estimated_touch_probability": round(touch, 4)
                if touch is not None
                else None,
                "estimated_fill_probability": None,
                "status": "PROPOSED_PAPER_ONLY",
            }
        )
    return levels, method
