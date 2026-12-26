"""Statistics behind the four fake-skill checks. Arrays in, numbers out.

A strategy can look skilful without its signal doing anything: it held a good
mix all along, its trades would have worked on other days too, or one plain
input does all the work. Each function isolates one of these.

Notation: ``w[t, j]`` is the weight held in instrument j that earned day t's
return ``r[t, j]``.

* ``signal_part``: the day's gain that comes from the positions CHANGING,
  ``sum_j (w[t, j] - mean_t w[., j]) * r[t, j]``. A mix that never moves has
  none, whatever it earned.
* ``slide_pvalue``: the positions are slid along the calendar by every offset
  allowed, each day's positions kept whole and in their order, and the signal
  part is measured again. This keeps what must be kept: which names were held
  together, how slowly the book turns, its trading cost, and the clustering of
  volatility in the returns. Shuffling single days or names would break those,
  make luck look smaller than it is and flatter the signal.
* ``least_trading``: the smallest amount of trading that can lead from one day's
  positions to the next. A flow that reports less has left out trading cost.
* ``smallest_visible_gain`` and ``smallest_visible_sharpe``: the size of edge
  that the existing tests would catch with the stated chance.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date, timedelta
from itertools import pairwise
from statistics import NormalDist

import numpy as np

from .selection_bias import expected_max_sharpe, sharpe_moments

_N = NormalDist()
_YEAR = 252


def _panel(positions, returns) -> tuple[np.ndarray, np.ndarray]:
    w = np.asarray(positions, dtype=float)
    r = np.asarray(returns, dtype=float)
    if w.ndim != 2 or w.shape != r.shape:
        raise ValueError("positions and returns must be aligned day by instrument panels")
    if not (np.isfinite(w).all() and np.isfinite(r).all()):
        raise ValueError("positions and returns must be finite")
    return w, r


def never_moves(positions, *, tolerance: float = 1e-12) -> bool:
    """The same positions every day: there is no signal to test."""
    w = np.asarray(positions, dtype=float)
    return not len(w) or bool(np.ptp(w, axis=0).max() <= tolerance)


def held_still(positions, returns) -> np.ndarray:
    """Daily return of the strategy's own average position, never changed."""
    w, r = _panel(positions, returns)
    return r @ w.mean(axis=0)


def signal_part(positions, returns) -> np.ndarray:
    """Daily gross gain from the positions changing (see the module text)."""
    w, r = _panel(positions, returns)
    return ((w - w.mean(axis=0)) * r).sum(axis=1)


def _next_session(day: str, later: str) -> bool:
    """No weekday lies between the two dates, so no session was left out."""
    d, end = date.fromisoformat(day) + timedelta(days=1), date.fromisoformat(later)
    while d < end and d.weekday() >= 5:
        d += timedelta(days=1)
    return d >= end


def least_trading(
    positions, returns, *, dates: Sequence[str], instruments: Sequence[str]
) -> np.ndarray:
    """Least share of capital, buys plus sells, traded to reach each day's positions.

    Always on the low side, so an honest flow passes however it counts its trades:

    * per instrument the smaller of two readings counts: the change of the weight,
      and the change after yesterday's price moves have shifted the weights;
    * the first day, and a day after a gap in the calendar, count as no trading,
      since what was held just before is not in the panel;
    * an instrument with several columns ("AAPL" and "AAPL@open") may move between
      them without a trade, so its closest pair of columns counts.
    """
    w, r = _panel(positions, returns)
    if not (len(dates) == len(w) and len(instruments) == w.shape[1]):
        raise ValueError("dates and instruments must match the positions")
    out = np.zeros(len(w))
    if len(w) < 2:
        return out
    grown = np.maximum(1 + (w[:-1] * r[:-1]).sum(axis=1, keepdims=True), 1e-9)
    drifted = w[:-1] * (1 + r[:-1]) / grown
    columns: dict[str, list[int]] = {}
    for j, name in enumerate(instruments):
        columns.setdefault(name.partition("@")[0], []).append(j)
    for js in columns.values():
        moves = [np.abs(w[1:, j] - before[:, i])
                 for before in (w[:-1], drifted) for i in js for j in js]
        out[1:] += np.min(moves, axis=0)
    follows = [_next_session(a, b) for a, b in pairwise(dates)]
    out[1:][~np.array(follows, dtype=bool)] = 0.0
    return out


def _t(x: np.ndarray) -> float:
    sd = float(x.std(ddof=1))
    return float(x.mean()) / sd if sd > 0 else 0.0


def slide_pvalue(positions, returns, *, min_shift: int = 21, max_shifts: int = 1000) -> dict:
    """Share of calendar slides that do at least as well as the real order.

    The statistic is mean over standard deviation of the signal part, so a book
    that is large on volatile days is not credited or punished for that alone.
    Slides shorter than ``min_shift`` days either way are left out, because they
    still overlap the real signal. With more than ``max_shifts`` allowed offsets
    an evenly spaced set is used; nothing here is random.
    """
    if min_shift < 1 or max_shifts < 19:
        raise ValueError("invalid slide controls")
    w, r = _panel(positions, returns)
    n = len(w)
    moving = w - w.mean(axis=0)
    observed = _t((moving * r).sum(axis=1)) if n > 2 else 0.0
    offsets = np.arange(min_shift, n - min_shift + 1)
    if len(offsets) < 19:
        return {"statistic": observed, "p_value": 1.0, "n_slides": 0}
    if len(offsets) > max_shifts:
        offsets = np.unique(np.linspace(offsets[0], offsets[-1], max_shifts).round().astype(int))
    twice = np.concatenate([moving, moving])
    level = observed - 1e-12
    slid = np.empty(len(offsets))
    for i, k in enumerate(offsets):
        slid[i] = _t(np.einsum("tj,tj->t", twice[k : k + n], r))
        # Too close to call: add up in the plain order.
        if abs(slid[i] - level) <= 1e-9 * max(1.0, abs(level)):
            slid[i] = _t((twice[k : k + n] * r).sum(axis=1))
    p = (1 + int((slid >= level).sum())) / (len(offsets) + 1)
    return {"statistic": observed, "p_value": float(p), "n_slides": len(offsets)}


def volatility_scale(x, other) -> float:
    """Multiple of ``other`` with the volatility of ``x`` (0 if ``other`` never moves)."""
    a, b = np.asarray(x, dtype=float), np.asarray(other, dtype=float)
    sb = float(b.std(ddof=1)) if len(b) > 1 else 0.0
    return float(a.std(ddof=1)) / sb if sb > 0 else 0.0


def beyond(x, plain) -> tuple[np.ndarray, float]:
    """What ``x`` earns after taking out its share of ``plain``, and that share.

    The share is the least-squares slope, never negative: leaning against the
    plain input is not credited as extra skill. With a share of zero nothing is
    taken out and the question is whether ``x`` earns anything at all.
    """
    a, b = np.asarray(x, dtype=float), np.asarray(plain, dtype=float)
    moved = b - b.mean()
    size = float(moved @ moved)
    share = max(float(moved @ (a - a.mean())) / size, 0.0) if size > 0 else 0.0
    return a - share * b, share


def block_mean_error(x, block: int) -> float:
    """Standard error of a mean when nearby days move together.

    The spread that a moving-block bootstrap with this block length gives, worked
    out exactly instead of by resampling.
    """
    a = np.asarray(x, dtype=float)
    n = len(a)
    if type(block) is not int or block < 1 or n < 2 * block:
        return math.nan
    sums = np.convolve(a - a.mean(), np.ones(block), mode="valid")
    return math.sqrt(float(((sums - sums.mean()) ** 2).mean()) / (block * n))


def smallest_visible_gain(excess, *, block: int, alpha: float, power: float) -> float:
    """Yearly gain over the comparison that the mean test finds with chance ``power``."""
    z = _N.inv_cdf(1 - alpha) + _N.inv_cdf(power)
    return z * block_mean_error(excess, block) * _YEAR


def smallest_visible_sharpe(
    net, *, n_trials: int, sharpe_variance: float, dsr_min: float, power: float
) -> float:
    """Yearly Sharpe ratio that clears the deflated Sharpe bar with chance ``power``."""
    m = sharpe_moments(net)
    n = m["n"]
    if n < 3 or not math.isfinite(m["sharpe"]):
        return math.nan
    luck = expected_max_sharpe(max(n_trials, 1), sharpe_variance)
    z = _N.inv_cdf(dsr_min) + _N.inv_cdf(power)
    s = luck
    for _ in range(100):  # the error of a Sharpe ratio grows with the ratio itself
        var = 1.0 - m["skew"] * s + (m["kurtosis"] - 1.0) / 4.0 * s * s
        if var <= 0:
            return math.nan
        s = luck + z * math.sqrt(var) / math.sqrt(n - 1)
    return s * math.sqrt(_YEAR)
