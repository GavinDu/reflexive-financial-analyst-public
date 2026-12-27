"""The Python versions of rules that now live only in the Rust core.

Only tests use them. They keep the results behind the evidence fingerprints on file, so a
change in Rust that moves even the last digit of a result shows up here.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def portfolio_series(weights: pd.DataFrame, close: pd.DataFrame
                     ) -> tuple[pd.Series, pd.Series]:
    """Gross return and turnover; weights at a close earn the next session.

    The order of each sum is written out, since the last digit of the results goes
    into the evidence fingerprint. pandas picks an order by its version and by how the
    frame lies in memory. This is the order behind the fingerprints on file.
    """
    w = weights.reindex(index=close.index, columns=close.columns).fillna(0.0)
    w, price = (np.array(f.to_numpy(dtype=float), order="C") for f in (w, close))
    held, moves = np.zeros_like(w), np.zeros_like(w)
    held[1:] = w[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        moves[1:] = price[1:] / price[:-1] - 1.0
        moves[np.isnan(moves)] = 0.0
        earned = held * moves
    earned[np.isnan(earned)] = 0.0
    gross = np.zeros(len(w))
    for column in earned.T:  # one instrument after the other
        gross += column
    traded = np.zeros_like(held)
    traded[1:] = np.abs(held[1:] - held[:-1])
    turnover = traded.sum(axis=1)  # NumPy's own pairwise order within a day
    return pd.Series(gross, index=close.index), pd.Series(turnover, index=close.index)


def holding_value(gross: pd.Series, turnover: pd.Series, cost_bps: float) -> pd.Series:
    """Total holding value after each session, start 1.0.

    Every reallocation is compounded into the value: the value on a session is
    the product of all prior net returns, each net of the cost of the trade
    that produced it.
    """
    net = gross - (cost_bps / 1e4) * turnover
    return (1.0 + net).cumprod()


def reallocation_log(value: pd.Series, turnover: pd.Series) -> pd.DataFrame:
    """Holding value right after each session that reallocated."""
    mask = turnover > 1e-12
    return pd.DataFrame({"value": value[mask], "turnover": turnover[mask]})


def news_weights(
    close: pd.DataFrame,
    news: pd.DataFrame,
    threshold: float = 0.02,
    gross: float = 1.0,
    long_only: bool = False,
) -> pd.DataFrame:
    """Target weights of the news candidate.

    Sums run one name after the other, whatever pandas version is installed: the last
    digit of a weight goes into the evidence fingerprint.
    """
    sig = news.reindex(index=close.index, columns=close.columns).fillna(0.0)
    sig = sig.to_numpy(dtype=float)
    sig = np.where(np.abs(sig) >= threshold, sig, 0.0)
    if long_only:
        sig = np.where(sig < 0.0, 0.0, sig)
    else:
        sig = sig - (_by_name(sig) / max(sig.shape[1], 1))[:, None]
    scale = _by_name(np.abs(sig))
    scale[scale == 0.0] = np.nan
    out = sig / scale[:, None] * gross
    return pd.DataFrame(
        np.where(np.isnan(out), 0.0, out), index=close.index, columns=close.columns)


def _by_name(values: np.ndarray) -> np.ndarray:
    total = np.zeros(len(values))
    for column in values.T:
        total += column
    return total


STATUS_RULES: dict[str, tuple[set[str], str]] = {
    "backtest": ({
        "candidate",
        "backtested",
    }, "backtested"),
    "request_approval": ({"backtested"}, "in_review"),
    "reject": ({"in_review"}, "rejected"),
    "promote": ({"in_review"}, "promoted"),
}
STATUSES: tuple[str, ...] = (
    "candidate",
    "backtested",
    "in_review",
    "promoted",
    "rejected",
)


def next_status(status: str, event: str) -> str:
    allowed, target = STATUS_RULES.get(event, (set(), ""))
    if status not in STATUSES or event not in STATUS_RULES or status not in allowed:
        raise ValueError("invalid status transition")
    return target


def axiom_transition_allowed(prev, to) -> bool:
    return (
        (prev is None and to == "shadow")
        or (prev == "shadow" and to == "probation")
        or (prev == "probation" and to == "active")
        or (to == "retired" and prev is not None)
        or (prev in ("probation", "active") and to == "shadow")
    )


def axiom_is_promotion(prev, to) -> bool:
    return (
        (prev == "shadow" and to == "probation")
        or (prev == "probation" and to == "active")
    )


def vol_match(x: np.ndarray, c: np.ndarray) -> float:
    """Scale that gives ``c`` the realised volatility of ``x``."""
    if len(x) < 2:
        return math.nan
    sx, sc = float(np.std(x, ddof=1)), float(np.std(c, ddof=1))
    return sx / sc if sx > 0 and sc > 0 else math.nan


def matched(x: np.ndarray, c: np.ndarray) -> np.ndarray | None:
    k = vol_match(x, c)
    if not math.isfinite(k):
        return None
    kc = k * c
    return None if (kc <= -1).any() or (x <= -1).any() else kc


def overlay_downside_gain(x: np.ndarray, c: np.ndarray) -> float:
    """Downside semivariance of the vol-matched comparator minus the overlay's (> 0 = overlay better)."""
    kc = matched(x, c)
    if kc is None:
        return math.nan
    return float(np.mean(np.minimum(kc, 0.0) ** 2) - np.mean(np.minimum(x, 0.0) ** 2))


def max_drawdown(returns: np.ndarray) -> float:
    r = np.asarray(returns, dtype=float)
    if len(r) == 0:
        return 0.0
    eq = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    return float((eq / peak - 1.0).min())


def paired_at_most(x: np.ndarray, y: np.ndarray, statistic, starts: np.ndarray, block: int,
                   tol: float) -> int:
    """How many paired resamples have a statistic of at most ``tol``, or none at all."""
    count = 0
    for row in starts:
        idx = (row[:, None] + np.arange(block)[None, :]).ravel()[:len(x)]
        value = statistic(x[idx], y[idx])
        count += not math.isfinite(value) or value <= tol
    return count
