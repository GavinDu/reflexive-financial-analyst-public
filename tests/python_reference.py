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
    "discard": ({"candidate"}, "rejected"),
    "request_approval": ({"backtested"}, "in_review"),
    "integrate": ({"backtested"}, "promoted"),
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


def simulate(rv, pv, flags, traded, cost_bps, borrow_bps, risk_free,
             interval_end):
    holdings = np.zeros(pv.shape[1], dtype=float)
    cash = 1.0
    values, returns, turnovers, fees = [], [], [], []
    observed_weights = []
    daily_cash_yield = (1 + risk_free) ** (1 / 252) - 1
    for t in range(len(rv)):
        nav_before = float(cash + holdings.sum())
        if not np.isfinite(nav_before) or nav_before <= 0:
            raise ValueError("portfolio NAV exhausted before trade")
        turnover = 0.0
        fee = 0.0

        if not interval_end and flags[t]:
            # Caller must prove the target was actionable before rv[t].
            desired = pv[t]
            preweights = holdings / nav_before
            turnover = float(np.abs((desired - preweights)[traded]).sum())
            fee = nav_before * turnover * cost_bps / 10000.0
            nav_after_cost = nav_before - fee
            if nav_after_cost <= 0:
                raise ValueError("trading cost exhausts portfolio NAV")
            holdings = desired * nav_after_cost
            cash = (1 - float(desired.sum())) * nav_after_cost

        # Accrue the return on PRE-EXISTING positions, not on a position
        # whose decision and close-fill only become known at the row's end.
        # An interval-end series starts with its first close as initial NAV;
        # there is no preceding observed period on which to earn cash yield.
        explicit_cash = float(holdings[~traded].sum())
        interest_base = max(0.0, min(cash + explicit_cash, nav_before - fee))
        borrow_fee = float(np.maximum(-holdings[traded], 0).sum()
                           * borrow_bps / (252 * 10000.0))
        if not interval_end or t > 0:
            cash += interest_base * daily_cash_yield - borrow_fee
        holdings *= (1 + rv[t])
        nav_after_market = float(cash + holdings.sum())
        if not np.isfinite(nav_after_market) or nav_after_market <= 0:
            raise ValueError("asset return or cash yield exhausts portfolio NAV")

        if interval_end and flags[t]:
            # Execution occurs at the close *after* rv[t] was realized.
            # Its transaction fee belongs to this closing NAV, while the
            # new exposure first earns rv[t+1].
            desired = pv[t]
            preweights = holdings / nav_after_market
            turnover = float(np.abs((desired - preweights)[traded]).sum())
            fee = nav_after_market * turnover * cost_bps / 10000.0
            nav_after_cost = nav_after_market - fee
            if nav_after_cost <= 0:
                raise ValueError("trading cost exhausts portfolio NAV")
            holdings = desired * nav_after_cost
            cash = (1 - float(desired.sum())) * nav_after_cost
        nav_end = float(cash + holdings.sum())
        if not np.isfinite(nav_end) or nav_end <= 0:
            raise ValueError("portfolio NAV exhausted after rebalance")
        observed_weights.append((holdings / nav_end).copy())
        returns.append(nav_end / nav_before - 1.0)
        turnovers.append(turnover)
        fees.append(fee / nav_before)
        values.append(nav_end)
    return observed_weights, returns, turnovers, fees, values


def replaced_snapshots(
    known: list, *, rule: str = "snapshot-selection/2"
) -> dict[str, str]:
    """Snapshot id -> id of the later snapshot that replaces it. Give them oldest first."""
    replaced: dict[str, str] = {}
    latest: dict = {}
    for manifest in known:
        for old in manifest.supersedes:
            replaced.setdefault(old, manifest.snapshot_id)
        if manifest.window is not None:
            producer = manifest.producer if rule == "snapshot-selection/2" else None
            previous = latest.get((producer, manifest.window))
            if previous is not None:
                replaced.setdefault(previous.snapshot_id, manifest.snapshot_id)
            latest[producer, manifest.window] = manifest
    return replaced


def select_snapshots_asof(
    manifests: list,
    cutoff=None,
    *,
    rule: str = "snapshot-selection/2",
) -> list:
    """Snapshots a decision at ``asof`` could have used, oldest first.

    A snapshot generated after ``asof`` is excluded. Among the rest, a
    snapshot is dropped when a later one (still not after ``asof``) either
    lists it in ``supersedes`` or is the same ``producer`` collecting exactly
    the same window again: the later one is that source's reconciled view.
    Snapshots that name no producer count as one source. Another source's
    snapshot of the window is kept; what the two repeat is a question of
    stories, not of snapshots (see ``stories``).
    """
    known = [m for m in manifests if cutoff is None or m.generated_at <= cutoff]
    known.sort(key=lambda m: (m.generated_at, m.snapshot_id))
    replaced = replaced_snapshots(known, rule=rule)
    return [m for m in known if m.snapshot_id not in replaced]


def bracket_tax(brackets: list[list[float]], income: float) -> float:
    """Tax from a progressive schedule of ``[over, rate]`` rows."""
    if income <= 0:
        return 0.0
    total = 0.0
    for i, (floor, rate) in enumerate(brackets):
        ceiling = brackets[i + 1][0] if i + 1 < len(brackets) else float("inf")
        if income > floor:
            total += (min(income, ceiling) - floor) * rate
    return total


def marginal_bracket_rate(brackets: list[list[float]], income: float) -> float:
    rate = brackets[0][1]
    for floor, r in brackets:
        if income > floor:
            rate = r
    return rate


def net_capital(
    st: float,
    lt28: float,
    ltg: float,
    limit: float,
    carry_st: float = 0.0,
    carry_lt: float = 0.0,
) -> dict[str, float]:
    """Schedule D style netting.

    Returns the ordinary-taxed short-term gain, the 28%-group gain, the
    0/15/20%-group gain, the ordinary-income deduction for a net loss (capped at
    ``limit``) and the carryforwards that remain.
    """
    st = st - carry_st
    ltg = ltg - carry_lt
    x, y = lt28, ltg
    tot = x + y
    lt_loss = 0.0
    if tot >= 0:
        if x < 0:
            x, y = 0.0, tot
        elif y < 0:
            x, y = tot, 0.0
    else:
        lt_loss, x, y = -tot, 0.0, 0.0

    st_loss = 0.0
    net_st = st
    if lt_loss > 0 and st > 0:
        net_st = st - lt_loss
        if net_st >= 0:
            lt_loss = 0.0
        else:
            lt_loss, net_st = -net_st, 0.0
        # st <= 0: both pools are losses and stay separate
    if net_st < 0:
        st_loss = -net_st
        net_st = 0.0
        need = st_loss
        for attr in ("x", "y"):
            gain = x if attr == "x" else y
            used = min(gain, need)
            if attr == "x":
                x -= used
            else:
                y -= used
            need -= used
        st_loss = need  # remaining short-term loss after offsetting LT gains

    loss_total = st_loss + lt_loss
    deduction = min(loss_total, limit)
    use_st = min(st_loss, deduction)
    use_lt = deduction - use_st
    return {
        "ordinary_gain": net_st,
        "gain_28": x,
        "gain_pref": y,
        "loss_deduction": deduction,
        "carry_st_out": st_loss - use_st,
        "carry_lt_out": lt_loss - use_lt,
        "net_gain": net_st + x + y - deduction,
    }
