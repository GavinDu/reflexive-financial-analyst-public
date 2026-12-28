"""The Python versions of rules that now live only in the Rust core.

Only tests use them. They keep the results behind the evidence fingerprints on file, so a
change in Rust that moves even the last digit of a result shows up here. The statistics
that use a logarithm, a power or the bell curve match up to that last digit only.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, date, datetime
from itertools import pairwise
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

from reflexive.exploration.compare import ProductionComparison
from reflexive.exploration.conditions import ConditionBucket
from reflexive.exploration.contracts import EvidenceKind
from reflexive.exploration.verdict import Decision
from reflexive.research.final_target_risk import FinalTargetRiskPolicy
from reflexive.research.model_training import ModelExposure
from reflexive.research.papers.fates import (
    Assessment,
    Fate,
    FatePolicy,
    FateRecommendation,
)
from reflexive.research.skill_checks import _next_session
from rfa.bayes import _numeric, _source_family
from rfa.tax.lots import Lot

EULER_GAMMA = 0.5772156649015329
_N = NormalDist()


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


def sharpe_moments(returns: Sequence[float]) -> dict:
    """Per-period Sharpe, sample size, skew and (non-excess) kurtosis."""
    r = np.asarray(returns, dtype=float)
    n = len(r)
    if n < 3:
        return {"sharpe": math.nan, "n": n, "skew": math.nan, "kurtosis": math.nan}
    mu = float(r.mean())
    sd = float(r.std(ddof=1))
    if sd == 0.0:
        return {"sharpe": math.nan, "n": n, "skew": 0.0, "kurtosis": 3.0}
    z = (r - mu) / float(r.std(ddof=0))
    return {
        "sharpe": mu / sd,
        "n": n,
        "skew": float((z**3).mean()),
        "kurtosis": float((z**4).mean()),
    }


def probabilistic_sharpe_ratio(
    sharpe: float, benchmark: float, n: int, skew: float, kurtosis: float
) -> float:
    """P(true per-period Sharpe > benchmark). NaN inputs give 0.0 (fail closed)."""
    vals = (sharpe, benchmark, skew, kurtosis)
    if n < 3 or any(not math.isfinite(v) for v in vals):
        return 0.0
    denom = 1.0 - skew * sharpe + (kurtosis - 1.0) / 4.0 * sharpe**2
    if denom <= 0.0:
        return 0.0
    z = (sharpe - benchmark) * math.sqrt(n - 1) / math.sqrt(denom)
    return float(_N.cdf(z))


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Expected maximum per-period Sharpe among ``n_trials`` null trials."""
    if type(n_trials) is not int or n_trials < 1:
        raise ValueError("n_trials must be a positive integer")
    if not math.isfinite(sharpe_variance) or sharpe_variance < 0:
        raise ValueError("sharpe_variance must be finite and non-negative")
    if n_trials == 1:
        return 0.0
    a = _N.inv_cdf(1.0 - 1.0 / n_trials)
    b = _N.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return math.sqrt(sharpe_variance) * ((1 - EULER_GAMMA) * a + EULER_GAMMA * b)


def trial_sharpe_variance(trial_sharpes: Sequence[float], n_obs: int) -> float:
    """Variance of Sharpe across trials, floored at the null sampling variance.

    With few recorded trials the sample variance is unreliable and can be
    near zero, which would make the deflation vanish. Under the null the
    estimated per-period Sharpe has variance about 1/n_obs, so that is the
    floor.
    """
    if n_obs < 2:
        raise ValueError("n_obs must be at least 2")
    floor = 1.0 / n_obs
    vals = [float(s) for s in trial_sharpes if math.isfinite(float(s))]
    if len(vals) < 2:
        return floor
    return max(float(np.var(vals, ddof=1)), floor)


def overlay_growth_gap(x: np.ndarray, c: np.ndarray, margin_daily: float) -> float:
    """Mean daily log growth of the overlay minus the vol-matched comparator, plus the margin."""
    kc = matched(x, c)
    if kc is None:
        return math.nan
    return float(np.mean(np.log1p(x) - np.log1p(kc))) + margin_daily


def expected_shortfall(r: np.ndarray, level: float) -> float:
    k = max(round((1 - level) * len(r)), 1)
    return float(-np.sort(r)[:k].mean()) if len(r) else math.nan


def scenario_cvar_loss(
    scenario_returns: np.ndarray, weights: np.ndarray, alpha: float = 0.95
) -> float:
    """Positive CVaR of portfolio losses under a joint scenario matrix.

    For each scenario: loss = -(asset_returns @ final_portfolio_weights).
    Unlike a normal-model VaR, this keeps whatever tail dependence and shocks
    the supplied scenarios contain. It does NOT certify that the scenario
    generator is representative or point-in-time safe.
    """
    r = np.asarray(scenario_returns, dtype=float)
    w = np.asarray(weights, dtype=float)
    if (
        r.ndim != 2
        or w.ndim != 1
        or r.shape[0] == 0
        or r.shape[1] != len(w)
        or not np.isfinite(r).all()
        or not np.isfinite(w).all()
        or not 0 < alpha < 1
    ):
        raise ValueError("invalid CVaR scenario matrix, weights, or alpha")
    # Finite inputs are not proof of finite portfolio products, quantile
    # interpolation or tail sums. A NaN CVaR would defeat cvar > budget checks.
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            losses = -(r @ w)
            if not np.isfinite(losses).all():
                raise ValueError("nonfinite scenario portfolio losses")
            threshold = float(np.quantile(losses, alpha))
            result = threshold + float(
                np.maximum(losses - threshold, 0.0).mean() / (1 - alpha)
            )
    except FloatingPointError as exc:
        raise ValueError("scenario CVaR numeric overflow") from exc
    if not np.isfinite(result):
        raise ValueError("scenario CVaR must remain finite")
    return result


def tail_loss(losses: list[float], confidence: float) -> float:
    """Equal-probability discrete CVaR with a fractional boundary scenario.

    Worst losses are descending, and the worst (1-confidence) probability
    mass receives an exact fractional share of the boundary observation.
    The risk metric is floored at zero: uniformly profitable scenarios are
    not treated as a negative budget that can offset other missing risks.
    """
    ordered = sorted(losses, reverse=True)
    mass = len(ordered) * (1.0 - confidence)
    whole = math.floor(mass)
    remaining = mass - whole
    # Scale by the largest absolute observed tail loss BEFORE dividing by
    # probability mass. Direct raw tail sums can overflow even when their
    # average is finite, while dividing tiny subnormal losses by mass first
    # can silently underflow a genuine nonzero risk to zero.
    boundary = ordered[:whole]
    if remaining:
        boundary = [*boundary, ordered[whole]]
    scale = max((abs(loss) for loss in boundary), default=0.0)
    if scale == 0.0:
        return 0.0
    contributions = [(loss / scale) / mass for loss in ordered[:whole]]
    if remaining:
        contributions.append((remaining / mass) * (ordered[whole] / scale))
    result = scale * math.fsum(contributions)
    if not math.isfinite(result):
        raise ValueError("unrepresentable discrete CVaR")
    return max(0.0, result)


def target_risk(ws: list[float], cash_idx: int, losses: list[float], reported: float | None,
                policy: FinalTargetRiskPolicy) -> tuple:
    gross = math.fsum(abs(x) for x in ws)
    cash = ws[cash_idx]
    largest = max((abs(w) for i, w in enumerate(ws) if i != cash_idx), default=0.0)
    reasons = []
    if math.fsum(ws) != 1.0:
        reasons.append("weights_not_fully_funded")
    if any(x < 0.0 for x in ws):
        reasons.append("short_positions_not_supported")
    if cash < policy.min_cash_weight or cash < 0:
        reasons.append("cash_floor_breached")
    if gross > policy.max_gross_leverage:
        reasons.append("gross_leverage_limit_breached")
    if largest > policy.max_single_risky_weight:
        reasons.append("concentration_limit_breached")
    if len(losses) < policy.min_scenarios:
        reasons.append("too_few_scenarios")
    cvar = tail_loss(losses, policy.tail_confidence)
    if cvar > policy.max_scenario_cvar_loss:
        reasons.append("empirical_cvar_budget_breached")
    if reported is not None and (reported < 0 or reported != cvar):
        reasons.append("reported_cvar_mismatch")
    return gross, cash, largest, cvar, reasons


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


def holm_adjust(pvalues: np.ndarray) -> list:
    """Holm step-down adjusted p-values, in the input order."""
    p = [float(v) for v in pvalues]
    if any(not (0.0 <= v <= 1.0) for v in p):
        raise ValueError("p-values must lie in [0, 1]")
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def cost_stress(
    gross: np.ndarray,
    turnover: np.ndarray,
    cost_bps: float,
    multipliers: np.ndarray = (1.0, 2.0, 3.0),
    freq: int = 252,
) -> dict:
    """Net mean and Sharpe at cost multiples, plus the break-even cost in bps.

    ``turnover`` is the traded fraction of capital per period (one-way sum of
    absolute weight changes). Cost per period = turnover * cost_bps / 1e4.
    """
    g = np.asarray(gross, dtype=float)
    t = np.asarray(turnover, dtype=float)
    if len(g) != len(t) or (t < 0).any():
        raise ValueError("turnover must be non-negative and aligned to returns")
    if not math.isfinite(cost_bps) or cost_bps < 0:
        raise ValueError("cost_bps must be finite and non-negative")
    out = {}
    for m in multipliers:
        net = g - t * cost_bps * m / 1e4
        sd = float(net.std(ddof=1)) if len(net) > 1 else 0.0
        out[f"x{m:g}"] = {
            "annualized_mean": float(net.mean() * freq) if len(net) else math.nan,
            "annualized_sharpe": (
                float(net.mean() / sd * math.sqrt(freq)) if sd > 0 else math.nan
            ),
        }
    mean_turn = float(t.mean()) if len(t) else 0.0
    breakeven = float(g.mean() / mean_turn * 1e4) if mean_turn > 0 else math.inf
    return {"by_multiplier": out, "breakeven_cost_bps": breakeven}


def least_trading(
    positions, returns, *, dates: list[str], instruments: list[str]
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
    w, r = np.asarray(positions, dtype=float), np.asarray(returns, dtype=float)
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
    w, r = np.asarray(positions, dtype=float), np.asarray(returns, dtype=float)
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


def _overlay_fate(a: Assessment, reasons: list[str], p_overlay_adj: float,
                  policy: FatePolicy) -> Fate:
    if reasons:
        return Fate.DISCARD
    om = a.metrics.get("overlay") or {}
    dd_gain = om.get("drawdown_gain_matched")
    dd_ok = dd_gain is not None and dd_gain >= 0
    if p_overlay_adj < policy.alpha and dd_ok:
        reasons.append("RISK_OVERLAY_LESS_DOWNSIDE_SAME_GROWTH")
        return Fate.INTEGRATE
    reasons.append("NO_USABLE_EDGE")
    p_risk = (om.get("downside_test") or {}).get("p_value", 1.0)
    p_growth = (om.get("growth_noninferiority_test") or {}).get("p_value", 1.0)
    if p_risk >= policy.alpha:
        reasons.append("OVERLAY_DOWNSIDE_NOT_LOWER_AT_MATCHED_VOL")
    if p_growth >= policy.alpha:
        reasons.append("OVERLAY_GROWTH_SHORTFALL_NOT_RULED_OUT")
    if p_risk < policy.alpha and p_growth < policy.alpha and p_overlay_adj >= policy.alpha:
        reasons.append("NOT_SIGNIFICANT_AFTER_HOLM")
    if not dd_ok:
        reasons.append("OVERLAY_DRAWDOWN_DEEPER_AT_MATCHED_VOL")
    return Fate.DISCARD


def decide(
    a: Assessment,
    *,
    p_standalone_adj: float,
    p_incremental_adj: float,
    p_overlay_adj: float | None = None,
    policy: FatePolicy | None = None,
    now: str | None = None,
) -> FateRecommendation:
    """Apply the fate rule to one assessment with family-adjusted p-values.

    From ``paper-fate/3`` on this is the fate before the fake-skill checks; put it
    through ``papers.skill.apply_checks``.
    """
    policy = policy or FatePolicy()
    if a.policy_version and a.policy_version != policy.version:
        raise ValueError(
            f"assessment made under {a.policy_version}, decided under {policy.version}")
    reasons: list[str] = list(a.hard_fail)
    dsr = (a.metrics.get("deflated_sharpe") or {}).get("dsr") or 0.0
    no_book = a.main_is_absent and policy.absent_book_decides_nothing
    standalone = (
        not reasons and dsr >= policy.dsr_min and p_standalone_adj < policy.alpha
    )
    if a.p_overlay is not None:
        if p_overlay_adj is None:
            raise ValueError("a risk overlay needs its family-adjusted overlay p-value")
        fate = _overlay_fate(a, reasons, p_overlay_adj, policy)
    elif reasons:
        fate = Fate.DISCARD
    elif not standalone:
        fate = Fate.DISCARD
        sr = a.metrics.get("net_sharpe_annualized")
        reasons.append("BAD_PERFORMANCE" if sr is not None and sr < 0 else "NO_USABLE_EDGE")
        if dsr < policy.dsr_min:
            reasons.append("DEFLATED_SHARPE_BELOW_BAR")
        if p_standalone_adj >= policy.alpha:
            reasons.append("NOT_BETTER_THAN_B1_BASELINE")
    elif a.main_is_synthetic or no_book:  # nothing to compare it with
        fate = Fate.KEEP_INDEPENDENT
        reasons.append("STANDALONE_EDGE")
    elif (
        p_incremental_adj < policy.alpha
        and a.drawdown_worsening is not None
        and a.drawdown_worsening <= policy.max_drawdown_worsening
    ):
        fate = Fate.INTEGRATE
        reasons.append("IMPROVES_MAIN_FLOW")
    elif a.corr_with_main is not None and abs(a.corr_with_main) <= policy.max_corr_independent:
        fate = Fate.KEEP_INDEPENDENT
        reasons.append("STANDALONE_EDGE_LOW_CORRELATION")
    else:
        fate = Fate.DISCARD
        reasons.append("REDUNDANT_WITH_MAIN")
    metrics = {
        **a.metrics,
        "p_standalone_raw": a.p_standalone,
        "p_standalone_holm": p_standalone_adj,
        "p_incremental_raw": a.p_incremental,
        "p_incremental_holm": p_incremental_adj,
    }
    if a.p_overlay is not None:
        metrics["p_overlay_raw"] = a.p_overlay
        metrics["p_overlay_holm"] = p_overlay_adj
    if a.main_is_synthetic:
        metrics["main_is_synthetic"] = True
        if fate != Fate.DISCARD:
            reasons.append("SYNTHETIC_MAIN_BOOK")
    if no_book:
        metrics["main_is_absent"] = True
        if fate != Fate.DISCARD:
            reasons.append("NO_MAIN_BOOK")
    return FateRecommendation(
        candidate_id=a.candidate_id,
        paper_key=a.paper_key,
        fate=fate,
        reason_codes=tuple(reasons),
        metrics=metrics,
        policy_version=policy.version,
        evidence_sha256=a.evidence_sha256,
        recommended_at=now or datetime.now(UTC).isoformat(),
        requires_human_approval=fate != Fate.DISCARD,
    )


_HARD_REJECT = {
    "UNGROUNDED_DIGEST",
    "SANDBOX_VIOLATION",
    "LOOKAHEAD_DETECTED",
    "EVALUATED_ON_DISCOVERY_DATA",
    "IN_SAMPLE_EVIDENCE",
    "RETURNS_DO_NOT_MATCH_SPEC",
    "OVERLAY_COMPARATOR_MISMATCH",
}


def explore_decision(
    fate: FateRecommendation,
    grade: EvidenceKind,
    buckets: Sequence[ConditionBucket],
    production: Sequence[ProductionComparison],
    early: Sequence[str],
    exposure: ModelExposure | None = None,
) -> tuple[Decision, list[str]]:
    reasons = list(dict.fromkeys([*early, *fate.reason_codes]))
    if _HARD_REJECT & set(reasons):
        return "reject", reasons
    unclean = exposure.reason_code if exposure is not None else None
    if unclean or "MODEL_CUTOFF_UNKNOWN" in reasons:
        return "insufficient_evidence", list(dict.fromkeys(
            [unclean or "MODEL_CUTOFF_UNKNOWN", *reasons]))
    if "NEWS_SCORED_AFTER_THE_FACT" in reasons:  # the fate rule read it (paper-fate/5)
        return "insufficient_evidence", reasons
    if grade == "synthetic":
        return "insufficient_evidence", ["SYNTHETIC_EVIDENCE", *reasons]
    if "INSUFFICIENT_HOLDOUT" in reasons:
        return "insufficient_evidence", reasons
    if "REPLICATION_FAILED" in reasons:
        return "reject", reasons
    if fate.fate in (Fate.INTEGRATE, Fate.KEEP_INDEPENDENT):
        if grade != "post_publication_oos":
            return "keep_watching", ["REPLICATION_ONLY", *reasons]
        return "candidate_for_approval", reasons
    if any(b.status == "supports" for b in buckets):
        return "evolve_and_retest", ["CONDITIONAL_EDGE_ONLY", *reasons]
    if any(c.relation == "complement" for c in production):
        return "evolve_and_retest", ["COMPLEMENTS_PRODUCTION", *reasons]
    if {"COST_FRAGILE", "BAD_PERFORMANCE", "REDUNDANT_WITH_MAIN"} & set(reasons):
        return "reject", reasons
    return "keep_watching", reasons


def _clip(value: float, lo: float, hi: float) -> float:
    return min(max(float(value), lo), hi)


def _effective_lr(raw: float, reliability: float) -> float:
    if raw <= 0:
        raise ValueError("likelihood_ratio must be positive")
    # Reliability shrinks an asserted LR toward no information (1.0).
    return math.exp(_clip(reliability, 0.0, 1.0) * math.log(raw))


def _single_use_log_factors(
    log_lr: float, supported: float, contradicted: float
) -> tuple[float, float]:
    """Log weights of one observation for the sides it supports and contradicts.

    The spec defines LR = P(O | H) / P(O | not H), and "not H" contains the
    other side. Multiplying one side by LR and dividing the other by it
    therefore uses the same observation twice: 3 to 1 becomes 9 to 1 between
    two rivals. These weights are the only ones, relative to hypotheses the
    observation says nothing about, that move the odds of the supported side
    against everything else by exactly LR and the odds of the contradicted
    side by exactly 1/LR. ``supported`` and ``contradicted`` are the prior
    shares of the two sides. With only one side present the weight is LR (or
    1/LR) itself.
    """
    if not supported or not contradicted:
        return log_lr, -log_lr
    ratio = math.exp(log_lr)
    return (
        math.log(ratio * (1.0 - contradicted) + contradicted),
        math.log((1.0 - supported) / ratio + supported),
    )


def bayes_score(
    hypotheses: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    excluded_family: str | None = None,
) -> tuple[
    dict[str, float],
    dict[str, list[dict[str, Any]]],
    dict[str, list[dict[str, Any]]],
]:
    # One strongest observation per evidence family prevents price, close,
    # persistence, and benchmark-adjusted return from counting as independent
    # proof of the same market move.
    by_hyp: dict[str, dict[str, list[dict[str, Any]]]] = {
        h["id"]: {} for h in hypotheses
    }
    details: dict[str, list[dict[str, Any]]] = {h["id"]: [] for h in hypotheses}
    contested: dict[str, list[dict[str, Any]]] = {h["id"]: [] for h in hypotheses}
    for item in evidence:
        # False is a research request, not a historical observation.
        if item["observed"] is not True:
            continue
        family = _source_family(item)
        if family == excluded_family:
            continue
        raw_lr = float(item.get("likelihood_ratio", 2.0))
        reliability = float(item.get("reliability", 0.5))
        result_map = item.get("hypothesis_results", {})
        for hid, result in result_map.items():
            if result == "unknown":
                continue
            lr = _effective_lr(
                raw_lr if result == "support" else 1.0 / raw_lr, reliability
            )
            log_lr = math.log(lr)
            by_hyp[hid].setdefault(family, []).append(
                {
                    "id": item["id"],
                    "family": family,
                    "result": result,
                    "likelihood_ratio": round(lr, 6),
                    "log_likelihood_ratio": log_lr,
                    "reliability": reliability,
                    "source_priority": 0 if (
                        item.get("source_family") == "news_unverified_single_family"
                        or any(
                            token in str(item.get("source_family", item.get("family", ""))).casefold()
                            for token in ("copy", "syndication", "aggregator", "repost")
                        )
                    ) else 1,
                }
            )
    # Numeric log-sum-exp avoids overflow from many otherwise valid
    # hypothesis evidence families, without clipping an optimistic result.
    priors = {
        h["id"]: _numeric(h["prior"], "hypothesis_prior", 1e-15, 1.0)
        for h in hypotheses
    }
    log_mass = {hid: math.log(prior) for hid, prior in priors.items()}
    # Observation id -> the hypotheses that use it, so that one observation
    # is weighed once across all of them.
    used: dict[str, dict[str, dict[str, Any]]] = {}
    for h in hypotheses:
        hid = h["id"]
        for family in sorted(by_hyp[hid]):
            candidates = by_hyp[hid][family]
            strength = max(abs(item["log_likelihood_ratio"]) for item in candidates)
            strongest = [
                item for item in candidates
                if math.isclose(
                    abs(item["log_likelihood_ratio"]),
                    strength,
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
            ]
            directions = {
                1 if item["log_likelihood_ratio"] > 0 else -1
                if item["log_likelihood_ratio"] < 0 else 0
                for item in strongest
            }
            if 1 in directions and -1 in directions:
                contested[hid].append(
                    {
                        "family": family,
                        "observation_ids": sorted(item["id"] for item in strongest),
                    }
                )
                continue
            detail = min(
                strongest,
                key=lambda item: (-item["reliability"], -item["source_priority"], item["id"]),
            )
            used.setdefault(detail["id"], {})[hid] = detail
            details[hid].append(detail)
    prior_total = math.fsum(priors.values())
    for obs_id in sorted(used):
        users = used[obs_id]
        share = {
            side: math.fsum(
                priors[hid] for hid, x in users.items() if x["result"] == side
            )
            / prior_total
            for side in ("support", "contradict")
        }
        # Both sides carry the same asserted ratio, with opposite signs.
        first = next(iter(users.values()))
        log_lr = first["log_likelihood_ratio"]
        if first["result"] == "contradict":
            log_lr = -log_lr
        support, contradict = _single_use_log_factors(
            log_lr, share["support"], share["contradict"]
        )
        for hid, x in users.items():
            log_mass[hid] += support if x["result"] == "support" else contradict
    highest = max(log_mass.values())
    scaled = {hid: math.exp(x - highest) for hid, x in log_mass.items()}
    total = math.fsum(scaled.values())
    if not math.isfinite(total) or total <= 0:
        raise ValueError("evidence produced no valid posterior mass")
    for rows in contested.values():
        rows.sort(key=lambda item: item["family"])
    return {hid: value / total for hid, value in scaled.items()}, details, contested


WASH_SALE_DAYS = 30


def _add_year(d: date) -> date:
    try:
        return d.replace(year=d.year + 1)
    except ValueError:  # Feb 29
        return d.replace(year=d.year + 1, day=28)


def holding_term(acquired: date | None, sold: date) -> str:
    """'long' only if held more than one year; unknown dates are 'short'."""
    if acquired is None:
        return "short"
    return "long" if sold > _add_year(acquired) else "short"


def plan_sale(
    lots: list[Lot],
    dollars: float,
    sold_on: date,
    rates: dict[str, float],
    method: str = "min_tax",
) -> dict[str, Any]:
    """Select lots to sell ``dollars`` of a position and report realized gains.

    ``rates`` maps 'short' and 'long' to the marginal tax rate on a gain of that
    term (used only to rank lots for method ``min_tax``).
    """
    if method not in ("min_tax", "fifo", "hifo"):
        raise ValueError(f"unknown lot method {method!r}")
    items = []
    for lot in lots:
        term = holding_term(lot.acquired, sold_on)
        basis = lot.basis if lot.basis is not None else 0.0  # unknown basis: worst case
        frac_gain = (lot.value - basis) / lot.value if lot.value else 0.0
        items.append(
            {
                "lot": lot,
                "term": term,
                "frac_gain": frac_gain,
                "basis_unknown": lot.basis is None,
                "date_unknown": lot.acquired is None,
            }
        )
    if method == "min_tax":
        items.sort(key=lambda i: rates[i["term"]] * i["frac_gain"])
    elif method == "hifo":
        items.sort(key=lambda i: i["frac_gain"])
    else:
        items.sort(
            key=lambda i: (i["lot"].acquired is None, i["lot"].acquired or date.max)
        )
    remaining = max(0.0, dollars)
    out = {
        "short_gain": 0.0,
        "long_gain": 0.0,
        "sold": 0.0,
        "lots": [],
        "basis_unknown": False,
        "date_unknown": False,
        "shortfall": 0.0,
    }
    for i in items:
        if remaining <= 1e-9:
            break
        take = min(remaining, i["lot"].value)
        gain = take * i["frac_gain"]
        out["short_gain" if i["term"] == "short" else "long_gain"] += gain
        out["sold"] += take
        out["basis_unknown"] |= i["basis_unknown"]
        out["date_unknown"] |= i["date_unknown"]
        out["lots"].append(
            {
                "ticker": i["lot"].ticker,
                "sold": take,
                "term": i["term"],
                "gain": gain,
                "basis_unknown": i["basis_unknown"],
                "date_unknown": i["date_unknown"],
            }
        )
        remaining -= take
    out["shortfall"] = remaining
    return out


def wash_sale_flag(
    ticker: str,
    loss: float,
    asof: date,
    recent_purchases: list[dict[str, Any]],
    applies: bool,
) -> bool:
    """True if a loss sale falls inside the 30-day window of a purchase."""
    if not applies or loss >= 0:
        return False
    for p in recent_purchases or []:
        if str(p.get("ticker", "")).upper() != ticker:
            continue
        d = p.get("date")
        d = date.fromisoformat(d) if isinstance(d, str) else d
        if d and abs((asof - d).days) <= WASH_SALE_DAYS:
            return True
    return False


# ----------------------------------------------------------------- the allocation rules
def held_lots(
    ticker: str,
    market_value: float | None,
    quantity: float | None,
    rows: list[dict[str, Any]],
) -> list[Lot] | None:
    """The rows of the lots file for one holding, valued at today's price.

    ``rows`` are complete rows of ``rfa.tax_lot_sources.load_lots``. Returns None when the
    holding's value or share count is unknown, so its lots can't be valued. Raises when the
    lots don't add up to the shares held, because the missing shares' cost is unknown.
    """
    if not market_value or not quantity:
        return None
    total = math.fsum(row["quantity"] for row in rows)
    if abs(total - quantity) > 1e-4 * quantity:
        raise ValueError(f"{ticker}: lots add up to {total:g} shares, not {quantity:g}")
    lots = []
    for row in rows:
        value = market_value * row["quantity"] / total
        sheltered = row["tax_character"] == "tax_advantaged"
        lots.append(
            Lot(
                ticker,
                value,
                # No gain to tax: the sale stays inside the account.
                value if sheltered else row["quantity"] * row["cost_basis_per_unit"],
                date.fromisoformat(row["acquired_at"]),
                row["account"],
            )
        )
    return lots


def sale_tax(
    lots: list[Lot], dollars: float, sold_on: date, rates: dict[str, float]
) -> dict[str, float]:
    """The tax on selling ``dollars`` of a holding, taking the least-taxed lots first.

    Only gains are taxed. A loss is reported but not counted as a saving: whether it can be
    used depends on the year's other gains and on purchases within 30 days.
    """
    sale = plan_sale(lots, dollars, sold_on, rates, "min_tax")
    if sale["shortfall"] > 1e-6 * max(1.0, dollars):
        raise ValueError("sale is larger than the lots held")
    gains = [(row["gain"], rates[row["term"]]) for row in sale["lots"]]
    return {
        "tax": math.fsum(max(0.0, gain) * rate for gain, rate in gains),
        "gain": math.fsum(max(0.0, gain) for gain, _ in gains),
        "loss_not_counted": math.fsum(max(0.0, -gain) for gain, _ in gains),
    }


def _fraction(value: object, name: str) -> float:
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a number between 0 and 1")
    return float(value)


def target_bounds(
    assets: list[str], target: object, band: object
) -> tuple[list[float], list[float]]:
    """Lowest and highest weight of each asset around the target mix.

    ``target`` gives every asset its long-term weight and adds up to 1. ``band`` is how far
    a weight may drift before a trade is due (0.05 is five points of the portfolio). An
    asset that the mix leaves out is an error: 0 has to be written down to mean "sell it".
    """
    if type(target) is not dict or any(type(a) is not str for a in target):
        raise ValueError("target mix must map each asset to its weight")
    weights = {a.strip().upper(): _fraction(w, "target weight") for a, w in target.items()}
    drift = _fraction(band, "target band")
    if len(weights) != len(target) or abs(math.fsum(weights.values()) - 1.0) > 1e-6:
        raise ValueError("target mix must list each asset once and add up to 1")
    if set(assets) - set(weights):
        raise ValueError("target mix leaves out an asset")
    if any(w > 0 for a, w in weights.items() if a not in assets):
        raise ValueError("target mix has an asset outside the universe")
    mix = [weights[a] for a in assets]
    return [max(w - drift, 0.0) for w in mix], [min(w + drift, 1.0) for w in mix]


def outside_band(weights: list[float], low: list[float], high: list[float]) -> bool:
    """True when any weight is outside its bounds by more than solver precision."""
    return any(not lo - 1e-6 <= w <= hi + 1e-6 for lo, w, hi in zip(low, weights, high))


def narrow_bounds(floor, cap, low, high):
    lo, hi = np.maximum(floor, low), np.minimum(cap, high)
    if (
        (lo > hi + 1e-10).any()
        or math.fsum(lo) > 1.0 + 1e-10
        or math.fsum(hi) < 1.0 - 1e-10
    ):
        return None
    return np.minimum(lo, hi).tolist(), hi.tolist()


def target_obstacle(now, low, high, can_sell, turnover_cap):
    must_sell = np.maximum(np.subtract(now, high), 0.0)
    must_buy = np.maximum(np.subtract(low, now), 0.0)
    if (must_sell[~np.asarray(can_sell, dtype=bool)] > 1e-9).any():
        return "target_mix_needs_a_blocked_sale"
    if turnover_cap is not None and (
        2 * max(math.fsum(must_sell), math.fsum(must_buy)) > turnover_cap + 1e-9
    ):
        return "target_mix_needs_more_turnover"
    return None


def trade_improvement(mu, now, new):
    return math.fsum(m * (b - a) for m, a, b in zip(mu, now, new))


def restores_loss_budget(before, after, budget):
    return after <= budget + 1e-9 < before - 1e-9


def exact_weights(solved: list[float], low: list[float], high: list[float]) -> list[float]:
    """The solver's weights without its rounding noise, adding up to exactly 1.

    The gate refuses a total that is off by any amount. The last crumbs (under 1e-9) go to
    the asset furthest from its own limits, so that no limit is crossed by them.
    """
    weights = [float(min(max(round(w, 12), lo), hi)) for w, lo, hi in zip(solved, low, high)]
    room = [min(w - lo, hi - w) for w, lo, hi in zip(weights, low, high)]
    i = room.index(max(room))
    others = math.fsum(w for j, w in enumerate(weights) if j != i)
    weights[i] = max(0.0, 1.0 - others)
    for _ in range(4):
        total = math.fsum(weights)
        if total == 1.0:
            break
        weights[i] = max(0.0, math.nextafter(weights[i], math.inf if total < 1 else -math.inf))
    return weights
