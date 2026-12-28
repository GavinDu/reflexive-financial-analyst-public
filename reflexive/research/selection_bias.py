"""Selection-bias statistics for a research loop that tests many ideas.

A pipeline that backtests new candidates every day is a multiple-testing
machine. A fixed Sharpe threshold lets roughly 1 in 20 null ideas through
at a 5% gate, and the expected best Sharpe among N useless trials grows with
N. These helpers make the bar rise with the number of trials:

* ``probabilistic_sharpe_ratio``: probability the true Sharpe exceeds a
  benchmark, adjusted for sample length, skew and fat tails
  (Bailey and Lopez de Prado, 2012).
* ``expected_max_sharpe`` and ``deflated_sharpe_ratio``: the PSR against the
  Sharpe the best of N null trials would show by luck
  (Bailey and Lopez de Prado, 2014).
* ``holm_adjust``: Holm step-down adjustment of a family of p-values.
* ``block_bootstrap_pvalue``: one-sided paired block-bootstrap p-value for a
  positive mean difference, keeping serial dependence within blocks.
* ``paired_block_bootstrap_pvalue``: the same for a statistic of two aligned
  series, resampling both together.
* ``max_drawdown``: the deepest fall of a compounded path from its peak.
* ``cost_stress``: net performance at multiples of the assumed cost and the
  break-even cost.

The Rust core works all of it out; the random block starts are drawn here, with NumPy's
generator, so a seed keeps giving the same p-value.

All Sharpe ratios here are PER PERIOD (not annualized), because that is the
scale the PSR formula uses.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from typing import Literal

import numpy as np

from rfa_core import native as _native


def _finite_array(values: Sequence[float], name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a finite one-dimensional series")
    return arr


def sharpe_moments(returns: Sequence[float]) -> dict:
    """Per-period Sharpe, sample size, skew and (non-excess) kurtosis."""
    r = _finite_array(returns, "returns")
    sharpe, skew, kurtosis = _native.sharpe_moments(r)
    return {"sharpe": sharpe, "n": len(r), "skew": skew, "kurtosis": kurtosis}


def probabilistic_sharpe_ratio(
    sharpe: float, benchmark: float, n: int, skew: float, kurtosis: float
) -> float:
    """P(true per-period Sharpe > benchmark). NaN inputs give 0.0 (fail closed)."""
    return _native.probabilistic_sharpe_ratio(sharpe, benchmark, n, skew, kurtosis)


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """Expected maximum per-period Sharpe among ``n_trials`` null trials."""
    if type(n_trials) is not int or n_trials < 1:
        raise ValueError("n_trials must be a positive integer")
    return _native.expected_max_sharpe(n_trials, sharpe_variance)


def trial_sharpe_variance(trial_sharpes: Sequence[float], n_obs: int) -> float:
    """Variance of Sharpe across trials, floored at the null sampling variance.

    With few recorded trials the sample variance is unreliable and can be
    near zero, which would make the deflation vanish. Under the null the
    estimated per-period Sharpe has variance about 1/n_obs, so that is the
    floor.
    """
    if n_obs < 2:
        raise ValueError("n_obs must be at least 2")
    return _native.trial_sharpe_variance([float(s) for s in trial_sharpes], n_obs)


def deflated_sharpe_ratio(
    returns: Sequence[float], n_trials: int, sharpe_variance: float
) -> dict:
    """DSR: PSR measured against the expected best Sharpe of the trial family."""
    m = sharpe_moments(returns)
    sr0 = expected_max_sharpe(n_trials, sharpe_variance)
    dsr = probabilistic_sharpe_ratio(
        m["sharpe"], sr0, m["n"], m["skew"], m["kurtosis"]
    )
    return {
        **m,
        "n_trials": n_trials,
        "sharpe_variance": sharpe_variance,
        "expected_max_null_sharpe": sr0,
        "dsr": dsr,
    }


def holm_adjust(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    return _native.holm_adjust([float(v) for v in pvalues])


_MAX_DRAWS = 1_000_000  # block starts held at once, so memory stays small


def block_starts(n: int, block: int, n_boot: int, rng: np.random.Generator
                 ) -> Iterator[np.ndarray]:
    """The first day of every block, a row per resample, in batches.

    The starts are the ones that drawing resample by resample gives.
    """
    nb = math.ceil(n / block)
    rows = max(_MAX_DRAWS // nb, 1)
    for done in range(0, n_boot, rows):
        yield rng.integers(0, n - block + 1, (min(rows, n_boot - done), nb))


def block_bootstrap_pvalue(
    diffs: Sequence[float], block: int = 21, n_boot: int = 2000, seed: int = 0
) -> dict:
    """One-sided p-value for mean(diffs) > 0 by a centred moving-block bootstrap.

    The bootstrap distribution is re-centred on zero (the null), so the
    p-value is the share of null resamples whose mean is at least the
    observed mean.
    """
    d = _finite_array(diffs, "diffs")
    n = len(d)
    if type(block) is not int or block < 1 or type(n_boot) is not int or n_boot < 99:
        raise ValueError("invalid bootstrap controls")
    if n < 2 * block:
        return {"mean": float(d.mean()) if n else math.nan, "p_value": 1.0,
                "n": n, "block": block, "note": "too few observations"}
    if n * n_boot > 50_000_000:
        raise ValueError("bootstrap exceeds bounded work budget")
    observed = float(d.mean())
    centred = d - d.mean()
    count = sum(
        int((_native.block_bootstrap_means(centred, starts, block) >= observed).sum())
        for starts in block_starts(n, block, n_boot, np.random.default_rng(seed)))
    p = (1 + count) / (n_boot + 1)
    return {"mean": observed, "p_value": float(p), "n": n, "block": block}


def paired_block_bootstrap_pvalue(
    x: Sequence[float],
    y: Sequence[float],
    statistic: Literal["downside_gain", "growth_gap"],
    block: int = 21,
    n_boot: int = 2000,
    seed: int = 0,
    tol: float = 1e-12,
    margin: float = 0.0,
) -> dict:
    """One-sided p-value for ``statistic(x, y) > 0`` by a paired moving-block bootstrap.

    Both series are resampled with the same block starts, so their
    dependence is kept. The p-value is the share of resamples whose
    statistic is not above ``tol`` (percentile bootstrap): unlike the
    re-centred form used for a mean, it stays sensible for skewed statistics.
    A resample whose statistic is not finite counts against the claim.

    ``"downside_gain"`` is the fall in downside semivariance from ``y`` to ``x``, and
    ``"growth_gap"`` the daily log growth of ``x`` over ``y`` plus ``margin``. Both bring
    ``y`` to the volatility of ``x`` first.
    """
    a = _finite_array(x, "x")
    b = _finite_array(y, "y")
    n = len(a)
    if len(b) != n:
        raise ValueError("paired series must be aligned")
    if type(block) is not int or block < 1 or type(n_boot) is not int or n_boot < 99:
        raise ValueError("invalid bootstrap controls")
    if statistic == "downside_gain":
        observed = _native.overlay_downside_gain(a, b)
    else:
        observed = _native.overlay_growth_gap(a, b, margin)
    if n < 2 * block or not math.isfinite(observed):
        return {"statistic": observed if math.isfinite(observed) else None,
                "p_value": 1.0, "n": n, "block": block,
                "note": "too few observations" if n < 2 * block else "statistic not finite"}
    if n * n_boot > 50_000_000:
        raise ValueError("bootstrap exceeds bounded work budget")
    exceed = sum(
        _native.paired_bootstrap_exceed(a, b, starts, block, statistic, margin, tol)
        for starts in block_starts(n, block, n_boot, np.random.default_rng(seed)))
    p = (1 + exceed) / (n_boot + 1)
    return {"statistic": observed, "p_value": float(p), "n": n, "block": block}


def max_drawdown(returns: Sequence[float]) -> float:
    r = _finite_array(returns, "returns")
    return _native.max_drawdown(_native.value_path(r))


def cost_stress(
    gross: Sequence[float],
    turnover: Sequence[float],
    cost_bps: float,
    multipliers: Sequence[float] = (1.0, 2.0, 3.0),
    freq: int = 252,
) -> dict:
    """Net mean and Sharpe at cost multiples, plus the break-even cost in bps.

    ``turnover`` is the traded fraction of capital per period (one-way sum of
    absolute weight changes). Cost per period = turnover * cost_bps / 1e4.
    """
    g = _finite_array(gross, "gross returns")
    t = _finite_array(turnover, "turnover")
    if not math.isfinite(cost_bps) or cost_bps < 0:
        raise ValueError("cost_bps must be finite and non-negative")
    rows, breakeven = _native.cost_stress(g, t, cost_bps, list(multipliers), freq)
    return {
        "by_multiplier": {
            f"x{m:g}": {"annualized_mean": mean, "annualized_sharpe": sharpe}
            for m, (mean, sharpe) in zip(multipliers, rows, strict=True)},
        "breakeven_cost_bps": breakeven,
    }
