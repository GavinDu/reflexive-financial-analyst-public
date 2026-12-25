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
* ``paired_block_bootstrap_pvalue``: the same for any statistic of two
  aligned series (e.g. a drawdown difference), resampling both together.
* ``cost_stress``: net performance at multiples of the assumed cost and the
  break-even cost.

All Sharpe ratios here are PER PERIOD (not annualized), because that is the
scale the PSR formula uses.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import NormalDist

import numpy as np

EULER_GAMMA = 0.5772156649015329
_N = NormalDist()


def _finite_array(values: Sequence[float], name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a finite one-dimensional series")
    return arr


def sharpe_moments(returns: Sequence[float]) -> dict:
    """Per-period Sharpe, sample size, skew and (non-excess) kurtosis."""
    r = _finite_array(returns, "returns")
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


_MAX_DRAWS = 1_000_000  # block starts held at once, so memory stays small


def _resampled_means_at_least(
    x: np.ndarray, level: float, block: int, n_boot: int, rng: np.random.Generator
) -> int:
    """How many moving-block resamples of ``x`` have a mean of at least ``level``.

    Running totals give each block's sum by one subtraction, for all resamples
    at once. The starts are the ones that drawing resample by resample gives. A
    mean that rounding could put on the wrong side of ``level`` is computed again
    from its own days, so the count is the one adding up every resample gives.
    """
    n = len(x)
    nb = math.ceil(n / block)
    tail = n - (nb - 1) * block  # the last block is cut so a resample has n days
    total = np.concatenate([[0.0], np.cumsum(x)])
    rounding = 4 * nb * n * np.finfo(float).eps * float(np.abs(x).max())
    rows = max(_MAX_DRAWS // nb, 1)
    count = 0
    for done in range(0, n_boot, rows):
        starts = rng.integers(0, n - block + 1, (min(rows, n_boot - done), nb))
        full, last = starts[:, :-1], starts[:, -1]
        means = ((total[full + block] - total[full]).sum(axis=1)
                 + total[last + tail] - total[last]) / n
        for i in np.flatnonzero(np.abs(means - level) <= rounding):
            means[i] = np.concatenate([x[s : s + block] for s in starts[i]])[:n].mean()
        count += int((means >= level).sum())
    return count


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
    count = _resampled_means_at_least(
        d - d.mean(), observed, block, n_boot, np.random.default_rng(seed))
    p = (1 + count) / (n_boot + 1)
    return {"mean": observed, "p_value": float(p), "n": n, "block": block}


def paired_block_bootstrap_pvalue(
    x: Sequence[float],
    y: Sequence[float],
    statistic,
    block: int = 21,
    n_boot: int = 2000,
    seed: int = 0,
    tol: float = 1e-12,
) -> dict:
    """One-sided p-value for ``statistic(x, y) > 0`` by a paired moving-block bootstrap.

    Both series are resampled with the same block starts, so their
    dependence is kept. The p-value is the share of resamples whose
    statistic is not above ``tol`` (percentile bootstrap): unlike the
    re-centred form used for a mean, it stays sensible for skewed path
    statistics such as a drawdown difference. A resample whose statistic is
    not finite counts against the claim.
    """
    a = _finite_array(x, "x")
    b = _finite_array(y, "y")
    n = len(a)
    if len(b) != n:
        raise ValueError("paired series must be aligned")
    if type(block) is not int or block < 1 or type(n_boot) is not int or n_boot < 99:
        raise ValueError("invalid bootstrap controls")
    observed = float(statistic(a, b)) if n else math.nan
    if n < 2 * block or not math.isfinite(observed):
        return {"statistic": observed if math.isfinite(observed) else None,
                "p_value": 1.0, "n": n, "block": block,
                "note": "too few observations" if n < 2 * block else "statistic not finite"}
    if n * n_boot > 50_000_000:
        raise ValueError("bootstrap exceeds bounded work budget")
    rng = np.random.default_rng(seed)
    nb = math.ceil(n / block)
    exceed = 0
    for _ in range(n_boot):
        starts = rng.integers(0, n - block + 1, nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        s = float(statistic(a[idx], b[idx]))
        if not math.isfinite(s) or s <= tol:
            exceed += 1
    p = (1 + exceed) / (n_boot + 1)
    return {"statistic": observed, "p_value": float(p), "n": n, "block": block}


def max_drawdown(returns: Sequence[float]) -> float:
    r = _finite_array(returns, "returns")
    if len(r) == 0:
        return 0.0
    eq = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    return float((eq / peak - 1.0).min())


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
