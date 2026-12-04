"""Matched chronological, net-of-assumed-cost investment baselines.

All baseline signals use only historical closes known on the signal date.
Trades occur in the next return interval. Metrics use only candidate's OOS
intervals, and a paired block bootstrap over non-overlapping 21-session
windows. This is screening, NOT evidence that vendor data are as-of vintages
or fills executable at modeled prices.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import backtest
from .baselines import paired_block_bootstrap
from .risk import risk_report


class IncompleteBaselineEvidence(ValueError):
    """A required practical benchmark is unavailable; no OOS edge verdict."""


def _validated_price_panel(close: pd.DataFrame, benchmark: str,
                           lookback: int) -> None:
    """Refuse selective omission of bad benchmark-training sessions."""
    if (not isinstance(close, pd.DataFrame) or close.empty
            or not close.index.is_unique or not close.index.is_monotonic_increasing
            or not close.columns.is_unique
            or type(lookback) is not int or lookback < 20
            or len(close) < lookback + 2
            or not isinstance(benchmark, str) or not benchmark
            or benchmark == "CASH" or benchmark not in close.columns
            or any(not isinstance(col, str) or not col.strip()
                   for col in close.columns)
            or any(not pd.api.types.is_numeric_dtype(dtype)
                   or pd.api.types.is_bool_dtype(dtype)
                   for dtype in close.dtypes)):
        raise IncompleteBaselineEvidence("incomplete or invalid baseline price panel")
    values = close.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise IncompleteBaselineEvidence("incomplete or invalid baseline price panel")
    if "CASH" in close and (close["CASH"] != close["CASH"].iloc[0]).any():
        raise IncompleteBaselineEvidence("CASH cannot carry a changing price return")


def baseline_targets(close: pd.DataFrame, *, benchmark: str = "SPY",
                     lookback: int = 63,
                     rebalance_every: int = 21,
                     annual_vol_target: float = 0.10) -> dict[str, pd.DataFrame]:
    _validated_price_panel(close, benchmark, lookback)
    if (type(rebalance_every) is not int or rebalance_every < 1
            or isinstance(annual_vol_target, bool)
            or not isinstance(annual_vol_target, (int, float))
            or not 0 < annual_vol_target < 1):
        raise ValueError("invalid economic baseline configuration")
    risky = [column for column in close.columns if column != "CASH"]
    if not risky:
        raise ValueError("no risky assets available")
    first = close.index[0]
    targets = {
        "benchmark_buy_hold": pd.DataFrame(
            {a: [1.0 if a == benchmark else 0.0] for a in risky},
            index=[first]),
        "equal_weight_buy_hold": pd.DataFrame(
            {a: [1 / len(risky)] for a in risky}, index=[first]),
    }
    rets = close[risky].pct_change(fill_method=None)
    dates = close.index[lookback::rebalance_every]
    inverse_rows, vol_rows = [], []
    for date in dates:
        historical = rets.loc[:date].iloc[-lookback:]
        if (len(historical) != lookback
                or not np.isfinite(historical.to_numpy(dtype=float)).all()):
            raise IncompleteBaselineEvidence("incomplete rolling baseline training fold")
        sigma = historical.std(ddof=1) * np.sqrt(252)
        if (sigma <= 1e-9).any() or not np.isfinite(sigma).all():
            raise IncompleteBaselineEvidence("degenerate or unestimable rolling baseline volatility")
        inv = 1 / sigma
        weights = inv / inv.sum()
        inverse_rows.append((date, weights.to_dict()))
        benchmark_sigma = float(sigma[benchmark])
        fractional = min(1.0, annual_vol_target / benchmark_sigma)
        vol_rows.append((date, {a: fractional if a == benchmark else 0.0
                                for a in risky}))
    if not inverse_rows or not vol_rows:
        raise IncompleteBaselineEvidence("no complete rolling economic baselines available")
    targets["inverse_vol_rolling"] = pd.DataFrame(
        [w for _, w in inverse_rows],
        index=[t for t, _ in inverse_rows], columns=risky).fillna(0.0)
    targets["benchmark_vol_target"] = pd.DataFrame(
        [w for _, w in vol_rows],
        index=[t for t, _ in vol_rows], columns=risky).fillna(0.0)
    return targets


def simultaneous_benchmark_bootstrap(
    paired_differences: dict[str, np.ndarray], *,
    block: int = 4, n_boot: int = 500, seed: int = 0,
) -> dict:
    """One-sided simultaneous 95% lower bounds for candidate vs EVERY baseline.

    All benchmark comparisons must use the exact same chronologically paired
    OOS fold indices. Shared moving-block draws preserve the covariance among
    competing benchmarks. A max-error bootstrap gives familywise coverage
    for this predeclared benchmark family (NOT for candidate/model selection).

    A local numerical BETTER_THAN_ALL is still only research evidence, never
    an externally verified economic advantage or trade authorization.
    """
    if (not isinstance(paired_differences, dict) or not paired_differences
            or any(not isinstance(k, str) or not k.strip()
                   for k in paired_differences)
            or type(block) is not int or block < 1
            or type(n_boot) is not int or n_boot < 1
            or type(seed) is not int or seed < 0):
        raise ValueError("invalid joint bootstrap contract")
    columns = []
    names = list(paired_differences)
    size = None
    for key in names:
        data = np.asarray(paired_differences[key])
        if data.ndim != 1 or data.dtype.kind not in ("i", "u", "f"):
            raise ValueError("joint bootstrap requires numeric one-dimensional fold series")
        value = np.asarray(data, dtype=float)
        if (not np.isfinite(value).all()
                or (size is not None and len(value) != size)):
            raise ValueError("joint bootstrap requires complete matched finite folds")
        size = len(value)
        columns.append(value)
    n = size or 0
    if block > n and n >= 8:
        raise ValueError("joint bootstrap block exceeds fold count")
    matrix = np.column_stack(columns) if n else np.empty((0, len(names)))
    means = matrix.mean(axis=0) if n else np.zeros(len(names))
    if n and not np.isfinite(means).all():
        raise ValueError("nonfinite joint bootstrap mean")
    output = {
        "method": "shared_block_max_error_simultaneous_lower_95",
        "baseline_names": names,
        "n_folds": n,
        "n_baselines": len(names),
        "n_boot": n_boot,
        "block_folds": block,
        "mean_improvement_by_baseline": {
            name: float(value) if n else None
            for name, value in zip(names, means)
        },
        "simultaneous_lower_95_by_baseline": None,
        "verdict": "INCONCLUSIVE",
        "reason_codes": [],
        "economically_validated": False,
        "promotion_authorized": False,
        "broker_execution_allowed": False,
    }
    if n < 8:
        output["reason_codes"] = ["too_few_nonoverlapping_folds"]
        return output
    # Pre-register a sufficiently large simulation count before interpreting
    # joint bounds. Caller B=20 may be useful for test smoke but not inference.
    if n_boot < 200:
        output["reason_codes"] = ["too_few_bootstrap_replicates"]
        return output

    rng = np.random.default_rng(seed)
    nblocks = int(np.ceil(n / block))
    maximum_errors = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=nblocks)
        indices = np.concatenate([
            np.arange(start, start + block) for start in starts
        ])[:n]
        boot_mean = matrix[indices].mean(axis=0)
        if not np.isfinite(boot_mean).all():
            raise ValueError("joint bootstrap sample overflow")
        # Simultaneous one-sided lower confidence correction, preserving
        # cross-benchmark dependence via the SAME sampled block indices.
        maximum_errors[i] = np.max(means - boot_mean)
    # A negative estimated quantile must never make a lower confidence
    # bound more optimistic than its own observed paired mean.
    critical = max(0.0, float(np.quantile(
        maximum_errors, 0.95, method="higher")))
    lower = means - critical
    if not np.isfinite(lower).all():
        raise ValueError("nonfinite simultaneous confidence bounds")
    output["simultaneous_lower_95_by_baseline"] = {
        name: float(bound) for name, bound in zip(names, lower)
    }
    output["simultaneous_95_max_error"] = critical
    if (lower > 0).all():
        output["verdict"] = "BETTER_THAN_ALL_NUMERICALLY"
        output["reason_codes"] = ["source_and_selection_validation_still_required"]
    else:
        output["reason_codes"] = ["joint_superiority_not_established"]
    return output


def compare_net_cost_baselines(close: pd.DataFrame,
                               candidate_returns: pd.Series, *,
                               benchmark: str = "SPY",
                               cost_bps: float = 5.0,
                               lookback: int = 63,
                               rebalance_every: int = 21,
                               n_boot: int = 500) -> dict:
    if (not isinstance(candidate_returns, pd.Series)
            or not pd.api.types.is_numeric_dtype(candidate_returns.dtype)
            or pd.api.types.is_bool_dtype(candidate_returns.dtype)):
        raise ValueError("candidate must be numeric observed net returns")
    candidate = candidate_returns.astype(float)
    if (candidate.empty or not candidate.index.is_unique
            or not candidate.index.isin(close.index).all()
            or not candidate.index.is_monotonic_increasing
            or not np.isfinite(candidate.to_numpy()).all()
            or (candidate < -1.0).any()):
        raise ValueError("candidate must be finite chronological returns on price sessions")
    if type(n_boot) is not int or n_boot < 1:
        raise ValueError("n_boot must be positive integer")
    if (isinstance(cost_bps, bool) or not isinstance(cost_bps, (int, float))
            or not np.isfinite(cost_bps) or cost_bps < 0):
        raise ValueError("cost_bps must be finite and nonnegative")
    if not np.isfinite(np.cumprod(1 + candidate.to_numpy())).all():
        raise ValueError("candidate compounded wealth is nonfinite")
    if len(candidate) < 21:
        raise IncompleteBaselineEvidence(
            "insufficient observed candidate sessions for one 21-session comparison")
    # The 21-session compounded-return comparator cannot silently stitch
    # arbitrary disjoint OOS periods together. Those require explicit
    # fold-aware evaluation, which this simple screening API lacks.
    positions = close.index.get_indexer(candidate.index)
    if len(positions) > 1 and not np.all(np.diff(positions) == 1):
        raise ValueError("candidate OOS sessions must be contiguous price sessions")
    all_target = baseline_targets(
        close, benchmark=benchmark, lookback=lookback,
        rebalance_every=rebalance_every)
    rows = {}
    matched_differences: dict[str, np.ndarray] = {}
    partial_tail = len(candidate) % 21
    for name, signals in all_target.items():
        bt = backtest(close, signals, cost_bps=cost_bps)
        base = bt["returns"].reindex(candidate.index)
        if base.isna().any():
            raise ValueError("baseline cannot align to candidate test intervals")
        # Group the same OOS sessions (not different benchmark dates) into
        # non-overlapping monthly windows to preserve chronological pairing.
        improvements = []
        for start in range(0, len(candidate) - 20, 21):
            end = start + 21
            cand_window = float(np.prod(1 + candidate.iloc[start:end]) - 1)
            base_window = float(np.prod(1 + base.iloc[start:end]) - 1)
            if not all(np.isfinite(v) for v in (cand_window, base_window)):
                raise ValueError("nonfinite matched OOS economic window")
            improvements.append(cand_window - base_window)
        aligned = np.asarray(improvements, dtype=float)
        matched_differences[name] = aligned
        comparison = paired_block_bootstrap(
            aligned, block=4, n_boot=n_boot, seed=0)
        # A low-N confidence interval is unknown, not JSON NaN/Infinity.
        # Preserve this descriptive mean while prohibiting finite-looking
        # significance claims and keeping the public report JSON-safe.
        if not all(np.isfinite(bound) for bound in comparison["ci"]):
            comparison["ci"] = (None, None)
        baseline_metrics = risk_report(base)
        rows[name] = {
            "baseline": {"n_oos_sessions": len(base),
                         "total_return_oos": float(np.prod(1 + base) - 1),
                         "annualized_return": baseline_metrics["annualized"],
                         "sharpe": baseline_metrics["sharpe"],
                         "max_drawdown": baseline_metrics["max_drawdown"]},
            "paired_21_session_windows": comparison,
            "candidate_vs_baseline": comparison["verdict"],
        }
    joint = simultaneous_benchmark_bootstrap(
        matched_differences, block=4, n_boot=n_boot, seed=0)
    if partial_tail:
        # A selectively ignored last period can contain the worst realized
        # losses. Invalidate the overall verdict rather than promoting on a
        # convenient subset of fully elapsed 21-session blocks.
        joint["verdict"] = "INCONCLUSIVE"
        joint["reason_codes"] = ["incomplete_final_21_session_oos_window"]
        joint["simultaneous_lower_95_by_baseline"] = None
    joint["n_unscored_oos_sessions"] = partial_tail
    joint["complete_21_session_coverage"] = partial_tail == 0
    # The individual tests are descriptive, not a familywise approval and
    # especially not an independently source-attested model selection.
    # This is a pre-approval economic SCREEN, never self-promotion.
    return {
        "status": "research_screening_only",
        "benchmark": benchmark,
        "annual_vol_target": 0.10,
        "cost_bps_per_unit_risky_turnover": cost_bps,
        "matched_oos_sessions": len(candidate),
        "comparisons": rows,
        "candidate_vs_best_practical": joint,
        "positive_economic_edge_proven": False,
        "promotion_authorized": False,
        "broker_execution_allowed": False,
        "limitations": [
            "Input close prices are not independently verified PIT adjusted vintages.",
            "Calendar/corporate actions, impact, spread, taxes and fills are missing.",
            "The joint max-error screen corrects only comparisons across this baseline family; candidate/model selection and blocked walk-forward folds remain untested.",
            "Partial final OOS windows block a joint verdict rather than being scored selectively.",
            "Non-overlapping 21-session windows assume one consistent exchange calendar.",
        ],
    }
