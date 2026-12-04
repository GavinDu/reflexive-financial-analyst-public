"""Same-input, same-clock tri-engine comparison; never a promotion or fill claim.

The canonical model, pinned VectorBT and NautilusTrader model different cash,
fee, event and fill assumptions. Comparisons are *measurements*, not a parity
threshold and not evidence that source bars were executable or point-in-time.
"""
from __future__ import annotations

import math
from copy import deepcopy

import numpy as np
import pandas as pd

REQUIRED_ENGINES = ("canonical", "vectorbt", "nautilus")
PAIRS = (("canonical", "vectorbt"), ("canonical", "nautilus"),
         ("vectorbt", "nautilus"))


def paired_engine_audit(
    source_index: pd.DatetimeIndex, results: dict[str, dict], *,
    cost_bps: float,
) -> dict:
    """Independently check matched session, arithmetic and NAV for all engines.

    Any missing/truncated/nonfinite ledger blocks an economic comparison.
    No unobserved session is inserted or dropped and no engine is made to
    match a chosen percentage tolerance.
    """
    if (not isinstance(source_index, pd.DatetimeIndex)
            or source_index.empty or source_index.hasnans
            or not source_index.is_unique or not source_index.is_monotonic_increasing
            or type(cost_bps) not in (int, float)
            or not math.isfinite(cost_bps) or not 0 <= cost_bps <= 1000
            or not isinstance(results, dict)
            or set(results) != set(REQUIRED_ENGINES)):
        raise ValueError("multi-engine audit requires complete matched source sessions")
    returns: dict[str, np.ndarray] = {}
    equities: dict[str, np.ndarray] = {}
    by_engine = {}
    for name in REQUIRED_ENGINES:
        report = results[name]
        if (not isinstance(report, dict)
                or not isinstance(report.get("returns"), pd.Series)
                or not isinstance(report.get("equity"), pd.Series)):
            raise TypeError(f"multi-engine audit missing return/NAV contract: {name}")
        ret = report["returns"]
        eq = report["equity"]
        if (not ret.index.equals(source_index)
                or not eq.index.equals(source_index)
                or not pd.api.types.is_numeric_dtype(ret.dtype)
                or pd.api.types.is_bool_dtype(ret.dtype)
                or not pd.api.types.is_numeric_dtype(eq.dtype)
                or pd.api.types.is_bool_dtype(eq.dtype)):
            raise ValueError(f"multi-engine audit session/metric mismatch: {name}")
        r = ret.to_numpy(dtype=float)
        nav = eq.to_numpy(dtype=float)
        if (not np.isfinite(r).all() or not np.isfinite(nav).all()
                or (r <= -1).any() or (nav <= 0).any()):
            raise ValueError(f"multi-engine audit invalid NAV/return evidence: {name}")
        normal = nav / nav[0]
        # A matched return stream must reconstruct the reported NAV. Silent
        # NaN-filled difference or a post-hoc fee subtraction is not a pass.
        reconstructed = np.empty(len(r), dtype=float)
        reconstructed[0] = 0.0
        reconstructed[1:] = nav[1:] / nav[:-1] - 1.0
        if (not np.isfinite(normal).all()
                or not np.allclose(r, reconstructed, atol=1e-8, rtol=1e-8)):
            raise ValueError(f"multi-engine audit returns do not reconcile to NAV: {name}")
        returns[name], equities[name] = r, normal
        by_engine[name] = {
            "total_return_fraction": float(normal[-1] - 1.0),
            "maximum_drawdown_fraction": float(
                (normal / np.maximum.accumulate(np.r_[1.0, normal])[1:] - 1.0).min()
            ),
            "n_sessions": len(r),
            "cash_and_fill_model_only": True,
            "observed_venue_execution_attested": False,
        }
    comparisons = {}
    for left, right in PAIRS:
        difference = returns[left] - returns[right]
        nav_difference = equities[left] - equities[right]
        comparisons[f"{left}_vs_{right}"] = {
            "max_abs_daily_net_return_difference": float(np.abs(difference).max()),
            "mean_abs_daily_net_return_difference": float(np.abs(difference).mean()),
            "sessions_with_difference_gt_1e_10": int(
                np.count_nonzero(np.abs(difference) > 1e-10)),
            "max_abs_normalized_nav_difference": float(np.abs(nav_difference).max()),
            "final_normalized_nav_difference": float(nav_difference[-1]),
            "n_matched_sessions": len(source_index),
        }
    return {
        "status": "research_only",
        "model_contract": "frozen_eod_targets_identical_price_sessions_v1",
        "included_engines": list(REQUIRED_ENGINES),
        "comparison_pairs": comparisons,
        "by_engine": by_engine,
        "n_matched_sessions": len(source_index),
        "cost_bps_per_trade_notional_model_assumption": float(cost_bps),
        "canonical_is_report_reference_not_truth": True,
        "nautilus_aggregated_final_order_reports_only": True,
        "execution_disagreements_are_measurements_not_pass_fail_thresholds": True,
        "vendor_pit_verified": False,
        "venue_executability_verified": False,
        "original_partial_fills_attested": False,
        "candidate_oos_verified": False,
        "parity_certified": False,
        "promotion_authorized": False,
        "paper_risk_on_allowed": False,
        "broker_execution_allowed": False,
    }


def run_engine_comparison(close: pd.DataFrame, targets: pd.DataFrame, *,
                          cost_bps: float = 5.0) -> dict:
    """Run all three engines; never substitute the canonical fallback."""
    from reflexive.research.backtest import backtest
    from reflexive.research.nautilus import run_nautilus_backtest
    from reflexive.research.vectorbt_engine import run_vectorbt_backtest

    # Never trust a library to leave input DataFrames untouched. Each engine
    # receives its OWN value snapshot; refuse a result if it rewrites either
    # that snapshot or the original caller-owned inputs. The native venue
    # / quote provenance is still unverified: this is only local isolation.
    if not isinstance(close, pd.DataFrame) or not isinstance(targets, pd.DataFrame):
        raise TypeError("multi-engine run requires pandas source panels")
    frozen_close, frozen_targets = deepcopy(close), deepcopy(targets)

    def assert_identical(actual: pd.DataFrame, expected: pd.DataFrame,
                         name: str) -> None:
        try:
            pd.testing.assert_frame_equal(actual, expected, check_exact=True)
            # RFA's content-addressed CSV source digest is in attrs, which
            # pandas frame equality does NOT compare by default.
            if actual.attrs != expected.attrs:
                raise AssertionError("input metadata differs")
        except (AssertionError, ValueError) as exc:
            raise ValueError(
                f"multi-engine source snapshot changed during {name}"
            ) from exc

    def isolated_run(name: str, runner):
        assert_identical(close, frozen_close, name)
        assert_identical(targets, frozen_targets, name)
        source_close = deepcopy(frozen_close)
        source_targets = deepcopy(frozen_targets)
        report = runner(source_close, source_targets, cost_bps=cost_bps)
        assert_identical(source_close, frozen_close, name)
        assert_identical(source_targets, frozen_targets, name)
        assert_identical(close, frozen_close, name)
        assert_identical(targets, frozen_targets, name)
        return report

    # Missing installed native engines cause a hard failure, never a
    # canonical fallback with misleading comparison metadata.
    canonical = isolated_run("canonical", backtest)
    vectorbt = isolated_run("vectorbt", run_vectorbt_backtest)
    nautilus = isolated_run("nautilus", run_nautilus_backtest)
    compare = paired_engine_audit(
        frozen_close.index, {
            "canonical": canonical,
            "vectorbt": vectorbt,
            "nautilus": nautilus,
        }, cost_bps=cost_bps,
    )
    compare["same_in_memory_eod_inputs_verified"] = True
    compare["separate_engine_input_snapshots_verified"] = True
    compare["local_input_hashes_from_unattested_csv_only"] = {
        "prices": frozen_close.attrs.get("analysis_input_sha256"),
        "targets": frozen_targets.attrs.get("analysis_input_sha256"),
    }
    compare["modeled_order_counts"] = {
        "vectorbt": int(vectorbt["stats"]["n_orders"]),
        "nautilus": int(nautilus["n_trades"]),
    }
    compare["engines_have_distinct_execution_assumptions"] = {
        "canonical": "idealized_next_close_target_rebalance",
        "vectorbt": "next_observed_close_target_percent_orders",
        "nautilus": nautilus["execution_fidelity"],
    }
    return {"canonical": canonical, "comparison": compare}
