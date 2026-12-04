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

from reflexive.research.native_balance_comparison import compare_native_final_balances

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
    # This is an EOD equity-model comparison, not an intraday/24-7 venue
    # backtest. Unique timestamps alone permit multiple bars per UTC day,
    # which the actual pinned native adapters already disallow.
    source_days = (source_index.tz_convert("UTC").normalize()
                   if source_index.tz is not None
                   else source_index.normalize())
    if not source_days.is_unique:
        raise ValueError("multi-engine audit requires one EOD bar per UTC session")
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


def _modeled_native_ledger(close: pd.DataFrame, report: dict) -> dict:
    """Pair native execution quantities and fees to source-session marks."""
    fills = report.get("fills")
    if fills is not None and not isinstance(fills, pd.DataFrame):
        raise TypeError("native final modeled order report not a DataFrame")
    orders = 0 if fills is None else len(fills)
    native_fees = report.get("native_fee_usd")
    if native_fees is None and orders == 0:
        native_fees = pd.Series(0.0, index=close.index)
    if (not isinstance(native_fees, pd.Series)
            or not native_fees.index.equals(close.index)
            or not np.isfinite(native_fees.to_numpy(dtype=float)).all()
            or (native_fees < -1e-10).any()):
        raise ValueError("native fee receipts are missing or do not match source sessions")
    idx = close.index
    source_days = (idx.tz_convert("UTC").tz_localize(None).normalize()
                   if idx.tz is not None else idx.normalize())
    native_nav = report["equity"].to_numpy(dtype=float)
    shares = np.zeros((len(idx), len(close.columns)), dtype=float)
    notional = np.zeros(len(idx), dtype=float)
    if orders != report["n_trades"]:
        raise ValueError("native modeled fill count does not reconcile")
    if orders:
        required = {"ts_last", "instrument_id", "side", "filled_qty", "avg_px"}
        if not required.issubset(fills.columns):
            raise ValueError("native final order ledger omits position/cost data")
        for row in fills.itertuples(index=False):
            identifier = str(row.instrument_id)
            if not identifier.endswith(".SIM"):
                raise ValueError("native modeled venue identifier unsupported")
            symbol = identifier[:-4]
            if symbol not in close.columns:
                raise ValueError("native modeled fill instrument not in source universe")
            event = pd.Timestamp(row.ts_last)
            if event.tzinfo is not None:
                event = event.tz_convert("UTC").tz_localize(None)
            day_idx = int(source_days.get_indexer([event.normalize()])[0])
            if day_idx < 0:
                raise ValueError("native modeled fill date not in source session")
            try:
                qty = float(row.filled_qty)
                px = float(row.avg_px)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("invalid native modeled fill amount") from exc
            side = {"BUY": 1, "SELL": -1}.get(str(row.side))
            if (side is None or not np.isfinite(qty) or not np.isfinite(px)
                    or qty <= 0 or px <= 0):
                raise ValueError("invalid native final fill side/quantity/price")
            shares[day_idx, close.columns.get_loc(symbol)] += side * qty
            notional[day_idx] += qty * px
    costs = native_fees.to_numpy(dtype=float)
    units = np.cumsum(shares, axis=0)
    if (units < -1e-9).any():
        raise ValueError("native modeled ledger implies uncovered short position")
    position_market = units * close.to_numpy(dtype=float)
    weights = pd.DataFrame(position_market / native_nav[:, None],
                           index=idx, columns=close.columns)
    starting_nav = float(native_nav[0])
    before = np.r_[starting_nav, native_nav[:-1]]
    fee_fraction = pd.Series(costs / before, index=idx)
    turnover_fraction = pd.Series(notional / before, index=idx)
    if (not np.isfinite(weights.to_numpy()).all()
            or not np.isfinite(fee_fraction).all()
            or not np.isfinite(turnover_fraction).all()):
        raise ValueError("native modeled position and cost ledger invalid")
    return {
        "modeled_held_weights": weights,
        "modeled_fee_fraction": fee_fraction,
        "modeled_turnover_fraction": turnover_fraction,
        "native_fee_usd": native_fees.copy(),
        "native_account_reconciled": report.get("native_account_reconciled") is True,
    }


def _modeled_session_divergences(
    source: pd.DatetimeIndex, reports: dict[str, dict], columns: pd.Index,
) -> dict:
    """Pairwise position/fee/turnover divergence with explicit coverage."""
    required = ("modeled_held_weights", "modeled_fee_fraction",
                "modeled_turnover_fraction")
    for name, report in reports.items():
        if not all(k in report for k in required):
            return {"status": "not_reported",
                    "reason": f"{name} did not supply an independently inspectable modeled ledger"}
    ledgers = {}
    for name, report in reports.items():
        weights = report["modeled_held_weights"]
        fees = report["modeled_fee_fraction"]
        turnover = report["modeled_turnover_fraction"]
        if (not isinstance(weights, pd.DataFrame)
                or not weights.index.equals(source)
                or not weights.columns.equals(columns)
                or not isinstance(fees, pd.Series) or not fees.index.equals(source)
                or not isinstance(turnover, pd.Series) or not turnover.index.equals(source)):
            raise ValueError(f"modeled {name} ledger sessions/assets differ")
        wv = weights.to_numpy(dtype=float)
        fv = fees.to_numpy(dtype=float)
        tv = turnover.to_numpy(dtype=float)
        if (not np.isfinite(wv).all() or not np.isfinite(fv).all()
                or not np.isfinite(tv).all()
                or (wv < -1e-10).any() or (fv < -1e-10).any()
                or (tv < -1e-10).any()):
            raise ValueError(f"modeled {name} ledger nonfinite or negative")
        ledgers[name] = (wv, fv, tv)
    pairs = {}
    for a, b in PAIRS:
        aw, af, at = ledgers[a]
        bw, bf, bt = ledgers[b]
        pos = np.max(np.abs(aw - bw), axis=1)
        fee = np.abs(af - bf)
        trade = np.abs(at - bt)
        pairs[f"{a}_vs_{b}"] = {
            "max_abs_asset_held_weight_difference": float(pos.max()),
            "sessions_with_held_weight_difference": int((pos > 1e-10).sum()),
            "max_abs_modeled_fee_fraction_difference": float(fee.max()),
            "total_modeled_fee_fraction_difference": float(af.sum() - bf.sum()),
            "sessions_with_fee_difference": int((fee > 1e-10).sum()),
            "max_abs_modeled_turnover_fraction_difference": float(trade.max()),
            "total_modeled_turnover_fraction_difference": float(at.sum() - bt.sum()),
            "sessions_with_turnover_difference": int((trade > 1e-10).sum()),
            "n_matched_sessions": len(source),
        }
    return {
        "status": "modeled_ledgers_matched_source_sessions_only",
        "pairs": pairs,
        "independent_broker_inventory_or_fee_attested": False,
        "native_subfills_or_queue_priority_attested": False,
    }


def run_engine_comparison(
    close: pd.DataFrame,
    targets: pd.DataFrame,
    *,
    cost_bps: float = 5.0,
    ohlc: dict | None = None,
    volume: pd.DataFrame | None = None,
    assumed_volume_per_bar: int | None = None,
) -> dict:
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
    if (volume is not None
            and (not isinstance(volume, pd.DataFrame)
                 or not volume.index.equals(close.index))):
        raise ValueError("multi-engine volume must align with source sessions")
    if ohlc is not None and (
            not isinstance(ohlc, dict)
            or any(not isinstance(panel, pd.DataFrame)
                   or not panel.index.equals(close.index)
                   for panel in ohlc.values())):
        raise ValueError("multi-engine OHLC panels must align with source sessions")
    frozen_close, frozen_targets = deepcopy(close), deepcopy(targets)
    frozen_volume = deepcopy(volume)
    frozen_ohlc = deepcopy(ohlc)

    def assert_market_inputs_unchanged(name: str) -> None:
        if volume is not None:
            try:
                pd.testing.assert_frame_equal(volume, frozen_volume, check_exact=True)
            except AssertionError as exc:
                raise ValueError(
                    f"multi-engine volume snapshot changed during {name}"
                ) from exc
        if ohlc is not None:
            if not isinstance(ohlc, dict) or ohlc.keys() != frozen_ohlc.keys():
                raise ValueError(
                    f"multi-engine OHLC snapshot changed during {name}"
                )
            try:
                for field, panel in ohlc.items():
                    pd.testing.assert_frame_equal(
                        panel, frozen_ohlc[field], check_exact=True)
            except (AssertionError, KeyError, TypeError) as exc:
                raise ValueError(
                    f"multi-engine OHLC snapshot changed during {name}"
                ) from exc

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
        assert_market_inputs_unchanged(name)
        source_close = deepcopy(frozen_close)
        source_targets = deepcopy(frozen_targets)
        report = runner(source_close, source_targets, cost_bps=cost_bps)
        assert_identical(source_close, frozen_close, name)
        assert_identical(source_targets, frozen_targets, name)
        assert_identical(close, frozen_close, name)
        assert_identical(targets, frozen_targets, name)
        assert_market_inputs_unchanged(name)
        return report

    # Missing installed native engines cause a hard failure, never a
    # canonical fallback with misleading comparison metadata.
    canonical = isolated_run("canonical", backtest)
    vectorbt = isolated_run("vectorbt", run_vectorbt_backtest)

    def run_native(source_close, source_targets, *, cost_bps):
        kwargs = {"cost_bps": cost_bps}
        native_ohlc = deepcopy(frozen_ohlc)
        native_volume = deepcopy(frozen_volume)
        if ohlc is not None:
            kwargs["ohlc"] = native_ohlc
        if volume is not None:
            kwargs["volume"] = native_volume
        if assumed_volume_per_bar is not None:
            kwargs["assumed_volume_per_bar"] = assumed_volume_per_bar
        report = run_nautilus_backtest(source_close, source_targets, **kwargs)
        if native_volume is not None:
            pd.testing.assert_frame_equal(
                native_volume, frozen_volume, check_exact=True)
        if native_ohlc is not None:
            if native_ohlc.keys() != frozen_ohlc.keys():
                raise ValueError("multi-engine native OHLC input changed")
            for field in native_ohlc:
                pd.testing.assert_frame_equal(
                    native_ohlc[field], frozen_ohlc[field], check_exact=True)
        return report

    nautilus = isolated_run("nautilus", run_native)
    compare = paired_engine_audit(
        frozen_close.index, {
            "canonical": canonical,
            "vectorbt": vectorbt,
            "nautilus": nautilus,
        }, cost_bps=cost_bps,
    )
    # Native aggregate orders are not individual exchange executions;
    # reconstruct a model-only final-order position/cost series and compare
    # it to actual vectorbt orders plus canonical pre/post-close holdings.
    native_ledger = _modeled_native_ledger(frozen_close, nautilus)
    model_reports = {
        "canonical": {
            **canonical,
            "modeled_held_weights": canonical["held_weights"],
            "modeled_fee_fraction": canonical["fees"],
            "modeled_turnover_fraction": canonical["turnover"],
        },
        "vectorbt": vectorbt,
        "nautilus": {**nautilus, **native_ledger},
    }
    compare["modeled_session_ledger_comparison"] = _modeled_session_divergences(
        frozen_close.index, model_reports, frozen_close.columns)
    compare["native_final_balance_comparison"] = compare_native_final_balances(
        frozen_close, vectorbt, nautilus,
        target_symbols=tuple(frozen_targets.columns), starting_cash=1_000_000.0,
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
    compare["native_volume_mode"] = nautilus.get(
        "volume_mode", "not_reported")
    compare["native_assumed_volume_per_bar"] = nautilus.get(
        "assumed_volume_per_bar")
    compare["native_liquidity_source_attested"] = False
    compare["native_account_reconciled"] = (
        nautilus.get("native_account_reconciled") is True)
    compare["native_security_settlement_mode"] = nautilus.get(
        "security_settlement_mode", "not_reported")
    compare["native_security_settlement_attested"] = (
        nautilus.get("security_settlement_attested") is True)
    return {"canonical": canonical, "comparison": compare}


def run_consumed_source_engine_comparison(
    prices_path: str, targets_path: str, *,
    expected_prices_sha256: str,
    expected_targets_sha256: str,
    cost_bps: float = 5.0,
    assumed_volume_per_bar: int | None = None,
) -> dict:
    """Run all three actual models on local byte-bound CSV observations.

    Unlike caller-injected DataFrame.attrs, receipts are produced only from
    bytes read by the bounded parser that built the numeric inputs. They
    attest local consumption into a research model, not true market PIT.
    """
    from data_loader.consumed_panels import read_consumed_eod_csv

    prices, price_receipt = read_consumed_eod_csv(
        prices_path, role="prices", expected_sha256=expected_prices_sha256)
    targets, target_receipt = read_consumed_eod_csv(
        targets_path, role="targets", expected_sha256=expected_targets_sha256)
    if (set(targets.columns) - set(prices.columns)
            or not targets.index.isin(prices.index).all()):
        raise ValueError("consumed EOD targets must align to parsed price universe/sessions")
    # Fail before even canonical/vectorbt simulation if this source cannot
    # honestly be modeled by the mandatory USD equity Nautilus v2 adapter.
    # This pure preflight imports no native event-driven engine.
    from reflexive.research.nautilus import _validate_inputs
    _validate_inputs(
        prices, targets, starting_balance=1_000_000.0, cost_bps=cost_bps)
    result = run_engine_comparison(
        prices, targets, cost_bps=cost_bps,
        assumed_volume_per_bar=assumed_volume_per_bar)
    comparison = result["comparison"]
    comparison["source_consumption_receipts"] = {
        "prices": price_receipt, "targets": target_receipt,
    }
    comparison["local_parser_to_engine_input_bytes_bound"] = True
    comparison["actual_vendor_pit_publication_attested"] = False
    comparison["native_volume_assumption"] = (
        "explicit_constant_model" if assumed_volume_per_bar is not None
        else "missing_unknown_no_liquidity"
    )
    comparison["broker_execution_allowed"] = False
    comparison["promotion_authorized"] = False
    return result
