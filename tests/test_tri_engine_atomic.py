"""Atomic #22: same-input canonical, vectorbt and Nautilus model audit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.backtest import backtest
from reflexive.research.engine_comparison import run_engine_comparison


def fixture():
    index = pd.bdate_range("2026-04-01", periods=70, tz="UTC")
    close = pd.DataFrame(
        {
            "SPY": np.round(np.linspace(100.0, 115.0, len(index)), 2),
            "GLD": np.round(np.linspace(120.0, 123.0, len(index)), 2),
        },
        index=index,
    )
    target = pd.DataFrame(
        {"SPY": [0.35, 0.25], "GLD": [0.25, 0.40]},
        index=index[[0, 25]],
    )
    return close, target


def test_canonical_eod_signal_never_harvests_same_bar_return():
    idx = pd.bdate_range("2026-09-01", periods=5, tz="UTC")
    close = pd.DataFrame({"SPY": [100.0, 200.0, 400.0, 400.0, 400.0]}, index=idx)
    target = pd.DataFrame({"SPY": [1.0]}, index=idx[[0]])
    out = backtest(close, target, cost_bps=0.0)
    assert out["returns"].iloc[0] == pytest.approx(0.0)
    assert out["returns"].iloc[1] == pytest.approx(0.0)
    assert out["returns"].iloc[2] == pytest.approx(1.0)
    assert out["held_weights"].iloc[3, 0] == pytest.approx(1.0)


def test_same_eod_inputs_yield_descriptive_three_engine_comparison():
    pytest.importorskip("vectorbt")
    pytest.importorskip("nautilus_trader")
    close, target = fixture()
    p = run_engine_comparison(
        close, target, cost_bps=5.0, assumed_volume_per_bar=100_000
    )
    compare = p["comparison"]
    assert compare["n_matched_sessions"] == 70
    assert set(compare["included_engines"]) == {"canonical", "vectorbt", "nautilus"}
    assert len(compare["comparison_pairs"]) == 3
    assert all(
        x["n_matched_sessions"] == 70 for x in compare["comparison_pairs"].values()
    )
    assert compare["modeled_order_counts"]["vectorbt"] > 0
    assert compare["modeled_order_counts"]["nautilus"] > 0
    assert compare["engines_have_distinct_execution_assumptions"]
    modeled = compare["modeled_session_ledger_comparison"]
    assert modeled["status"] == "modeled_ledgers_matched_source_sessions_only"
    assert len(modeled["pairs"]) == 3
    assert all(
        pair["n_matched_sessions"] == len(close) for pair in modeled["pairs"].values()
    )
    assert all(
        "max_abs_asset_held_weight_difference" in pair
        and "total_modeled_fee_fraction_difference" in pair
        and "total_modeled_turnover_fraction_difference" in pair
        for pair in modeled["pairs"].values()
    )
    assert modeled["independent_broker_inventory_or_fee_attested"] is False
    assert compare["parity_certified"] is False
    assert compare["vendor_pit_verified"] is False
    assert compare["original_partial_fills_attested"] is False
    assert compare["paper_risk_on_allowed"] is False
    assert compare["broker_execution_allowed"] is False


def test_vectorbt_next_bar_order_refuses_immediate_pre_entry_profit():
    pytest.importorskip("vectorbt")
    from reflexive.research.vectorbt_engine import run_vectorbt_backtest

    idx = pd.bdate_range("2026-09-01", periods=5, tz="UTC")
    close = pd.DataFrame({"SPY": [100.0, 200.0, 400.0, 400.0, 400.0]}, index=idx)
    target = pd.DataFrame({"SPY": [1.0]}, index=idx[[0]])
    out = run_vectorbt_backtest(close, target, cost_bps=0.0)
    assert out["returns"].iloc[0] == pytest.approx(0.0)
    assert out["returns"].iloc[1] == pytest.approx(0.0)
    assert out["returns"].iloc[2] == pytest.approx(1.0)
    assert out["stats"]["n_orders"] >= 1
    assert out["broker_execution_allowed"] is False


def test_tri_engine_comparison_is_deterministic_on_exact_inputs():
    pytest.importorskip("vectorbt")
    pytest.importorskip("nautilus_trader")
    close, targets = fixture()
    a = run_engine_comparison(
        close, targets, cost_bps=5.0, assumed_volume_per_bar=100_000
    )["comparison"]
    b = run_engine_comparison(
        close, targets, cost_bps=5.0, assumed_volume_per_bar=100_000
    )["comparison"]
    assert a["comparison_pairs"] == b["comparison_pairs"]
    assert a["modeled_order_counts"] == b["modeled_order_counts"]


def test_unverified_result_cannot_authorize_execution_via_comparison():
    pytest.importorskip("vectorbt")
    pytest.importorskip("nautilus_trader")
    close, target = fixture()
    out = run_engine_comparison(
        close, target, assumed_volume_per_bar=100_000
    )
    assert out["comparison"]["candidate_oos_verified"] is False
    assert out["comparison"]["promotion_authorized"] is False
    assert out["comparison"]["broker_execution_allowed"] is False


def test_pinned_local_csv_bytes_feed_actual_three_engines(tmp_path):
    """Real pinned native libraries, no synthetic stand-in called an engine."""
    pytest.importorskip("vectorbt")
    pytest.importorskip("nautilus_trader")
    from hashlib import sha256

    from reflexive.research.engine_comparison import (
        run_consumed_source_engine_comparison,
    )

    close, targets = fixture()

    def write_panel(path, frame):
        lines = ["asof," + ",".join(frame.columns)]
        for timestamp, row in frame.iterrows():
            lines.append(
                timestamp.isoformat().replace("+00:00", "Z")
                + ","
                + ",".join(str(float(v)) for v in row)
            )
        path.write_text("\n".join(lines) + "\n")
        return sha256(path.read_bytes()).hexdigest()

    source = tmp_path / "observed_prices.csv"
    signals = tmp_path / "observed_targets.csv"
    ph, th = write_panel(source, close), write_panel(signals, targets)
    from_csv = run_consumed_source_engine_comparison(
        str(source),
        str(signals),
        expected_prices_sha256=ph,
        expected_targets_sha256=th,
        cost_bps=5.0,
        assumed_volume_per_bar=100_000,
    )
    direct = run_engine_comparison(
        close, targets, cost_bps=5.0, assumed_volume_per_bar=100_000
    )
    assert (
        from_csv["comparison"]["comparison_pairs"]
        == (direct["comparison"]["comparison_pairs"])
    )
    assert (
        from_csv["comparison"]["modeled_order_counts"]
        == (direct["comparison"]["modeled_order_counts"])
    )
    assert (
        from_csv["comparison"]["source_consumption_receipts"]["prices"]["source_sha256"]
        == ph
    )
    assert (
        from_csv["comparison"]["source_consumption_receipts"]["targets"][
            "source_sha256"
        ]
        == th
    )
    assert from_csv["comparison"]["local_parser_to_engine_input_bytes_bound"] is True
    assert from_csv["comparison"]["vendor_pit_verified"] is False
    assert from_csv["comparison"]["original_partial_fills_attested"] is False
    assert from_csv["comparison"]["broker_execution_allowed"] is False
