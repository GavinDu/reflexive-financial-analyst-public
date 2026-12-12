"""Independent synthetic native-shaped report claims, not native execution."""
from datetime import UTC, datetime

import pandas as pd
import pytest

from reflexive.research.execution_schedule import CloseMark
from reflexive.research.nautilus_reference_receipts import (
    _epoch,
    _number,
    reconcile_nautilus_reference,
)


def fixture():
    sessions = tuple(datetime(2026, 11, d, 21, tzinfo=UTC) for d in (6, 9, 10, 12))
    args = {
        "sessions": sessions, "symbols": ("SPY", "GLD"),
        "marks": tuple(CloseMark(t, s, p) for t, prices in zip(sessions, [(100, 200), (200, 400), (300, 500), (400, 600)], strict=True)
                       for s, p in zip(("SPY", "GLD"), prices, strict=True)),
        "targets_ppm": {sessions[0]: {"SPY": 1_000_000, "GLD": 0}, sessions[1]: {"SPY": 0, "GLD": 1_000_000}},
        "starting_cash_cents": 10000, "reserved_cash_cents": 1000, "cost_bps": 5,
    }
    orders, fills = [], []
    for t, s, side, qty, px, fee in [(sessions[1], "SPY", "BUY", 44, "2.00", "0.05 USD"),
                                     (sessions[2], "SPY", "SELL", 44, "3.00", "0.07 USD"),
                                     (sessions[2], "GLD", "BUY", 26, "5.00", "0.07 USD")]:
        ts = pd.Timestamp(t)
        orders.append({"instrument_id": s + ".SIM", "status": "FILLED", "side": side, "quantity": str(qty),
                       "filled_qty": str(qty), "avg_px": px, "commissions": [fee], "ts_init": ts.value, "ts_last": ts.value})
        fills.append({"instrument_id": s + ".SIM", "order_side": side, "last_qty": str(qty), "last_px": px,
                      "currency": "USD", "commission": fee, "ts_event": ts})
    report = {
        "native_account_reconciled": True, "stats": {"total_orders": 3}, "n_trades": 3,
        "fills": pd.DataFrame(orders), "native_executions": pd.DataFrame(fills),
        "native_cash_snapshot": {"balance_total_usd": 13.81, "balance_free_usd": 13.81},
        "native_positions_snapshot": {"SPY": 0., "GLD": 26.}, "native_position_scope": "registered_target_instruments",
        "native_position_unregistered_source_symbols": [],
        "native_account_report": pd.DataFrame({"currency": ["USD"], "total": ["13.81"], "free": ["13.81"]}),
        "equity": pd.Series([100., 99.95, 143.81, 169.81], index=sessions),
        "native_fee_usd": pd.Series([0., .05, .14, 0.], index=sessions),
    }
    return args, report


def test_exact_reference_receipts_match_without_native_authority():
    args, report = fixture()
    out = reconcile_nautilus_reference(report=report, **args)
    assert out["modeled_reference_receipts_reconciled"] is True
    assert out["n_matched_orders"] == 3
    assert out["n_matched_modeled_nav_sessions"] == 4
    assert out["final_native_account_matched"] is True
    assert out["reference"].sessions[-1].cash_cents == 1381
    assert all(out[k] is False for k in ("native_session_account_snapshots_attested", "intrabar_order_sequence_attested", "settlement_attested", "source_truth_attested", "parity_certified", "broker_execution_allowed", "promotion_authorized"))


@pytest.mark.parametrize("field,value", [("quantity", "45"), ("filled_qty", "43"), ("avg_px", "2.01"), ("side", "SELL"), ("status", "REJECTED"), ("ts_init", 0), ("ts_last", 0), ("commissions", ["0.04 USD"])])
def test_final_order_mismatch_rejected(field, value):
    args, report = fixture()
    report["fills"].at[0, field] = value
    with pytest.raises(ValueError, match="reference receipts"):
        reconcile_nautilus_reference(report=report, **args)


@pytest.mark.parametrize("field,value", [("last_qty", "43"), ("last_px", "2.01"), ("order_side", "SELL"), ("currency", "EUR"), ("instrument_id", "SPY.OTHER"), ("commission", "0.04 USD")])
def test_execution_mismatch_rejected(field, value):
    args, report = fixture()
    report["native_executions"].at[0, field] = value
    with pytest.raises(ValueError, match="reference receipts"):
        reconcile_nautilus_reference(report=report, **args)


@pytest.mark.parametrize("case", ["missing", "duplicate", "wrong_identity", "wrong_count", "clock", "cash", "free", "positions", "scope", "account", "nav", "fees", "unattested"])
def test_inconsistent_receipts_rejected(case):
    args, report = fixture()
    if case == "missing":
        report["native_executions"] = report["native_executions"].iloc[1:]
    elif case == "duplicate":
        report["native_executions"].index = [0, 0, 2]
    elif case == "wrong_identity":
        report["native_executions"].index = [3, 1, 2]
    elif case == "wrong_count":
        report["stats"]["total_orders"] = 4
    elif case == "clock":
        report["native_executions"].at[0, "ts_event"] += pd.Timedelta(hours=1)
    elif case in ("cash", "free"):
        report["native_cash_snapshot"]["balance_" + ("total" if case == "cash" else "free") + "_usd"] += .01
    elif case == "positions":
        report["native_positions_snapshot"].pop("SPY")
    elif case == "scope":
        report["native_position_unregistered_source_symbols"] = ["SPY"]
    elif case == "account":
        report["native_account_report"].at[0, "total"] = "13.82"
    elif case == "nav":
        report["equity"].iloc[1] += .01
    elif case == "fees":
        report["native_fee_usd"].iloc[1] -= .01
    else:
        report["native_account_reconciled"] = False
    with pytest.raises(ValueError, match="reference receipts"):
        reconcile_nautilus_reference(report=report, **args)


def test_fee_difference_cannot_be_hidden_by_coherent_cash_and_nav():
    args, report = fixture()
    report["fills"].at[0, "commissions"] = ["0.04 USD"]
    report["native_executions"].at[0, "commission"] = "0.04 USD"
    report["native_fee_usd"].iloc[1] -= .01
    report["equity"].iloc[1:] += .01
    report["native_cash_snapshot"] = {"balance_total_usd": 13.82, "balance_free_usd": 13.82}
    report["native_account_report"][["total", "free"]] = "13.82"
    with pytest.raises(ValueError, match="execution terms mismatch"):
        reconcile_nautilus_reference(report=report, **args)


def test_no_trade_requires_explicit_empty_reports_and_flat_native_account():
    args, report = fixture()
    args["targets_ppm"] = {}
    report.update(fills=pd.DataFrame(), native_executions=pd.DataFrame(), stats={"total_orders": 0}, n_trades=0,
                  native_cash_snapshot={"balance_total_usd": 100., "balance_free_usd": 100.}, native_positions_snapshot={"SPY": 0., "GLD": 0.})
    report["native_account_report"][["total", "free"]] = "100.00"
    report["equity"][:] = 100.
    report["native_fee_usd"][:] = 0.
    assert reconcile_nautilus_reference(report=report, **args)["n_matched_orders"] == 0
    report["native_executions"] = None
    with pytest.raises(ValueError, match="reference receipts"):
        reconcile_nautilus_reference(report=report, **args)

def test_reference_private_parsers_distinguish_wrong_type_and_invalid_value():
    with pytest.raises(TypeError, match="invalid numeric witness"):
        _number(True)
    with pytest.raises(ValueError, match="invalid numeric witness"):
        _number("bad")
    with pytest.raises(TypeError, match="invalid clock"):
        _epoch(False)
    with pytest.raises(ValueError, match="invalid clock"):
        _epoch(pd.Timestamp("2026-11-06"))


def test_reference_public_receipt_preserves_numeric_value_error():
    args, report = fixture()
    report["native_cash_snapshot"]["balance_total_usd"] = True
    with pytest.raises(ValueError, match="invalid numeric witness") as caught:
        reconcile_nautilus_reference(report=report, **args)
    assert isinstance(caught.value.__cause__, TypeError)


def test_reference_public_receipt_preserves_clock_value_error():
    args, report = fixture()
    report["native_executions"]["ts_event"] = report["native_executions"]["ts_event"].astype(object)
    report["native_executions"].at[0, "ts_event"] = True
    with pytest.raises(ValueError, match="invalid clock") as caught:
        reconcile_nautilus_reference(report=report, **args)
    assert isinstance(caught.value.__cause__, TypeError)
