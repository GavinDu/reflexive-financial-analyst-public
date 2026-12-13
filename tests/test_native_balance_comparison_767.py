"""Synthetic account summaries exercise the arithmetic, not native provenance."""
import pandas as pd
import pytest

from reflexive.research.native_balance_comparison import compare_native_final_balances


def fixture():
    idx = pd.bdate_range("2026-11-02", periods=3, tz="UTC")
    close = pd.DataFrame({"SPY": [100., 101., 110.], "GLD": [200., 201., 210.]}, index=idx)
    vectorbt = {"equity": pd.Series([1., 1., 1.035], index=idx),
                "modeled_native_account": {"modeled_native_account_reconciled": True,
                                           "final_cash_usd": 650., "final_position_quantities": {"SPY": 3.5, "GLD": 0.},
                                           "final_nav_usd": 1035.}}
    nautilus = {"equity": pd.Series([1000., 1000., 1030.], index=idx),
                "native_account_reconciled": True, "native_cash_snapshot": {"balance_total_usd": 700.},
                "native_positions_snapshot": {"SPY": 3.}, "native_position_scope": "registered_target_instruments",
                "native_position_unregistered_source_symbols": ["GLD"]}
    return close, vectorbt, nautilus


def compare(args):
    return compare_native_final_balances(*args, target_symbols=("SPY",), starting_cash=1000.)


def test_common_mark_cash_and_holding_decomposition():
    result = compare(fixture())
    assert result["status"] == "modeled_final_balance_decomposed"
    assert result["cash_difference_usd"] == -50.
    assert result["marked_holding_differences_usd"] == {"SPY": 55., "GLD": 0.}
    assert result["nav_difference_usd"] == 5.
    assert result["arithmetic_residual_usd"] == 0.
    assert result["fees_already_reflected_in_cash"] is True
    assert result["nautilus_unregistered_source_symbols"] == ["GLD"]
    assert result["causal_attribution_verified"] is result["parity_certified"] is result["broker_execution_allowed"] is False


@pytest.mark.parametrize("engine", [1, 2])
def test_missing_reconciled_summary_never_implies_zero_gap(engine):
    args = list(fixture())
    args[engine] = {}
    result = compare(args)
    assert result["status"] == "not_reported"
    assert "nav_difference_usd" not in result
    assert result["parity_certified"] is False


@pytest.mark.parametrize("change", ["vector_cash", "native_cash", "vector_nav", "native_nav", "opening_nav", "native_fractional", "unregistered", "missing_registered", "missing_vector", "price", "shifted"])
def test_inconsistent_account_or_source_evidence_rejected(change):
    close, v, n = fixture()
    if change == "vector_cash":
        v["modeled_native_account"]["final_cash_usd"] += 1.
    elif change == "native_cash":
        n["native_cash_snapshot"]["balance_total_usd"] += 1.
    elif change == "vector_nav":
        v["modeled_native_account"]["final_nav_usd"] += 1.
    elif change == "native_nav":
        n["equity"].iloc[-1] += 1.
    elif change == "opening_nav":
        v["equity"].iloc[0] = 1.01
    elif change == "native_fractional":
        n["native_positions_snapshot"]["SPY"] = 3.5
    elif change == "unregistered":
        n["native_position_unregistered_source_symbols"] = []
    elif change == "missing_registered":
        n["native_positions_snapshot"] = {}
    elif change == "missing_vector":
        del v["modeled_native_account"]["final_position_quantities"]["GLD"]
    elif change == "price":
        close.iloc[-1, 0] = float("inf")
    elif change == "shifted":
        n["equity"].index = close.index + pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="native balance comparison"):
        compare((close, v, n))


def test_native_cash_witness_cent_residual_is_disclosed_not_erased():
    close, v, n = fixture()
    n["native_cash_snapshot"]["balance_total_usd"] += .02
    result = compare((close, v, n))
    assert result["nav_difference_usd"] == 5.
    assert result["arithmetic_residual_usd"] == pytest.approx(.02)
    assert result["nautilus_marked_balance_residual_usd"] == pytest.approx(-.02)
    assert result["causal_attribution_verified"] is False
    n["native_cash_snapshot"]["balance_total_usd"] += .01
    with pytest.raises(ValueError, match="Nautilus marked balance"):
        compare((close, v, n))
