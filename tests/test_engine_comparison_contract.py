"""P60 principal quant challenger: same-source tri-engine comparisons.

The pure audit runs without either optional engine, to ensure malformed
independent ledgers fail closed in core Python 3.12 CI.
"""

from importlib import import_module

import numpy as np
import pandas as pd
import pytest

from reflexive.research.engine_comparison import (
    paired_engine_audit,
    run_engine_comparison,
)


def valid():
    index = pd.bdate_range("2026-09-01", periods=6, tz="UTC")
    nav = pd.Series([1.0, 1.0, 1.1, 1.12, 1.11, 1.2], index=index)
    ret = nav.pct_change(fill_method=None).fillna(0)
    result = {"returns": ret, "equity": nav}
    return index, {
        name: result.copy() for name in ("canonical", "vectorbt", "nautilus")
    }


def test_even_identical_models_do_not_claim_real_world_engine_parity():
    index, models = valid()
    summary = paired_engine_audit(index, models, cost_bps=5.0)
    assert len(summary["comparison_pairs"]) == 3
    assert all(
        x["max_abs_daily_net_return_difference"] == 0
        for x in summary["comparison_pairs"].values()
    )
    assert summary["parity_certified"] is False
    assert summary["vendor_pit_verified"] is False
    assert summary["promotion_authorized"] is False
    assert summary["broker_execution_allowed"] is False


@pytest.mark.parametrize("timezone", ["UTC", "America/New_York", None])
def test_public_multi_engine_eod_audit_rejects_two_ticks_on_same_utc_date(timezone):
    # Every engine is deliberately made to agree perfectly on the same six
    # strictly increasing timestamps. Those timestamps are not six EOD days.
    index = pd.bdate_range("2026-09-01", periods=6, tz=timezone)
    alias = index.to_list()
    alias[1] = alias[0] + pd.Timedelta(hours=6)
    duplicated_day_index = pd.DatetimeIndex(alias)
    nav = pd.Series([1.0, 1.0, 1.1, 1.12, 1.11, 1.2], index=duplicated_day_index)
    returns = nav.pct_change(fill_method=None).fillna(0)
    matched = {
        name: {"returns": returns.copy(), "equity": nav.copy()}
        for name in ("canonical", "vectorbt", "nautilus")
    }
    assert duplicated_day_index.is_unique
    assert duplicated_day_index.is_monotonic_increasing
    with pytest.raises(ValueError, match="one EOD bar per UTC session"):
        paired_engine_audit(duplicated_day_index, matched, cost_bps=5.0)


def test_pairwise_comparison_preserves_direction_and_full_coverage():
    index, models = valid()
    v = models["vectorbt"]["equity"].copy()
    v.iloc[2:] *= 1.01
    models["vectorbt"] = {
        "equity": v,
        "returns": v.pct_change(fill_method=None).fillna(0),
    }
    report = paired_engine_audit(index, models, cost_bps=0)
    gap = report["comparison_pairs"]["canonical_vs_vectorbt"]
    assert gap["n_matched_sessions"] == len(index)
    assert gap["max_abs_daily_net_return_difference"] > 0
    assert gap["final_normalized_nav_difference"] < 0
    assert report["by_engine"]["canonical"]["n_sessions"] == len(index)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.pop("nautilus"),
        lambda d: d["vectorbt"].update(returns=d["vectorbt"]["returns"].iloc[:-1]),
        lambda d: d["nautilus"].update(equity=d["nautilus"]["equity"].iloc[:-1]),
        lambda d: d["vectorbt"].update(
            returns=d["vectorbt"]["returns"].fillna(0).map(lambda x: x + 0.01)
        ),
        lambda d: d["nautilus"].update(
            equity=pd.Series(
                [1.0, 1.0, np.inf, 1.0, 1.0, 1.0], index=d["nautilus"]["equity"].index
            )
        ),
        lambda d: d["canonical"].update(
            equity=pd.Series(
                [1.0, 1.0, 0, 1.0, 1.0, 1.0], index=d["canonical"]["equity"].index
            )
        ),
    ],
)
def test_missing_truncated_or_forged_native_curve_never_becomes_parity(mutate):
    ix, models = valid()
    mutate(models)
    with pytest.raises((ValueError, TypeError), match="multi-engine audit"):
        paired_engine_audit(ix, models, cost_bps=5)


@pytest.mark.parametrize("fee", [True, "5", np.nan, -1, 1001])
def test_untrusted_comparison_fee_contract_fails_before_engine_run(fee):
    ix, models = valid()
    with pytest.raises(ValueError, match="multi-engine audit"):
        paired_engine_audit(ix, models, cost_bps=fee)


def panels():
    index = pd.bdate_range("2026-08-03", periods=7, tz="UTC")
    close = pd.DataFrame(
        {"SPY": [100.0, 102.0, 101.0, 104.0, 105.0, 103.0, 106.0]}, index=index
    )
    weights = pd.DataFrame({"SPY": [0.5, 0.2]}, index=index[[0, 3]])
    close.attrs["analysis_input_sha256"] = "price-digest-fixture"
    weights.attrs["analysis_input_sha256"] = "signal-digest-fixture"
    return close, weights


def patch_all_runners(
    monkeypatch, *, mutate_engine=None, mutate_kind="value", seen=None
):
    """No native engine installation needed to test the isolation boundary."""
    backtest_module = import_module("reflexive.research.backtest")
    vector_module = import_module("reflexive.research.vectorbt_engine")
    nautilus_module = import_module("reflexive.research.nautilus")

    def runner(name):
        def run(close, weights, *, cost_bps):
            if seen is not None:
                seen.append((name, close, weights))
            if mutate_engine == name:
                if mutate_kind == "value":
                    close.iloc[2, 0] += 5.0
                elif mutate_kind == "weights":
                    weights.iloc[0, 0] += 0.1
                elif mutate_kind == "metadata":
                    close.attrs["analysis_input_sha256"] = "forged"
                elif mutate_kind == "clock":
                    close.index = close.index + pd.Timedelta(days=1)
            equity = pd.Series(np.ones(len(close)), index=close.index)
            zeros = pd.Series(np.zeros(len(close)), index=close.index)
            positions = pd.DataFrame(0.0, index=close.index, columns=close.columns)
            result = {
                "equity": equity,
                "returns": zeros,
                # Explicit zero-order/zero-position truth of this mock
                # (not a bypass of modeled-ledger reconciliation).
                "modeled_held_weights": positions,
                "modeled_fee_fraction": zeros,
                "modeled_turnover_fraction": zeros,
            }
            if name == "canonical":
                result.update(held_weights=positions, fees=zeros, turnover=zeros)
            if name == "vectorbt":
                result["stats"] = {"n_orders": 0}
            if name == "nautilus":
                result.update(
                    n_trades=0, fills=None, execution_fidelity="fixture_model"
                )
            return result

        return run

    monkeypatch.setattr(backtest_module, "backtest", runner("canonical"))
    monkeypatch.setattr(vector_module, "run_vectorbt_backtest", runner("vectorbt"))
    monkeypatch.setattr(nautilus_module, "run_nautilus_backtest", runner("nautilus"))


def test_all_engine_snapshots_are_distinct_and_preserve_original_source(monkeypatch):
    close, weights = panels()
    baseline_close, baseline_weights = close.copy(deep=True), weights.copy(deep=True)
    seen = []
    patch_all_runners(monkeypatch, seen=seen)
    result = run_engine_comparison(close, weights)
    assert len(seen) == 3
    assert all(p is not close and w is not weights for _, p, w in seen)
    assert len({id(p) for _, p, _ in seen}) == 3
    assert len({id(w) for _, _, w in seen}) == 3
    pd.testing.assert_frame_equal(close, baseline_close, check_exact=True)
    pd.testing.assert_frame_equal(weights, baseline_weights, check_exact=True)
    assert result["comparison"]["same_in_memory_eod_inputs_verified"] is True
    assert result["comparison"]["separate_engine_input_snapshots_verified"] is True
    assert result["comparison"]["local_input_hashes_from_unattested_csv_only"] == {
        "prices": "price-digest-fixture",
        "targets": "signal-digest-fixture",
    }
    assert result["comparison"]["broker_execution_allowed"] is False
    assert result["comparison"]["parity_certified"] is False


@pytest.mark.parametrize(
    "engine,kind",
    [
        ("canonical", "value"),
        ("vectorbt", "value"),
        ("nautilus", "weights"),
        ("canonical", "metadata"),
        ("nautilus", "clock"),
    ],
)
def test_engine_input_mutation_never_becomes_matched_comparison(
    monkeypatch, engine, kind
):
    close, weights = panels()
    patch_all_runners(monkeypatch, mutate_engine=engine, mutate_kind=kind)
    with pytest.raises(ValueError, match="multi-engine source snapshot changed"):
        run_engine_comparison(close, weights)
