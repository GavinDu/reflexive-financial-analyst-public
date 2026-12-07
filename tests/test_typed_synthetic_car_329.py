"""#329 source-mature typed synthetic analogs never claim tradable returns."""
from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.event_car import ArithmeticResidualCAR
from reflexive.research.hidden.events import make_events
from reflexive.research.hidden.synthetic import TypedSyntheticCAR, synthetic_event


def setup(n=12):
    idx = pd.bdate_range("2026-01-05", periods=n, tz="UTC")
    residuals = pd.DataFrame({"SPY": [0.10, -0.10] + [0.] * (n - 2),
                              "QQQ": [0.02] * n}, index=idx)
    factors = pd.DataFrame({"LF1": [float(i) for i in range(n)]}, index=idx)
    raw = [{"date": idx[i], "confidence": 0.7 - 0.1 * i,
            "source": "price_detector"} for i in (0, 1, 2)]
    evs = make_events(raw, residuals, factors, attach_arithmetic_car=True)
    now = pd.Series({"LF1": 1.1})
    return idx, residuals, factors, raw, evs, now


def typed(events=None, *, idx=None, decision=None, current=None, **options):
    default_idx, _, _, _, default_events, _now = setup()
    idx = default_idx if idx is None else idx
    return synthetic_event(_now if current is None else current,
                           default_events if events is None else events,
                           ["SPY", "QQQ"], horizon="5d",
                           response_family="typed_car_h5", source_sessions=idx,
                           decision_asof=idx[6] if decision is None else decision,
                           **options)


def test_explicit_typed_car_mode_preserves_unit_clocks_and_blocks_broker():
    idx, _, _, _, evs, _now = setup()
    result = typed(evs, idx=idx)
    assert isinstance(result, TypedSyntheticCAR)
    assert result.response_schema == "rfa/event-response/arithmetic-residual-car/v1"
    assert result.response_origin == "event_inclusive"
    assert result.horizon_source_sessions == 5
    assert result.decision_asof == idx[6]
    assert list(result.arithmetic_event_car.index) == ["SPY", "QQQ"]
    assert result.arithmetic_event_car["QQQ"] == pytest.approx(0.10)
    assert result.ess >= 1 and np.isfinite(result.sigma)
    assert result.weights.sum() == pytest.approx(1.0)
    assert not result.source_first_known_attested
    assert not result.broker_execution_allowed
    assert not result.promotion_authorized
    assert not hasattr(result, "response")


def test_default_legacy_api_unchanged_and_no_typed_result():
    idx, residuals, factors, raw, _, _now = setup()
    legacy = make_events(raw, residuals, factors)
    result = synthetic_event(_now, legacy, ["SPY", "QQQ"], horizon="5d")
    assert isinstance(result, dict)
    assert set(["weights", "response", "contributors", "ess", "sigma", "horizon"]).issubset(result)
    assert result["response"]["SPY"] <= 0


def test_typed_mode_does_not_invoke_old_legacy_matrix(monkeypatch):
    from reflexive.research.hidden import events
    def prohibited(*a, **kw):
        raise AssertionError("must not access legacy compounded matrix")
    monkeypatch.setattr(events, "build_event_matrix", prohibited)
    assert typed().response_schema.endswith("arithmetic-residual-car/v1")


def test_valid_minus_115_percent_residual_survives_in_typed_not_price():
    idx, residuals, factors, raw, evs, _now = setup()
    residuals.iloc[0, 0] = -1.15
    revised = make_events(raw, residuals, factors, attach_arithmetic_car=True)
    result = typed(revised, idx=idx)
    assert result.arithmetic_event_car["SPY"] < -0.1
    assert not result.broker_execution_allowed


def test_future_outcome_not_mature_at_decision_is_denied():
    idx, _, _, _, evs, _now = setup()
    with pytest.raises(ValueError, match="mature|cutoff"):
        typed(evs, idx=idx, decision=idx[4])


def test_incomplete_H5_source_must_not_be_silently_dropped():
    idx, residuals, factors, raw, _, _now = setup()
    raw[2]["date"] = idx[10]
    evs = make_events(raw, residuals, factors, attach_arithmetic_car=True)
    with pytest.raises(ValueError, match="mature|source"):
        typed(evs, idx=idx)


def test_mixed_legacy_cannot_be_fed_to_typed_mode():
    idx, residuals, factors, raw, _, _now = setup()
    legacy = make_events(raw, residuals, factors)
    with pytest.raises(ValueError, match="family|typed"):
        typed(legacy, idx=idx)


def test_typed_producer_with_forged_legacy_gross_field_is_denied():
    idx, _, _, _, evs, _now = setup()
    evs[1].response_5d.loc["SPY"] = 0.5
    with pytest.raises(ValueError, match="mixed legacy"):
        typed(evs, idx=idx)


def test_event_car_magnitude_does_not_change_similarity_kernel_weights():
    idx, _, _, _, evs, _now = setup()
    original = typed(evs, idx=idx)
    old = evs[1].typed_car_5d
    changed = old.abnormal_return_sum
    changed.loc["SPY"] = 50.0  # valid arithmetic residual, NOT tradable PnL
    evs[1].typed_car_5d = ArithmeticResidualCAR(
        old.response_schema, old.event_session, old.last_observed_session,
        old.horizon_source_sessions, changed,
    )
    revised = typed(evs, idx=idx)
    pd.testing.assert_series_equal(original.weights, revised.weights)
    assert revised.arithmetic_event_car["SPY"] != original.arithmetic_event_car["SPY"]


def test_zero_confidence_far_outlier_never_changes_typed_weights():
    idx, _, _, _, evs, _now = setup()
    evs[2].confidence = 0.0
    before = typed(evs, idx=idx)
    evs[2].factor_state.loc["LF1"] = 1e50
    after = typed(evs, idx=idx)
    pd.testing.assert_series_equal(before.weights, after.weights)
    assert evs[2].event_id not in after.weights.index



def test_zero_confidence_incomplete_car_does_not_poison_positive_analog():
    idx, _, _, _, evs, _now = setup()
    evs[2].confidence = 0.0
    evs[2].typed_car_5d = None
    result = typed(evs, idx=idx)
    assert set(result.weights.index) == {evs[0].event_id, evs[1].event_id}
    assert evs[2].event_id not in result.contributors["event_id"].tolist()

def test_missing_or_unidentifiable_factor_state_denied():
    idx, _, _, _, evs, _now = setup()
    for ev in evs:
        ev.factor_state.loc["LF1"] = 0.
    with pytest.raises(ValueError, match="unidentifiable|scale"):
        typed(evs, idx=idx)


def test_only_one_positive_comparable_contributor_fails_closed():
    idx, _, _, _, evs, _now = setup()
    evs[1].confidence = 0.
    evs[2].confidence = 0.
    with pytest.raises(ValueError, match="two positive"):
        typed(evs, idx=idx)


def test_topk_one_is_not_a_predictive_typed_analog():
    with pytest.raises(ValueError, match="two positive final"):
        typed(top_k=1)


def test_mode_family_horizon_and_unpaired_clock_invalid():
    idx, _, _, _, evs, _now = setup()
    with pytest.raises(ValueError, match="family"):
        synthetic_event(_now, evs, ["SPY", "QQQ"], response_family=True)
    with pytest.raises(ValueError, match="five event-inclusive"):
        synthetic_event(_now, evs, ["SPY", "QQQ"], horizon="1d",
                        response_family="typed_car_h5", source_sessions=idx,
                        decision_asof=idx[6])
    with pytest.raises(ValueError, match="clock context"):
        synthetic_event(_now, evs, ["SPY", "QQQ"], source_sessions=idx)


def test_result_snapshot_rejects_external_mutation_and_forged_authority():
    result = typed()
    expected = result.arithmetic_event_car.copy()
    modified = result.arithmetic_event_car
    modified.loc["SPY"] = 10000
    modified.index = ["FAKE", "QQQ"]
    w = result.weights
    w.iloc[0] = 1
    contrib = result.contributors
    contrib.iloc[0, 1] = 1e20
    pd.testing.assert_series_equal(result.arithmetic_event_car, expected)
    assert result.weights.sum() == pytest.approx(1.0)
    assert result.contributors["weight"].max() <= 1.0
    with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
        result.broker_execution_allowed = True


def test_source_rows_after_completed_event_do_not_rewrite_old_analog():
    idx, _, _, _, evs, _now = setup()
    previous = typed(evs, idx=idx)
    extended = idx.append(pd.DatetimeIndex([idx[-1] + pd.Timedelta(days=1)]))
    new = typed(evs, idx=extended, decision=idx[6])
    pd.testing.assert_series_equal(previous.arithmetic_event_car,
                                   new.arithmetic_event_car)
