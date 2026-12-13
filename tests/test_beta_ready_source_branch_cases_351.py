# Epic #72 port: test cases kept from branch feat/epic2-beta-ready-source-h5-351.
# They were missing from main and pass against main unchanged.
"""#351: no pre-beta CAR forgery; raw-price baseline uses same source floor.

These are source-local research tests, NOT signed first-known or trade evidence.
"""
from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden import events, walkforward
from reflexive.research.hidden.beta_ready_source import select_beta_ready_source_cohort


def source(n=25, warmup=7):
    ix = pd.bdate_range("2026-01-05", periods=n, tz="UTC")
    neutral = pd.DataFrame({"SPY": np.linspace(-.05, .07, n),
                            "QQQ": np.linspace(.025, .015, n)}, index=ix)
    neutral.iloc[:warmup, :] = np.nan
    raw = [{"date": ix[i], "source": "price_detector", "confidence": .7,
            "n_assets": 2, "label": f"shock{i}", "event_type": "price_shock"}
           for i in (2, 5, 9, 13, 16)]
    return ix, neutral, raw


def cohort(neutral=None, raw=None, *, at=None, assets=None):
    ix, default, event_rows = source()
    return select_beta_ready_source_cohort(
        event_rows if raw is None else raw,
        default if neutral is None else neutral,
        ["SPY", "QQQ"] if assets is None else assets,
        decision_asof=ix[20] if at is None else at,
    )


def test_pre_outcome_all_asset_source_floor_is_counted_and_immutable():
    ix, values, raw = source()
    result = cohort(values, raw)
    assert result.beta_ready_start == ix[7]
    assert result.decision_asof == ix[20]
    assert result.pre_beta_unobserved_rows == 7
    assert result.pre_beta_excluded_events == 2
    assert result.retained_event_count == 3
    assert [r["date"] for r in result.raw_events] == [ix[9], ix[13], ix[16]]
    assert not result.source_first_known_attested
    assert not result.broker_execution_allowed
    assert not result.promotion_authorized
    edited = result.raw_events
    edited[0]["confidence"] = 0.
    assert result.raw_events[0]["confidence"] == .7
    with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
        result.promotion_authorized = True


def test_fully_known_source_has_no_warmup_exclusion():
    ix, data, raw = source(warmup=0)
    got = cohort(data, raw)
    assert got.beta_ready_start == ix[0]
    assert got.retained_event_count == 5
    assert got.pre_beta_excluded_events == 0


def test_partial_asset_known_during_warmup_is_not_full_beta_readiness():
    ix, values, raw = source()
    values.loc[ix[6], "SPY"] = 0.1
    assert cohort(values, raw).beta_ready_start == ix[7]


@pytest.mark.parametrize("index,asset,value", [(15, "QQQ", np.nan),
                                                (17, "SPY", np.nan),
                                                (19, "SPY", np.nan)])
def test_any_late_beta_gap_fails_all_events_not_selective_filter(index, asset, value):
    ix, values, raw = source()
    values.loc[ix[index], asset] = value
    with pytest.raises(ValueError, match="noncontiguous"):
        cohort(values, raw)


def test_missing_all_beta_history_is_inconclusive_not_zero_filled():
    _ix, values, raw = source()
    values["SPY"] = np.nan
    with pytest.raises(ValueError, match="no identifiable"):
        cohort(values, raw)


def test_infinite_beta_source_does_not_create_return():
    ix, values, raw = source()
    values.loc[ix[11], "SPY"] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        cohort(values, raw)


def test_only_post_decision_changes_cannot_change_prebeta_source_floor():
    _ix, values, raw = source()
    original = cohort(values, raw)
    changed = values.copy()
    changed.iloc[21:, :] = np.inf
    after = cohort(changed, raw)
    assert original == after


def test_negative_regression_residual_valid_for_car_source_readiness():
    ix, values, raw = source()
    values.loc[ix[10], "SPY"] = -1.15
    assert cohort(values, raw).raw_events == cohort().raw_events


@pytest.mark.parametrize("bad", [True, "0.7", np.float64(.7), np.nan,
                                np.inf, -0.1, 1.1])
def test_coercive_or_nonfinite_prebeta_event_confidence_not_hidden(bad):
    _ix, values, raw = source()
    raw[0] = dict(raw[0], confidence=bad)
    with pytest.raises(ValueError, match="literal confidence"):
        cohort(values, raw)


def test_future_event_before_exclusion_must_fail():
    ix, values, raw = source()
    with pytest.raises(ValueError, match="outside observed"):
        cohort(values, raw + [{"date": ix[22], "source": "price_detector",
                               "confidence": .7}])


def test_naive_nonobserved_or_duplicate_prebeta_event_must_fail():
    ix, values, raw = source()
    with pytest.raises(ValueError, match="aware"):
        cohort(values, [dict(raw[0], date=ix[2].tz_localize(None))] + raw[1:])
    with pytest.raises(ValueError, match="outside observed"):
        cohort(values, [dict(raw[0], date=ix[0]-pd.Timedelta(days=1))] + raw[1:])
    with pytest.raises(ValueError, match="duplicated"):
        cohort(values, raw + [dict(raw[0])])


def test_untrusted_source_fields_news_and_broker_authority_denied():
    _ix, values, raw = source()
    with pytest.raises(ValueError, match="price-detector"):
        cohort(values, [dict(raw[0], source="newsdb")] + raw[1:])
    with pytest.raises(ValueError, match="unsupported"):
        cohort(values, [dict(raw[0], broker_execution_allowed=True)] + raw[1:])
    with pytest.raises(ValueError, match="breadth"):
        cohort(values, [dict(raw[0], n_assets=np.int64(2))] + raw[1:])


def test_source_session_and_asset_identity_cannot_be_reordered():
    _ix, values, raw = source()
    for malformed in (values.iloc[::-1], values.tz_localize(None),
                      values[["QQQ", "SPY"]],
                      pd.concat([values.iloc[[0]], values])):
        with pytest.raises(ValueError, match="source"):
            cohort(malformed, raw)
    for assets in (["QQQ", "SPY"], ["SPY"], ["SPY", "SPY"], ["SPY", True]):
        with pytest.raises(ValueError, match="source|asset"):
            cohort(values, raw, assets=assets)


def test_two_markers_on_same_utc_day_not_two_model_eod_sessions():
    ix, values, raw = source()
    marks = list(ix)
    marks[1] = marks[0] + pd.Timedelta(hours=2)
    values.index = pd.DatetimeIndex(marks)
    with pytest.raises(ValueError, match="source"):
        cohort(values, raw)


def test_exact_aware_decision_source_clock_required():
    ix, values, raw = source()
    for when in (ix[20].tz_localize(None), ix[20] + pd.Timedelta(seconds=1)):
        with pytest.raises(ValueError, match="decision"):
            cohort(values, raw, at=when)


def test_local_source_panel_is_bounded_before_building_beta_mask():
    ix = pd.bdate_range("2024-01-02", periods=60000, tz="UTC")
    assets = [f"A{i}" for i in range(20)]
    many = pd.DataFrame(np.zeros((len(ix),len(assets))), index=ix,
                        columns=assets)
    with pytest.raises(ValueError, match="source"):
        select_beta_ready_source_cohort([], many, assets, decision_asof=ix[0])


def test_raw_source_is_not_modified_or_relabelled():
    _ix, values, raw = source()
    before = values.copy(deep=True)
    original = [dict(x) for x in raw]
    cohort(values, raw)
    pd.testing.assert_frame_equal(values, before)
    assert raw == original


def test_real_detector_frozen_pca_trailing_beta_and_scipy_use_same_source_floor(monkeypatch):
    rng = np.random.default_rng(10)
    ix = pd.bdate_range("2024-01-02", periods=420, tz="UTC")
    returns = rng.normal(0, .01, (len(ix), 4))
    returns[[70,85,105,160,176,200,226,251,271,288,300,316,329],:] *= 12
    panel = pd.DataFrame(100*np.exp(np.cumsum(returns, axis=0)),
                         index=ix, columns=["SPY","QQQ","IWM","DIA"])
    detected = events.detect_price_shocks(panel, z_thresh=3., min_assets=2)
    assert len(detected) >= 8
    assert min(ix.get_loc(e["date"]) for e in detected) < 127
    actual_kde = walkforward.gaussian_kde
    calls=[]
    def observed_density(values, *args, **kw):
        calls.append(np.asarray(values, dtype=float))
        return actual_kde(values, *args, **kw)
    monkeypatch.setattr(walkforward, "gaussian_kde", observed_density)
    audit=[]
    result = walkforward.walk_forward_event_score(
        panel, "SPY", horizon=5, step=20, n_factors=2, min_events=2,
        z_thresh=3., min_assets=2, factor_basis="train_frozen",
        event_response_family="typed_car_h5", fold_audit=audit)
    assert len(result) == 5
    assert all(a["status"] == "scored" for a in audit[3:])
    assert all(a["excluded_pre_beta_shocks"] == 3 for a in audit[3:])
    assert all(a["beta_ready_source_start"] == ix[127].isoformat()
               for a in audit[3:])
    for k, fold in enumerate(audit[3:]):
        fwd = walkforward._forward_returns(
            panel.loc[:pd.Timestamp(fold["decision_date"]), "SPY"], 5).dropna()
        expected = fwd.loc[ix[127]:].to_numpy()
        np.testing.assert_allclose(calls[2*k+1], expected, rtol=0, atol=0)
        assert np.isin(calls[2*k], calls[2*k+1]).all()
        assert fold["baseline_samples"] == len(calls[2*k+1])
        assert fold["conditional_samples"] == len(calls[2*k])
        assert not fold["original_source_first_known_attested"]
        assert not fold["broker_execution_allowed"]
