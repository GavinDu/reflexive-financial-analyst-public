"""#347 real original walk_forward_event_score, frozen PCA/beta and SciPy KDE.

Source-observed research clocks and local fold digests only: not original
first-known venue receipts, genuine fills, net-of-cost trading or capital.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden import events, factors, fold_factors, walkforward


@pytest.fixture
def panel() -> pd.DataFrame:
    random = np.random.default_rng(1047)
    source = pd.bdate_range("2024-01-02", periods=342, tz="UTC")
    shocks = random.normal(0, 0.015, (len(source), 4))
    prices = np.exp(np.cumsum(shocks, axis=0)) * np.array([100., 200., 80., 50.])
    return pd.DataFrame(prices, index=source, columns=["SPY", "QQQ", "IWM", "DIA"])


@pytest.fixture(autouse=True)
def source_local_detector(monkeypatch):
    # Keep original canonical price/factor/CAR/KDE implementation unmocked;
    # only control historical *shock detection* to avoid RNG-dependent
    # threshold-triggered events and exercise the exact source clock path.
    def detected(observed: pd.DataFrame, z_thresh=3.0, min_assets=3):
        return [{"date": observed.index[i], "confidence": .7 + (i % 3) * .05,
                 "source": "price_detector"}
                for i in range(155, len(observed) - 8, 8)]
    monkeypatch.setattr(events, "detect_price_shocks", detected)


def scored(close, *, audit=None, family="typed_car_h5", factor_basis="train_frozen", **kw):
    return walkforward.walk_forward_event_score(
        close, "SPY", horizon=5, step=20, n_factors=2,
        min_events=2, z_thresh=3., min_assets=2,
        factor_basis=factor_basis,
        event_response_family=family, fold_audit=audit, **kw)


def test_actual_canonical_source_runs_frozen_pca_betas_car_raw_kde(panel):
    audit = []
    output = scored(panel, audit=audit)
    assert len(output) == 1
    assert output.date.iloc[0] == panel.index[317]
    assert output.n_events.iloc[0] >= 15
    assert output.ess.iloc[0] > 0
    assert np.isfinite(output[["ll_cond", "ll_uncond", "ll_gain"]].to_numpy()).all()
    assert audit[-1]["status"] == "scored"
    assert audit[-1]["conditional_samples"] >= 30
    assert audit[-1]["baseline_samples"] >= 100
    assert audit[-1]["factor_basis"] == "train_frozen"
    assert audit[-1]["event_response_family"] == "typed_car_h5"
    assert audit[-1]["event_response_schema"] == "rfa/event-response/arithmetic-residual-car/v1"
    assert audit[-1]["density_label_schema"] == "rfa/event-response/raw-price-geometric-h5-decision-exclusive/v1"
    assert audit[-1]["conditional_source_schema"] == audit[-1]["baseline_source_schema"]
    assert audit[-1]["fold_basis_comparable_across_folds"] is False
    assert audit[-1]["original_source_first_known_attested"] is False
    assert audit[-1]["promotion_authorized"] is False
    assert audit[-1]["broker_execution_allowed"] is False
    assert len(audit[-1]["fold_training_sha256"]) == 64


def test_actual_scipy_kde_uses_only_raw_price_returns_for_both_families(panel,monkeypatch):
    source_kde = walkforward.gaussian_kde
    called = []
    def audited_kde(values, *args, **kwargs):
        called.append((np.array(values,dtype=float), kwargs.get("weights")))
        return source_kde(values,*args,**kwargs)
    monkeypatch.setattr(walkforward,"gaussian_kde",audited_kde)
    audit=[]
    got = scored(panel,audit=audit)
    assert len(got) == 1
    assert len(called) == 2
    first,weights=called[0]
    base,_=called[1]
    fwd=walkforward._forward_returns(panel.loc[:panel.index[317],"SPY"],5).dropna()
    # Typed H5 candidate AND B0 raw-price baseline must start at the SAME
    # predeclared source row with ALL asset betas identified. Earlier raw
    # prices are real but not comparable to then-unidentified event CAR.
    fwd = fwd.loc[pd.Timestamp(audit[-1]["beta_ready_source_start"]):]
    np.testing.assert_allclose(base,fwd.to_numpy(),rtol=0,atol=0)
    # All conditional observations are drawn from this SAME original raw H5
    # grid; never from a residual CAR/legacy compounded event response.
    assert np.isin(first,base).all()
    assert len(first)>=30 and len(base)>=100
    assert weights is not None
    assert np.isfinite(weights).all() and (weights>0).all()


def test_default_legacy_mode_keeps_backward_compatible_result(panel):
    implicit = walkforward.walk_forward_event_score(
        panel,"SPY",step=20,n_factors=2,min_events=2,min_assets=2,
        factor_basis="train_frozen")
    explicit=scored(panel,family="legacy")
    pd.testing.assert_frame_equal(implicit,explicit)


def test_typed_mode_never_calls_legacy_response_matrix(panel,monkeypatch):
    def prohibited(*args,**kwargs):
        raise AssertionError("legacy event response matrix cannot enter typed scorer")
    monkeypatch.setattr(events,"build_event_matrix",prohibited)
    assert len(scored(panel))==1


def test_typed_no_fabricated_car_price_translation(monkeypatch,panel):
    orig = factors.factor_neutral_returns
    def anomalous(*args,**kwargs):
        measured=orig(*args,**kwargs)
        # A regression residual can be below -100%; NOT a tradable return.
        measured.loc[panel.index[155],"SPY"] = -1.15
        return measured
    regular = scored(panel)
    monkeypatch.setattr(factors,"factor_neutral_returns",anomalous)
    changed = scored(panel)
    # Numeric CAR magnitude cannot determine the density or historical
    # conditional weights when latent factors/confidences are unchanged.
    pd.testing.assert_frame_equal(regular,changed)
    legacy = scored(panel,family="legacy")
    assert legacy.n_events.iloc[0] < changed.n_events.iloc[0]


def test_unknown_response_family_denied_prior_to_model_fitting(panel):
    for wrong in (None,False,True,"raw_price","typed_car_h1",""):
        with pytest.raises(ValueError,match="family"):
            scored(panel,family=wrong)


def test_typed_refuses_retrospective_PCA_even_if_all_prices_observed(panel):
    with pytest.raises(ValueError,match="train_frozen"):
        scored(panel,factor_basis="retrospective")


def test_typed_refuses_unverified_news_before_any_db_read(panel):
    class ForbiddenNews:
        def __getattr__(self,key):
            raise AssertionError("must not consult retroactively published news")
    with pytest.raises(ValueError,match="news"):
        scored(panel,news_db=ForbiddenNews())


def test_typed_refuses_naive_dates_without_fabricated_utc_midnight(panel):
    with pytest.raises(ValueError,match="aware"):
        scored(panel.tz_localize(None))


def test_horizon_not_modeled_cannot_reuse_5d_density(panel):
    with pytest.raises(ValueError,match="5-session"):
        walkforward.walk_forward_event_score(
            panel,"SPY",horizon=21,step=21,n_factors=2,min_events=2,
            min_assets=2,factor_basis="train_frozen",
            event_response_family="typed_car_h5")


def test_no_eligible_events_is_explicit_empty_fold_and_inconclusive(panel,monkeypatch):
    monkeypatch.setattr(events,"detect_price_shocks",lambda *a,**k:[])
    audit=[]
    empty=scored(panel,audit=audit)
    assert empty.empty
    assert "date" in empty and "ll_gain" in empty
    assert audit[-1]["status"] == "insufficient_mature_events"
    assert audit[-1]["eligible_events"] == 0
    assert not audit[-1]["broker_execution_allowed"]
    assert walkforward.summarize_walk_forward(empty)["performance_verdict"] == "INCONCLUSIVE"


def test_typed_early_unidentified_beta_event_excluded_by_fixed_source_floor(panel,monkeypatch):
    def early_event(hist,**kw):
        return [{"date":hist.index[20],"confidence":.8,"source":"price_detector"}]
    monkeypatch.setattr(events,"detect_price_shocks",early_event)
    audit=[]
    result = scored(panel,audit=audit)
    assert result.empty
    assert audit[-1]["status"] == "insufficient_mature_events"
    assert audit[-1]["excluded_pre_beta_shocks"] == 1
    assert audit[-1]["retained_post_beta_shocks"] == 0
    assert audit[-1]["beta_ready_source_start"] == panel.index[127].isoformat()
    assert not audit[-1]["original_source_first_known_attested"]


def test_extra_future_raw_event_cannot_be_disguised_as_missing_hist_data(panel,monkeypatch):
    def forward_event(hist,**kw):
        return [{"date":hist.index[-1]+pd.Timedelta(days=1),"confidence":.8,
                 "source":"price_detector"}]
    monkeypatch.setattr(events,"detect_price_shocks",forward_event)
    audit=[]
    with pytest.raises(ValueError,match="source unavailable"):
        scored(panel,audit=audit)
    assert audit[-1]["status"] == "typed_joint_source_inconclusive"


def test_forged_frozen_PCA_train_scores_rejected_by_original_audit(panel,monkeypatch):
    source=fold_factors.fit_frozen_asof_fold
    def tamper(*args,**kwargs):
        fold=source(*args,**kwargs)
        fold.train_scores.iloc[0,0]+=10.0
        return fold
    monkeypatch.setattr(fold_factors,"fit_frozen_asof_fold",tamper)
    audit=[]
    with pytest.raises(ValueError,match="frozen factor source unavailable") as err:
        scored(panel,audit=audit)
    assert "projected scores mismatch" in str(err.value.__cause__)
    assert audit[-1]["status"] == "frozen_factor_inconclusive"


def test_future_positive_price_change_cannot_rewrite_earlier_fold_source(panel):
    before=[]
    old=scored(panel,audit=before)
    changed=panel.copy()
    # Only adjust price marks *after* the complete first scored fold's
    # realized five next observed source rows; historical source must match.
    changed.iloc[326:,:]*=np.linspace(1.0001,1.01,len(changed)-326)[:,None]
    after=[]
    new=scored(changed,audit=after)
    pd.testing.assert_frame_equal(old,new)
    keys=("factor_basis", "event_response_schema", "density_label_schema",
          "eligible_events","conditional_samples","baseline_samples")
    assert tuple(before[-1][k] for k in keys)==tuple(after[-1][k] for k in keys)


def test_constant_source_price_panel_rejected_by_original_frozen_factor_gate(panel):
    bad = panel.copy()
    bad.iloc[:, 0] = 100.
    # Original frozen PCA correctly rejects the unidentified SPY asset
    # BEFORE it could generate a singular raw-price KDE likelihood.
    audit = []
    with pytest.raises(ValueError, match="frozen factor source unavailable") as err:
        scored(bad, audit=audit)
    assert "frozen PCA cannot identify constant assets" in str(err.value.__cause__)
    assert audit[-1]["status"] == "frozen_factor_inconclusive"


def test_early_fold_audit_source_schema_is_explicit_even_when_unscored(panel):
    audit=[]
    scored(panel,audit=audit)
    assert all(a["event_response_family"]=="typed_car_h5" for a in audit)
    assert any(a["status"]=="insufficient_history" for a in audit)
    assert all(not a["promotion_authorized"] for a in audit)


def test_density_support_shortage_is_audited_not_positive_return(panel,monkeypatch):
    def sparse(hist,**kw):
        return [{"date":hist.index[i],"confidence":.7,"source":"price_detector"}
                for i in (155,215)]
    monkeypatch.setattr(events,"detect_price_shocks",sparse)
    audit=[]
    result=scored(panel,audit=audit)
    assert result.empty
    assert audit[-1]["status"] == "insufficient_density_support"
    assert audit[-1]["conditional_samples"] < 30
    assert audit[-1]["density_support_status"] == "INCONCLUSIVE_INSUFFICIENT_H5_SOURCE_SUPPORT"


def test_summarizer_never_promotes_even_positive_scored_pattern(panel):
    df=scored(panel)
    result=walkforward.summarize_walk_forward(df)
    assert result["performance_verdict"] == "INCONCLUSIVE"
    assert not result["promotion_authorized"]
    assert not result["broker_execution_allowed"]


def test_typed_frozen_source_identity_is_enforced_even_without_audit(panel,monkeypatch):
    # The security/integrity gate cannot be conditional on optional logging.
    original=fold_factors.fit_frozen_asof_fold
    def fraudulent(*args,**kwargs):
        fit=original(*args,**kwargs)
        fit.heldout_scores.iloc[0,0]+=0.75
        return fit
    monkeypatch.setattr(fold_factors,"fit_frozen_asof_fold",fraudulent)
    with pytest.raises(ValueError, match="frozen factor source unavailable") as err:
        scored(panel,audit=None)
    assert "projected scores mismatch" in str(err.value.__cause__)


def test_typed_roll_beta_failure_is_explicitly_audited_inconclusive(panel,monkeypatch):
    def bad_beta(*args,**kwargs):
        raise ValueError("unrepresentable original rolling betas")
    monkeypatch.setattr(factors,"estimate_betas",bad_beta)
    audit=[]
    with pytest.raises(ValueError,match="typed beta/residual source unavailable") as err:
        scored(panel,audit=audit)
    assert "unrepresentable original rolling betas" in str(err.value.__cause__)
    assert audit[-1]["status"] == "typed_factor_source_inconclusive"
    assert audit[-1]["eligible_events"] == 0
