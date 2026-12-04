"""Tests for the latent-factor event model (synthetic market with known structure)."""
import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden import (
    extract_latent_factors, estimate_betas, factor_neutral_returns,
    detect_price_shocks, make_events, build_event_matrix,
    group_by_signature, kl_divergence, conditional_distributions,
    scenario_mixture, synthetic_event, current_pressures, detect_conflicts,
    walk_forward_event_score, summarize_walk_forward, run_mvp,
)

GOLD = ["GLD", "SLV", "GDX"]
EQ = ["VOO", "QQQ", "XLF"]
ASSETS = GOLD + EQ + ["TLT", "USO"]


def _synth(n_days=800, seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n_days)
    mkt = rng.standard_normal(n_days) * 0.01
    gold_f = rng.standard_normal(n_days) * 0.008
    shocks = {}
    # shock dates scale with n_days so shorter panels still contain them
    gdays = [int(n_days * f) for f in (0.19, 0.50, 0.81)]
    edays = [int(n_days * f) for f in (0.31, 0.62, 0.90)]
    for d in gdays:
        shocks[idx[d]] = ("gold", 0.04)
    for d in edays:
        shocks[idx[d]] = ("eq", -0.035)
    rets = {}
    for a in ASSETS:
        r = mkt * 0.8 + rng.standard_normal(n_days) * 0.006
        if a in GOLD:
            r += gold_f * 1.2
        for d, (kind, mag) in shocks.items():
            i = idx.get_loc(d)
            if kind == "gold" and a in GOLD:
                r[i] += mag
            if kind == "gold" and a in EQ:
                r[i] -= 0.01
            if kind == "eq" and a in EQ:
                r[i] += mag
            if kind == "eq" and a in GOLD:
                r[i] += 0.008
        rets[a] = r
    return pd.DataFrame({a: 100 * np.exp(np.cumsum(r))
                         for a, r in rets.items()}, index=idx)


def _pipeline(close):
    rets = close.pct_change()
    fac, loadings, expl = extract_latent_factors(rets.fillna(0.0), 3)
    betas = estimate_betas(rets.fillna(0.0), fac)
    neutral = factor_neutral_returns(rets.fillna(0.0), betas, fac)
    raw = detect_price_shocks(close, z_thresh=2.5, min_assets=2)
    events = make_events(raw, neutral, fac)
    return rets, fac, betas, neutral, events


def test_pca_factors():
    close = _synth()
    fac, loadings, expl = extract_latent_factors(
        close.pct_change().fillna(0.0), 3)
    assert fac.shape == (800, 3)
    assert abs(fac.std().mean() - 1.0) < 0.05
    assert expl.sum() <= 1.0 + 1e-9
    assert (expl.values[:-1] >= expl.values[1:]).all()  # descending


def test_factor_neutral_strips_common():
    close = _synth()
    rets, fac, betas, neutral, _ = _pipeline(close)
    # residuals ~uncorrelated with factors (in-sample, full overlap region)
    sub = neutral.iloc[200:].dropna()
    fsub = fac.loc[sub.index]
    corrs = [abs(np.corrcoef(sub[a], fsub["LF1"])[0, 1]) for a in ASSETS]
    assert np.nanmean(corrs) < 0.25


def test_detects_injected_shocks():
    close = _synth()
    raw = detect_price_shocks(close, z_thresh=2.5, min_assets=2)
    assert len(raw) >= 4  # most of the 6 injected shocks found
    found = pd.DatetimeIndex([r["date"] for r in raw])
    target = close.index[int(len(close) * 0.19)]
    assert any(abs((found - target).days) <= 3)


def test_event_matrix_shape():
    close = _synth()
    _, _, _, _, events = _pipeline(close)
    mat = build_event_matrix(events, ASSETS)
    assert mat.shape[1] == len(ASSETS)
    assert len(mat) == len(events) > 0


def test_groups_recover_true_clusters():
    # the grouping principle: within-true-group signature distance <
    # cross-group distance (not a brittle fixed-k cluster assertion)
    from scipy.spatial.distance import pdist, squareform
    from reflexive.research.hidden import response_signatures
    close = _synth()
    _, _, _, _, events = _pipeline(close)
    mat = build_event_matrix(events, ASSETS)
    sig = response_signatures(mat)
    d = pd.DataFrame(squareform(pdist(sig.values, metric="cosine")),
                     index=sig.index, columns=sig.index)
    iu = np.triu_indices(len(GOLD), k=1)
    within_gold = d.loc[GOLD, GOLD].values[iu].mean()
    within_eq = d.loc[EQ, EQ].values[iu].mean()
    cross = d.loc[GOLD, EQ].values.mean()
    assert within_gold < cross and within_eq < cross
    # smoke: the clusterer itself runs and covers every asset
    groups = group_by_signature(mat, n_groups=3)
    assert set(groups) == set(mat.columns)


def test_kl_divergence():
    rng = np.random.default_rng(0)
    p = np.linspace(0.01, 0.09, 20)
    p /= p.sum()
    assert kl_divergence(p, p) < 1e-9
    q = np.roll(p, 5)
    assert kl_divergence(p, q) > 0.1


def test_synthetic_event_weights():
    close = _synth()
    rets, fac, _, _, events = _pipeline(close)
    syn = synthetic_event(fac.iloc[-1], events, ASSETS, top_k=6)
    assert abs(syn["weights"].sum() - 1.0) < 1e-9
    assert syn["ess"] > 1.0
    # nearest event gets the top weight
    assert syn["contributors"].iloc[0]["weight"] >= \
        syn["contributors"].iloc[-1]["weight"]


def test_conditional_distributions():
    close = _synth()
    # condition on the 10 sessions BEFORE each gold shock: those 5-day
    # forward windows contain the +4% shock moves
    fwd = close["GLD"].pct_change(5).shift(-5)
    w = pd.Series(0.0, index=fwd.index)
    for f in (0.19, 0.50, 0.81):
        d = close.index[int(len(close) * f)]
        w.loc[d - pd.tseries.offsets.BDay(10):d - pd.tseries.offsets.BDay(1)] = 1.0
    w = w / w.sum()
    rep = conditional_distributions(pd.DataFrame({"GLD": fwd}), w)
    assert rep.loc[0, "kl_cond_vs_uncond"] > 0.05
    assert rep.loc[0, "mean_shift_sigma"] > 0


def test_scenario_mixture_sums_to_one():
    close = _synth()
    fwd = close["GLD"].pct_change(5).shift(-5).dropna()
    w = pd.Series(1.0 / len(fwd), index=fwd.index)
    sc = scenario_mixture(fwd, w)
    assert abs(sum(s["probability"] for s in sc["scenarios"]) - 1.0) < 0.02
    assert [s["label"] for s in sc["scenarios"]] == ["bear", "base", "bull"]


def test_conflict_detection():
    # geopolitical risk bullish for gold, but a concurrent risk-on equity
    # bid bearish for gold -> genuine conflict on GLD, none on VOO
    pressures = pd.Series({"gold": 0.9, "equities": 0.8, "rates": -0.2})
    betas = pd.DataFrame({"gold": [0.8, 0.1], "equities": [-0.4, 0.9],
                          "rates": [-0.6, 0.5]},
                         index=["GLD", "VOO"])
    out = detect_conflicts(pressures, betas, ["GLD", "VOO"])
    gld = out.set_index("asset").loc["GLD"]
    voo = out.set_index("asset").loc["VOO"]
    assert bool(gld["conflict"]) is True
    assert gld["top_bullish"] == "gold" and gld["top_bearish"] == "equities"
    assert bool(voo["conflict"]) is False


def test_walk_forward_runs():
    close = _synth(n_days=650)
    df = walk_forward_event_score(close, "GLD", horizon=5, step=126,
                                  min_events=3, z_thresh=2.5, min_assets=2)
    assert not df.empty
    assert df["ll_gain"].notna().all()
    s = summarize_walk_forward(df)
    assert s["n_folds"] == len(df) and "verdict" in s


def test_walk_forward_shrinkage_dampens():
    # shrinkage pulls ll_gain toward 0 vs the naive spec
    close = _synth(n_days=650)
    kw = dict(horizon=5, step=126, min_events=3, z_thresh=2.5, min_assets=2)
    naive = walk_forward_event_score(close, "GLD", **kw)
    shrunk = walk_forward_event_score(close, "GLD", shrink_k=20.0, **kw)
    assert not shrunk.empty
    assert (shrunk["ll_gain"].abs() <= naive["ll_gain"].abs() + 1e-9).all()


def test_mvp_end_to_end():
    close = _synth(n_days=600)
    res = run_mvp(close=close, assets=ASSETS, news_events=[],
                  n_factors=3)
    assert res["n_events"] > 0
    assert set(res["scenarios"]) == {"GLD", "VOO"}
    assert "GLD" in res["groups"] and "VOO" in res["groups"]


def test_news_incremental_effectiveness_uses_matched_price_only_folds():
    from reflexive.research.hidden.effectiveness import _summarize_incremental

    dates = pd.date_range("2024-01-01", periods=6, freq="90D")
    base = pd.DataFrame({"date": dates, "ll_gain": [0.0] * 6})
    news = pd.DataFrame({"date": dates, "ll_gain": [0.10] * 6})

    result = _summarize_incremental(base, news)

    assert result["n_folds"] == 6
    assert result["mean_ll_gain"] == pytest.approx(0.10)
    assert result["ci95_lower"] > 0
    assert result["screening_direction"] == "positive_unadjusted"
    assert result["verdict"] == "RESEARCH_ONLY_UNVALIDATED"
    assert result["economic_edge_proven"] is False


def test_news_event_training_labels_need_complete_market_sessions():
    from reflexive.research.hidden.walkforward import event_response_matured

    sessions = pd.to_datetime([
        "2026-11-02", "2026-11-03", "2026-11-04", "2026-11-05",
        "2026-11-06", "2026-11-09", "2026-11-10"])
    assert event_response_matured(sessions, sessions[2], 5)
    assert not event_response_matured(sessions[:-1], sessions[2], 5)
    # Five elapsed calendar days is not the same as five exchange bars.
    assert not event_response_matured(sessions, sessions[-3], 5)
    with pytest.raises(ValueError, match="invalid event response"):
        event_response_matured(sessions, sessions[0], 0)


def test_hidden_effectiveness_refuses_duplicate_or_missing_fold_pseudoreplication():
    from reflexive.research.hidden.effectiveness import _summarize_incremental

    dates = pd.bdate_range("2026-04-01", periods=6)
    baseline = pd.DataFrame({"date": dates, "ll_gain": np.zeros(6)})
    candidate = pd.DataFrame({"date": dates, "ll_gain": np.full(6, .3)})
    for manipulated in (
        pd.concat([candidate, candidate.iloc[[0]]], ignore_index=True),
        candidate.drop(candidate.index[0]),
        candidate.assign(ll_gain=[.3, .3, np.nan, .3, .3, .3]),
    ):
        with pytest.raises(ValueError, match="folds|complete finite"):
            _summarize_incremental(baseline, manipulated)
    assert _summarize_incremental(baseline, candidate)[
        "screening_direction"] == "positive_unadjusted"


def test_correlated_asset_replays_never_become_false_alpha_approval():
    from reflexive.research.hidden.effectiveness import (
        _summarize_incremental, _verdict)

    dates = pd.bdate_range("2026-04-01", periods=6)
    baseline = pd.DataFrame({"date": dates, "ll_gain": np.zeros(6)})
    candidate = pd.DataFrame({"date": dates, "ll_gain": np.full(6, .4)})
    identical = _summarize_incremental(baseline, candidate)
    assert identical["screening_direction"] == "positive_unadjusted"
    verdict = _verdict({"SPY": {"news_incremental": identical},
                        "VOO": {"news_incremental": identical},
                        "GLD": {"news_incremental": identical}})
    assert "RESEARCH_ONLY_UNVALIDATED" in verdict
    assert "not independent" in verdict
    assert "EFFECTIVE" not in verdict


def test_unverified_direct_news_cannot_create_backfilled_event_response():
    from data_loader.news import NewsEvent, EventType
    from datetime import datetime, timezone

    close = _synth(n_days=600)
    claim = NewsEvent(
        published_at=datetime(2020, 5, 5, 10, tzinfo=timezone.utc),
        fetched_at=datetime(2026, 11, 12, 10, tzinfo=timezone.utc),
        source="unverified LLM claim", headline="Retrospective major shock",
        event_type=EventType.MARKET_STRUCTURE, dedup_key="fake-hindsight",
        sentiment=0.9, severity=1.0, reliability=0.9)
    out = run_mvp(close=close, assets=ASSETS, news_events=[claim],
                  n_factors=3)
    assert out["n_news_events"] == 0
    assert out["unverified_direct_news_excluded_from_event_library"] == 1
    assert out["promotion_authorized"] is False
    assert out["broker_execution_allowed"] is False



def test_hidden_event_response_never_zero_imputes_missing_session_return():
    from reflexive.research.hidden.events import _forward_response

    days = pd.bdate_range("2026-10-01", periods=7)
    neutral = pd.DataFrame({
        "SPY": [.01] * 7,
        "GLD": [.02, .02, np.nan, .02, .02, .02, .02],
        "TLT": [.0] * 6 + [float("inf")],
    }, index=days)
    first = _forward_response(neutral, days[0], 5)
    assert first["SPY"] == pytest.approx((1.01 ** 5) - 1)
    assert np.isnan(first["GLD"])
    assert first["TLT"] == pytest.approx(0.0)
    final = _forward_response(neutral, days[-1], 5)
    assert final.isna().all()
    last_one_day = _forward_response(neutral, days[-1], 1)
    assert last_one_day["SPY"] == pytest.approx(.01)
    assert np.isnan(last_one_day["TLT"])


def test_hidden_event_builder_discloses_immature_horizon_as_nan():
    days = pd.bdate_range("2026-10-01", periods=6)
    panel = pd.DataFrame({"SPY": [.01] * 6,
                          "GLD": [0.0, 0.0, np.nan, 0.0, 0.0, 0.0]},
                         index=days)
    factors = pd.DataFrame({"factor": [0.0] * 6}, index=days)
    records = make_events([
        {"date": days[0], "label": "complete"},
        {"date": days[-2], "label": "immature"},
    ], panel, factors)
    assert len(records) == 2
    assert records[0].response_5d["SPY"] == pytest.approx(1.01 ** 5 - 1)
    assert np.isnan(records[0].response_5d["GLD"])
    assert records[1].response_5d.isna().all()
    assert records[1].response_1d["SPY"] == pytest.approx(.01)



def test_synthetic_event_does_not_treat_missing_returns_as_flat_market():
    from reflexive.research.hidden.events import EventRecord

    dates = pd.bdate_range("2026-10-01", periods=2)
    states = [pd.Series({"factor": 0.0}), pd.Series({"factor": 1.0})]
    events = [
        EventRecord(event_id="first", date=dates[0], label="first",
                    event_type="price_shock", confidence=1.0,
                    factor_state=states[0],
                    response_5d=pd.Series({"SPY": 0.10, "GLD": np.nan,
                                           "BTC-USD": np.nan})),
        EventRecord(event_id="second", date=dates[1], label="second",
                    event_type="price_shock", confidence=1.0,
                    factor_state=states[1],
                    response_5d=pd.Series({"SPY": 0.30, "GLD": 0.20,
                                           "BTC-USD": np.nan})),
    ]
    out = synthetic_event(pd.Series({"factor": 0.3}), events,
                          ["SPY", "GLD", "BTC-USD"], sigma=10.0)
    assert out["weights"].sum() == pytest.approx(1)
    assert out["response"]["GLD"] == pytest.approx(0.20)
    assert out["asset_response_coverage"]["GLD"] == pytest.approx(
        out["weights"]["second"])
    assert out["asset_response_coverage"]["SPY"] == pytest.approx(1)
    assert out["asset_response_coverage"]["BTC-USD"] == pytest.approx(0)
    assert np.isnan(out["response"]["BTC-USD"])
    assert out["broker_execution_allowed"] is False


def test_unimplemented_latent_response_horizon_never_silently_becomes_one_day():
    from reflexive.research.hidden.events import EventRecord

    day = pd.Timestamp("2026-10-01")
    event = EventRecord(
        event_id="one", date=day, label="one", event_type="price_shock",
        factor_state=pd.Series({"factor": 1.0}),
        response_1d=pd.Series({"SPY": -0.25}),
        response_5d=pd.Series({"SPY": 0.05}))
    with pytest.raises(ValueError, match="unimplemented event response horizon"):
        build_event_matrix([event], ["SPY"], horizon="21d")
    with pytest.raises(ValueError, match="unimplemented event response horizon"):
        synthetic_event(pd.Series({"factor": 1.0}), [event], ["SPY"],
                        horizon="21d")
