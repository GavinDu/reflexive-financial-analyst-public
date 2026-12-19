"""Domain record and research-output contracts for the belief-game work.

Shapes and invariants only; no data, no network.
"""

import hashlib
import json
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from data_loader.providers import (
    DatasetDescriptor,
    HoldingPosition,
    ImpliedProbability,
    PriceBar,
    RecordKind,
    Snapshot,
    SnapshotManifest,
    SourceProfile,
)
from reflexive.research.belief_contracts import (
    MIN_GAME_SESSIONS,
    AllocationImplication,
    BeliefGameEstimate,
    BeliefState,
    Coefficient,
    LearnedSourceWeight,
    Regime,
)


def bar(**kw):
    base = {
        "instrument_id": "SPY", "source_id": "vendor-x", "session_date": "2026-12-18",
        "session_close_at": "2026-12-18T21:00:00+00:00",
        "published_at": "2026-12-18T21:30:00+00:00",
        "fetched_at": "2026-12-18T22:30:00+00:00",
        "close": 600.0, "open": 598.0, "high": 603.0, "low": 597.0, "volume": 1e6,
        "revision_ref": "r1",
    }
    return PriceBar(**{**base, **kw})


def implied(**kw):
    base = {
        "hypothesis_id": "fed-hike-2027-01", "source_id": "kalshi", "market_id": "MKT-1",
        "outcome": "yes", "mapping": "exact", "method": "mid", "probability": 0.42,
        "bid": 0.40, "ask": 0.44, "quoted_at": "2026-12-18T22:00:00+00:00",
        "fetched_at": "2026-12-18T22:01:00+00:00", "revision_ref": "r1",
    }
    return ImpliedProbability(**{**base, **kw})


# -- provider records ---------------------------------------------------------


def test_price_bar_valid_and_first_usable():
    b = bar()
    assert b.first_usable_at == datetime(2026, 12, 18, 22, 30, tzinfo=UTC)
    assert b.adjustment.value == "raw"


@pytest.mark.parametrize("change", [
    {"published_at": "2026-12-18T20:00:00+00:00"},  # before the close
    {"fetched_at": "2026-12-18T21:10:00+00:00"},  # before publication
    {"high": 596.0},  # below low
    {"close": 610.0},  # outside range
    {"close": 0.0},
    {"instrument_id": "spy"},
    {"currency": "usd"},
    {"session_close_at": "2026-12-18T21:00:00"},  # naive
    {"close": float("inf")},
])
def test_price_bar_rejects(change):
    with pytest.raises(ValidationError):
        bar(**change)


def test_implied_probability_rules():
    assert implied().probability == 0.42
    with pytest.raises(ValidationError, match="between bid and ask"):
        implied(probability=0.5)
    with pytest.raises(ValidationError, match="needs both bid and ask"):
        implied(bid=None)
    with pytest.raises(ValidationError, match="bid is above ask"):
        implied(bid=0.5, ask=0.4, method="last")
    with pytest.raises(ValidationError, match="method_note"):
        implied(mapping="proxy")
    assert implied(mapping="proxy", method_note="fed funds futures strip").mapping.value == "proxy"
    with pytest.raises(ValidationError):
        implied(fetched_at="2026-12-18T21:00:00+00:00")
    with pytest.raises(ValidationError):
        implied(probability=1.2, method="last", bid=None, ask=None)


def test_holdings_must_be_private():
    HoldingPosition(account_id="demo", instrument_id="IAU", quantity=10,
                    market_value=900, valued_at="2026-12-18T21:00:00+00:00",
                    fetched_at="2026-12-18T22:00:00+00:00", synthetic=True,
                    revision_ref="r1")
    with pytest.raises(ValidationError, match="must be private"):
        DatasetDescriptor(provider_id="p", dataset_id="h",
                          record_kind="holding_position", record_schema_version=1,
                          title="Holdings", visibility="public")
    with pytest.raises(ValidationError, match="zero quantity"):
        HoldingPosition(account_id="demo", instrument_id="IAU", quantity=0,
                        market_value=5, valued_at="2026-12-18T21:00:00+00:00",
                        fetched_at="2026-12-18T22:00:00+00:00", revision_ref="r1")


def test_source_profile_prior_bounds():
    p = SourceProfile(source_id="reuters", source_class="wire", prior_weight=0.8,
                      valid_from="2026-12-14T00:00:00+00:00", set_by="gavin")
    assert p.source_class.value == "wire"
    with pytest.raises(ValidationError):
        SourceProfile(source_id="x", source_class="wire", prior_weight=0,
                      valid_from="2026-12-14T00:00:00+00:00", set_by="gavin")
    with pytest.raises(ValidationError):
        SourceProfile(source_id="x", source_class="blogger", prior_weight=0.3,
                      valid_from="2026-12-14T00:00:00+00:00", set_by="gavin")


@pytest.mark.parametrize(("kind", "record"), [
    ("price_bar", bar()),
    ("implied_probability", implied()),
])
def test_records_travel_in_snapshots(kind, record):
    d = DatasetDescriptor(provider_id="p", dataset_id="d", record_kind=kind,
                          record_schema_version=1, title="t")
    assert d.record_kind is RecordKind(kind)
    body = json.dumps([record.model_dump(mode="json")], sort_keys=True)
    m = SnapshotManifest(provider_id="p", dataset_id="d", snapshot_id="s1",
                         generated_at="2026-12-18T23:00:00+00:00", status="complete",
                         record_count=1,
                         content_sha256=hashlib.sha256(body.encode()).hexdigest())
    Snapshot(descriptor=d, manifest=m, records=(record,))
    early = m.model_copy(update={"generated_at": datetime(2026, 12, 18, 21, 45, tzinfo=UTC)})
    with pytest.raises(ValidationError, match="fetched after"):
        Snapshot(descriptor=d, manifest=early, records=(record,))


# -- research outputs -----------------------------------------------------------


def test_belief_state_needs_a_quantity():
    kw = {"hypothesis_id": "h", "asof": "2026-12-19T00:00:00+00:00", "effective_origins": 3,
              "attention": 2, "disagreement": 0.1, "missingness": 0.2, "series_version": "s",
              "stance_method_version": "m"}
    assert BeliefState(b_log_odds=0.3, **kw).b_log_odds == 0.3
    with pytest.raises(ValidationError, match="at least one"):
        BeliefState(**kw)


def test_learned_weight_must_match_formula():
    kw = {"source_id": "reuters", "fold_id": "f1", "prior_weight": 0.8, "lead": 1.5,
              "n_scored": 30, "k": 30, "fitted_through": "2026-12-01T00:00:00+00:00"}
    LearnedSourceWeight(weight=0.8 * (30 + 30 * 1.5) / 60, **kw)
    with pytest.raises(ValidationError, match="shrinkage formula"):
        LearnedSourceWeight(weight=0.8, **kw)
    assert LearnedSourceWeight(weight=0.8, **{**kw, "n_scored": 0}).weight == 0.8


def coef(x):
    return Coefficient(estimate=x, std_error=0.05)


def game(**kw):
    base = {"scope_id": "fed-path", "window_start": "2027-01-01T00:00:00+00:00",
                "window_end": "2027-07-01T00:00:00+00:00", "n_sessions": MIN_GAME_SESSIONS,
                "a": coef(0.1), "h": coef(0.3), "m": coef(0.4), "lambda_f": coef(0.15),
                "lambda_c": coef(0.1), "g": coef(0.1), "spectral_radius": 0.85,
                "regime": "convergent", "data_kind": "real", "estimator_version": "v1"}
    return BeliefGameEstimate(**{**base, **kw})


def test_game_estimate_guards():
    assert game().regime is Regime.CONVERGENT
    with pytest.raises(ValidationError, match="insufficient_data"):
        game(n_sessions=22)
    assert game(n_sessions=22, regime="insufficient_data").n_sessions == 22
    with pytest.raises(ValidationError, match="every coefficient"):
        game(g=None)
    with pytest.raises(ValidationError, match="spectral radius of at least"):
        game(regime="reflexive")
    with pytest.raises(ValidationError, match="after window_start"):
        game(window_end="2026-12-01T00:00:00+00:00")


def implication(**kw):
    base = {"hypothesis_id": "gold-2027-03", "instrument_id": "GLD",
                "asof": "2026-12-19T00:00:00+00:00", "sign_if_true": 1, "p": 0.6, "pi": 0.5,
                "regime": "convergent"}
    return AllocationImplication(**{**base, **kw})


def test_allocation_implication_is_gated():
    a = implication()
    assert a.tilt_pct == 0 and a.broker_execution_allowed is False
    with pytest.raises(ValidationError, match="unpromoted"):
        implication(tilt_pct=1.0)
    assert implication(promoted=True, kappa=0.25, tilt_pct=1.0).tilt_pct == 1.0
    with pytest.raises(ValidationError, match="capped"):
        implication(promoted=True, kappa=0.25, tilt_pct=6.0)
    with pytest.raises(ValidationError, match="sign"):
        implication(promoted=True, kappa=0.25, tilt_pct=-1.0)
    with pytest.raises(ValidationError):
        implication(broker_execution_allowed=True)
    assert implication(regime="herding", adds_stress_scenario=True).adds_stress_scenario
