"""#107 Phase 1: point-in-time news belief series and the agreement harness."""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from data_loader.news import EventType, NewsEvent
from data_loader.providers.schema import Stance, validate_research_graph
from reflexive.research.public_belief import (
    BeliefInput,
    BeliefParams,
    LabelSet,
    RuleStanceMethod,
    TopicRule,
    agreement_report,
    belief_at,
    belief_series,
    calibration,
    cohen_kappa,
    news_to_content,
    observe_archive,
    series_digest,
    synthetic_labels,
)

T0 = datetime(2026, 3, 2, 14, 0, tzinfo=UTC)
RULE = TopicRule(hypothesis_id="oil-above-90", entities={"BZ=F"},
                 terms=("brent", "opec cut"), direction=1)


def ev(key: str, *, at: datetime = T0, fetched: datetime | None = None,
       sentiment: float = 0.6, reliability: float = 0.8, headline: str = "Brent rallies",
       entities=("BZ=F",), source: str = "Reuters", rev: str = "unversioned",
       license_id: str = "archive-licence-1") -> NewsEvent:
    return NewsEvent(
        published_at=at, fetched_at=fetched or at, source=source, headline=headline,
        entities=list(entities), event_type=EventType.ENERGY, sentiment=sentiment,
        severity=0.5, reliability=reliability, dedup_key=key,
        source_revision_id=rev, license_id=license_id,
    )


def inputs_for(events, *, origin_of=None, method=None):
    items, claims, inputs = observe_archive(events, RULE, origin_of=origin_of,
                                            method=method)
    validate_research_graph(items, claims, [i.stance for i in inputs])
    return inputs


# -- mapping -------------------------------------------------------------------


def test_unattested_vendor_time_is_not_trusted():
    late = T0 + timedelta(hours=3)
    item = news_to_content(ev("k1", fetched=late))
    assert item.published_at == T0
    assert item.available_at == late  # usable from fetch, not publication
    assert item.first_usable_at == late
    assert item.source_id == "reuters"
    assert item.origin_id == item.content_id
    assert item.point_in_time_eligible


def test_attested_vendor_time_is_used():
    first = T0 + timedelta(minutes=5)
    event = NewsEvent(
        published_at=T0, fetched_at=T0 + timedelta(hours=1), source="Wire",
        headline="Brent jumps", entities=["BZ=F"], event_type=EventType.ENERGY,
        sentiment=0.5, severity=0.5, reliability=0.9, dedup_key="wire|1",
        source_version="v2", source_revision_id="r1",
        vendor_first_available_at=first, vendor_first_available_attested=True,
        availability_evidence_sha256="a" * 64, license_id="lic",
    )
    assert news_to_content(event).available_at == first


def test_unlicensed_news_stays_private_and_ineligible():
    item = news_to_content(ev("k1", license_id="unknown"))
    assert not item.point_in_time_eligible
    assert not item.redistribution_allowed


# -- stance --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sentiment", "reliability", "direction", "expected"),
    [
        (0.6, 0.8, 1, Stance.ENDORSES),
        (-0.6, 0.8, 1, Stance.REJECTS),
        (0.6, 0.8, -1, Stance.REJECTS),
        (0.05, 0.8, 1, Stance.NEUTRAL),
        (0.2, 0.8, 1, Stance.UNCLEAR),   # framing too weak to call
        (0.9, 0.2, 1, Stance.UNCLEAR),   # source too unreliable to call
    ],
)
def test_rule_stance(sentiment, reliability, direction, expected):
    rule = RULE.model_copy(update={"direction": direction})
    event = ev("k", sentiment=sentiment, reliability=reliability)
    claim, stance = RuleStanceMethod().observe(news_to_content(event), event, rule)
    assert stance.stance is expected
    assert stance.method_version == "rfa-rule-stance/1"
    if expected is Stance.UNCLEAR:
        assert stance.confidence == 0.0
        assert claim.polarity.value == "uncertain"


def test_relevance_by_entity_or_term_only():
    method = RuleStanceMethod()
    unrelated = ev("k", entities=("SPY",), headline="Stocks drift")
    assert method.observe(news_to_content(unrelated), unrelated, RULE) is None
    by_term = ev("k2", entities=(), headline="OPEC cut deepens")
    assert method.observe(news_to_content(by_term), by_term, RULE) is not None
    partial = ev("k3", entities=(), headline="Brentwood council meets")
    assert method.observe(news_to_content(partial), partial, RULE) is None


def test_stance_method_rejects_bad_bands():
    with pytest.raises(ValueError):
        RuleStanceMethod(neutral_band=0.5, decisive=0.3)


# -- series --------------------------------------------------------------------


def test_late_news_is_not_used_before_it_was_fetched():
    late = T0 + timedelta(hours=6)
    inputs = inputs_for([ev("late", fetched=late)])
    before = belief_at(inputs, late - timedelta(seconds=1), hypothesis_id="h")
    after = belief_at(inputs, late, hypothesis_id="h")
    assert before.log_odds == 0.0 and not before.covered
    assert before.missingness == 1.0
    assert after.log_odds > 0 and after.covered


def test_correction_replaces_the_story_only_from_when_it_was_usable():
    fix = T0 + timedelta(hours=2)
    first = ev("story", sentiment=0.7, rev="r1")
    corrected = ev("story", fetched=fix, sentiment=-0.7, rev="r2")
    inputs = inputs_for([corrected, first])
    assert inputs[1].item.supersedes_revision_id == inputs[0].item.revision_id
    pre = belief_at(inputs, fix - timedelta(minutes=1))
    post = belief_at(inputs, fix)
    assert pre.log_odds > 0
    assert post.log_odds < 0
    assert post.origins == 1  # the story counts once, at its latest revision


def test_repost_chain_counts_as_one_origin_with_a_bounded_contribution():
    events = [ev(f"copy{i}", at=T0 + timedelta(minutes=i), source=f"Outlet {i}")
              for i in range(5)]
    inputs = inputs_for(events, origin_of=lambda e: "wire-story-1")
    point = belief_at(inputs, T0 + timedelta(hours=1))
    assert point.origins == 1
    assert point.effective_origins == pytest.approx(1.0)
    assert 0 < point.log_odds <= BeliefParams().origin_cap


def test_burst_from_one_origin_cannot_outweigh_independent_origins():
    burst = [ev(f"b{i}", at=T0, sentiment=-0.9, reliability=0.9) for i in range(50)]
    independent = [ev(f"i{i}", at=T0, sentiment=0.6, reliability=0.8) for i in range(3)]
    inputs = inputs_for(
        burst + independent,
        origin_of=lambda e: "burst" if e.dedup_key.startswith("b") else e.dedup_key,
    )
    point = belief_at(inputs, T0 + timedelta(minutes=1))
    assert point.log_odds > 0
    assert point.origins == 4
    assert point.attention == 53
    assert 0 < point.disagreement < 1
    assert 1.0 < point.effective_origins < 4.0


def test_unclear_is_kept_explicit_and_moves_nothing():
    inputs = inputs_for([ev("u1", sentiment=0.2), ev("u2", reliability=0.1),
                         ev("n1", sentiment=0.05)])
    point = belief_at(inputs, T0)
    assert point.log_odds == 0.0
    assert point.unclear == 2
    assert point.attention == 3
    assert point.missingness == pytest.approx(2 / 3)
    stances = sorted(i.stance.stance.value for i in inputs)
    assert stances == ["neutral", "unclear", "unclear"]


def test_timezone_boundaries_are_instants_not_wall_clocks():
    ny = ZoneInfo("America/New_York")
    at = datetime(2026, 3, 8, 6, 59, 59, tzinfo=UTC)  # 01:59:59 EST, before the DST jump
    inputs = inputs_for([ev("tz", at=at)])
    edge_ny = at.astimezone(ny)
    assert belief_at(inputs, edge_ny).inputs_sha256 == belief_at(inputs, at).inputs_sha256
    assert belief_at(inputs, at).covered
    assert not belief_at(inputs, at - timedelta(microseconds=1)).covered
    with pytest.raises(ValueError):
        belief_at(inputs, at.replace(tzinfo=None))


def test_series_reports_change_novelty_and_decay():
    events = [ev("a", at=T0), ev("b", at=T0 + timedelta(days=2), sentiment=-0.8)]
    inputs = inputs_for(events)
    times = [T0, T0 + timedelta(days=1), T0 + timedelta(days=2)]
    series = belief_series(inputs, times, hypothesis_id="oil-above-90")
    assert series[0].change is None
    assert series[1].log_odds < series[0].log_odds  # decay with no new news
    assert series[1].change == pytest.approx(series[1].log_odds - series[0].log_odds)
    assert series[0].novelty == 1.0
    assert series[1].attention == 0 and series[1].novelty == 0.0
    assert series[2].log_odds < 0
    assert all(p.hypothesis_id == "oil-above-90" for p in series)


def test_replay_is_deterministic_under_input_order():
    events = [ev(f"k{i}", at=T0 + timedelta(minutes=7 * i),
                 sentiment=random.Random(i).uniform(-1, 1)) for i in range(30)]
    times = [T0 + timedelta(hours=h) for h in range(8)]
    a = belief_series(inputs_for(events), times, hypothesis_id="h")
    shuffled = list(events)
    random.Random(7).shuffle(shuffled)
    b = belief_series(inputs_for(shuffled), list(reversed(times)), hypothesis_id="h")
    assert series_digest(a) == series_digest(b)
    changed = belief_series(inputs_for(events[:-1]), times, hypothesis_id="h")
    assert series_digest(changed) != series_digest(a)


def test_params_are_validated():
    with pytest.raises(ValueError):
        BeliefParams(half_life_hours=0)
    with pytest.raises(ValueError):
        BeliefParams(origin_cap=float("inf"))


def test_belief_input_usable_after_stance_observed():
    item = news_to_content(ev("x"))
    _, stance = RuleStanceMethod().observe(item, ev("x"), RULE)
    later = stance.model_copy(update={"observed_at": T0 + timedelta(hours=1)})
    assert BeliefInput(item, later).usable_at == T0 + timedelta(hours=1)


# -- agreement harness ---------------------------------------------------------


def test_cohen_kappa_known_values():
    assert cohen_kappa(["endorses", "rejects"] * 5, ["endorses", "rejects"] * 5) == 1.0
    a = ["endorses"] * 20 + ["rejects"] * 30
    b = ["endorses"] * 15 + ["rejects"] * 5 + ["endorses"] * 10 + ["rejects"] * 20
    # observed 0.7, expected 0.4*0.5 + 0.6*0.5 = 0.5 -> kappa 0.4
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        cohen_kappa(["endorses"], ["maybe"])


def test_calibration_scores():
    out = calibration([1.0, 1.0, 0.0, 0.0], [True, True, False, False])
    assert out["brier"] == 0.0 and out["ece"] == 0.0
    out = calibration([0.9] * 10, [True] * 5 + [False] * 5)
    assert out["ece"] == pytest.approx(0.4)


def test_synthetic_labels_are_seeded_and_marked():
    truth = {f"s{i}": Stance.ENDORSES.value for i in range(100)}
    a = synthetic_labels(truth, seed=3, flip_rate=0.2)
    assert a == synthetic_labels(truth, seed=3, flip_rate=0.2)
    assert a.kind == "synthetic" and "SYNTHETIC" in a.note
    flipped = sum(v != "endorses" for v in a.labels.values())
    assert 5 < flipped < 40
    with pytest.raises(ValueError):
        LabelSet(kind="human", labeler_id="x", labels={"a": "maybe"})


def test_agreement_report_never_lets_synthetic_labels_support_a_claim():
    events = [ev(f"k{i}", sentiment=random.Random(i).uniform(-1, 1),
                 reliability=random.Random(100 + i).uniform(0, 1)) for i in range(300)]
    stances = [i.stance for i in inputs_for(events)]
    truth = {s.stance_id: s.stance.value for s in stances}
    synthetic = synthetic_labels(truth, seed=1, flip_rate=0.1)
    report = agreement_report(stances, synthetic)
    assert report["reference_kind"] == "synthetic"
    assert report["claim_eligible"] is False
    assert "SYNTHETIC" in report["warning"]
    assert 0.6 < report["kappa"] < 1.0
    assert report["calibration"]["bins"]
    human = LabelSet(kind="human", labeler_id="annotator-a", labels=truth)
    assert agreement_report(stances, human)["claim_eligible"] is True
    small = LabelSet(kind="human", labeler_id="annotator-a",
                     labels=dict(list(truth.items())[:10]))
    assert agreement_report(stances, small)["claim_eligible"] is False
    with pytest.raises(ValueError):
        agreement_report(stances, LabelSet(kind="human", labeler_id="x", labels={}))
