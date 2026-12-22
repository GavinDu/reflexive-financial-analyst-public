"""Event decomposition and historical analogs (docs/research/event-analogs.md)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from data_loader.news import NewsEvent
from data_loader.providers.schema import Claim, HoldingPosition, PriceBar
from reflexive.event_analogs import (
    DecomposedEvent,
    EventFact,
    EventStudy,
    FactDimension,
    FactSchema,
    NumberLimit,
    PricePanel,
    StudyBoundary,
    StudyPolicy,
    study_event,
)
from reflexive.event_analogs.facts import (
    BackdropRule,
    ClaimRule,
    TextRule,
    backdrop_facts,
    facts_from_claims,
    facts_from_news,
)
from reflexive.event_analogs.impact import order_range, random_anchor_sets
from reflexive.event_analogs.match import FactTable, separate
from reflexive.event_analogs.schemas import export_json_schemas
from reflexive.event_analogs.study import book_from_holdings

START = datetime(2024, 1, 1, 21, tzinfo=UTC)
FLAGS = ("actor.a", "actor.b", "action.strike", "action.truce", "action.tariff", "channel.oil",
         "channel.chips")
SCHEMA = FactSchema(schema_id="test-facts", version=1, dimensions=(
    *(FactDimension(dimension_id=f, role="event", kind="flag", absent_means="false",
                    description=f) for f in FLAGS),
    FactDimension(dimension_id="stage", role="event", kind="category", description="stage"),
    FactDimension(dimension_id="backdrop.vol", role="backdrop", kind="number", scale=0.1,
                  description="volatility"),
))
POLICY = StudyPolicy(n_placebo=499)


def _close(i: int) -> datetime:
    return START + timedelta(days=i)


def _panel(returns: np.ndarray, names=("AAA", "BBB", "CCC")) -> PricePanel:
    closes = 100 * np.cumprod(1 + np.vstack([np.zeros(returns.shape[1]), returns]), axis=0)
    n = len(closes)
    return PricePanel(tuple(_close(i).date().isoformat() for i in range(n)),
                      tuple(_close(i) for i in range(n)), tuple(names), closes)


def _event(eid, day, flags, *, vol=0.2, stage=None, status="past", **kw) -> DecomposedEvent:
    """An event known three hours after session ``day - 1`` closed."""
    t = _close(day - 1) + timedelta(hours=3)
    basis = "assumed" if status == "possible" else "observed"
    facts = [EventFact(dimension_id=f, value=True, known_at=t, basis=basis) for f in flags]
    if stage:
        facts.append(EventFact(dimension_id="stage", value=stage, known_at=t, basis=basis))
    if vol is not None:
        facts.append(EventFact(dimension_id="backdrop.vol", value=vol, known_at=_close(day - 1)))
    return DecomposedEvent(event_id=eid, title=eid, status=status, known_at=t,
                           facts=tuple(facts), **kw)


def _holdings(**values) -> list[HoldingPosition]:
    return [HoldingPosition(account_id="demo", instrument_id=k, quantity=1, market_value=v,
                            valued_at=START, fetched_at=START, synthetic=True, revision_ref="r1")
            for k, v in values.items()]


BOOK = _holdings(AAA=60.0, CASH=40.0)


def _world(effect: float, seed: int = 0, n_events: int = 80, gap: int = 12):
    """Strikes by A move AAA by ``effect`` over five sessions; tariffs do nothing."""
    rng = np.random.default_rng(seed)
    days = n_events * gap + 40
    rets = rng.normal(0, 0.01, (days, 3))
    events = []
    for k in range(n_events):
        day = 20 + k * gap
        if k % 2:
            events.append(_event(f"tariff-{k}", day, ("actor.b", "action.tariff",
                                                      "channel.chips")))
        else:
            events.append(_event(f"strike-{k}", day, ("actor.a", "action.strike",
                                                      "channel.oil")))
            rets[day - 1: day + 4, 0] += effect / 5
    asked = _event("next-strike", days, ("actor.a", "action.strike", "channel.oil"),
                   status="possible")
    return events, _panel(rets), asked


def _run(event, events, panel, holdings=BOOK, **kw) -> EventStudy:
    kw.setdefault("policy", POLICY)
    return study_event(event, events, panel, holdings, schema=SCHEMA, data_kind="synthetic",
                       candidates=("BBB", "CCC"), **kw)


# -- the answer ------------------------------------------------------------


def test_planted_effect_is_found_in_the_right_place():
    events, panel, asked = _world(-0.06)
    s = _run(asked, events, panel)
    assert s.status == "direction_supported"
    used = [m for m in s.matches if m.overlaps_with is None]
    assert used and all(m.event_id.startswith("strike") for m in used)
    views = {p.instrument: p.view for p in s.picks}
    assert views["AAA"] == "avoid"
    assert views["BBB"] not in ("favor", "avoid") and views["CCC"] not in ("favor", "avoid")
    assert s.history_check.passed and s.history_check.direction_skill > 0
    # Joint book outcome: 60% in AAA, the rest cash.
    path = next(i for i in s.impacts if i.instrument == "AAA")
    at5 = next(p for p in path.points if p.horizon == 5)
    assert s.book.median == pytest.approx(0.6 * at5.median)
    assert at5.mean == pytest.approx(-0.06, abs=0.02)
    assert s.supported.unusual_until_session is not None
    assert all(p.tilt_pct == 0 and p.broker_execution_allowed is False for p in s.picks)
    assert s.live_effect is False


def test_no_effect_gives_a_range_and_no_direction():
    strong = 0
    for seed in range(8):
        events, panel, asked = _world(0.0, seed=seed)
        s = _run(asked, events, panel)
        assert s.status in ("range_only", "direction_supported")
        strong += s.status == "direction_supported"
    assert strong == 0


def test_an_event_unlike_any_before_gets_no_range():
    events, panel, _ = _world(-0.06)
    odd = _event("odd", 1000, ("action.truce",), status="possible", stage="signed")
    s = _run(odd, events, panel)
    assert s.status == "no_close_analog"
    assert not s.impacts and s.book is None and not s.picks
    assert any("closest past event" in n for n in s.notes)


def test_too_few_separate_episodes_gives_no_range():
    events, panel, asked = _world(-0.06, n_events=10)
    s = _run(asked, events, panel)
    assert s.status == "too_few_episodes" and s.n_episodes == 5 and s.matches


# -- point in time ---------------------------------------------------------


def test_nothing_after_the_cutoff_changes_the_answer():
    events, panel, _ = _world(-0.06)
    asked = _event("mid", 600, ("actor.a", "action.strike", "channel.oil"), status="possible")
    before = _run(asked, events, panel)
    closes = panel.closes.copy()
    closes[600:] *= 7
    later = [*events, _event("strike-late", 700, ("actor.a", "action.strike", "channel.oil"))]
    after = _run(asked, later, PricePanel(panel.sessions, panel.close_at, panel.instruments,
                                          closes))
    assert after == before


def test_an_event_whose_window_is_still_open_is_not_used():
    events, panel, _ = _world(-0.06)
    # strike-40 is known at day 500; ten sessions later its window has closed.
    for day, expected in ((505, False), (511, True)):
        asked = _event("mid", day, ("actor.a", "action.strike", "channel.oil"),
                       status="possible")
        ids = {m.event_id for m in _run(asked, events, panel).matches}
        assert ("strike-40" in ids) is expected


def test_returns_start_before_the_news_or_after_it_as_asked():
    rets = np.zeros((400, 3))
    events = []
    for k in range(20):
        day = 20 + k * 15
        rets[day - 1, 0] = -0.05  # the first close after the news takes it all
        events.append(_event(f"strike-{k}", day, ("actor.a", "action.strike")))
    rets += np.random.default_rng(1).normal(0, 1e-4, rets.shape)
    asked = _event("next", 400, ("actor.a", "action.strike"), status="possible")
    for anchor, expected in (("before_event", -0.05), ("after_event", 0.0)):
        s = _run(asked, events, _panel(rets), policy=StudyPolicy(n_placebo=199, anchor=anchor))
        path = next(i for i in s.impacts if i.instrument == "AAA")
        assert path.points[0].mean == pytest.approx(expected, abs=1e-3)


def test_facts_known_late_or_assumed_cannot_enter_the_past():
    t = _close(5)
    late = EventFact(dimension_id="actor.a", value=True, known_at=t + timedelta(seconds=1))
    with pytest.raises(ValidationError, match="after the event"):
        DecomposedEvent(event_id="x", title="x", status="past", known_at=t, facts=(late,))
    assumed = EventFact(dimension_id="actor.a", value=True, known_at=t, basis="assumed")
    with pytest.raises(ValidationError, match="observed facts only"):
        DecomposedEvent(event_id="x", title="x", status="past", known_at=t, facts=(assumed,))
    # A backdrop number stamped at the event itself could hold its reaction.
    events, panel, asked = _world(0.0)
    vol = EventFact(dimension_id="backdrop.vol", value=0.2, known_at=t)
    act = EventFact(dimension_id="actor.a", value=True, known_at=t)
    bad = DecomposedEvent(event_id="x", title="x", status="past", known_at=t, facts=(act, vol))
    with pytest.raises(ValueError, match="not known before the event"):
        _run(asked, [*events, bad], panel)


# -- separate evidence -----------------------------------------------------


def test_overlapping_events_count_once():
    events, panel, asked = _world(-0.06)
    echo = [_event(f"{e.event_id}-echo-{d}", 20 + 12 * int(e.event_id.split("-")[1]) + d,
                   ("actor.a", "action.strike", "channel.oil"))
            for e in events if e.event_id.startswith("strike") for d in (1, 2, 3)]
    policy = StudyPolicy(n_placebo=199, max_analogs=500)
    alone, crowded = (_run(asked, ev, panel, policy=policy) for ev in (events, [*events, *echo]))
    assert len(crowded.matches) > 3 * len(alone.matches)
    assert crowded.n_episodes <= alone.n_episodes
    assert separate([10, 12, 25, 21], 10) == [None, 0, None, 2]


def test_range_level_is_what_the_count_supports():
    rng = np.random.default_rng(0)
    for n, level in ((9, 0.8), (19, 0.8), (40, 1 - 8 / 41)):
        _, _, stated = order_range(np.arange(n, dtype=float), 0.8)
        assert stated == pytest.approx(level)
        hits = 0
        for _ in range(3000):
            x = rng.standard_t(3, n + 1)
            lo, hi, _ = order_range(x[:n], 0.8)
            hits += lo <= x[n] <= hi
        assert hits / 3000 == pytest.approx(stated, abs=0.03)
    assert order_range(np.arange(4.0), 0.8)[2] == pytest.approx(0.6)


def test_random_dates_do_not_overlap_and_stay_in_the_period():
    sets = random_anchor_sets(5, 104, 10, 10, 200, np.random.default_rng(0))
    assert sets.min() >= 5 and sets.max() <= 104
    assert (np.diff(sets, axis=1) >= 10).all()
    with pytest.raises(ValueError, match="too short"):
        random_anchor_sets(0, 50, 10, 10, 5, np.random.default_rng(0))


# -- similarity and boundaries ---------------------------------------------


def test_similarity_reads_facts_not_shared_absence():
    lib = [_event("same", 10, ("actor.a", "action.strike")),
           _event("half", 20, ("actor.a", "action.truce")),
           _event("none", 30, ("actor.b", "action.tariff"))]
    table = FactTable(SCHEMA, lib)
    q = table.encode(_event("q", 40, ("actor.a", "action.strike")))
    sim, cov, _ = table.score(q, table.rows, StudyPolicy())
    assert sim[0] == pytest.approx(1) and sim[0] > sim[1] > sim[2]
    assert sim[2] == pytest.approx(0.3)  # only the backdrop agrees
    assert cov == pytest.approx(1)


def test_an_unstated_fact_is_listed_and_a_false_one_counts_against():
    lib = [_event("more", 10, ("actor.a", "action.strike", "channel.oil"))]
    events, panel, _ = _world(-0.06)
    plain = _event("q", 1000, ("actor.a", "action.strike"), status="possible")
    match = _run(plain, events, panel).matches[0]
    assert match.similarity == pytest.approx(1) and match.extra_facts == ("channel.oil",)
    table = FactTable(SCHEMA, lib)
    no_oil = EventFact(dimension_id="channel.oil", value=False, known_at=plain.known_at,
                       basis="assumed")
    ruled = plain.model_copy(update={"facts": (*plain.facts, no_oil)})
    sims = [table.score(table.encode(e), table.rows, StudyPolicy())[0][0] for e in (plain, ruled)]
    assert sims[1] < sims[0] == pytest.approx(1)


def test_what_followed_each_match_is_shown_even_when_there_are_few():
    events, panel, asked = _world(-0.06, n_events=10)
    s = _run(asked, events, panel)
    assert s.status == "too_few_episodes"
    m = s.matches[0]
    i = panel.last_before(m.known_at)
    a = panel.column("AAA")
    assert m.returns["AAA"] == pytest.approx([a[i + h] / a[i] - 1 for h in POLICY.horizons])
    assert m.book_return == pytest.approx(0.6 * (a[i + 5] / a[i] - 1))


def test_unknown_facts_lower_coverage_not_similarity():
    lib = [_event("bare", 10, ("actor.a",), vol=None)]
    table = FactTable(SCHEMA, lib)
    q = table.encode(_event("q", 40, ("actor.a",), stage="signed"))
    sim, cov, _ = table.score(q, table.rows, StudyPolicy())
    assert sim[0] == pytest.approx(1) and cov[0] < 0.6


def test_a_person_sets_the_boundary():
    events, panel, asked = _world(-0.06)
    s = _run(asked, events, panel, boundary=StudyBoundary(must_not_have=("action.strike",)))
    assert s.status == "no_close_analog"
    s = _run(asked, events, panel, boundary=StudyBoundary(limits=(
        NumberLimit(dimension_id="backdrop.vol", low=0.5, high=0.9),)))
    assert s.status == "no_close_analog"
    cut = _close(500)
    s = _run(asked, events, panel, boundary=StudyBoundary(
        must_share=("action.strike",), not_before=cut))
    assert s.matches and all(m.known_at >= cut for m in s.matches)
    with pytest.raises(ValueError, match="not set on the studied event"):
        _run(asked, events, panel, boundary=StudyBoundary(must_share=("stage",)))


def test_the_supported_boundary_names_what_history_never_saw():
    events, panel, _ = _world(-0.06)
    asked = _event("next", 1000, ("actor.a", "action.strike", "channel.oil", "channel.chips"),
                   status="possible", vol=0.9)
    s = _run(asked, events, panel, policy=StudyPolicy(n_placebo=199, min_similarity=0.4))
    got = {f.dimension_id: f for f in s.supported.facts}
    assert got["action.strike"].support == "covered"
    assert got["channel.chips"].support == "never_seen"
    assert got["backdrop.vol"].support == "never_seen"
    assert got["backdrop.vol"].analog_high == pytest.approx(0.2)
    assert "action.strike" in s.supported.defining_facts
    assert set(s.supported.uncovered_facts) == {"channel.chips", "backdrop.vol"}
    assert {i.dimension_id for i in s.supported.influence} == {
        "actor.a", "action.strike", "channel.oil", "channel.chips"}


# -- records to facts ------------------------------------------------------


def _claim(cid, obj="hike", polarity="asserted", at=START, conf=0.9):
    return Claim(claim_id=cid, content_id="c", content_revision_id="r", source_id="wire",
                 origin_id="o", subject="fed", predicate="decides", object=obj,
                 polarity=polarity, observed_at=at, extractor_version="1", confidence=conf)


def test_claims_become_facts_and_disputes_stay_unknown():
    rules = [ClaimRule(dimension_id="stage", predicate="decides", value_from="object")]
    late = _claim("c2", at=START + timedelta(days=2))
    facts = facts_from_claims([_claim("c1"), late], rules, asof=START)
    assert [(f.value, f.source_refs) for f in facts] == [("hike", ("c1",))]
    assert facts_from_claims([_claim("c1"), _claim("c3", obj="hold")], rules, asof=START) == []
    assert facts_from_claims([_claim("c1", polarity="uncertain")], rules, asof=START) == []
    assert facts_from_claims([_claim("c1", conf=0.2)], rules, asof=START) == []


def test_news_wording_becomes_flags_at_the_time_it_was_known():
    n = NewsEvent(published_at=START, fetched_at=START + timedelta(days=30), source="Wire",
                  headline="A strikes B", event_type="geopolitical", sentiment=-0.9, severity=0.9,
                  reliability=0.9, dedup_key="wire|1")
    rules = [TextRule(dimension_id="action.strike", any_of=(r"\bstrikes?\b",),
                      none_of=("labor",))]
    assert facts_from_news([n], rules, asof=START) == []
    (fact,) = facts_from_news([n], rules, asof=START, backfill=True)
    assert fact.value is True and fact.known_at == START and fact.source_refs == ("wire|1",)


def test_backdrop_uses_closes_before_the_event():
    panel = _panel(np.array([[0.1, 0, 0], [-0.5, 0, 0]]))
    rules = [BackdropRule(dimension_id="backdrop.vol", instrument="AAA", measure="change"),
             BackdropRule(dimension_id="backdrop.long", instrument="AAA", measure="change",
                          sessions=50)]
    (fact,) = backdrop_facts(panel, rules, before=_close(2))
    assert fact.value == pytest.approx(0.1) and fact.known_at == _close(1)


def _bar(day, name, close, usable=None, adjustment="total_return"):
    at = datetime.combine(day, datetime.min.time(), UTC) + timedelta(hours=21)
    return PriceBar(instrument_id=name, source_id="vendor", session_date=day,
                    session_close_at=at, published_at=at, fetched_at=usable or at, close=close,
                    adjustment=adjustment, revision_ref="r")


def test_price_bars_keep_shared_sessions_and_the_latest_usable_revision():
    d1, d2 = date(2026, 1, 5), date(2026, 1, 6)
    asof = datetime(2026, 1, 7, tzinfo=UTC)
    fixed = _bar(d1, "AAA", 11, usable=datetime(2026, 1, 6, tzinfo=UTC))
    future = _bar(d1, "AAA", 99, usable=datetime(2026, 1, 9, tzinfo=UTC))
    bars = [_bar(d1, "AAA", 10), fixed, future, _bar(d1, "BBB", 5), _bar(d2, "AAA", 12)]
    panel = PricePanel.from_bars(bars, asof=asof)
    assert panel.sessions == ("2026-01-05",) and panel.closes.tolist() == [[11, 5]]
    with pytest.raises(ValueError, match="mix adjustment"):
        PricePanel.from_bars([*bars, _bar(d2, "BBB", 5, adjustment="raw")], asof=asof)


def test_holdings_become_weights():
    book = book_from_holdings(BOOK, asof=START)
    assert book.weights == {"AAA": 0.6, "CASH": 0.4} and book.value == 100
    with pytest.raises(ValueError, match="no holding is usable"):
        book_from_holdings(BOOK, asof=START - timedelta(days=1))
    with pytest.raises(ValueError, match="no prices for"):
        events, panel, asked = _world(0.0)
        _run(asked, events, panel, holdings=_holdings(ZZZ=1.0))


# -- contracts -------------------------------------------------------------


def test_a_study_cannot_claim_more_than_its_checks():
    events, panel, asked = _world(-0.06)
    good = _run(asked, events, panel).model_dump()
    for change in ({"history_check": None}, {"status": "range_only"},
                   {"status": "too_few_episodes"}):
        with pytest.raises(ValidationError):
            EventStudy.model_validate({**good, **change})
    pick = {**good["picks"][0], "tilt_pct": 1}
    with pytest.raises(ValidationError):
        EventStudy.model_validate({**good, "picks": [pick]})


def test_study_round_trips_through_json():
    events, panel, asked = _world(-0.06)
    s = _run(asked, events, panel)
    assert EventStudy.model_validate_json(s.model_dump_json()) == s


def test_published_json_schemas_are_current():
    folder = Path(__file__).resolve().parents[1] / "schemas" / "event-analogs"
    expected = export_json_schemas()
    assert {p.name for p in folder.glob("*.json")} == set(expected)
    for name, schema in expected.items():
        assert json.loads((folder / name).read_text(encoding="utf-8")) == schema, name
