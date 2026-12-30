"""Finding what causes big market moves (docs/research/cause-finder.md).

The numbers here are written by hand to test one rule at a time. They are not markets,
and no error rate is read off them: those come from real prices, in the document.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from data_loader.providers.schema import PriceBar
from reflexive.causes import (
    BigMove,
    BigMoveRule,
    Cause,
    CauseCheckPolicy,
    CauseList,
    CauseOccurrence,
    CauseReport,
    MarketExpectation,
    MarketSeries,
    ReasonKind,
    ReasonPolicy,
    ToldReason,
    TopicCounts,
    case_file,
    causal_edge,
    check_news_topics,
    check_scheduled,
    find_big_moves,
    forward_count,
    order_mark,
    weigh_reasons,
)
from reflexive.causes.check import calm_sessions, topic_days
from reflexive.causes.contracts import CaseFile, SessionClock, WeighedReason
from reflexive.causes.forward import registry_fields
from reflexive.causes.moves import MoveBoard
from reflexive.causes.schemas import export_json_schemas
from reflexive.research.belief_contracts import BeliefState
from reflexive.research.hypothesis_registry import Hypothesis
from rfa_core import native

RULE = BigMoveRule(size=3.0, window=4, min_history=4, gap=5)
MONDAY = date(2024, 1, 1)
NOON = datetime(2024, 3, 1, 12, tzinfo=UTC)


def weekdays(n: int, start: date = MONDAY) -> tuple[date, ...]:
    days = (start + timedelta(days=i) for i in range(2 * n + 7))
    return tuple(d for d in days if d.weekday() < 5)[:n]


def series(jumps, n: int = 60, name: str = "AAA", days=None) -> MarketSeries:
    """1% up, 1% down, and a 10% rise on the sessions named."""
    steps = np.array([0.01 if i % 2 else -0.01 for i in range(n)])
    steps[list(jumps)] = 0.1
    return MarketSeries(name, days or weekdays(n), 100 * np.exp(np.cumsum(steps)))


def board(jumps, n: int = 60, **kw) -> MoveBoard:
    markets = [series(jumps, n)]
    days = markets[0].sessions
    return MoveBoard.build(markets, calendar_of="AAA", rule=RULE, first=days[0], last=days[-1])


def causes(*ids: str, kind="scheduled") -> CauseList:
    return CauseList(list_id="test-list", version=1, written_at=NOON, causes=tuple(
        Cause(cause_id=i, kind=kind, description=f"days of {i} by rule", source="hand")
        for i in ids))


def dates(cause_id: str, days) -> list[CauseOccurrence]:
    return [CauseOccurrence(cause_id=cause_id, day=d, set_in_advance=True) for d in days]


# -- big moves -------------------------------------------------------------


def test_a_move_is_big_against_the_instruments_own_past():
    moves = find_big_moves(series([20]), RULE)
    assert [m.session for m in moves] == [weekdays(60)[20]]
    assert moves[0].starts_move and moves[0].change == pytest.approx(0.1)
    assert moves[0].previous_session == weekdays(60)[19]
    assert moves[0].closed_part is None
    # The same 10% is nothing special where every day looks like it.
    wild = MarketSeries("AAA", weekdays(60), 100 * np.exp(
        np.cumsum([0.1 if i % 2 else -0.1 for i in range(60)])))
    assert find_big_moves(wild, RULE) == ()


def test_the_opening_price_splits_a_move_in_two():
    plain = series([20])
    opens = np.array(plain.closes)
    opens[20] = plain.closes[19] * np.exp(0.08)
    move, = find_big_moves(MarketSeries("AAA", plain.sessions, plain.closes, opens), RULE)
    assert move.closed_part == pytest.approx(0.08)
    assert move.open_part == pytest.approx(0.02)
    with pytest.raises(ValidationError, match="add up"):
        BigMove(**{**move.model_dump(), "open_part": 0.05})


def _bar(day: date, close: float, **kw) -> PriceBar:
    at = datetime(day.year, day.month, day.day, 21, tzinfo=UTC)
    return PriceBar(**{"instrument_id": "AAA", "source_id": "hand", "session_date": day,
                       "session_close_at": at, "published_at": at, "fetched_at": at,
                       "close": close, "adjustment": "total_return", "revision_ref": "r1", **kw})


def test_price_bars_are_taken_as_known_at_the_time():
    a, b = weekdays(2)
    late = datetime(2024, 2, 1, tzinfo=UTC)
    bars = [_bar(a, 10.0), _bar(b, 11.0, open=10.5),
            _bar(b, 12.0, published_at=late, fetched_at=late)]
    early = MarketSeries.from_bars(bars, asof=datetime(2024, 1, 5, tzinfo=UTC))
    assert list(early.closes) == [10.0, 11.0]
    assert np.isnan(early.opens[0]) and early.opens[1] == 10.5
    assert MarketSeries.from_bars(bars, asof=late).closes[1] == 12.0
    with pytest.raises(ValueError, match="adjusted"):
        MarketSeries.from_bars([_bar(a, 10.0, adjustment="raw")], asof=late)
    with pytest.raises(ValueError, match="mix"):
        MarketSeries.from_bars([*bars, _bar(MONDAY - timedelta(days=3), 9.0,
                                            adjustment="split_adjusted")], asof=late)
    with pytest.raises(ValueError, match="one instrument"):
        MarketSeries.from_bars([_bar(a, 10.0), _bar(b, 1.0, instrument_id="BBB")], asof=late)
    with pytest.raises(ValueError, match="no price bar"):
        MarketSeries.from_bars(bars, asof=datetime(2023, 1, 1, tzinfo=UTC))


def test_a_market_open_at_the_weekend_keeps_its_own_past():
    days = tuple(MONDAY + timedelta(days=i) for i in range(84))
    # Sessions 19 and 26 are a Saturday; session 40 is a Saturday too, 44 a Wednesday.
    coin = series([33, 44], 84, "COIN", days)
    assert days[33].weekday() == 5
    b = MoveBoard.build([series([]), coin], calendar_of="AAA", rule=RULE,
                        first=MONDAY, last=days[-1])
    assert b.sessions == weekdays(60)
    assert [b.sessions[i] for i in np.flatnonzero(b.hits[1])] == [days[44]]
    with pytest.raises(ValueError, match="calendar"):
        MoveBoard.build([coin], calendar_of="AAA", rule=RULE, first=MONDAY, last=days[-1])


def test_a_day_the_market_was_shut_counts_for_the_next_session():
    b = board([])
    saturday = MONDAY + timedelta(days=5)
    assert list(np.flatnonzero(b.on([saturday]))) == [5]
    assert not b.on([MONDAY - timedelta(days=2), date(2030, 1, 1)]).any()


# -- the check -------------------------------------------------------------


# Six moves on Fridays, seven sessions or more apart, all inside one quarter.
FRIDAYS = [i for i in range(60) if weekdays(60)[i].weekday() == 4][1:]
MOVED = FRIDAYS[::2]


def test_a_cause_on_the_days_of_the_moves_is_confirmed():
    b = board(MOVED)
    days = [b.sessions[i] for i in MOVED]
    other = [b.sessions[i] for i in range(60) if b.sessions[i].weekday() == 1][:5]
    policy = CauseCheckPolicy(late_from=MONDAY, min_cause_days=3)
    report = check_scheduled(b, causes("real", "idle"), dates("real", days) + dates("idle", other),
                             rule=RULE, data_kind="synthetic", policy=policy)
    hit, idle = report.results
    n, k = 12, len(MOVED)
    chance = 1.0
    for i in range(k):  # the one way in C(n, k) to pick exactly these Fridays
        chance *= (k - i) / (n - i)
    assert hit.p_value == pytest.approx(chance)
    assert hit.answer == "confirmed" and hit.p_adjusted == pytest.approx(2 * chance)
    assert (hit.all_days.cause_days, hit.all_days.big_moves, hit.all_days.usual) == (k, k, 0)
    assert hit.all_days.times_as_likely is None
    assert hit.by_market[0].up == k
    assert idle.answer == "not_shown" and idle.p_value == 1.0
    assert report.sessions == 60 and report.big_move_sessions == k
    assert not report.causal_proof_established and not report.live_effect


def test_days_of_two_causes_are_set_aside_for_both():
    b = board(MOVED)
    days = [b.sessions[i] for i in MOVED]
    report = check_scheduled(
        b, causes("one", "two"), dates("one", days) + dates("two", days[:2]), rule=RULE,
        data_kind="synthetic", policy=CauseCheckPolicy(min_cause_days=1))
    assert [r.days_shared for r in report.results] == [2, 2]
    assert report.result("one").all_days.cause_days == len(MOVED) - 2
    # Nothing is left of the second, and that is not "no effect".
    assert report.result("two").answer == "not_enough_evidence"
    with pytest.raises(ValueError, match="not on this list"):
        report.result("three")


def test_a_cause_must_still_hold_in_the_last_years():
    b = board(MOVED)
    days = [b.sessions[i] for i in MOVED]
    policy = CauseCheckPolicy(late_from=date(2025, 1, 1), min_cause_days=3)
    report = check_scheduled(b, causes("old"), dates("old", days), rule=RULE,
                             data_kind="synthetic", policy=policy)
    assert report.results[0].p_adjusted < 0.05
    assert report.results[0].answer == "not_shown"


def test_the_check_refuses_records_that_do_not_fit_the_list():
    b = board(MOVED)
    days = [b.sessions[i] for i in MOVED]
    kw = {"rule": RULE, "data_kind": "synthetic"}
    with pytest.raises(ValueError, match="exactly the causes"):
        check_scheduled(b, causes("one", "two"), dates("one", days), **kw)
    with pytest.raises(ValueError, match="exactly the causes"):
        check_scheduled(b, causes("one"), dates("one", days) + dates("extra", days), **kw)
    with pytest.raises(ValueError, match="in advance"):
        check_scheduled(b, causes("one"), [CauseOccurrence(cause_id="one", day=days[0])], **kw)
    with pytest.raises(ValueError, match="scheduled causes"):
        check_scheduled(b, causes("one", kind="news_topic"), dates("one", days), **kw)
    with pytest.raises(ValidationError, match="listed twice"):
        causes("one", "one")


def test_a_report_cannot_claim_more_than_its_numbers():
    b = board(MOVED)
    report = check_scheduled(b, causes("one"), dates("one", [b.sessions[i] for i in MOVED]),
                             rule=RULE, data_kind="synthetic",
                             policy=CauseCheckPolicy(late_from=MONDAY, min_cause_days=3))
    raw = report.model_dump(mode="json")
    assert CauseReport.model_validate(raw) == report
    raw["results"][0]["p_adjusted"] = 0.2
    with pytest.raises(ValidationError, match="without passing"):
        CauseReport.model_validate(raw)
    raw = report.model_dump(mode="json")
    raw["cause_list"]["version"] = 2
    with pytest.raises(ValidationError, match="another cause list"):
        CauseReport.model_validate(raw)


# -- news topics -----------------------------------------------------------


POLICY = CauseCheckPolicy(loud_weeks=4, loud_allow=0, slide_edge=5, slide_step=1,
                          late_from=MONDAY, min_cause_days=3)


def topic(loud, n_days: int, first: date) -> TopicCounts:
    """Quiet days count 1; a loud one counts more than any before it."""
    counts = [1.0] * n_days
    for rank, day in enumerate(sorted(loud)):
        counts[(day - first).days] = 2.0 + rank
    return TopicCounts(cause_id="war", first_day=first, counts=tuple(counts), source_ref="hand")


def test_monday_reads_the_papers_since_friday_and_never_its_own():
    b = board([], 60)
    first = MONDAY - timedelta(weeks=5)
    monday, tuesday = b.sessions[10], b.sessions[11]
    for paper, expected in ((monday - timedelta(days=1), [10]),  # Sunday
                            (monday - timedelta(days=3), [10]),  # Friday
                            (monday, [11])):
        follows, known = topic_days(b, topic([paper], 130, first), POLICY)
        assert list(np.flatnonzero(follows)) == expected
        assert not known[0] and known[1:].all()
    assert tuesday.weekday() == 1
    # A missing paper makes the day impossible to judge.
    counts = list(topic([], 130, first).counts)
    counts[(monday - first).days] = None
    holed = TopicCounts(cause_id="war", first_day=first, counts=tuple(counts), source_ref="hand")
    known = topic_days(b, holed, POLICY)[1]
    assert not known[11] and known[10]
    # Nor can one before the counts begin or after they end.
    assert not topic_days(b, topic([], 40, first), POLICY)[1][-1]


def test_only_sessions_after_a_calm_stretch_count():
    b = board([20])
    calm = calm_sessions(b, 5)
    assert list(np.flatnonzero(~calm)) == [21, 22, 23, 24, 25]


def test_a_topic_that_is_loud_before_each_move_is_confirmed():
    n = 120
    moved = list(range(12, 110, 13))
    b = board(moved, n)
    assert int(b.hits.sum()) == len(moved)
    first = MONDAY - timedelta(weeks=5)
    loud = [b.sessions[i] - timedelta(days=1) for i in moved]
    span = (b.sessions[-1] - first).days + 1
    kw = {"rule": RULE, "data_kind": "synthetic", "policy": POLICY}
    names = causes("war", kind="news_topic")
    report = check_news_topics(b, names, [topic(loud, span, first)], **kw)
    result = report.results[0]
    # Slid by any number of sessions, the loud days miss nearly every move.
    assert result.all_days.big_moves == len(moved) and result.answer == "confirmed"
    late = [b.sessions[i] + timedelta(days=1) for i in moved[:-1]]
    after = check_news_topics(b, names, [topic(late, span, first)], **kw)
    assert after.results[0].answer == "not_enough_evidence"  # it follows the moves
    with pytest.raises(ValueError, match="too short"):
        check_news_topics(board([12]), names, [topic([], 100, first)],
                          **{**kw, "policy": POLICY.model_copy(update={"slide_edge": 25})})


# -- one move, traced back --------------------------------------------------


OPEN = datetime(2024, 3, 5, 14, 30, tzinfo=UTC)
CLOCK = SessionClock(previous_close_at=OPEN - timedelta(hours=17, minutes=30), open_at=OPEN,
                     close_at=OPEN + timedelta(hours=6, minutes=30))


def _move(closed: float, opened: float) -> BigMove:
    return BigMove(instrument="OIL", session=date(2024, 3, 5), previous_session=date(2024, 3, 4),
                   change=closed + opened, multiple=4.0, closed_part=closed, open_part=opened,
                   starts_move=True)


def _story(hours: float | None, day=date(2024, 3, 5), **kw) -> CauseOccurrence:
    at = None if hours is None else OPEN + timedelta(hours=hours)
    return CauseOccurrence(cause_id="strike", day=day, known_at=at, **kw)


@pytest.mark.parametrize(("story", "closed", "opened", "mark"), [
    (_story(-3), 0.08, 0.02, "order_known"),  # overnight, and the move came at the open
    (_story(-3), 0.02, 0.08, "order_unknown"),  # overnight, but the move came later
    (_story(-0.1), 0.08, 0.02, "order_unknown"),  # minutes before the open
    (_story(2), 0.08, 0.02, "order_unknown"),
    (_story(-20), 0.02, 0.08, "order_known"),  # before the last close
    (_story(7), 0.08, 0.02, "too_late"),
    (_story(None), 0.08, 0.02, "too_late"),
    (_story(-3, reports_price_move=True), 0.08, 0.02, "too_late"),
    (_story(None, set_in_advance=True), 0.02, 0.08, "order_known"),
    (_story(7, set_in_advance=True), 0.02, 0.08, "too_late"),  # after the close that day
])
def test_the_order_of_story_and_move(story, closed, opened, mark):
    assert order_mark(story, _move(closed, opened), CLOCK) == mark


def _belief(subject: str, hours: float, attention: float, lean: float = 0.5) -> BeliefState:
    return BeliefState(hypothesis_id=subject, asof=OPEN + timedelta(hours=hours), b_log_odds=lean,
                       pi_log_odds=0.0, effective_origins=3, attention=attention, disagreement=0,
                       missingness=0, series_version="1", stance_method_version="1")


def test_a_case_file_holds_what_was_known_before_the_move():
    stories = [_story(2), _story(-3), _story(9), _story(-30, day=date(2024, 3, 4)),
               _story(-400, day=date(2024, 2, 17))]
    beliefs = [_belief("ceasefire", -40, 5), _belief("ceasefire", -20, 9, lean=1.5),
               _belief("rate-cut", -20, 2), _belief("ceasefire", -1, 50)]
    file = case_file(_move(0.08, 0.02), CLOCK, stories, beliefs=beliefs,
                     answers={"strike": "not_shown"})
    assert [t.order for t in file.traced] == [
        "order_known", "order_known", "order_unknown", "too_late"]
    assert len(file.could_have_caused_it) == 2
    assert {t.answer for t in file.traced} == {"not_shown"}
    assert [(s.subject, s.lean, s.market_odds) for s in file.stories] == [
        ("ceasefire", 1.5, 0.5), ("rate-cut", 0.5, 0.5)]
    # What comes out later never changes the readings of an old file.
    again = case_file(_move(0.08, 0.02), CLOCK, stories,
                      beliefs=[*beliefs, _belief("new", 100, 99)], answers={"strike": "not_shown"})
    assert again == file


def test_a_surprise_needs_a_forecast_that_stood_before():
    known = {"known_at": OPEN, "actual": 3.4}
    given = CauseOccurrence(cause_id="cpi", day=OPEN.date(), forecast=3.1,
                            forecast_known_at=OPEN - timedelta(days=1), **known)
    assert given.surprise == pytest.approx(0.3)
    assert CauseOccurrence(cause_id="cpi", day=OPEN.date(), **known).surprise is None
    with pytest.raises(ValidationError, match="before the news"):
        CauseOccurrence(cause_id="cpi", day=OPEN.date(), forecast=3.1, forecast_known_at=OPEN,
                        **known)


# -- reasons given for a move ----------------------------------------------


def _market(name: str, last: float) -> MarketSeries:
    """Steps of 1% up and down, then ``last`` on the day of the move, 5 March 2024."""
    days = tuple(d for d in weekdays(60) if d <= date(2024, 3, 5))
    steps = np.array([0.01 if i % 2 else -0.01 for i in range(len(days))])
    steps[-1] = last
    return MarketSeries(name, days, 100 * np.exp(np.cumsum(steps)))


MARKETS = [_market("OIL", 0.1), _market("SPX", -0.02), _market("GOLD", 0.001)]
SCARE = {"OIL": "up", "SPX": "down"}


def _told(name: str, expects: dict[str, str] | None, hours: float | None = -3, *,
          quiet=(200, 10), written_at=NOON, **event) -> ToldReason:
    kind = expects and ReasonKind(kind_id=f"kind-{name}", version=1, written_at=written_at, expects=[
        MarketExpectation(instrument=i, direction=d) for i, d in expects.items()])
    return ToldReason(reason_id=name, text=f"the {name} story", kind=kind, told_in=("a paper",),
                      event=_story(hours, **event), quiet_days=quiet and quiet[0],
                      quiet_days_with_it=quiet and quiet[1])


def _weigh(*reasons, **kw) -> CaseFile:
    return weigh_reasons(case_file(_move(0.08, 0.02), CLOCK, []), reasons, MARKETS, rule=RULE, **kw)


def test_a_reason_is_weighed_on_the_markets_it_was_not_told_for():
    file = _weigh(_told("scare", SCARE), _told("only-oil", {"OIL": "up", "SPX": "quiet"}))
    scare, only = file.reasons
    # Oil is why somebody looked for a reason, so it is no evidence for this one.
    assert [m.seen for m in scare.markets] == ["made_the_move", "agrees"]
    assert [m.multiple < 0 for m in scare.markets] == [False, True]
    assert scare.standing == "holds_so_far" and not scare.kind_written_after
    assert only.standing == "strained"
    assert file.best_so_far == scare and not file.causal_proof_established
    # Nothing was compared when a reason stands alone.
    assert _weigh(_told("scare", SCARE)).best_so_far is None


@pytest.mark.parametrize(("reason", "order", "standing"), [
    (_told("late", SCARE, 7), "too_late", "ruled_out"),
    (_told("same-hours", SCARE, 2), "order_unknown", "open"),
    # No clock time, or a report of the price: that says nothing about the event itself.
    (_told("no-clock", SCARE, None), "order_unknown", "open"),
    (_told("price-report", SCARE, reports_price_move=True), "order_unknown", "open"),
    (_told("election", None), "order_known", "open"),  # says nothing of other markets
    (_told("long-war", SCARE, quiet=(200, 120)), "order_known", "open"),
    (_told("nobody-looked", SCARE, quiet=None), "order_known", "open"),
    (_told("no-price", {"BOND": "down"}), "order_known", "open"),
])
def test_what_leaves_a_reason_open_and_what_rules_it_out(reason, order, standing):
    weighed, = _weigh(reason).reasons
    assert (weighed.order, weighed.standing) == (order, standing)
    # An open rival keeps the question open.
    best = _weigh(reason, _told("scare", SCARE)).best_so_far
    assert (best is None) == (standing == "open")


def test_a_reason_without_a_report_of_its_event_stays_open():
    bare = ToldReason(reason_id="forced-selling", text="no single news item")
    weighed, = _weigh(bare).reasons
    assert weighed.standing == "open" and weighed.markets == ()


def _long(name: str, scale: float, last: float) -> MarketSeries:
    """300 sessions up to 5 March 2024 that share their steps, and a last step of their own."""
    days = tuple(d for d in weekdays(420, date(2022, 12, 1)) if d <= date(2024, 3, 5))[-300:]
    steps = scale * 0.01 * np.sin(np.arange(300) * 1.7)
    steps[-1] = last
    return MarketSeries(name, days, 100 * np.exp(np.cumsum(steps)))


def test_a_move_in_one_price_only_is_no_move_to_explain():
    case = case_file(_move(0.08, 0.02), CLOCK, [])
    markets = [_long("OIL", 1.0, 0.1), _long("SPX", 1.0, -0.02)]
    reasons = [_told("scare", SCARE), _told("only-oil", {"OIL": "up", "SPX": "quiet"})]

    def file(second):
        return weigh_reasons(case, reasons, markets, rule=RULE, second_price=second)

    real = file(_long("CRUDE", 0.5, 0.04))
    assert real.second_price.confirms and real.second_price.share == pytest.approx(0.8, abs=0.01)
    assert real.best_so_far.reason.reason_id == "scare"
    # A payout missing from one file looks like this: the other price hardly moved.
    false = file(_long("CRUDE", 0.5, 0.004))
    assert not false.second_price.confirms
    assert {r.standing for r in false.reasons} == {"ruled_out"} and false.best_so_far is None
    assert CaseFile.model_validate(false.model_dump(mode="json")) == false
    with pytest.raises(ValidationError, match="no such move"):
        CaseFile.model_validate({**false.model_dump(), "second_price": None})
    # A price that goes its own way on other days can't tell, nor one with no history.
    alone = MarketSeries("CRUDE", markets[0].sessions, 100 * np.exp(np.cumsum(
        0.01 * np.cos(np.arange(300) * 0.9))))
    assert file(alone).second_price is None
    assert file(_market("CRUDE", 0.0)).second_price is None
    assert file(alone).best_so_far is not None
    with pytest.raises(ValueError, match="market that moved"):
        file(markets[0])
    with pytest.raises(ValidationError, match="price_history"):
        ReasonPolicy(price_history=300)


def test_hindsight_shows_in_the_record():
    after = _told("scare", SCARE, written_at=CLOCK.close_at + timedelta(days=1))
    assert _weigh(after).reasons[0].kind_written_after


def test_weighed_reasons_cannot_claim_more_than_their_tests():
    file = _weigh(_told("scare", SCARE), _told("late", SCARE, 7))
    assert CaseFile.model_validate(file.model_dump(mode="json")) == file
    scare, late = (r.model_dump(mode="json") for r in file.reasons)
    with pytest.raises(ValidationError, match="came later is ruled out"):
        WeighedReason.model_validate({**late, "standing": "open"})
    with pytest.raises(ValidationError, match="by nothing else"):
        CaseFile.model_validate({**file.model_dump(), "reasons": [
            {**scare, "standing": "ruled_out"}]})
    with pytest.raises(ValidationError, match="came first"):
        WeighedReason.model_validate({**scare, "markets": []})
    with pytest.raises(ValidationError, match="limits"):
        CaseFile.model_validate({**file.model_dump(), "reason_policy": None})
    with pytest.raises(ValidationError, match="listed twice"):
        _weigh(_told("scare", SCARE), _told("scare", SCARE))
    with pytest.raises(ValueError, match="given twice"):
        weigh_reasons(file, [], [*MARKETS, MARKETS[0]], rule=RULE)
    with pytest.raises(ValueError, match="limits"):
        _weigh(_told("scare", SCARE), policy=ReasonPolicy(push=5.0))
    with pytest.raises(ValidationError, match="more quiet days"):
        _told("scare", SCARE, quiet=(10, 11))
    with pytest.raises(ValidationError, match="both numbers"):
        ToldReason(reason_id="a", text="a story", quiet_days=10)
    with pytest.raises(ValidationError, match="market twice"):
        ReasonKind(kind_id="k", version=1, written_at=NOON, expects=[
            MarketExpectation(instrument="OIL", direction=d) for d in ("up", "down")])


# -- looking forward -------------------------------------------------------


def _passed(data_kind="real") -> CauseReport:
    b = board(MOVED)  # the last of these moves falls on an ordinary Friday
    return check_scheduled(b, causes("fed_day"),
                           dates("fed_day", [b.sessions[i] for i in MOVED[:-1]]), rule=RULE,
                           data_kind=data_kind,
                           policy=CauseCheckPolicy(late_from=MONDAY, min_cause_days=3))


def test_a_confirmed_cause_becomes_a_claim_the_registry_accepts():
    report = _passed()
    coming = [date(2028, m, 15) for m in range(1, 13)]
    claim = forward_count(report, "fed_day", coming)
    result = report.results[0].all_days
    assert claim.usual_rate == pytest.approx(result.usual / result.cause_days)
    assert claim.least == native.unusual_count(12, claim.usual_rate, 0.05)
    row = Hypothesis(
        hypothesis_id="causes.fed-day-2028", version=1, owner="a person", created_at=NOON,
        protocol_version="cf-1", factors=({"factor": "volatility", "direction": 1,
                                           "mapping_version": "v1"},),
        **registry_fields(claim, report, source_id="yahoo"))
    assert row.resolution.outcome(float(claim.least)) is True
    assert row.resolution.outcome(float(claim.least - 1)) is False
    edge = causal_edge(report, "fed_day", mechanism="rates reprice", confidence=0.3,
                       alternative_explanation="other news that day", checked_at=NOON.replace(
                           year=2025))
    assert edge.status == "proposed" and edge.confidence == 0.3


def test_no_claim_without_a_confirmed_cause_on_real_data():
    coming = [date(2028, 1, 15), date(2028, 2, 15)]
    with pytest.raises(ValueError, match="real data"):
        forward_count(_passed("synthetic"), "fed_day", coming)
    b = board([MOVED[0]])
    weak = check_scheduled(b, causes("fed_day"), dates("fed_day", [b.sessions[i] for i in MOVED]),
                           rule=RULE, data_kind="real")
    with pytest.raises(ValueError, match="no claim"):
        forward_count(weak, "fed_day", coming)
    b = board(MOVED)
    bare = check_scheduled(b, causes("fed_day"), dates("fed_day", [b.sessions[i] for i in MOVED]),
                           rule=RULE, data_kind="real",
                           policy=CauseCheckPolicy(late_from=MONDAY, min_cause_days=3))
    with pytest.raises(ValueError, match="no usual number"):
        forward_count(bare, "fed_day", coming)
    report = _passed()
    with pytest.raises(ValueError, match="after the checked period"):
        forward_count(report, "fed_day", [report.last_session, coming[0]])
    claim = forward_count(report, "fed_day", [date(2028, m, 15) for m in range(1, 13)])
    with pytest.raises(ValueError, match="another report"):
        registry_fields(claim, _passed("synthetic"), source_id="yahoo")


def test_published_json_schemas_are_current():
    folder = Path(__file__).resolve().parents[1] / "schemas" / "cause-discovery"
    expected = export_json_schemas()
    assert {p.name for p in folder.iterdir()} == set(expected)
    for name, schema in expected.items():
        assert json.loads((folder / name).read_text(encoding="utf-8")) == schema
