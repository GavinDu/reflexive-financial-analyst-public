"""How the effect of a kind of event grows and fades (docs/research/impact-curve.md).

The prices here are built by hand to test one rule at a time. They are not markets, and
no error rate is read off them: those come from real prices, in the document.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from reflexive.core.events import shock_decay_study
from reflexive.event_analogs import (
    CurvePolicy,
    DecomposedEvent,
    EventFact,
    ImpactKind,
    KindResult,
    PricePanel,
    measure_impact,
    where_now,
)
from reflexive.event_analogs.curve import day_zero
from reflexive.event_analogs.curve_contracts import (
    EdgeCheck,
    EventTaken,
    FastStretch,
    ImpactCurveReport,
)
from rfa_core import native

START = datetime(2020, 1, 1, 21, tzinfo=UTC)
POLICY = CurvePolicy(last_day=8, shortest=2, least_past=5, least_taken=10, beta_window=20,
                     fixed_hold=2, n_slides=199, min_slide=9, shrink_events=2)
STRIKE = ImpactKind(kind_id="strike", description="a strike", nature="one_off",
                    facts={"action.strike": True})
TARIFF = ImpactKind(kind_id="tariff", description="a tariff takes effect",
                    nature="lasting_rule", facts={"action.tariff": True, "stage": "adopted"})
N = 900
# Uneven gaps, so that a slid calendar never lands on itself.
DAYS = [int(d) for d in 40 + np.cumsum([13, 29, 17, 23, 31, 19, 26, 14] * 5)][:36]


def event(name: str, day: int, minutes: int = -120, basis="first_seen", **facts):
    at = START + timedelta(days=day, minutes=minutes)
    return DecomposedEvent(
        event_id=name, title=name, status="past", known_at=at, knowledge_basis=basis,
        facts=tuple(EventFact(dimension_id=k.replace("__", "."), value=v, known_at=at)
                    for k, v in facts.items()))


def panel(effects, n: int = N, seed: int = 0) -> PricePanel:
    """A broad market and three others: AAA and BBB feel ``effects``, CCC doesn't."""
    rng = np.random.default_rng(seed)
    broad = 0.01 * rng.standard_normal(n)
    own = 0.004 * rng.standard_normal((n, 3))
    for days, path in effects:
        for d in days:
            for lag, size in enumerate(path):
                own[d + lag, 0] += size
                own[d + lag, 1] -= size / 2
    returns = np.column_stack([broad, own + broad[:, None] * [1.2, 0.8, 1.0]])
    closes = 100 * np.cumprod(1 + returns, axis=0)
    at = tuple(START + timedelta(days=i) for i in range(n))
    return PricePanel(tuple(t.date().isoformat() for t in at), at, ("MKT", "AAA", "BBB", "CCC"),
                      closes)


def strikes(days=DAYS, **kwargs):
    return [event(f"s{d}", d, action__strike=True, **kwargs) for d in days]


def measure(events, prices, kinds=(STRIKE,), policy=POLICY):
    return measure_impact(kinds, events, prices, broad_market="MKT", data_kind="synthetic",
                          policy=policy)


BUILDS_THEN_FADES = (0.004, 0.0, 0.006, 0.006, 0.0, -0.005, -0.005, -0.006, 0.0)


def test_an_effect_that_builds_and_fades_is_found_with_its_days():
    result = measure(strikes(), panel([(DAYS, BUILDS_THEN_FADES)])).results[0]
    c = result.curve
    assert (result.n_events, result.answer, c.course) == (36, "edge", "fades")
    assert c.peak_day in (3, 4)
    assert c.half_gone_day in (6, 7)
    assert abs(c.left_at_end) < 0.35
    # Markets move in proportion: AAA up, BBB half as much down, CCC hardly.
    assert c.sizes["AAA"] > 0.7 and c.sizes["BBB"] < -0.3 and abs(c.sizes["CCC"]) < 0.2
    assert c.in_step > 0.8 and c.chance_in_step < 0.05
    # The fade is as fast as the growth here, so either is a fair answer, never day 0.
    assert (c.stretch.from_day, c.stretch.way) in {(2, 1), (5, -1)}
    assert result.edge.p_adjusted <= 0.05 and result.edge.mean_net > 0
    assert c.level[c.peak_day] == pytest.approx(sum(c.daily[: c.peak_day + 1]))


def test_a_jump_on_day_zero_that_stays_lasts_and_gives_no_edge():
    path = (0.02, *([0.0] * 8))
    result = measure(strikes(), panel([(DAYS, path)])).results[0]
    c = result.curve
    assert (c.course, c.fastest_day) == ("lasts", 0)
    assert c.left_at_end > 0.7 and c.chance_end <= 0.05
    # Nearly all of it was over at the first close, so there is nothing left to take.
    assert result.answer == "no_edge"
    assert where_now(result, 0) == "no_edge"


def test_without_an_effect_little_is_claimed():
    results = [measure(strikes(), panel([], seed=s)).results[0] for s in range(40)]
    # Each claim is allowed one time in 20. Seven or more in 40 would come up 3 times in
    # 1,000.
    assert sum(r.answer == "edge" for r in results) < 7
    assert sum(r.curve.course != "no_clear_effect" for r in results) < 7


def test_two_kinds_with_overlapping_days_are_separated():
    late = [d + 3 for d in DAYS[::2]]
    tariffs = [event(f"t{d}", d, action__tariff=True, stage="adopted") for d in late]
    threats = [event("threat", 500, action__tariff=True, stage="announced")]
    prices = panel([(DAYS, (0.0, 0.01, 0.01, *([0.0] * 6)))])
    both = measure([*strikes(), *tariffs, *threats], prices, (STRIKE, TARIFF)).results
    # The threat is not an adopted tariff, so it is in no kind.
    assert [r.n_events for r in both] == [36, 18]
    assert both[1].n_overlapping == 18
    assert both[0].curve.course == "lasts"
    assert both[1].curve.course == "no_clear_effect"
    # By itself the tariff would be credited with nothing here either, but a kind on the
    # very same days as another can't be judged at all.
    twins = [event(f"t{d}", d, action__tariff=True, stage="adopted") for d in DAYS]
    same = measure([*strikes(), *twins], prices, (STRIKE, TARIFF)).results
    assert {r.answer for r in same} == {"cannot_be_separated"}


def test_events_are_chosen_on_earlier_ones_only():
    prices = panel([(DAYS, BUILDS_THEN_FADES)])
    whole = measure(strikes(), prices).results[0].taken
    cut = DAYS[20] + 9
    early = PricePanel(prices.sessions[:cut], prices.close_at[:cut], prices.instruments,
                       prices.closes[:cut])
    part = measure(strikes(DAYS[:21]), early).results[0].taken
    assert part and part == whole[: len(part)]


def test_every_kind_on_the_list_counts():
    prices = panel([(DAYS, BUILDS_THEN_FADES)])
    quiet = [event(f"t{d}", d, action__tariff=True, stage="adopted") for d in (100, 300)]
    alone = measure(strikes(), prices).results[0]
    listed = measure([*strikes(), *quiet], prices, (STRIKE, TARIFF)).results
    assert listed[1].answer == "too_few_events" and listed[1].curve is None
    assert listed[0].edge.p_adjusted == pytest.approx(2 * listed[0].edge.p_value)
    assert alone.edge.p_adjusted == alone.edge.p_value


def test_too_few_events_to_judge_an_edge_still_show_the_curve():
    result = measure(strikes(DAYS[:12]), panel([(DAYS[:12], BUILDS_THEN_FADES)])).results[0]
    assert result.answer == "too_few_events"
    assert result.edge is None and result.curve is not None and result.taken


def test_day_zero_leaves_time_to_act():
    prices = panel([])
    assert day_zero(prices, event("a", 5, minutes=-31, x=True), POLICY) == 5
    assert day_zero(prices, event("b", 5, minutes=-29, x=True), POLICY) == 6
    assert day_zero(prices, event("c", N, x=True), POLICY) is None


def test_a_kind_needs_the_same_fact_not_a_look_alike():
    odd = [event(f"o{d}", d, action__strike=1.0) for d in DAYS]
    assert measure(odd, panel([])).results[0].n_events == 0


def test_where_an_event_stands():
    result = measure(strikes(), panel([(DAYS, BUILDS_THEN_FADES)])).results[0]
    stretch = FastStretch(from_day=3, to_day=5, way=1)
    curve = result.curve.model_copy(update={"stretch": stretch})
    result = result.model_copy(update={"curve": curve})
    assert [where_now(result, d) for d in range(7)] == [
        "too_early", "too_early", "now", "now", "now", "over", "over"]
    with pytest.raises(ValueError, match="day 0"):
        where_now(result, -1)


def test_bad_input_is_refused():
    prices = panel([])
    with pytest.raises(ValueError, match="duplicate kind"):
        measure(strikes(), prices, (STRIKE, STRIKE))
    with pytest.raises(ValueError, match="duplicate event"):
        measure([*strikes(), *strikes()], prices)
    possible = strikes()[0].model_copy(update={"status": "possible"})
    with pytest.raises(ValueError, match="past events"):
        measure([possible], prices)
    with pytest.raises(ValueError, match="slide the calendar"):
        measure(strikes(), panel([], n=38))
    with pytest.raises(ValidationError, match="must fit"):
        CurvePolicy(last_day=10, fixed_hold=11)


def test_records_cannot_claim_too_much():
    check = EdgeCheck(n=20, n_entered=10, mean_net=-0.01, mean_fixed_net=0.0, p_value=0.01,
                      p_adjusted=0.01)
    head = {"kind_id": "strike", "n_events": 30, "n_overlapping": 0, "n_backfilled": 0}
    with pytest.raises(ValidationError, match="gain after costs"):
        KindResult(**head, answer="edge", edge=check)
    with pytest.raises(ValidationError, match="only with"):
        KindResult(**head, answer="too_few_events", edge=check)
    with pytest.raises(ValidationError, match="gains nothing"):
        EventTaken(session=date(2024, 1, 2), stretch=FastStretch(from_day=1, to_day=3, way=1),
                   expected=0.0, cost=0.001, entered=False, net=0.01, fixed_net=0.0)
    report = measure(strikes(basis="backfill"), panel([(DAYS, BUILDS_THEN_FADES)]))
    assert report.results[0].n_backfilled == 36 and "hindsight" in report.notes[-1]
    raw = report.model_dump()
    raw["results"][0]["edge"]["p_adjusted"] = 0.2
    with pytest.raises(ValidationError, match="must pass"):
        ImpactCurveReport(**raw)
    assert ImpactCurveReport(**json.loads(report.model_dump_json())) == report


def test_the_curve_schemas_are_published():
    folder = Path(__file__).resolve().parents[1] / "schemas" / "event-analogs"
    schema = json.loads((folder / "impact-curve-report.v1.schema.json").read_text("utf-8"))
    assert schema["$id"].startswith("rfa/impact-curve/1/")


def _shock(after: list[float]) -> str:
    """The label of a fall of 5% in a quiet market, followed by ``after``."""
    quiet = [0.002, -0.002] * 40
    px = 100 * np.cumprod(1 + np.array([*quiet, -0.05, *after]))
    close = pd.DataFrame({"SPY": px}, index=pd.date_range("2024-01-01", periods=len(px)))
    return shock_decay_study(close)["regime"].iloc[0]


def test_a_shock_is_labelled_by_what_the_price_kept():
    still = [0.0] * 20
    # These were the wrong way round: staying read "absorb", a full return "persist" or
    # "amplify", because the sign was dropped and the shock itself was left out.
    assert _shock(still) == "persist"
    assert _shock([0.0527, *still[1:]]) == "absorb"
    assert _shock([0.03, 0.03, 0.03, *still[3:]]) == "absorb"
    assert _shock([-0.03, -0.03, -0.03, *still[3:]]) == "amplify"
    assert native.shock_kept(100.0, 95.0, 95.0) == 1.0
