"""The first two ideas that went to a test: their signal code and their records."""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from reflexive.ideas.contracts import IdeaBatch, TryArchive
from reflexive.ideas.screen import screen_batch
from reflexive.ideas.tries import count_tries
from reflexive.research.papers.sandbox import check_target
from reflexive.research.sandbox_candidates import half_year_season, trend_monthly

IDEAS = Path(__file__).resolve().parents[1] / "research" / "ideas"
TESTED = {"half-year-season", "trend-across-funds"}


def _tries(name):
    return TryArchive.model_validate_json((IDEAS / name).read_text(encoding="utf-8")).tries


def _prices(n_assets=3, seed=0):
    # Good Friday closes the market on the last weekday of March 2013 and March 2018.
    closed = pd.to_datetime(["2013-03-29", "2018-03-30"])
    days = pd.bdate_range("2012-01-02", "2018-12-31").difference(closed)
    r = np.random.default_rng(seed).normal(0.0002, 0.01, (len(days), n_assets))
    return pd.DataFrame(100 * np.exp(np.cumsum(r, 0)), days, [f"A{i}" for i in range(n_assets)])


@pytest.mark.parametrize("name", ["half_year_season", "trend_monthly"])
def test_code_passes_the_sandbox_check(name):
    assert check_target(f"reflexive.research.sandbox_candidates.{name}.weights") == []


def test_season_holds_exactly_november_to_april():
    px = _prices(1)
    held = half_year_season.weights(px).shift(1).iloc[1:, 0]  # what earns each day's return
    assert ((held == 1.0) == held.index.month.isin([11, 12, 1, 2, 3, 4])).all()
    assert set(held.unique()) == {0.0, 1.0}


def test_trend_trades_only_at_the_last_close_of_a_month():
    px = _prices()
    w = trend_monthly.weights(px)
    moved = w.index[(w.diff().abs().sum(axis=1) > 0).to_numpy()]
    last = {g.index[-1] for _, g in px.groupby([px.index.year, px.index.month])}
    assert set(moved) <= last
    assert {pd.Timestamp("2013-03-28"), pd.Timestamp("2018-03-29")} <= set(moved)
    assert (w.loc[:"2012-12-30"] == 0).all().all()  # 12 month ends are needed first


def test_trend_follows_each_assets_own_year_at_equal_risk():
    px = _prices()
    w = trend_monthly.weights(px)
    d, before = pd.Timestamp("2017-06-30"), pd.Timestamp("2016-06-30")
    assert (np.sign(w.loc[d]) == np.sign(px.loc[d] / px.loc[before] - 1)).all()
    vol = px.pct_change().ewm(com=60).std(bias=True).loc[d] * np.sqrt(261)
    assert np.allclose(w.loc[d].abs() * vol, 0.10 / 3)


@pytest.mark.parametrize("fn", [half_year_season.weights, trend_monthly.weights])
@pytest.mark.parametrize("cut", ["2014-07-16", "2018-03-29", "2018-10-31"])
def test_later_prices_never_change_earlier_weights(fn, cut):
    px = _prices()
    pd.testing.assert_frame_equal(fn(px.loc[:cut]), fn(px).loc[:cut])


def test_both_ideas_can_reach_the_pipeline_and_the_rest_cannot():
    batch = IdeaBatch.model_validate_json(
        (IDEAS / "batch-2026-12-23.json").read_text(encoding="utf-8"))
    ready = {i.idea_id for i in batch.ideas if i.origins[0].content_sha256}
    assert ready == TESTED
    for i in batch.ideas:
        if i.idea_id in TESTED:
            assert i.to_ref(retrieved_at="2026-12-23T04:40:00+00:00").holdout_start() \
                == i.clean_from()


def test_the_two_tries_are_on_the_count_and_the_quarter():
    old, new = _tries("tries-to-2026-12-22.json"), _tries("tries-to-2026-12-23.json")
    assert new[:14] == old and {t.idea_id for t in new[14:]} == TESTED and len(new) == 16
    counts = count_tries(new, asof=date(2026, 12, 23))
    assert counts.strict == 16
    assert counts.used["older_research"] == 2 and sum(counts.left.values()) == 10


def test_a_second_run_of_either_idea_is_refused_as_a_repeat():
    batch = IdeaBatch.model_validate_json(
        (IDEAS / "batch-2026-12-23.json").read_text(encoding="utf-8"))
    screen = screen_batch(batch.ideas, asof=date(2026, 12, 23),
                          tries=_tries("tries-to-2026-12-23.json"),
                          available_data=batch.available_data)
    rows = {i.idea_id: i for i in screen.ideas}
    for k in TESTED:
        assert rows[k].outcome == "drop" and "REPEATS_A_TESTED_IDEA" in rows[k].reasons
