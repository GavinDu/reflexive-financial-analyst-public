"""Real closes in the simulation world; holdings stay synthetic; holding value compounds."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from data_loader.news import NewsEvent
from reflexive.research.papers.simulation import (
    KnownNews,
    build_world,
    holding_value,
    reallocation_log,
)

TICKERS = ("AAA", "BBB")


def _real_close() -> pd.DataFrame:
    dates = pd.bdate_range("2023-05-01", "2026-12-16")
    rng = np.random.default_rng(0)
    rets = rng.normal(0.0003, 0.01, (len(dates), 2))
    return pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=dates, columns=TICKERS)


def _news() -> list[KnownNews]:
    ev = NewsEvent(
        published_at=datetime(2025, 12, 15, 9, tzinfo=UTC), source="Wire",
        headline="h", event_type="earnings", sentiment=0.5, severity=0.5,
        reliability=0.9, dedup_key="wire|2025-12-15|h", fetched_at=datetime(2025, 12, 15, 10, tzinfo=UTC),
        entities=["AAA"],
    )
    return [KnownNews(ev.published_at, ev, "snap", False)]


def test_real_prices_are_used_and_flagged():
    real = _real_close()
    world = build_world(_news(), asof=date(2026, 12, 16), tickers=list(TICKERS),
                        mode="asof", real_close=real, real_provenance={"source": "test"})
    assert world.provenance["synthetic_prices"] is False
    assert world.provenance["synthetic_holdings"] is True
    assert world.provenance["real_prices"] == {"source": "test"}
    pd.testing.assert_frame_equal(world.close, real.loc[world.close.index, list(TICKERS)])


def test_real_prices_refuse_replay_and_planted_effects():
    real = _real_close()
    with pytest.raises(ValueError, match="as-of"):
        build_world(_news(), asof=date(2026, 12, 16), tickers=list(TICKERS),
                    mode="replay", real_close=real)
    with pytest.raises(ValueError, match="news_beta"):
        build_world(_news(), asof=date(2026, 12, 16), tickers=list(TICKERS),
                    mode="asof", real_close=real, news_beta=0.05)


def test_holding_value_compounds_every_reallocation():
    idx = pd.bdate_range("2025-01-01", periods=4)
    gross = pd.Series([0.0, 0.10, 0.0, -0.05], index=idx)
    turnover = pd.Series([0.0, 1.0, 0.0, 0.5], index=idx)
    v = holding_value(gross, turnover, cost_bps=100.0)  # 1% per unit turnover
    # day 2: 1.10 - 0.01 = 1.09 ; day 4: 1.09 * (1 - 0.05 - 0.005)
    assert v.tolist() == pytest.approx([1.0, 1.09, 1.09, 1.09 * 0.945])
    log = reallocation_log(v, turnover)
    assert log.index.tolist() == [idx[1], idx[3]]
    assert log["value"].tolist() == pytest.approx([1.09, 1.09 * 0.945])
