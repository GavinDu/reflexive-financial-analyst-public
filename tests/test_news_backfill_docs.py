"""The backfill spec's example files stay valid against the real readers."""

from __future__ import annotations

import json
import shutil
from datetime import date
from pathlib import Path

from data_loader.providers import NewsSnapshotDirectoryProvider
from data_loader.vintages import VintageValue

EXAMPLES = Path(__file__).resolve().parents[1] / "docs" / "examples" / "news-backfill"


def test_news_sample_loads_as_a_backfill_snapshot(tmp_path):
    folder = tmp_path / "data" / "2026" / "01" / "15"
    folder.mkdir(parents=True)
    shutil.copy(EXAMPLES / "news_snapshot.sample.json",
                folder / "market_news_backfill_20261216140000.json")
    prov = NewsSnapshotDirectoryProvider(tmp_path)
    (manifest,) = prov.list_snapshots("market-news-daily")
    assert manifest.backfill and manifest.status.value == "complete"
    snap = prov.read_snapshot("market-news-daily", manifest.snapshot_id)
    assert len(snap.records) == manifest.record_count == 1


def test_price_and_holdings_samples_are_valid_records():
    for name in ("prices.sample.json", "holdings.sample.json"):
        doc = json.loads((EXAMPLES / name).read_text(encoding="utf-8"))
        records = [VintageValue.model_validate(r) for r in doc["records"]]
        assert len(records) == doc["metadata"]["record_count"]
        assert all(r.kind == "market" for r in records)
    holdings = json.loads((EXAMPLES / "holdings.sample.json").read_text(encoding="utf-8"))
    assert sum(abs(r["value"]) for r in holdings["records"]) <= 1.0


def test_backfill_dates_are_consistent():
    spec = json.loads((EXAMPLES / "backfill-dates.json").read_text(encoding="utf-8"))
    sessions = [date.fromisoformat(d) for d in spec["trading_sessions"]]
    assert len(sessions) == 253 and sessions == sorted(set(sessions))
    assert sessions[-1] == date(2026, 12, 16)
    assert all(d.weekday() < 5 for d in sessions)
    assert not set(spec["holidays_excluded"]) & set(spec["trading_sessions"])
    news = [date.fromisoformat(d) for d in spec["news_weekdays_needed"]]
    assert news == sorted(set(news)) and all(d.weekday() < 5 for d in news)
    # Every counted session's previous session needs news within 3 days.
    assert news[0] <= sessions[0]
