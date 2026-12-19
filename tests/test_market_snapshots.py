"""Daily closes and implied-odds snapshots: offline, with fake fetchers only."""

import json
from datetime import UTC, date, datetime

import pytest

from data_loader import market_snapshots as ms
from data_loader.providers import ProviderError
from data_loader.providers.contract import check_provider_conformance
from data_loader.providers.observation_sync import sync_observations_to_store
from data_loader.vintages import VintageStore

NOW = datetime(2026, 12, 18, 22, 30, tzinfo=UTC)  # Friday, after the US close


def fake_closes(tickers):
    return {
        t: [(date(2026, 12, 17), 100.0 + i), (date(2026, 12, 18), 101.0 + i)]
        for i, t in enumerate(tickers)
    }


def kalshi_reply(**market):
    return {"market": {"ticker": "KX-TEST", **market}}


def poly_reply(outcomes=("Yes", "No"), prices=("0.37", "0.63")):
    return [{"slug": "test", "outcomes": json.dumps(list(outcomes)),
             "outcomePrices": json.dumps(list(prices))}]


def write_config(tmp_path, entries):
    path = tmp_path / "odds.yaml"
    path.write_text(json.dumps({"markets": entries}), encoding="utf-8")
    return path


def test_close_records_drop_unfinished_session():
    before_close = datetime(2026, 12, 18, 18, 0, tzinfo=UTC)
    run = ms.collect_closes(["SPY"], now=before_close, fetch=fake_closes)
    assert [r.observation_time.date() for r in run.records] == [date(2026, 12, 17)]
    after = ms.collect_closes(["SPY"], now=NOW, fetch=fake_closes)
    assert len(after.records) == 2
    rec = after.records[-1]
    assert rec.series == "SPY.close" and rec.unit == "USD"
    assert rec.observation_time == datetime(2026, 12, 18, 21, 0, tzinfo=UTC)
    assert rec.fetched_at == NOW and rec.adjustment == "raw_unadjusted"


def test_missing_ticker_marks_run_partial(tmp_path):
    def some(tickers):
        return {"SPY": [(date(2026, 12, 18), 600.0)]}

    run = ms.collect_closes(["SPY", "TLT"], now=NOW, fetch=some)
    assert run.failed == {"TLT": "no closes returned"}
    path = ms.write_snapshot(tmp_path, run, generated_at=NOW)
    manifest = json.loads(path.read_text())["manifest"]
    assert manifest["status"] == "partial"
    assert manifest["source_status"]["failed"] == {"TLT": "no closes returned"}


def test_vendor_failure_writes_empty_snapshot(tmp_path):
    def boom(tickers):
        raise OSError("network down")

    run = ms.collect_closes(["SPY"], now=NOW, fetch=boom)
    assert run.records == [] and "network down" in run.failed["SPY"]
    path = ms.write_snapshot(tmp_path, run, generated_at=NOW)
    assert json.loads(path.read_text())["manifest"]["status"] == "empty"


@pytest.mark.parametrize(
    ("market", "outcome", "expected"),
    [
        ({"yes_bid": 40, "yes_ask": 44}, "yes", 0.42),
        ({"yes_bid_dollars": "0.4000", "yes_ask_dollars": "0.4400"}, "yes", 0.42),
        ({"yes_bid": 0, "yes_ask": 0, "last_price": 30}, "yes", 0.30),
        ({"yes_bid": 40, "yes_ask": 44}, "no", 0.58),
    ],
)
def test_kalshi_probability(market, outcome, expected):
    assert ms.kalshi_probability(kalshi_reply(**market), outcome) == pytest.approx(expected)


def test_kalshi_without_quote_is_refused():
    with pytest.raises(ValueError):
        ms.kalshi_probability(kalshi_reply(yes_bid=0, yes_ask=0, last_price=0))


def test_polymarket_probability():
    assert ms.polymarket_probability(poly_reply(), "Yes") == pytest.approx(0.37)
    assert ms.polymarket_probability(poly_reply(), "no") == pytest.approx(0.63)
    with pytest.raises(ValueError):
        ms.polymarket_probability(poly_reply(), "Maybe")
    with pytest.raises(ValueError):
        ms.polymarket_probability([], "Yes")


def test_odds_config_rejects_unknown_venue_and_keys(tmp_path):
    with pytest.raises(ValueError, match="venue"):
        ms.load_odds_config(write_config(tmp_path, [
            {"hypothesis_id": "h", "venue": "betfair", "market": "m"}]))
    with pytest.raises(ValueError, match="unknown keys"):
        ms.load_odds_config(write_config(tmp_path, [
            {"hypothesis_id": "h", "venue": "kalshi", "market": "m", "url": "x"}]))


def test_collect_odds_keeps_going_after_a_failure(tmp_path):
    cfg = ms.load_odds_config(write_config(tmp_path, [
        {"hypothesis_id": "fed-hike-2027-01", "venue": "kalshi", "market": "KX-A"},
        {"hypothesis_id": "cpi-headline-2027-02", "venue": "polymarket",
         "market": "cpi-feb", "outcome": "Yes"},
    ]))
    seen = []

    def get_json(url):
        seen.append(url)
        if "kalshi" in url:
            raise OSError("timeout")
        return poly_reply()

    run = ms.collect_odds(cfg, now=NOW, get_json=get_json)
    assert len(run.records) == 1 and len(run.failed) == 1
    rec = run.records[0]
    assert rec.series == "implied:cpi-headline-2027-02:polymarket:cpi-feb:yes"
    assert rec.unit == "probability" and rec.value == pytest.approx(0.37)
    assert any("markets/KX-A" in u for u in seen)
    assert any("slug=cpi-feb" in u for u in seen)


def test_roundtrip_conformance_and_no_overwrite(tmp_path):
    cfg = write_config(tmp_path, [
        {"hypothesis_id": "fed-hike-2027-01", "venue": "kalshi", "market": "KX-A"}])
    out = ms.collect(tmp_path / "store", tickers=["SPY", "TLT"], odds_config=cfg,
                     now=NOW, fetch_closes=fake_closes,
                     get_json=lambda url: kalshi_reply(yes_bid=40, yes_ask=44))
    assert [p.name for p, _ in out] == ["daily-closes_20261218223000.json",
                                        "implied-odds_20261218223000.json"]
    provider = ms.MarketSnapshotDirectoryProvider(tmp_path / "store")
    report = check_provider_conformance(provider, max_snapshots_per_dataset=None)
    assert report.ok, report.summary()
    snap = provider.read_snapshot(ms.CLOSES, "daily-closes_20261218223000")
    assert snap.manifest.status.value == "complete" and len(snap.records) == 4
    with pytest.raises(FileExistsError):
        ms.write_snapshot(tmp_path / "store", out[0][1], generated_at=NOW)


def test_tampered_records_are_refused(tmp_path):
    run = ms.collect_closes(["SPY"], now=NOW, fetch=fake_closes)
    path = ms.write_snapshot(tmp_path, run, generated_at=NOW)
    payload = json.loads(path.read_text())
    payload["records"][0]["value"] = 1.0
    path.write_text(json.dumps(payload))
    provider = ms.MarketSnapshotDirectoryProvider(tmp_path)
    with pytest.raises(ProviderError, match="digest"):
        provider.read_snapshot(ms.CLOSES, path.stem)


def test_snapshots_sync_into_vintage_store(tmp_path):
    run = ms.collect_closes(["SPY"], now=NOW, fetch=fake_closes)
    ms.write_snapshot(tmp_path / "store", run, generated_at=NOW)
    provider = ms.MarketSnapshotDirectoryProvider(tmp_path / "store")
    store = VintageStore(tmp_path / "v.sqlite3",
                         clock=lambda: datetime(2026, 12, 19, 0, 0, tzinfo=UTC))
    try:
        report = sync_observations_to_store(provider, ms.CLOSES, store)
        assert report.snapshots_synced == ["daily-closes_20261218223000"]
        assert report.observations_inserted == 2
    finally:
        store.close()


def test_empty_odds_config_saves_no_odds_file(tmp_path):
    cfg = write_config(tmp_path, [])
    out = ms.collect(tmp_path / "store", tickers=["SPY"], odds_config=cfg, now=NOW,
                     fetch_closes=fake_closes, get_json=lambda url: {})
    assert [run.dataset_id for _, run in out] == [ms.CLOSES]


def test_check_passes_on_an_empty_root(tmp_path):
    assert ms.main(["check", "--root", str(tmp_path)]) == 0
