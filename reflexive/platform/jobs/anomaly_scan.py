"""An online/offline anomaly scan; no allocation or broker interaction."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from reflexive.research.discovery import AnomalyStore, detect_anomalies
from reflexive.research.discovery.news import detect_news_events


def scan(close: pd.DataFrame, *, asof: str, store_path: str,
         benchmark: str = "SPY", window: int = 30, threshold: float = 3.0,
         news: list[dict] | None = None) -> dict:
    candidates = detect_anomalies(close, asof=asof, benchmark=benchmark,
                                  window=window, threshold=threshold, news=news)
    candidates.extend(detect_news_events(news or [], asof=asof))
    store = AnomalyStore(store_path)
    try:
        for event in candidates:
            store.upsert(event)
        # Return existing lifecycle state, not a reset-to-unexplained view.
        persisted = {e["event_id"]: e for e in store.query(limit=10000)}
        return {"status": "scanned", "asof": asof, "count": len(candidates),
                "events": [{**e, "status": persisted[e["event_id"]]["status"]}
                           for e in candidates]}
    finally:
        store.close()


def main(argv=None):
    import argparse
    from data_loader.market import fetch_prices_sequential

    parser = argparse.ArgumentParser(prog="rfa-anomaly-scan")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prices", help="historical close CSV (timestamp index, ticker columns)")
    source.add_argument("--online", action="store_true", help="fetch completed bars with yfinance")
    parser.add_argument("--tickers", default="SPY,TLT,GLD,UUP,HYG,VOO,BTC-USD")
    parser.add_argument("--period", default="10d")
    parser.add_argument("--interval", default="5m")
    parser.add_argument("--asof", help="UTC cutoff; default current UTC")
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--news-db", help="optional existing NewsDB; independent of anomaly store")
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--threshold", type=float, default=3.0)
    parser.add_argument("--db", default="events/anomalies.sqlite3")
    a = parser.parse_args(argv)
    now = datetime.now(timezone.utc)
    asof = a.asof or now.isoformat()
    if a.online:
        tickers = [s.strip() for s in a.tickers.split(",") if s.strip()]
        market = fetch_prices_sequential(tickers, period=a.period, interval=a.interval)
        close = market["close"]
        if close.empty or len(close.columns) != len(tickers):
            raise SystemExit("market fetch incomplete; refusing to publish a misleading scan")
    else:
        close = pd.read_csv(Path(a.prices), index_col=0, parse_dates=True)
    news = []
    if a.news_db and Path(a.news_db).exists():
        from data_loader.news import NewsDB
        db = NewsDB(a.news_db)
        try:
            for n, recorded in db.query_with_receipts(
                    available_asof=pd.Timestamp(asof).to_pydatetime(), limit=1000):
                news.append({"published_at": n.published_at.isoformat(),
                             "fetched_at": n.fetched_at.isoformat(),
                             "recorded_at": recorded.isoformat(),
                             "source": n.source, "headline": n.headline,
                             "entities": n.entities, "severity": n.severity,
                             "dedup_key": n.dedup_key})
        finally:
            db.close()
    result = scan(close, asof=asof, store_path=a.db, benchmark=a.benchmark,
                  window=a.window, threshold=a.threshold, news=news)
    result["source"] = "online_yfinance" if a.online else "historical_csv"
    result["input_assets"] = list(close.columns)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
