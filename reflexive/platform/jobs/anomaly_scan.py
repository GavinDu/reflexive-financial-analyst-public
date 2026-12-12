"""An online/offline anomaly scan; no allocation or broker interaction."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import pandas as pd

from data_loader.receipts import receipt_sha256
from reflexive.research.discovery import AnomalyStore, detect_anomalies
from reflexive.research.discovery.news import detect_news_events


def scan(
    close: pd.DataFrame,
    *,
    asof: str,
    store_path: str,
    benchmark: str = "SPY",
    window: int = 30,
    threshold: float = 3.0,
    news: list[dict] | None = None,
) -> dict:
    candidates = detect_anomalies(
        close,
        asof=asof,
        benchmark=benchmark,
        window=window,
        threshold=threshold,
        news=news,
    )
    candidates.extend(detect_news_events(news or [], asof=asof))
    store = AnomalyStore(store_path)
    try:
        for event in candidates:
            store.upsert(event)
        # Return existing lifecycle state, not a reset-to-unexplained view.
        persisted = {e["event_id"]: e for e in store.query(limit=10000)}
        return {
            "status": "scanned",
            "asof": asof,
            "count": len(candidates),
            "events": [
                {**e, "status": persisted[e["event_id"]]["status"]} for e in candidates
            ],
        }
    finally:
        store.close()


def _strict_utc(value: str) -> datetime:
    if not isinstance(value, str):
        raise TypeError("anomaly scan asof requires an explicit UTC offset")
    if "Z" in value[:-1]:
        raise ValueError("anomaly timestamp contains embedded Z")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("invalid anomaly-scan asof") from exc
    if parsed.tzinfo is None:
        raise ValueError("anomaly scan asof requires an explicit UTC offset")
    return parsed.astimezone(UTC)


def load_news_asof(*, db_path: str | Path, asof: str, limit: int = 1000) -> list[dict]:
    """Load immutable news revisions as of scan decision; never mutable latest.

    News content is untrusted narrative context, NOT independent confirmation
    or a market-signal order/approval. Local receipts are not vendor signatures.
    """
    from data_loader.news import NewsDB

    cutoff = _strict_utc(asof)
    if type(limit) is not int or not 0 < limit <= 5000:
        raise ValueError("invalid bounded news lookup")
    if not Path(db_path).is_file():
        raise ValueError("explicit news DB is missing or not a regular file")
    db = NewsDB(db_path)
    try:
        revisions = db.query_with_receipts(available_asof=cutoff, limit=limit)
        news = []
        for event, recorded_at in revisions:
            payload_digest = sha256(event.model_dump_json().encode()).hexdigest()
            local_receipt = receipt_sha256(
                kind="news_revision",
                identity=[event.dedup_key, event.id],
                recorded_at=recorded_at.isoformat(),
                payload_sha256=payload_digest,
            )
            news.append(
                {
                    "published_at": event.published_at.isoformat(),
                    "fetched_at": event.fetched_at.isoformat(),
                    "available_at": recorded_at.isoformat(),
                    "revision_recorded_at": recorded_at.isoformat(),
                    "local_payload_sha256": payload_digest,
                    "local_revision_receipt_sha256": local_receipt,
                    "source": event.source,
                    "headline": event.headline,
                    "entities": list(event.entities),
                    "severity": event.severity,
                    "dedup_key": event.dedup_key,
                    "source_family": "news_unverified_single_family",
                    "data_only": True,
                    "independently_corroborated": False,
                    "broker_execution_allowed": False,
                }
            )
        return news
    finally:
        db.close()


def main(argv=None):
    import argparse

    from data_loader.market import fetch_prices_sequential

    parser = argparse.ArgumentParser(prog="rfa-anomaly-scan")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--prices", help="historical close CSV (timestamp index, ticker columns)"
    )
    source.add_argument(
        "--online", action="store_true", help="fetch completed bars with yfinance"
    )
    parser.add_argument("--tickers", default="SPY,TLT,GLD,UUP,HYG,VOO,BTC-USD")
    parser.add_argument("--period", default="10d")
    parser.add_argument("--interval", default="5m")
    parser.add_argument("--asof", help="UTC cutoff; default current UTC")
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument(
        "--news-db", help="optional existing NewsDB; independent of anomaly store"
    )
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--threshold", type=float, default=3.0)
    parser.add_argument("--db", default="events/anomalies.sqlite3")
    a = parser.parse_args(argv)
    now = datetime.now(UTC)
    if a.news_db and not a.asof:
        parser.error("--news-db requires an explicit offset-aware --asof")
    asof = _strict_utc(a.asof or now.isoformat()).isoformat()
    if a.online:
        tickers = [s.strip() for s in a.tickers.split(",") if s.strip()]
        market = fetch_prices_sequential(tickers, period=a.period, interval=a.interval)
        close = market["close"]
        if close.empty or len(close.columns) != len(tickers):
            raise SystemExit(
                "market fetch incomplete; refusing to publish a misleading scan"
            )
    else:
        close = pd.read_csv(Path(a.prices), index_col=0, parse_dates=True)
    news = []
    if a.news_db:
        news = load_news_asof(db_path=a.news_db, asof=asof)
    result = scan(
        close,
        asof=asof,
        store_path=a.db,
        benchmark=a.benchmark,
        window=a.window,
        threshold=a.threshold,
        news=news,
    )
    result["source"] = "online_yfinance" if a.online else "historical_csv"
    result["input_assets"] = list(close.columns)
    result["news_revision_policy"] = (
        "local_asof_immutable_revision_only" if a.news_db else "not_requested"
    )
    result["news_revision_evidence_count"] = len(news)
    result["news_source_truth_independently_attested"] = False
    result["new_risk_authorized"] = False
    result["broker_execution_allowed"] = False
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
