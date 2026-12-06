#!/usr/bin/env python3
"""Backtest current strategies with Drive news as a point-in-time annotation.

The Drive files contain news events, not price bars. This script therefore
reports (1) price-history strategy performance and (2) a small news-event
study pairing daily news sentiment with next-session returns. News is never
used after its publication date.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_loader import NewsDB, NewsEvent, daily_sentiment
from data_loader.market import fetch_prices_sequential
from reflexive.core.state import attach_news_sentiment, build_state_from_frames
from reflexive.core.strategies import (
    strategy_monthly_macro_regime,
    strategy_quarterly_accelerator,
    strategy_short_term_shock,
    strategy_weekly_trend,
    strategy_yearly_risk_budget,
)
from reflexive.research.backtest import backtest

NEWS_DIR = Path("/home/ubuntu/financial-data/all")
OUT = ROOT / "backtest_drive_news_results.json"
TICKERS = ["SPY", "TLT", "GLD", "UUP", "HYG", "BTC-USD"]


def read_news_files() -> list[dict]:
    events = []
    for path in sorted(NEWS_DIR.glob("*.json")):
        try:
            obj = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(obj, dict):
            continue
        for raw in obj.get("events", []):
            if "publication_time" not in raw or "headline" not in raw:
                continue
            event = dict(raw)
            event["published_at"] = event.pop("publication_time")
            event["entities"] = event.pop("tickers", event.get("entities", []))
            event["id"] = str(event.get("id", ""))
            events.append(event)
    return events


def load_news_db(events: list[dict], path: Path) -> tuple[int, int, str, str]:
    if path.exists():
        path.unlink()
    db = NewsDB(path)
    valid = invalid = 0
    for raw in events:
        try:
            ev = NewsEvent(**raw)
            db.upsert(ev)
            valid += 1
        except (ValueError, TypeError, KeyError, sqlite3.Error):
            invalid += 1
    dates = db.query(limit=100_000)
    first = min((e.published_at.date().isoformat() for e in dates), default=None)
    last = max((e.published_at.date().isoformat() for e in dates), default=None)
    db.close()
    return valid, invalid, first, last


def stats(res: dict) -> dict:
    out = {}
    for k, v in res["stats"].items():
        out[k] = (
            None
            if pd.isna(v)
            else float(v)
            if isinstance(v, (float, np.floating))
            else int(v)
        )
    return out


def news_event_study(
    db_path: Path, strategy_returns: dict[str, pd.Series], close: pd.DataFrame
) -> dict:
    db = NewsDB(db_path)
    s = daily_sentiment(db)
    events = db.query(limit=100_000)
    db.close()
    if s.empty:
        return {"n_news_days": 0, "rows": []}
    rows = []
    idx = pd.DatetimeIndex(close.index).tz_localize(None)
    for day, sentiment in s.items():
        day = (
            pd.Timestamp(day).tz_localize(None)
            if getattr(day, "tzinfo", None)
            else pd.Timestamp(day)
        )
        future = idx[idx > day]
        if len(future) == 0:
            continue
        next_day = future[0]
        row = {
            "news_date": day.date().isoformat(),
            "next_session": next_day.date().isoformat(),
            "news_sentiment": float(sentiment),
            "event_count": sum(
                pd.Timestamp(e.published_at).tz_localize(None).date() == day.date()
                for e in events
            ),
        }
        for name, rets in strategy_returns.items():
            row[name] = (
                float(rets.get(next_day, np.nan)) if next_day in rets.index else None
            )
        rows.append(row)
    return {
        "n_news_days": len(rows),
        "rows": rows,
        "warning": "Only the available news dates are included; this is not a statistically powered strategy backtest.",
    }


def main() -> None:
    db_path = ROOT / "news" / "drive_news.sqlite3"
    events = read_news_files()
    valid, invalid, first_news, last_news = load_news_db(events, db_path)
    prices = fetch_prices_sequential(TICKERS, period="2y")
    raw_close = prices["close"].dropna(how="all")
    volume = prices.get("volume")
    state = build_state_from_frames(raw_close, volume=volume, macro=pd.DataFrame())
    state = attach_news_sentiment(state, db_path)
    # Use the state builder's exchange-session calendar for all backtests.
    # Otherwise BTC-USD introduces weekend rows where ETF returns are zero.
    close = state.close

    weights = {
        "short_term_shock": strategy_short_term_shock(state, "SPY"),
        "weekly_trend": strategy_weekly_trend(state, "SPY"),
        "monthly_macro_regime": strategy_monthly_macro_regime(state),
        "quarterly_accelerator": strategy_quarterly_accelerator(state),
        "yearly_risk_budget": strategy_yearly_risk_budget(state),
    }
    results = {}
    returns = {}
    equities = {}
    for name, w in weights.items():
        res = backtest(close, w, cost_bps=5)
        results[name] = stats(res)
        returns[name] = res["returns"]
        equities[name] = res["equity"]
    benchmark = backtest(
        close, pd.DataFrame({"SPY": 1.0}, index=close.index), cost_bps=0
    )
    equities["SPY_buy_and_hold"] = benchmark["equity"]
    equity_path = ROOT / "backtest_drive_news_equity.csv"
    pd.DataFrame(equities).to_csv(equity_path, index_label="date")
    chart_path = ROOT / "backtest_drive_news_equity.png"
    try:
        import matplotlib.pyplot as plt

        ax = pd.DataFrame(equities).plot(figsize=(12, 6), linewidth=1.4)
        ax.set_title("Current strategy equity curves (2y price history; 5 bps costs)")
        ax.set_ylabel("Growth of $1")
        ax.set_xlabel("")
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=8)
        fig = ax.get_figure()
        fig.tight_layout()
        fig.savefig(chart_path, dpi=160)
        plt.close(fig)
    except (ImportError, OSError, RuntimeError, ValueError, TypeError) as exc:
        logging.getLogger(__name__).warning("News backtest chart generation failed: %s", exc)
        chart_path = None

    news = news_event_study(db_path, returns, close)
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "data": {
            "news_files": len(list(NEWS_DIR.glob("*.json"))),
            "news_events_read": len(events),
            "news_events_valid": valid,
            "news_events_invalid": invalid,
            "news_first_date": first_news,
            "news_last_date": last_news,
            "price_start": close.index.min().date().isoformat(),
            "price_end": close.index.max().date().isoformat(),
            "price_rows": len(close),
            "price_tickers": list(close.columns),
            "failed_price_tickers": prices.get("failed", []),
            "news_db": str(db_path),
            "macro_mode": "empty_price_only",
            "news_attached_to_state": True,
            "news_used_directly_by_current_strategies": False,
            "equity_curve_csv": str(equity_path),
            "equity_curve_chart": str(chart_path) if chart_path else None,
        },
        "benchmarks": {"SPY_buy_and_hold": stats(benchmark)},
        "strategies": results,
        "news_event_study": news,
    }
    OUT.write_text(json.dumps(payload, indent=2, default=str))
    print(json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
