#!/usr/bin/env python3
"""Analyze sentiment and affected tickers in the canonical Drive NewsDB."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "news" / "news.sqlite3"
OUT_JSON = ROOT / "drive_news_sentiment_analysis.json"
OUT_MD = ROOT / "drive_news_sentiment_analysis.md"
OUT_PNG = ROOT / "drive_news_sentiment_analysis.png"
OUT_TICKERS = ROOT / "drive_news_ticker_impact.csv"


def load_events() -> pd.DataFrame:
    con = sqlite3.connect(DB_PATH)
    rows = con.execute(
        """SELECT id, published_at, source, headline, entities, event_type,
                  sentiment, severity, reliability, dedup_key
           FROM news_events ORDER BY published_at, id"""
    ).fetchall()
    con.close()
    cols = [
        "id",
        "published_at",
        "source",
        "headline",
        "entities",
        "event_type",
        "sentiment",
        "severity",
        "reliability",
        "dedup_key",
    ]
    df = pd.DataFrame(rows, columns=cols)
    if df.empty:
        return df
    import ast

    def parse_entities(value):
        try:
            parsed = json.loads(value or "[]")
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
            try:
                parsed = ast.literal_eval(value or "[]")
            except (ValueError, SyntaxError, TypeError):
                parsed = []
        return list(dict.fromkeys(str(x).upper() for x in parsed if str(x).strip()))

    df["entities"] = df["entities"].map(parse_entities)
    for col in ["sentiment", "severity", "reliability"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["impact_weight"] = df["severity"] * df["reliability"]
    df["signed_impact"] = df["sentiment"] * df["impact_weight"]
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    return df


def ticker_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        for ticker in row["entities"]:
            rows.append(
                {
                    "ticker": ticker,
                    "event_count": 1,
                    "negative_events": int(row["sentiment"] < 0),
                    "positive_events": int(row["sentiment"] > 0),
                    "neutral_events": int(row["sentiment"] == 0),
                    "severity_sum": row["severity"],
                    "impact_weight_sum": row["impact_weight"],
                    "signed_impact_sum": row["signed_impact"],
                    "sentiment_sum": row["sentiment"],
                }
            )
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows).groupby("ticker", as_index=False).sum()
    out["mean_sentiment"] = out["sentiment_sum"] / out["event_count"]
    out["weighted_sentiment"] = out["signed_impact_sum"] / out[
        "impact_weight_sum"
    ].where(out["impact_weight_sum"] > 0)
    out["negative_share"] = out["negative_events"] / out["event_count"]
    return out.sort_values(["event_count", "impact_weight_sum"], ascending=False)


def make_chart(df: pd.DataFrame, tickers: pd.DataFrame) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15, 7), gridspec_kw={"width_ratios": [1, 1.45]}
    )
    bins = [-1.0001, -0.5, -0.1, 0.1, 0.5, 1.0001]
    labels = [
        "Strong bearish\n[-1,-.5)",
        "Bearish\n[-.5,-.1)",
        "Near neutral\n[-.1,.1]",
        "Bullish\n(.1,.5]",
        "Strong bullish\n(.5,1]",
    ]
    counts = []
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i + 1]
        if i == 2:
            mask = (df["sentiment"] >= lo) & (df["sentiment"] <= hi)
        else:
            mask = (
                (df["sentiment"] >= lo) & (df["sentiment"] < hi)
                if i < 2
                else (df["sentiment"] > lo) & (df["sentiment"] <= hi)
            )
        counts.append(int(mask.sum()))
    colors = ["#b2182b", "#ef8a62", "#bdbdbd", "#67a9cf", "#2166ac"]
    ax1.bar(labels, counts, color=colors)
    ax1.set_title("Sentiment distribution")
    ax1.set_ylabel("Unique events")
    ax1.tick_params(axis="x", labelsize=8)
    top = tickers.head(15).sort_values("event_count")
    bar_colors = [
        "#b2182b" if x < 0 else "#2166ac" if x > 0 else "#969696"
        for x in top["weighted_sentiment"]
    ]
    ax2.barh(top["ticker"], top["event_count"], color=bar_colors)
    ax2.set_title("Top affected tickers by event mentions")
    ax2.set_xlabel("Unique events mentioning ticker")
    for y, (_, r) in enumerate(top.iterrows()):
        ax2.text(
            r["event_count"] + 0.4,
            y,
            f"{r['weighted_sentiment']:+.2f}",
            va="center",
            fontsize=8,
        )
    ax2.text(
        0.99,
        -0.09,
        "Bar color / label = severity×reliability-weighted sentiment",
        transform=ax2.transAxes,
        ha="right",
        fontsize=8,
        color="#555",
    )
    fig.suptitle("Drive news events: sentiment and ticker exposure", fontsize=15)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df = load_events()
    if df.empty:
        raise SystemExit("NewsDB is empty: " + str(DB_PATH))
    tickers = ticker_table(df)
    sentiment = {
        "strong_bearish": int((df["sentiment"] < -0.5).sum()),
        "bearish": int(((df["sentiment"] >= -0.5) & (df["sentiment"] < -0.1)).sum()),
        "near_neutral": int(
            (df["sentiment"].between(-0.1, 0.1, inclusive="both")).sum()
        ),
        "bullish": int(((df["sentiment"] > 0.1) & (df["sentiment"] <= 0.5)).sum()),
        "strong_bullish": int((df["sentiment"] > 0.5).sum()),
        "negative_events": int((df["sentiment"] < 0).sum()),
        "neutral_events": int((df["sentiment"] == 0).sum()),
        "positive_events": int((df["sentiment"] > 0).sum()),
    }
    type_summary = (
        df.groupby("event_type")
        .agg(
            events=("id", "count"),
            mean_sentiment=("sentiment", "mean"),
            weighted_sentiment=("signed_impact", "sum"),
            impact_weight=("impact_weight", "sum"),
            mean_severity=("severity", "mean"),
        )
        .reset_index()
    )
    type_summary["weighted_sentiment"] = type_summary[
        "weighted_sentiment"
    ] / type_summary["impact_weight"].where(type_summary["impact_weight"] > 0)
    type_summary = type_summary.sort_values("events", ascending=False)
    overall_weighted = df["signed_impact"].sum() / df["impact_weight"].sum()
    result = {
        "database": str(DB_PATH),
        "unique_events_analyzed": len(df),
        "date_start": df["published_at"].min().isoformat(),
        "date_end": df["published_at"].max().isoformat(),
        "sources": int(df["source"].nunique()),
        "ticker_mentions": int(tickers["event_count"].sum())
        if not tickers.empty
        else 0,
        "unique_tickers": len(tickers),
        "sentiment": {
            **sentiment,
            "positive_events": int((df["sentiment"] > 0).sum()),
            "neutral_events": int((df["sentiment"] == 0).sum()),
            "negative_events": int((df["sentiment"] < 0).sum()),
            "mean": float(df["sentiment"].mean()),
            "median": float(df["sentiment"].median()),
            "severity_weighted_reliability_adjusted_mean": float(overall_weighted),
            "mean_severity": float(df["severity"].mean()),
            "mean_reliability": float(df["reliability"].mean()),
        },
        "event_types": json.loads(type_summary.to_json(orient="records")),
        "top_tickers_by_mentions": json.loads(
            tickers.head(25).to_json(orient="records")
        ),
        "top_negative_tickers": json.loads(
            tickers.sort_values("signed_impact_sum").head(15).to_json(orient="records")
        ),
        "top_positive_tickers": json.loads(
            tickers.sort_values("signed_impact_sum", ascending=False)
            .head(15)
            .to_json(orient="records")
        ),
        "note": "NewsDB contains unique deduplicated rows. The Drive sync reported 389 valid records; 385 unique rows remain after deduplication.",
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, default=str))
    tickers.to_csv(OUT_TICKERS, index=False)
    make_chart(df, tickers)

    top = tickers.head(15)
    lines = [
        "# Drive news sentiment and ticker impact",
        "",
        f"Analyzed **{len(df):,} unique deduplicated events** in `{DB_PATH}`. The Drive sync reported 389 valid records; four duplicate dedup keys collapsed to 385 stored rows.",
        "",
        f"Coverage: **{df['published_at'].min().date()} through {df['published_at'].max().date()}**, **{df['source'].nunique()} sources**, **{len(tickers)} unique tickers**.",
        "",
        "## Sentiment distribution",
        "",
        f"- Negative: **{sentiment['negative_events']} ({sentiment['negative_events'] / len(df):.1%})**; positive: **{sentiment['positive_events']} ({sentiment['positive_events'] / len(df):.1%})**; neutral: **{sentiment['neutral_events']} ({sentiment['neutral_events'] / len(df):.1%})**.",
        f"- Mean sentiment: **{df['sentiment'].mean():+.3f}**; median: **{df['sentiment'].median():+.3f}**.",
        f"- Severity×reliability-weighted mean sentiment: **{overall_weighted:+.3f}**.",
        f"- Mean severity: **{df['severity'].mean():.3f}**; mean reliability: **{df['reliability'].mean():.3f}**.",
        "",
        "| Bucket | Events | Share |",
        "|---|---:|---:|",
    ]
    for label, key in [
        ("Strong bearish", "strong_bearish"),
        ("Bearish", "bearish"),
        ("Near neutral", "near_neutral"),
        ("Bullish", "bullish"),
        ("Strong bullish", "strong_bullish"),
    ]:
        lines.append(f"| {label} | {sentiment[key]} | {sentiment[key] / len(df):.1%} |")
    lines += [
        "",
        "## Top affected tickers",
        "",
        "Ranked by number of unique events mentioning the ticker. The weighted sentiment column adjusts each event by severity and source reliability.",
        "",
        "| Ticker | Events | Negative share | Weighted sentiment | Severity×reliability exposure |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, r in top.iterrows():
        lines.append(
            f"| {r['ticker']} | {int(r['event_count'])} | {r['negative_share']:.1%} | {r['weighted_sentiment']:+.3f} | {r['impact_weight_sum']:.2f} |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        f"The aggregate signal is **{'net negative' if overall_weighted < -0.05 else 'net positive' if overall_weighted > 0.05 else 'close to neutral'}** after severity and reliability weighting. Ticker mention counts measure attention/exposure, not realized price impact; they should not be interpreted as trade recommendations without aligned point-in-time returns.",
        "",
        "![Sentiment and ticker impact chart](/home/ubuntu/reflexive-financial-analyst/drive_news_sentiment_analysis.png)",
        "",
    ]
    OUT_MD.write_text("\n".join(lines))
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
