"""Refresh current GLD/BTC/market comparison and portfolio scenarios."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research" / "runs" / "2026-11-05"
OUT.mkdir(parents=True, exist_ok=True)
SYMBOLS = ["IAU", "GLD", "BTC-USD", "SPY", "QQQ", "TLT", "HYG", "UUP", "^TNX", "^VIX"]
ASSETS = ["IAU", "BTC-USD", "SPY", "QQQ", "TLT", "HYG", "UUP"]


def fetch_close() -> pd.DataFrame:
    end = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() + pd.Timedelta(
        days=1
    )
    start = end - pd.Timedelta(days=1100)
    raw = yf.download(
        SYMBOLS,
        start=start.date(),
        end=end.date(),
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=True,
    )
    close = (
        raw["Close"].copy()
        if isinstance(raw.columns, pd.MultiIndex)
        else raw[["Close"]]
    )
    return close.dropna(how="all").ffill()


def pct(x: float) -> float:
    return round(float(x) * 100, 2)


def main() -> None:
    close = fetch_close()
    close.to_csv(OUT / "current_cross_asset_close.csv")
    last_date = close.index[-1].date().isoformat()
    metrics = {}
    for symbol in ASSETS:
        s = close[symbol].dropna()
        dd = s / s.cummax() - 1
        metrics[symbol] = {
            "latest": round(float(s.iloc[-1]), 4),
            "return_1m": pct(s.iloc[-1] / s.iloc[-22] - 1),
            "return_3m": pct(s.iloc[-1] / s.iloc[-64] - 1),
            "return_6m": pct(s.iloc[-1] / s.iloc[-127] - 1),
            "return_1y": pct(s.iloc[-1] / s.iloc[-253] - 1),
            "return_3y": pct(s.iloc[-1] / s.iloc[-757] - 1),
            "current_drawdown": pct(dd.iloc[-1]),
            "max_drawdown_window": pct(dd.min()),
        }
    returns = close[ASSETS].pct_change().dropna()
    metrics["realized_vol_1y"] = {
        k: pct(v) for k, v in (returns.tail(252).std() * 252**0.5).items()
    }
    metrics["correlation_1y"] = returns.tail(252).corr().round(3).to_dict()
    macro = {
        "vix_latest": round(float(close["^VIX"].dropna().iloc[-1]), 2),
        "nominal_10y_latest": round(float(close["^TNX"].dropna().iloc[-1]), 3),
        "dollar_proxy_latest": round(float(close["UUP"].dropna().iloc[-1]), 4),
    }
    weights = {
        "IAU": 90000 / 250000,
        "BTC-USD": 60000 / 250000,
        "cash": 100000 / 250000,
    }
    scenarios = {
        "risk_on_recovery": {
            "IAU": 0.05,
            "BTC-USD": 0.20,
            "SPY": 0.12,
            "cash": 0.0,
            "description": "Volatility normalizes and growth/liquidity recover.",
        },
        "inflation_fiscal_shock": {
            "IAU": 0.12,
            "BTC-USD": -0.10,
            "SPY": -0.08,
            "cash": 0.0,
            "description": "Inflation/fiscal concerns lift gold but pressure duration and speculative risk.",
        },
        "liquidity_crash": {
            "IAU": -0.08,
            "BTC-USD": -0.35,
            "SPY": -0.25,
            "cash": 0.0,
            "description": "Forced deleveraging dominates; gold is initially sold for liquidity.",
        },
        "disinflation_rate_cuts": {
            "IAU": 0.08,
            "BTC-USD": 0.15,
            "SPY": 0.15,
            "cash": 0.0,
            "description": "Real yields fall and financial conditions ease without a credit accident.",
        },
    }
    for scenario in scenarios.values():
        scenario["liquid_book_return"] = round(
            sum(weights.get(k, 0) * scenario.get(k, 0) for k in weights), 4
        )
        scenario["liquid_book_pnl"] = round(250000 * scenario["liquid_book_return"], 2)

    result = {
        "generated_at": datetime.now(UTC).isoformat(),
        "price_data_through": last_date,
        "source": "Yahoo Finance via yfinance; adjusted close for ETFs/equities, spot close for BTC-USD",
        "macro_proxies": macro,
        "metrics": metrics,
        "portfolio": {
            "liquid_value": 250000,
            "weights": weights,
            "notes": "Synthetic example only; IAU and BTC-USD are proxies; cash has zero scenario return.",
        },
        "scenarios": scenarios,
        "limitations": [
            "Scenario returns are illustrative stress assumptions, not forecasts.",
            "Synthetic holdings have unspecified cost basis and BTC venue.",
            "IAU is the synthetic example gold holding.",
            "No transaction, tax, or mortgage-liability effects are modeled.",
        ],
    }
    (OUT / "current_gld_btc_market_result.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )

    plot = close[["IAU", "BTC-USD", "SPY"]].dropna()
    normalized = plot / plot.iloc[0] * 100
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for col, label, color in [
        ("IAU", "IAU / gold", "#c9a227"),
        ("BTC-USD", "BTC", "#f7931a"),
        ("SPY", "SPY / market", "#2f6db0"),
    ]:
        ax.plot(
            normalized.index, normalized[col], label=label, linewidth=2, color=color
        )
    ax.set_title(f"GLD/BTC/market comparison — through {last_date}")
    ax.set_ylabel("Indexed total price (start = 100)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "current_gld_btc_market.png", dpi=160)
    plt.close(fig)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
