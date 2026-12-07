#!/usr/bin/env python3
"""Paper simulation: policy-probability repricing -> BTC liquidation bands.

This is a stylized stress test, not a calibrated forecast or venue-specific
liquidation engine. It uses a read-only BTC-USD reference price and explicit
isolated-margin assumptions.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research/runs/2026-11-08/btc_policy_liquidation"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261108
N = 50_000
DAYS = 14
P0 = 75_931.78125  # Yahoo Finance BTC-USD close, 2026-11-08 UTC
BTC_EXPOSURE = 60_000.0  # fictional demo exposure

# Isolated long approximation: initial margin = notional / leverage;
# liquidation occurs when equity <= maintenance_margin * current notional.
LEV = {"2x": 2, "3x": 3, "5x": 5, "10x": 10}
MAINT = {"2x": 0.005, "3x": 0.0075, "5x": 0.01, "10x": 0.015}

SCENARIOS = {
    "mild": {"shock": 0.04, "follow_drift": -0.001, "follow_vol": 0.025},
    "base": {"shock": 0.08, "follow_drift": -0.003, "follow_vol": 0.035},
    "severe": {"shock": 0.12, "follow_drift": -0.006, "follow_vol": 0.05},
}


def liq_price(entry: float, leverage: float, maintenance: float) -> float:
    return entry * (1.0 - 1.0 / leverage) / (1.0 - maintenance)


def run_scenario(name: str, cfg: dict) -> dict:
    rng = np.random.default_rng(SEED + list(SCENARIOS).index(name))
    # Day 1 repricing shock plus modest execution/venue noise.
    day1 = -cfg["shock"] + rng.normal(0.0, 0.012, N)
    follow = rng.normal(cfg["follow_drift"], cfg["follow_vol"], (N, DAYS - 1))
    returns = np.column_stack([day1, follow])
    prices = P0 * np.cumprod(1.0 + returns, axis=1)

    bands = {}
    for label, lev in LEV.items():
        lp = liq_price(P0, lev, MAINT[label])
        breached = (prices <= lp).any(axis=1)
        bands[label] = {
            "entry_price": P0,
            "leverage": lev,
            "maintenance_margin": MAINT[label],
            "liquidation_price": lp,
            "distance_below_reference_pct": (1.0 - lp / P0) * 100,
            "probability_breached_14d": float(breached.mean()),
            "median_first_breach_day": (np.argmax(prices <= lp, axis=1)[breached] + 1)
            .mean()
            .item()
            if breached.any()
            else None,
        }

    terminal = prices[:, -1]
    return {
        "name": name,
        "policy_repricing_shock": cfg["shock"],
        "follow_through_drift_daily": cfg["follow_drift"],
        "follow_through_vol_daily": cfg["follow_vol"],
        "terminal_price_percentiles": {
            "p05": float(np.percentile(terminal, 5)),
            "p25": float(np.percentile(terminal, 25)),
            "p50": float(np.percentile(terminal, 50)),
            "p75": float(np.percentile(terminal, 75)),
            "p95": float(np.percentile(terminal, 95)),
        },
        "terminal_return_percentiles": {
            "p05": float(np.percentile(terminal / P0 - 1, 5)),
            "p25": float(np.percentile(terminal / P0 - 1, 25)),
            "p50": float(np.percentile(terminal / P0 - 1, 50)),
            "p75": float(np.percentile(terminal / P0 - 1, 75)),
            "p95": float(np.percentile(terminal / P0 - 1, 95)),
        },
        "bands": bands,
    }


def main() -> None:
    result = {
        "schema": "rfa/btc-policy-liquidation-simulation/1",
        "asof": "2026-11-08T00:00:00Z",
        "reference_price": P0,
        "reference_source": "Yahoo Finance BTC-USD adjusted close/reference series; read-only and non-executable",
        "spot_exposure_value": BTC_EXPOSURE,
        "spot_exposure_note": "The fictional portfolio lists BTC exposure but no borrowing; unlevered spot has no liquidation threshold.",
        "horizon_days": DAYS,
        "paths": N,
        "seed": SEED,
        "assumptions": {
            "liquidation_formula": "P_liq = P_entry * (1 - 1/leverage) / (1 - maintenance_margin)",
            "venue_rules": "Not modeled; actual exchanges use mark price, fees, funding, tiered maintenance, cross/isolated margin, and risk-engine rules.",
            "policy_channel": "Policy repricing is represented as an exogenous first-day BTC shock; this does not claim election policy directly determines BTC value.",
            "cascade": "The output estimates threshold breaches, not forced-selling volume or a self-exciting liquidation cascade.",
        },
        "scenarios": {name: run_scenario(name, cfg) for name, cfg in SCENARIOS.items()},
    }
    (OUT / "simulation.json").write_text(json.dumps(result, indent=2) + "\n")

    lines = [
        "# BTC Policy-Probability Repricing: Liquidation-Threshold Simulation",
        "",
        f"Reference BTC price: **${P0:,.2f}** (Yahoo Finance BTC-USD, 2026-11-08 UTC).",
        f"Horizon: **{DAYS} days**; paths per scenario: **{N:,}**; portfolio BTC exposure: **${BTC_EXPOSURE:,.0f} spot**.",
        "",
        "> This is a paper stress test, not a forecast or an executable trading instruction. The portfolio file contains no BTC borrowing or margin terms, so the fictional spot position has no liquidation price by itself.",
        "",
        "## Isolated long liquidation bands",
        "",
        "| Leverage | Maintenance margin | Approx. liquidation price | Decline from reference |\n|---:|---:|---:|---:|",
    ]
    for label in LEV:
        b = result["scenarios"]["base"]["bands"][label]
        lines.append(
            f"| {label} | {b['maintenance_margin']:.2%} | ${b['liquidation_price']:,.0f} | {b['distance_below_reference_pct']:.1f}% |"
        )
    lines += [
        "",
        "## Probability of threshold breach within 14 days",
        "",
        "| Scenario | Policy shock | 2× | 3× | 5× | 10× | Median terminal BTC |\n|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, x in result["scenarios"].items():
        b = x["bands"]
        med = x["terminal_price_percentiles"]["p50"]
        lines.append(
            f"| {name.title()} | -{x['policy_repricing_shock']:.0%} | {b['2x']['probability_breached_14d']:.1%} | {b['3x']['probability_breached_14d']:.1%} | {b['5x']['probability_breached_14d']:.1%} | {b['10x']['probability_breached_14d']:.1%} | ${med:,.0f} |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "The policy-probability repricing matters to BTC mainly through a broader risk/liquidity channel, not because the modeled data-center policy directly changes Bitcoin cash flows. The most vulnerable modeled cohort is 10× long leverage, with its threshold only about 8.6% below the reference price; 5× leverage is roughly 20% below reference, while 2× and 3× leverage require much deeper declines.",
        "",
        "These are threshold-crossing probabilities, not liquidation-volume estimates. A real liquidation cascade requires venue-level open interest, mark prices, maintenance tiers, funding, collateral composition, and liquidation/insurance-fund data. The next RFA improvement should attach those observations to the event-causality ledger and estimate whether BTC weakness is policy-linked, a general risk-off move, or crypto-specific deleveraging.",
        "",
        "## Data and limitations",
        "",
        "- Reference price is a read-only Yahoo Finance BTC-USD series, not an executable quote or venue mark price.",
        "- Entry prices are assumed equal to the reference price; older leveraged cohorts have different thresholds.",
        "- The scenario shock sizes and follow-through distributions are stress assumptions, not historically calibrated likelihoods.",
        "- No conclusion here authorizes adding leverage, borrowing, or placing an order.",
    ]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT / 'report.md'}")
    print(
        json.dumps(
            {
                name: {
                    label: round(x["bands"][label]["probability_breached_14d"], 4)
                    for label in LEV
                }
                for name, x in result["scenarios"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
