# Phase 2 combined research run

Run date: 2026-11-04

## Scope

This run executed both available Phase 2 paths:

1. Drive NewsDB sentiment and affected-ticker shock monitoring.
2. Point-in-time crypto-network evidence, competing hypotheses, and deterministic Bayesian evaluation for the Binance/BTC case.

The run is research-only. It does not create live orders or alter the portfolio.

## A. Drive news shock monitoring

The canonical Drive NewsDB contained **385 unique deduplicated events** covering **2026-10-21 through 2026-10-24**.

Aggregate sentiment was:

- Negative: 129 events.
- Neutral: 5 events.
- Positive: 251 events.
- Mean sentiment: **+0.129**.
- Severity/reliability-weighted mean sentiment: **+0.121**.
- Mean severity: 0.608.
- Mean reliability: 0.847.

Therefore, the current sample does **not** produce a broad negative-news shock alert. It is net positive after the available severity and reliability weighting.

The most negatively weighted affected products were:

| Product | Events | Weighted sentiment |
|---|---:|---:|
| BZ=F | 33 | -0.218 |
| IXIC | 4 | -0.666 |
| QQQ | 11 | -0.240 |
| XLE | 6 | -0.478 |
| SMH | 13 | -0.214 |
| CL=F | 16 | -0.178 |
| MU | 12 | -0.187 |
| RSX | 9 | -0.233 |
| TLT | 27 | -0.079 |
| SPX | 6 | -0.296 |

These are attention and sentiment exposures, not validated return forecasts. The existing five strategies currently attach the news factor diagnostically but do not directly consume it in their trading signals.

The existing price-aligned event study found:

- The October 22 negative-sentiment day was followed by negative returns for all non-zero strategies.
- October 23 and October 24 mapped to the same next exchange session, so they do not provide independent observations.
- The sample is too short to establish a news edge.

The appropriate current interpretation is **news-risk monitoring**, not a deployable news-shock prediction model.

## B. Bayesian crypto-network evaluation

Case:

```text
BTC-BINANCE-20261029
```

Decision timestamp:

```text
2026-10-29 20:20 UTC
```

The plugin found:

- 4 signals available before the reaction window.
- 1 critical pre-reaction alert: the verified Binance drain.
- 4 later signals excluded from the initial context: stablecoin freezes, withdrawal halt, liquidation cascade, and reopening outflow.
- Network research status: `research_signal_only`.

The competing hypotheses were:

1. Persistent exchange-confidence shock.
2. Contained exchange-specific shock.
3. Broad crypto leverage unwind.

The mapped-evidence replay returned:

| Hypothesis | Posterior | Status |
|---|---:|---|
| Persistent exchange-confidence shock | 0.34 | Inconclusive |
| Contained exchange-specific shock | 0.33 | Contradicted by the mapped drain observation |
| Broad crypto leverage unwind | 0.33 | Inconclusive |

The nominal winner was the persistent exchange-confidence hypothesis, but the margin was only **0.01**. The result is therefore not decision-grade. The network observation was correctly recognized as relevant, but it did not move the posterior because the current heuristic likelihood ratio for this one-off observation was effectively neutral without a calibrated historical baseline.

The evaluator returned:

```json
{
  "tradeability": {
    "status": "paper_only",
    "max_tilt": 0.05,
    "reason_codes": [
      "heuristic_bayesian",
      "human_review_required"
    ]
  }
}
```

## Combined conclusion

The two paths are working together, but the evidence is not yet sufficient for automatic reallocation:

- Drive news monitoring currently shows a net-positive aggregate sample and several localized negative exposures.
- Crypto-network monitoring correctly detects a critical event before later market reactions.
- Bayesian evaluation preserves competing explanations and refuses to convert a narrow 0.01 posterior margin into a trade.
- Current strategies do not yet directly consume news sentiment.
- The crypto likelihood model is heuristic and not calibrated on a historical panel of comparable events.

## Required next step for predictive use

To make this a genuine news-shock prediction and reallocation research phase, add:

1. Continuous daily news files with at least one to two years of coverage.
2. Point-in-time prices, volume, volatility, options, liquidations, ETF flows, and cross-asset proxies.
3. A pre-specified news-conditioned signal separate from the existing price-only strategies.
4. Calibrated likelihood ratios learned only from prior chronological training windows.
5. Walk-forward testing with transaction costs, turnover, slippage, and false-positive reporting.
6. A second-stage gate that permits only bounded paper tilts after robustness checks.

Until those requirements are met, the correct automated behavior is to flag, investigate, and preserve a paper-only status—not to auto-reallocate live capital.

## Artifacts

- Machine-readable Bayesian result: `phase2_btc_binance_bayesian_result.json`
- Drive sentiment analysis: `drive_news_sentiment_analysis.json`
- Drive sentiment report: `drive_news_sentiment_analysis.md`
- Price-aligned strategy/event study: `backtest_drive_news_report.md`
- Crypto-network fixture: `examples/crypto_network_binance_case.json`
