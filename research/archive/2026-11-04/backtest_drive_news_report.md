# Strategy backtest against Drive financial data

## What was evaluated

The linked configured example news source contains news-event JSON, not historical price bars. I loaded the usable files into the project’s `NewsDB` contract and evaluated all five current strategies using two years of Yahoo Finance daily prices for `SPY`, `TLT`, `GLD`, `UUP`, `HYG`, and `BTC-USD`.

The state was built in price-only mode because no point-in-time macro series were supplied. News sentiment was attached to the state for diagnostics, but the current strategy implementations do not directly consume the news factor in their trading signals. Therefore, the results below are a price-history backtest with a separate news-event study, not a claim that the existing strategies have been trained or validated on news.

## Data coverage

- **News loaded:** 200 valid events, 0 invalid events.
- **Usable news dates:** October 22–24, 2026. The later Google Docs entries in the folder export as empty placeholders, so they were not treated as data.
- **Price history:** October 31, 2024–October 30, 2026; 501 exchange-session rows.
- **Execution model:** next-session weights, 5 bps turnover cost, matching the existing `reflexive.research.backtest.backtest` implementation.
- **Macro mode:** price-only/degraded. This matters especially for the macro-regime, quarterly accelerator, and yearly risk-budget strategies.

## Price-history results

| Strategy | Total return | Annualized | Volatility | Sharpe | Max drawdown | Avg daily turnover |
|---|---:|---:|---:|---:|---:|---:|
| SPY buy-and-hold | 35.97% | 16.81% | 16.54% | 1.02 | -18.76% | 0.20% |
| Short-term shock | -1.61% | -0.79% | 2.30% | -0.34 | -3.05% | 1.37% |
| Weekly trend | 4.66% | 2.64% | 8.36% | 0.32 | -9.57% | 11.47% |
| Monthly macro regime | 19.70% | 9.55% | 10.03% | 0.95 | -9.46% | 0.65% |
| Quarterly accelerator | 19.68% | 9.67% | 11.30% | 0.86 | -10.21% | 1.10% |
| Yearly risk budget | 10.23% | 5.14% | 6.96% | 0.74 | -6.11% | 0.15% |

The strongest result in this run was the monthly macro-regime strategy by Sharpe ratio, followed closely by the quarterly accelerator. Both still materially lagged SPY buy-and-hold on total return. The short-term shock strategy lost 1.61% over the period and did not show positive risk-adjusted performance. These are descriptive results, not promotion evidence: the macro-dependent strategies were run without macro data, and no walk-forward or parameter-stability analysis was performed here.

![Strategy equity curves](backtest_drive_news_equity.png)

## News-event study

The news sample is too short for a powered backtest, but it can be checked descriptively. Severity-weighted daily sentiment was paired with the next exchange session’s strategy return. The October 22 negative-sentiment day was followed by negative returns for every non-zero strategy. The October 23 and October 24 readings map to the October 26 session; their returns were positive for the slower regime strategies but negative for weekly trend and flat for the short-term shock strategy.

| News date | Events | Sentiment | Next session | Weekly trend | Monthly regime | Quarterly accelerator | Yearly budget |
|---|---:|---:|---|---:|---:|---:|---:|
| 2026-10-22 | 1 | -0.400 | 2026-10-23 | -0.53% | -0.43% | -0.52% | -0.23% |
| 2026-10-23 | 109 | -0.029 | 2026-10-26 | -0.05% | +0.53% | +0.71% | +0.06% |
| 2026-10-24 | 90 | +0.157 | 2026-10-26 | -0.05% | +0.53% | +0.71% | +0.06% |

This event study should not be interpreted as evidence of a news edge. There are only three news dates, two of which share the same next market session, and the current strategies do not directly use the news factor. A valid news-conditioned evaluation needs a continuous daily news archive plus point-in-time prices and a pre-specified signal that consumes the news data.

## Reproducibility

The reusable runner is [backtest_drive_news.py](../../../scripts/backtest_drive_news.py). The machine-readable output is [backtest_drive_news_results.json](backtest_drive_news_results.json), and the aligned equity curves are [backtest_drive_news_equity.csv](backtest_drive_news_equity.csv).

The next research step should be to populate the folder with non-empty daily news files for a substantially longer period, ideally at least one to two years, and then compare the existing price-only strategies with an explicitly defined news-conditioned variant using walk-forward splits and transaction costs.

## References

[1]: Private source link omitted.
[2]: ../../../reflexive/research/backtest.py "Project vectorized backtester"
