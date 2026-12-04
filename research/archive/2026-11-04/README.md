# Archived Phase 2 analysis outputs — 2026-11-04

This directory preserves the historical outputs generated from the Google Drive financial-news source and the Binance crypto-network replay. These are research artifacts, not production datasets or trading signals.

## Contents

- `backtest_drive_news_report.md` — price-history strategy backtest and short news-event study.
- `backtest_drive_news_results.json` — machine-readable backtest output.
- `backtest_drive_news_equity.csv` — aligned strategy and benchmark equity curves.
- `backtest_drive_news_equity.png` — equity-curve chart.
- `drive_news_sentiment_analysis.md` — sentiment distribution and ticker-impact report.
- `drive_news_sentiment_analysis.json` — machine-readable sentiment/ticker analysis.
- `drive_news_ticker_impact.csv` — ticker-level impact table.
- `drive_news_sentiment_analysis.png` — sentiment/ticker-impact chart.
- `phase2_combined_run_report.md` — combined Drive-news and crypto-network research report.
- `phase2_btc_binance_bayesian_result.json` — machine-readable Binance/BTC Bayesian replay.

## Provenance and limitations

The outputs were generated from the Drive folder linked in the project history and the local NewsDB snapshot available at run time. The Drive news coverage was sparse (primarily October 21–24, 2026), so the event study is descriptive and not a powered predictive backtest. The backtest uses Yahoo Finance price history and runs macro-dependent strategies in price-only/degraded mode when point-in-time macro data is absent. The crypto-network Bayesian likelihoods were heuristic and the result remained `paper_only`.

The reproducible backtest runner is [`scripts/backtest_drive_news.py`](../../../scripts/backtest_drive_news.py). Re-run it only when the source data snapshot and analysis assumptions are intentionally refreshed; do not overwrite this archive silently.
