# Architecture and refactor rules

## Package boundaries

- `data_loader` owns external-data acquisition, normalization, and persistence adapters. `market.py` handles price/macro/off-hours sources; `news.py` owns the validated news-event schema and SQLite store.
- `reflexive.core` owns deterministic market state, factors, events, reflexive gain, and strategies. It consumes loader outputs; it does not fetch news itself.
- `reflexive.bayes` owns prior/posterior reasoning and causal investigation.
- `reflexive.research` owns backtests, risk gates, and experiments. Hidden factors remain experimental until incremental out-of-sample value is demonstrated.
- `reflexive.platform` owns orchestration and portfolio-facing output.

## No duplicate implementations

The old flat modules and parallel `reflexive.latent`, `reflexive.investigate`, `reflexive.data`, and `news_loader` paths have been removed. Use canonical package paths directly; do not add re-export-only compatibility files. Each responsibility should have one implementation and one test location.

## Hidden-factor promotion gate

Evaluate the news-augmented model against a price-only baseline on matched chronological walk-forward dates. Report sample counts, fold dispersion, uncertainty, and robustness across assets, event definitions, horizons, and regimes. Use transaction-cost-aware portfolio evaluation before any production promotion. Synthetic tests validate plumbing, not market edge. `INCONCLUSIVE` is never a pass.

## Verification checklist

1. Run the complete test suite after structural changes.
2. Verify `data_loader` works independently from the analyst core and missing databases degrade gracefully.
3. Keep hidden-factor outputs research-only until a real-data effectiveness report supports promotion.
4. Report test execution and effectiveness results separately from repository changes.
