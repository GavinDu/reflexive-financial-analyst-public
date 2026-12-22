# Architecture and refactor rules

## Package boundaries

- `data_loader` owns external-data acquisition, normalization, and persistence adapters. `market.py` handles price/macro/off-hours sources; `news.py` owns the validated news-event schema and SQLite store.
- `data_loader.providers` owns the provider contract: dataset, snapshot and record schemas, the `DataProvider` interface, the provider registry, and syncs from providers into the core's stores. The repository ships schemas, never data; real datasets (public or private) stay with their providers and are wired in through a local, uncommitted config. See [docs/DATA_PROVIDERS.md](docs/DATA_PROVIDERS.md).
- `reflexive.core` owns deterministic market state, factors, events, reflexive gain, and strategies. It consumes loader outputs; it does not fetch news itself.
- `reflexive.bayes` owns prior/posterior reasoning and causal investigation.
- `reflexive.research` owns backtests, risk gates, and experiments. Hidden factors remain experimental until incremental out-of-sample value is demonstrated.
- `reflexive.platform` owns orchestration and portfolio-facing output.
- The research stack (data contracts, belief, belief game, paper pipeline, exploration, event analogs, allocation, approval gate) has its own module map: [docs/MODULE_BOUNDARIES.md](docs/MODULE_BOUNDARIES.md), enforced by `tests/test_module_boundaries.py`.

## No duplicate implementations

The old flat modules and parallel `reflexive.latent`, `reflexive.investigate`, `reflexive.data`, and `news_loader` paths have been removed. Use canonical package paths directly; do not add re-export-only compatibility files. Each responsibility should have one implementation and one test location.

## Hidden-factor promotion gate

Evaluate the news-augmented model against a price-only baseline on matched chronological walk-forward dates. Report sample counts, fold dispersion, uncertainty, and robustness across assets, event definitions, horizons, and regimes. Use transaction-cost-aware portfolio evaluation before any production promotion. Synthetic tests validate plumbing, not market edge. `INCONCLUSIVE` is never a pass.

## Verification checklist

1. Run the complete test suite after structural changes.
2. Verify `data_loader` works independently from the analyst core and missing databases degrade gracefully.
3. Keep hidden-factor outputs research-only until a real-data effectiveness report supports promotion.
4. Report test execution and effectiveness results separately from repository changes.

## Continuous research jobs

`reflexive.platform.jobs.anomaly_scan` owns scheduled discovery, with research-only
price and news detectors in `reflexive.research.discovery` and independent
SQLite event persistence. No news agent may alter the canonical NewsDB schema.
`rfa.orders` converts a `rfa-gate`-approved target into an unexecutable
paper ladder using `reflexive.research.execution`. `rfa.execution_gate` checks
order-level invariants, and `rfa.brief` reports all blockers. No brokerage
write paths exist. Preserve the original CVaR optimizer and strategic gate.

See [RFA_CONTINUOUS_JOBS.md](RFA_CONTINUOUS_JOBS.md).
