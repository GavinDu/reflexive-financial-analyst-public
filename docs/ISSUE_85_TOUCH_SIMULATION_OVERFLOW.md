# Epic #2 atomic #85 — nonfinite multi-bar Monte Carlo touch paths

## Verified numerical research gap

Atomic #79 introduced strictly typed finite per-bar historical return samples. The allowed model-domain range includes +1000% per bar. Yet the subsequent 500-step independent bootstrap still computed a float64 cumulative product (11 ** 500), which overflows to infinity. A sell-side extremum and its quantile can therefore become NaN/nonfinite, potentially escaping as a Decimal conversion error at tick rounding. This is **local modeled execution arithmetic**, not a documented real venue fill or first-known source.

## Scoped, independently testable fix

A shared simulation helper performs both price-quantile and subsequent touch-event path generation inside NumPy floating-point overflow/invalid traps, refusing any nonfinite path. Derived quote levels and tick-rounded prices are checked for finite values before returning a report. Errors are typed `InvalidTouchHistoryError`, already handled by `rfa.orders` as a per-symbol `invalid_historical_return_evidence` block; a partial paper plan fails last-hop execution screening. No data is clipped or treated as a usable observed fill. Deterministic RNG for normal inputs and the labeled heuristic fallback remain unchanged.

Direct pure `propose_levels` BUY/SELL and actual installed `rfa-orders --quotes` CLI regression cases cover finite allowed historical inputs whose 500-bar cumulative paths overflow; ordinary finite control remains covered by existing seed/quantile tests. No broker access. Python 3.12 only.

## Skeptical quant architect limits

An iid return bootstrap with three modeled windows cannot attest tradeable limit-order prices, queue priority, exchange halts, partial fills, or actual latency. Rejecting an extreme compounding path is not censoring empirical observations to demonstrate profitability: it makes the local touch estimate **unavailable** and requires a different, vetted market/asset event model. Provider first-published prices/calendar vintage (#25), original broker/custody fill receipts (#26), independent human release (#27), and after-cost OOS edge (#9/#10) remain OPEN. NautilusTrader serves as the pinned genuine native event-driven *modeled* comparator and vectorbt as a vectorized candidate-screening baseline, not a paper/live capital authorization.