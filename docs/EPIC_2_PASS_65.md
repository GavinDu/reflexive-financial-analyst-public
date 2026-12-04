# EPIC #2 P65 — Nautilus native walk-forward clock/cross-fold capital challenger

Python 3.12.x only; pinned native backtest packages remain NautilusTrader
1.231.0 and VectorBT 1.2.1. Issues #9, #10 and #12.

## Previously incorrect research economics

The previous `walk_forward_nautilus` constructed the weight target on
**every test bar**. Nautilus executes a dated close signal only at the next
observed bar, so a fold had (1) no pre-test EOD instruction to enter on its
first test close, (2) repeated rebalances throughout the test, and (3) new
turnover/commission and timing that the canonical frozen-fold research screen
does not model. Also, a step shorter than the test window could concatenate
the same OOS sessions twice.

Worse, each call to the event engine begins with fresh simulated cash.
Concatenating returns does not carry inventory, taxes, unsettled cash, or
open orders across fold boundaries. This is not a continuous investable book,
and the resulting report must never clear a quantitative promotion gate.

## Engineering and adversarial review

- Native fold replay receives the **last observed training bar as clock
  context**, with a single target instruction dated on that training close.
  Its first actionable bar is exactly the first test session. Exclude the
  context bar from scored OOS returns and reject any nonzero pre-signal P&L.
- Sparse single target means **no daily rebalance**. Each fold keeps its
  matched test timestamps; unaligned volume/macro/OHLC, overlapping/gapped
  steps and invalid parameter types fail closed.
- Native `walk_forward_nautilus` now explicitly reports
  `cross_fold_account_continuity_verified=false`,
  `economic_oos_promotion_eligible=false` and no broker authority.
  `run_promotion_protocol` adds a failed
  `native_cross_fold_account_continuity` gate until this missing custody
  and capital link is truly implemented; fixture Sharpe cannot bypass it.
- New `tests/test_nautilus_walk_forward_clock.py` tests both-fold signal
  clocks, source alignment, no daily target replay, truncated timeline,
  typed step guards and research-only status without optional imports.

## Picky quant challenger verdict

**PARTIAL**, not completed #9/#10/#12. Accounting safety improves, but
this still does not replicate a continuous cross-fold portfolio, execution
slippage at venue, corporate actions, independent PIT market data or genuine
after-cost OOS alpha. A proper successor must replay all chronological
folds in **one persistent native CASH account** with frozen decisions issued
at train-end, original order/fee/settlement records and matching holdings
at the next fold boundary. Add costed independent benchmarks and operator
evidence before ever marking the native economic gate passed. No paper
risk-on and no broker writes; keep PR draft and Epic #2 open.

## Verification extension

P65 now includes a real pinned NautilusTrader (Python 3.12)
integration regression asserting exactly one modeled submission per
non-overlapping test fold, the train-end signal clock, and no promotion
authority. A separate adversarial registry test forges *passing* quant
performance gates while the native account resets: the explicitly failed
continuity gate still blocks promotion. These protect integrity without
claiming venue-original fills or continuous self-financing alpha.

### Actual pinned-engine correction during review

On the first expanded native CI run, **91 integration tests passed and one
new P65 native test failed**. A strict `first test return == 0` assertion
was false: the pinned simulator reported roughly **-0.0000499** return
on a first-test-bar order even with `cost_bps=0`. This is an adverse
modeled order execution-price difference (about $4.99 per $100k starting
cash), **not** positive pre-entry alpha. The regression now insists that
entry-day realized return is small and **nonpositive** rather than
suppressing implicit execution friction. Native source/order/fill economic
provenance remains unverified. Rerun the whole exact-SHA Python 3.12
suite before claiming P65 engineering acceptance.
