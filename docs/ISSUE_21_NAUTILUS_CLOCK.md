# Issue #21 — pinned NautilusTrader native next-bar order clock

This focused PR extracts the P68 adapter from [draft PR #1](https://github.com/GavinDu/reflexive-financial-analyst-public/pull/11) onto main, without bringing in its unrelated research/data/CLI modules. **CPython 3.14.10**, pinned **nautilus_trader==2.0.0rc10** (the latest published 2.x release candidate, not a final stable release); VectorBT 1.2.2 is separately pinned for research comparison issue #22.

## Scope / safeguards

- A typed native equity CASH book with no silent position-read exception-to-zero fallback; no unsupported BTC/FX/futures mislabeled as Equities.
- An end-of-day target executes no earlier than the next observed bar; sparse targets do not turn into daily rebalances.
- All complete chronological walk-forward folds run through one modeled funded CASH book. Overlapping folds and silent instrument-universe drift fail closed.
- Coarse native aggregate order/fill report checks require one matching prior signal and exactly next-event modeled order initialization session. Bad timestamps, early orders later filled, duplicates, unreported orders, non-finite NAV, unfunded fills and false cash conservation fail closed.
- The registry appends an **unconditionally failed independent-economic-source gate** for native research and refuses to finalize native modeled report promotion, irrespective of attractive synthetic performance. No broker writes, external release approval or paper risk-on.

## Tests and skeptical principal-quant challenge

Existing main tests which asserted native/vectorized Sharpe parity by arbitrary tolerances are replaced by the P68 descriptive model-divergence tests. New negative pure tests and a **pinned actual native-engine** CI job evaluate ordering, timing, source formats and funding. The native report is internally generated, and is NOT a signed exchange ACK, original partial-fill/cancel sequence, observed spread, queue position, final venue settlement, original broker custody or actual source-available PIT alpha.

Engineering acceptance requires exact-SHA CPython 3.14.10 core and pinned installed-native CI, a focused reviewed PR squash-merged to main. External PIT #25, original observed broker receipts #26, separate qualified human trading-risk release #27 are independently blocked. Parent #10 remains open until those and other realism concerns are satisfied.
