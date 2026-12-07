# Atomic #22 — tri-engine research comparisons (CPython 3.14.10)

One frozen EOD target series and one price-panel snapshot are replayed by:

- Canonical RFA cash/holdings screen with a conservative *next observed
  close* execution clock. Sparse targets do not become daily rebalances;
  held weights drift between rebalance dates.
- VectorBT 1.2.2 pinned research engine using modeled target-percent
  orders at the next observed bar and an explicit cash pool.
- NautilusTrader 2.0.0rc10 pinned native event engine using a single funded
  CASH account and modeled next-bar native order states.

Paired audit refuses missing engines, inconsistent session labels, invalid
NAV/returns, fabricated return streams and mutated source panels. It
reports actual differences in daily net returns, normalized NAV, order
counts and assumptions **without arbitrary Sharpe/risk parity gates**.
The original ETF/BTC point-in-time source, venue depth and real broker
execution are NOT attested and may produce economically different fills.

## Strict quant challenger review and acceptance residuals

Source-independent position-by-session reconciliation, fee-vs-spread
separation and per-fill realized execution slippage versus original venue
receipts are not yet established by these aggregate engine-level models.
The report must explicitly describe those gaps rather than invent matching
position/fill histories. Independently authenticated data and custody
remain in #25 and #26; causal net-of-cost alpha in #9/#20.

**Engineering acceptance** requires CPython 3.14.10 core CI, pinned native
VectorBT/Nautilus integration CI, and focused review. If the position/
fee/turnover disclosure requirement of #22 is not met, keep #22 open
with a follow-up design and findings instead of claiming false parity.
No paper risk-on or live broker permissions.

## Matched model-only positions, fees and turnover

The focused tri-engine comparison additionally reports pairwise per-session
differences in *modeled* held risky asset weights, fee fraction and absolute
trade turnover as well as daily return/NAV and native order counts.
Canonical uses its explicit drifted closing holdings, fees and turnover.
VectorBT uses `Portfolio.assets()` and its native order records
(`idx,size,price,fees`), not a reconstructed curve.
Nautilus uses its **aggregate final-order** rows to build a model-only
closing-position and cost screen. If an order had intermediate partial
fills, this must **not** be mistaken for true earlier venue exposure or
individual paid maker/taker costs. All per-session ledgers require identical
source dates and symbols, finite nonnegative fees/turnover and valid
instrument IDs; mismatches are descriptive measurements, not promotion
thresholds.

**Important:** The returned position/fee/turnover fractions are based on
different engine timing and pricing assumptions. They are suitable for
model-divergence investigation, *not* observed P&L, original transaction
cost receipts, or benchmark-matched PIT alpha. Closing #22 is for
simulator research infrastructure only.

## Adversarial mock contract correction

In exact-SHA core run 43544893281, 251 tests passed and one pure
source-isolation test failed because its deliberately stubbed runner
provided only NAV/returns, omitting now-required modeled holdings, fees
and turnover. The stub now provides a **zero-order, zero-position,
zero-fee** funded mock ledger for each engine. This preserves the
source-mutation adversarial tests and verifies the full modeled contract;
no fallbacks or waived checks were added to production code.

## Historical VectorBT 1.2.1 order-format review (superseded by the 1.2.2 baseline)

The earlier pinned-engine integration run 43544893281 exposed that
`Portfolio.orders.records` is a **pandas DataFrame** with typed `idx,
size, price, fees, side` columns, not a NumPy structured array.
Updated the modeled per-session positions, fees and turnover derivation
to require that actual DataFrame schema and read numeric columns with
`to_numpy`, retaining the finite/range and session validations. This is
real native API behavior, not a mocked return. Re-run the full installed
comparison on the new exact SHA; neither green old-shape mock tests nor
an assumed dtype counts as evidence.
