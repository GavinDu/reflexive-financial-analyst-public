# Epic #2 atomic #77 — bounded typed paper-ladder instrument increments and horizons

## Scoped gap

The `rfa.orders` quote adapter used `float(quote["lot_size"])` and
`float(quote["tick_size"])` outside its guarded per-instrument ladder
constructor. Arbitrary objects/string prices could throw an unexpected
exception instead of yielding a controlled non-authorizing blocked entry,
while `float(True)=1` silently accepted a fabricated venue increment.
The standalone `propose_levels` function accepted fractional/boolean
`bars_per_window` by calling `int(window)`, silently changing the modeled
forward event horizon. Nonfinite/malformed quantity/lot/tick values were
also not explicitly rejected.

## Independent fix

The local modeled ladder now requires strictly typed finite positive
quantities, bid/ask, modeled lot size and tick increment. It rejects
overflowed quantity-to-lot and quantity-times-ask arithmetic instead of
proceeding with an infinite number of modeled units. Exactly three
strictly integer forward bar horizons in 1..500 are required by both the
low-level model and `rfa.orders`; a policy error is tagged
`missing_or_invalid_execution_policy` before order creation. Per-asset
invalid increments produce `invalid_lot_or_tick_size`, and partial plans
are not paper-valid at `rfa.execution_gate`. Valid fractional increments
remain supported as *synthetic* research parameters. Regression tests
exercise direct model, planner and installed quote sidecar CLI.

## Principal quant challenger caveats

The three bar windows and modeled fill-touch probabilities do not prove
that any limit order would have been touched or filled on a real venue.
The ladder's synthetic EOD/hours conventions and i.i.d. empirical-touch
simulator do not observe queue position, actual spread/impact, order-book
depth, exchange auctions, market halts or trade-by-trade event timestamps.
Venue-backed tick/lot/minimum order constraints need a typed instrument
registry and first-known source receipts (#25). Original fills and cash
reconciliation (#26), separate signed human approval (#27), and matched
net-of-cost out-of-sample alpha (#9) remain unavailable.

Python 3.12 only. NautilusTrader is the native event-driven comparison
engine; vectorbt is a vectorized research comparator. This patch adds
no broker/real/paper-risk-increasing order path; parent #10/#6/#8 and Epic
#2 must remain OPEN.
