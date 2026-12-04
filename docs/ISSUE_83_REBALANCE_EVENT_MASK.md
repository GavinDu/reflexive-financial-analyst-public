# Epic #2 atomic #83 — typed rebalance event masks

## Independent event-clock defect

`backtest_from_returns` previously accepted `rebalance_flags` if
`Series.isin([True, False])` held. Python equality makes numeric 1/0
equal to True/False, while pandas `to_numpy(dtype=bool)` coerced those
factor values to apparently discrete rebalance events. A numeric signal
could inadvertently turn into daily/repeated transaction costs and
position changes instead of a fail-closed type violation, weakening
candidate backtest comparability to native NautilusTrader and vectorbt.

## Focused engineering correction

If supplied, `rebalance_flags` now must be a genuine Pandas Series
with boolean dtype, no missing values, a unique index identical to the
corresponding return sessions, and explicit True/False entries.
Stringified, numeric 0/1, float, object-bool, missing, duplicated,
misordered and unequal session masks are rejected rather than
coerced/reindexed. A valid *sparse* True/False mask triggers rebalance
and costs only on its explicitly True rows. The documented
`rebalance_flags=None` option remains an **explicit model assumption**
of rebalance-every-row, not an inference about the true market.

Synthetic direct-API tests show no pre-event exposure, fees only at the
requested interval-end events, preserved inputs, and unchanged default.
The native pinned NautilusTrader next-bar event clock and vectorbt
event-driven comparator CI provide separate software regression checks,
not original venue event receipts. Python **3.12 only**.

## Principal quant / external limits

A boolean label on the correct Pandas session proves neither that a
strategy signal was available before that session nor that a target
could fill at a particular exchange close. True causality requires a
clock with `published_at`, `first_available_at`, revised source
vintage and market-calendar cutoffs (#25), and genuine broker/native
execution receipt events (#26). Mixed 24/7 BTC and ETF calendars,
settlement/corporate actions, slippage and tax costs remain distinct
validation. Signoff #27 and net-of-cost OOS efficacy #9 are not
established. Parent #8/#9/#10 and Epic #2 remain OPEN; no order write.
