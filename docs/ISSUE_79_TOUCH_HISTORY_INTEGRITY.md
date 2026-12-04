# Epic #2 atomic #79 — honest historical-sample contract for touch scenarios

## Empirical research integrity gap

The research-only `propose_levels` Monte Carlo touch model previously used
`np.asarray(..., dtype=float)` followed by
`history = history[np.isfinite(history)]`. A supplier could include
nonfinite gaps that the model silently erased, while 60 remaining records
still triggered `empirical_touch_scenarios_uncalibrated` as though the
input sample were complete. String numeric observations were converted;
boolean and nested/oversized arrays were not independently validated.
One extreme finite positive return could create overflowing simulated
compounding paths and an unsupported limit level.

## Focused independent fix

A standalone, unit-testable validation function now requires a bounded
1-dimensional list/tuple/NumPy vector of **strict typed finite numeric
simple returns**. Booleans, coercive strings, multidimensional arrays,
NaN/Infinity, and negative returns below -100% fail closed. The local
iid touch simulation explicitly supports returns from -100% through
+1,000% per observed bar; higher returns are out of scope for this
unvalidated exponential path simulator, not a statement that the
market cannot exhibit other outcomes. Above that bound, evidence is
rejected rather than clipped, so the method will never be mislabeled
as having used all supplied records. The model does not silently delete
observations. At least 60 complete, finite observations are required
for the **empirical-touch** label; missing or fewer observations use the
explicit `heuristic_offsets_uncalibrated` fallback. The same seed and
source inputs produce identical pure-model outputs.

`rfa.orders` catches the typed `InvalidTouchHistoryError` and
marks the affected asset `invalid_historical_return_evidence`. A
partially blocked candidate cannot pass `rfa.execution_gate`, and
no broker/new-risk/order-submission authorization is added.
Actual installed `rfa-orders --quotes` and direct Python model tests
cover bad history fields and valid parity. Python 3.12 only.

## Skeptical quant / source-provenance limits

A complete finite historical-return *list* is NOT historical market
evidence. Its timestamps, frequency, ex-ante availability, corporate
actions, selection window, survivorship and vendor first publication
are not authenticated here. Non-observed future bars or invented source
returns may still be fed in unless #25 binds true source-vintage and
sample-to-decision as-of clock. An iid return-resampling touch event is
not a venue-queue/execution fill probability or validated L2/L3 path.
For true intraday/session execution research we still require named
NautilusTrader native market-event export, order/fill records and a
calibrated microstructure/funding model under #10/#26. VectorBT is for
vectorized candidate baselines, not original broker receipts.
Human release #27 and actual net-of-cost OOS lift #9 remain blocked.
Parent #10/#4/#8 and Epic #2 stay OPEN; no risk-on or live execution.
