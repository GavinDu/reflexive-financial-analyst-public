# Epic #2 atomic #59 — paper subfill/reconciliation invariant kernel

This module is a **pure, research-only Python 3.12** deterministic
state-machine ledger that consumes *synthetic* typed order/subfill events.
It does not connect to any broker, cannot authorize paper/live submissions,
and makes no claim that native NautilusTrader provided the subfill stream.
It complements the already pinned actual NautilusTrader v1.231.0 event
engine and VectorBT v1.2.1 vectorized screening/comparison harness.

- Order and event schemas forbid extra keys, NaN/Inf, bool quantities,
  unbounded integers, malformed IDs and timezone-naive event/receipt/quote
  times. Submitted orders carry a source plan fingerprint; every replay
  enforces its exact local SHA.
- Legal sequence: \`SUBMIT -> ACK -> PARTIAL_FILL* -> FILL\`, or
  \`SUBMIT/ACK/PARTIAL_FILL -> CANCEL/REJECT\`. Monotonic event and
  recorded clocks, explicit remaining quantity and deduped immutable
  event IDs prevent missing/duplicate/forged transitions. Exact repeated
  receipts are idempotent; mismatched reused IDs fail.
- Simultaneous BUY orders reserve worst-case limit notional plus a
  conservatively bounded modeled fee; SELL orders reserve owned shares
  across siblings. Partial fills debit cash and inventory only when
  received and priced; cancel/reject releases unfilled reservations.
  Fills must respect the original order limit and a quote-age threshold;
  buy fees are bounded by the reserved fee envelope. All intermediate
  cash/held share states must reconcile and remain nonnegative.
- Every output has scenario-only source SHA-256 and final report digest,
  fill counts and modeled fees/positions/cash, explicitly
  \`subfills_attested_by_broker=false\`,
  \`native_nautilus_subfill_stream_attested=false\`,
  \`venue_queue_and_settlement_attested=false\`,
  \`new_risk_authorized=false\`,
  \`broker_execution_allowed=false\`, and
  \`order_submission_authorized=false\`.

## Skeptical quant limitations / residual #10

This kernel does **not** assert its synthetic events originated at a real
exchange or that book priority, queue fills, auction closing crosses, halts,
market impact, borrowed shares, crypto funding or settlement were modeled
correctly. No independently attested venue/broker subfill receipts, fees,
cash custody or calendar data are available (#25/#26). The input
\`known_at\` and quote timestamps are caller-declared, not original
vendor-signed or externally WORM-custodied. A passing deterministic replay
cannot validate profitability or fill quality or permit real orders.

Required next integrations: export the actual native NautilusTrader
OrderEvent lifecycle if provided by the pinned API, attach original source
order/ack/cancel/replace/fill/funding receipts as independently witnessed
artifacts, reconcile them to the model states and compare per-event fees
and net NAV versus the canonical/VectorBT screen. Must label missing native
subfill coverage UNKNOWN, never synthesize an allegedly genuine exchange
queue. Keep #10/#26/#27 OPEN until those external dependencies resolve.
