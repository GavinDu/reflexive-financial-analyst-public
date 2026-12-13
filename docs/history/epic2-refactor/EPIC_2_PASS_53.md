# EPIC #2 — P53 principal quant architect: acknowledgement-aware paper order lifecycle

**Runtime:** Python 3.12 ONLY. **Tickets:** #6, #7, #10, #12. Date: 2026-11-13.

## Confirmed issue

P52 supported immediate local `CANCEL` and `REPLACE` risk reductions,
but an EXCHANGE cancel request may still be filled or rejected. Prematurely
releasing committed cash/inventory at request time can overcommit a
second order, create a short position, double spend cash, or invent
a fill outcome not accepted by the venue. An exchange acknowledgement
and actual order-race evidence are still missing.

## Offline P53 implementation

- Maintain backwards-compatible **synthetic atomic** `CANCEL`/
  `REPLACE` for old offline fixtures; do not treat those as original
  venue events. Add separate `CANCEL_REQUEST`, `CANCEL_ACK`,
  `CANCEL_REJECT`, `REPLACE_REQUEST`, `REPLACE_ACK`,
  `REPLACE_REJECT` with immutable unique event IDs and explicit
  `request_id` correlation (references the request event ID).
- While a request is pending, original size/limit and *all* cash/share
  reservations remain intact. Other orders cannot spend those
  resources; a second pending request or legacy implicit mutation
  is rejected. In-flight partial/full FILL is allowed against old
  order limit/quantity until an acknowledged transition occurs.
- `CANCEL_ACK` releases residual committed resources and rejects any
  fill *after* the order is terminal; a complete fill can win the
  request/ack race without resurrecting quantity. `CANCEL_REJECT`
  preserves the old open order and reservations.
- REPLACE requests are strictly exposure reducing and cannot change
  symbol, side or fee; at `REPLACE_ACK` use
  `min(current_remaining, requested_remaining)` to prevent
  re-authorizing shares already filled in-flight.
  A rejected replace retains the original quantity and limit.
- Explicit report marks unresolved pending request count and keeps
  `exchange_acknowledgements_attested=false`,
  `paper_execution_authorized=false` and
  `broker_execution_allowed=false`. The design does not treat a
  missing ACK as permission to release funds.

## Skeptical principal quant-architect verdict

This is **pure modeled replay**, not signed native exchange or broker
acknowledgements, a confirmed time/sequence clock, an authenticated
L2/L3 book, or a venue-accurate replacement contract. In a real
exchange, replace quantities may express total original order
quantity instead of leaves, and cancel ack races and terminal late
fills require venue-specific event semantics. Do not map raw
NautilusTrader order updates into this model until normalized
order/fill/revision semantics, original receipt/availability clock,
source IDs, monotonic sequence gaps, event-family uniqueness,
broker order cash/position reconciliation, and WORM archival exist.

**Required next design:** define versioned typed external
`OrderRequest/Acknowledgement/Execution/Cancel/Replace/Reject`
envelopes with per-venue semantic and terminal-state policies,
source-signed original IDs and first-received time, crash/reconnect
replay and independently protected operator abort/kill switch. Verify
real cash, pending fees, inventory, fill-after-cancel and broker
settlement events independently before a production risk gate.

**Disposition:** #6/#7/#10/#12 PARTIAL; #9 BLOCKED; Epic #2 OPEN,
PR remains DRAFT, no live broker writes or approved risk-increasing
paper. Exact-head Python 3.12 core and pinned-engine CI required.


### Exact-code Python 3.12 CI verification

[P53 GitHub Actions run 43490916038](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43490916038) **SUCCESS** at the exact P53 code checkpoint: **926 core passed, 3 optional skipped**; **39 real installed pinned VectorBT 1.2.1 + NautilusTrader 1.231.0 integration tests passed**. Ruff, designated mypy and 34-CLI/121-internal-module audit green. P53 challenger evidence: Acknowledgement-aware CANCEL/REPLACE with reserved cash/shares until matching ACK, in-flight fills and request rejection. This is local software test evidence only, not signed data/vendor/broker custody or qualified independent human approval. A final documentation-only squash is separately verified at its exact SHA.
