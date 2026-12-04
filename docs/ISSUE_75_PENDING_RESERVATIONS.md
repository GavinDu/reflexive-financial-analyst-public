# Epic #2 atomic #75 — outstanding orders at the paper last-hop screen

## Confirmed independent execution-risk mismatch

The candidate `rfa.orders` planner subtracts pending BUY cash and blocks
new orders for symbols already pending, but `rfa.execution_gate` historically
computed `cash_reservation_exceeded` against the *entire* book cash above
the floor **without subtracting pending BUY reservations**. It also compared
only newly proposed SELL quantities to owned shares and ignored all existing
pending SELL quantities. A balanced reported book and apparently valid
paper plan could therefore show inflated `available_uncommitted_cash`,
or mark a plan `paper_plan_valid=true` alongside a pending SELL that
exceeded reported inventory.

## Focused implementation

At the independent, non-authorizing `rfa.execution_gate` edge, recompute
worst-case pending BUY limit-price notional and SELL outstanding quantities
for named held assets. Require strictly typed finite nonnegative order
quantities and strictly positive price, a bounded list, and a held non-CASH
symbol. Reject pending BUY oversubscription of preexisting cash above
the floor; reject existing or combined existing+new SELL demand above
held shares. Report pending reservations separately from new plan
`reserved_buy_notional`. `available_uncommitted_cash` is now **after**
pending BUY commitments but *before* candidate new BUY requirements.
All nonempty positive pending orders trigger
`existing_open_orders_require_reconciliation` until an independently
reconciled order state is supplied and reviewed. Thus this pure research
screen does not declare a new paper plan valid alongside outstanding
uncorroborated orders. Known inconsistent, typed/finite but oversubscribed
pending orders yield explicit reason codes. A first-pass challenger review
also found that malformed pending order objects had previously defaulted
to **zero** pending buys while reporting a positive available-cash number.
That result was misleading even if the Boolean was false. The revised
error path reports `pending_*_reserved_*` as unknown (`null`) and
`available_uncommitted_cash=0` until the source is reconciled.

Direct API and actual installed `rfa-execution-gate` CLI fixtures cover
partial inventory, account floor, sell overlap, new cash reservation,
nonfinite/bool coercion, unknown symbols, malformed pending inventory,
adversarial forged plan and a complete no-pending baseline.

## Skeptical principal quant caveat

The report is a **syntactic and model-only** cash/inventory bound: the
portfolio book, pending order list, estimated fees and quote limits are
caller-asserted. A locally self-consistent plan remains insufficient to
attest broker/custodian inventory, original venue ACK/cancel/fill sequence,
session order-book conditions, tax lots, settlement or correct fees.
Pending order identity and broker reconciliation need #26's original source
receipts; independently versioned market quotes and clocks need #25.
Actual matching-engine fill/latency/queue tests and durable, idempotent
cash/share reservation ledger remain parent #10/#17/#6 work.
Signed model/risk/security go/no-go #27 remains OPEN.

`paper_plan_valid` is solely a static candidate check and NEVER grants
`act`, `broker_execution_allowed`, `new_risk_authorized` or
`order_submission_authorized`. No broker or risk-increasing paper action
is implemented. Python 3.12 is the only supported interpreter; pinned
NautilusTrader and VectorBT test their own distinct modeled assumptions.
