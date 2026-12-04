# EPIC #2 — P52 principal quant architect: conservative cancel/replace event replay

Python **3.12 only**. Issues #6/#10/#12. Date 2026-11-13.

## Concrete failure boundary

The existing pure `replay_events` paper simulator correctly tracked
SUBMIT, fractional FILL, and CANCEL with unique event IDs, per-ticket
cash/share reservations and refusal of unsupported broker writes. It
did not admit a modeling-safe REPLACE, so neither liquidity withdrawal
nor a signed order's remaining limit/quantity change could be
reconstructed as an explicit discrete event. Treating replacement as
SUBMIT of a new order could over-reserve or duplicate exposure; simply
editing the prior row would destroy an auditable event sequence.

## Added conservative state machine semantics

- `REPLACE` is a NEW immutable event ID referring to one OPEN order ID.
  It updates only the order's **unfilled remaining quantity** and limit,
  retaining original symbol/side and preventing fee/symbol/side injection.
- Without a fresh independent signed approval, REPLACE is **risk reducing
  only**: remaining quantity may not increase, a BUY limit may not rise,
  a SELL limit may not fall. Zero remaining quantity requires CANCEL,
  not an implicit missing record. FILLED/CANCELED/unknown orders cannot
  be replaced.
- After every event, recompute aggregate cash and share reservations,
  rejecting overcommitted second/third orders. Partial fill + REPLACE
  + final fill, sell reservations released by a tighter replacement,
  duplicate events, attempted increase, and terminal replacement
  have deterministic tests.
- The public result remains offline modeled evidence:
  `paper_execution_authorized=false`,
  `broker_execution_allowed=false`.

## Picky quant review / missing production evidence

This is a pure state-transition model, not a Nautilus live event
subscription, issuer receipt, clocked venue exchange, atomic external
cash settlement or cancel acknowledgment. REPLACE intentionally does
**not** support aggressive repricing or order-size increases because
those require renewed risk/finance approval. Production needs true
on_order_* event receipts with order/replace/cancel correlation IDs,
original broker timestamps, tick/lot/commission and cash reservations,
exchange cancel/replace races, fill-after-cancel recovery, quote/halts
and WORM-anchored broker ledger custody. Native Nautilus still refuses
aggregate partial-status reports instead of fabricating per-execution
fills. The canonical pure replay can now model conservative risk
reductions, but it must not be confused with broker confirmation.

**Verdict:** #6/#10/#12 PARTIAL, #9 BLOCKED, Epic #2 OPEN. This
implementation cannot authorize live or risk-increasing paper orders.
Exact-head Python 3.12 CI required.

**P52 exact-code verification:** [Python 3.12 Actions 43440783135](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43440783135) **SUCCESS**, **912 core passed / 3 optional skipped**, Ruff/mypy/CLI audit green; **39 real pinned VectorBT+NautilusTrader integration tests passed**. These 13 new adversarial replace tests pass, with no claims of broker custody or live execution permission. The final docs-only squash is separately verified at its exact SHA.
