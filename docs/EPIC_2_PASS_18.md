# EPIC #2 — Principal quant architect challenger pass 18

Date: November 12, 2026. Reviewer: skeptical assistant-driven code and
adversarial fixture audit; not independent human quant/security certification.

## P18-01 — a paper settlement can generate infinite spendable cash (#10/#6)

**Counterexample:** Starting with 2×10^154 shares, two separate
SELL orders at 10^154 price each are individually finite. The
resulting 2 pending settlement receipts are individually finite (~10^308).
Adding them with ordinary float or SQLite SUM yields positive infinity.
The former settlement method could write infinite cash to SQLite; its
account reader, snapshot and order-reservation logic did not explicitly
reject this. An infinite balance defeats a real maximum capital limit.

**Implemented:** validate each receipt and finite aggregate with
`math.fsum`, reject overflow before any ledger changes or advancing
the simulated event clock. Snapshot refuses overflowed pending
receivables; account reads reject nonfinite, negative or unreserved
impossible balances.

## P18-02 — position addition overflow (#10)

A BUY filling into an existing large but finite position can overflow
the quantity into infinity even if its limit price, notional and
account cash were individually finite. A pre-fill `current + qty`
finite check now rejects and rolls back that fill. Durable position
reads refuse nonfinite and materially negative shares.

## P18-03 — corrupted account fields bypass local finance constraints (#6)

SQLite REAL columns can represent INF; an externally modified offline
account with `cash=INF` previously made budget checks meaningless.
The account boundary now fails closed, and snapshots reject nonfinite
cash or long holdings. Tests verify that stage/buy/sell and snapshot
cannot certify such a ledger. This does not make SQLite externally
tamperproof or authentic.

## Exit criteria still open

#3 independent protected operator authority; #4 vendor-source-attested
bitemporal and CA-adjusted market data; #5 real ex-ante calibrated
predictions; #6 independently governed risk and kill switch; #7
offsite WORM replay; #8 complete runtime/API parity; #9 matched
real after-cost OOS alpha; #10 observed broker venue fills/settlement
and model/reality reconciliation; #11 causal/latent-factor OOS proof;
#12 production operations/incident recovery. All remain BLOCKED/PARTIAL
per their acceptance criteria. Keep Epic #2 OPEN, draft PR #1
unmerged, no live broker writes and no risk-increasing paper orders.

## P18-04 — stale reserved cash can double-spend an open paper BUY (#10)

A caller or corrupted local DB could set `reserved_cash=0` while an
OPEN BUY order still reserved 500.10. The previous `_account` checker
saw two finite, nonnegative balances and would accept a second buy
that spent the first order's cash. Recompute the remaining commitment
for every open BUY from order quantity, fills, limit and commission.
Reject any missing, overflowed, or mismatching cash reservation;
the public snapshot and later stage both fail closed. Float arithmetic
is tolerated only at narrow representation-error scale. This protects
local consistency, not external state custody.

## P18-05 — artificial overflow in otherwise representable commissions

The first adversarial test run exposed an earlier guard firing before
the aggregated-settlement test: `gross * fee_bps / 10000` overflows at
finite ~1e308 notional and 2 bps, even though the actual fee (~2e304)
is finite. This is a false-denial numerical artifact, not permission
to loosen cash safety. Reordered the computation to
`gross * (fee_bps / 10000)` while retaining post-computation finite
checks and the settlement/position overflow guards.
