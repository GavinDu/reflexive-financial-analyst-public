# EPIC #2 P66 — one funded native account across walk-forward folds

Python 3.12.x exclusively; NautilusTrader 1.231.0 and VectorBT 1.2.1.

## Principal-quant finding

The former P65 native walk-forward fixed train-end next-bar timing, but
still ran one standalone cash account per fold. Concatenating the
resulting percentages forgets holdings, unsettled receipts, open orders
and intra-fold price drift at every boundary. Even a large positive
synthetic Sharpe was not an investable portfolio.

## Implementation

- Form each training state from the exact preceding `train_days` inputs,
  at its own train-end timestamp, with one target per fold. Forbid
  overlapping/gapped folds and silent risky instrument universe changes.
- Replay **all** complete OOS folds in ONE `run_nautilus_backtest` call,
  preceded only by one train-end context bar. Hence the event engine uses
  one modeled CASH account and carries positions across subsequent
  train/test boundaries, instead of economically invalid fold resets.
- Preserve native whole-engine equity and return series, verify both
  source timestamps and their arithmetic, first context-bar NAV, fill
  order counts, fail-closed broker permission, and per-fold final fill
  timestamps. Attribute each native final order to one held-out period.
- Return `modeled_cross_fold_account_continuity=true` alongside
  `cross_fold_account_continuity_verified=false`: self-consistent
  local simulated cash/inventory is NOT independent original custody.
  `economic_oos_promotion_eligible=false` remains mandatory.
- The registry always appends a failing native empirical-evidence
  promotion gate. No engine-returned boolean or forged good Sharpe can
  convert synthetic evidence into authorization.

## Strict challenger tests

New pure checks simulate one native call across two chronological folds,
vary the target only at train end, and reject nonexistent/mismatched
native NAV, first-bar pre-signal return, forged trade permission,
omitted order rows, and instrument-universe drift. The installed real
Nautilus engine runs the same two-fold chronology to catch API/model
incompatibilities. Legacy P65 test expectations were updated to reflect
one funded native run rather than two separate books.

## Independent review and open design

Do NOT read this as confirmation of exchange/broker cash, taxes, fees,
corporate actions, partial executions, original order acknowledgments,
quote availability, settlement or alpha. The native final-order report
still aggregates individual executions, and costs/queue priority are
modeled. Use real first-known as-of market/news/macro vintages, original
venue event IDs, custody reconciliation and a protected human
risk/security release process before declaring any research or paper
risk-on approval. The next candidate is a persistent event/cash
reconciliation protocol across live observed paper events, not another
naive percentage compounding shortcut.

Challenger verdict: engineered subset only; #9/#10/#12 remain PARTIAL,
Epic #2 remains OPEN, draft PR #1 remains unmerged, no broker writes.

## Picky reviewer follow-up — all-cash NAV cannot drift

A pure native runner stub could claim a reconciled NAV trajectory
without ANY reported orders, because a consistent return series alone
does not prove self-financing custody. The challenge now requires
`n_native_orders=0` to imply flat modeled NAV at the initial CASH
balance (this v1 adapter pays no risk-free cash yield, taxes or interest).
Positive *and* negative phantom all-cash returns are rejected with
adversarial tests. This must not be generalized to a real interest-bearing
cash account without an independently sourced accrual event ledger.
