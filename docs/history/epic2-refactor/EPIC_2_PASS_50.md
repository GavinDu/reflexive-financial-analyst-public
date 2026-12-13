# EPIC #2 — P50 pinned NautilusTrader 1.231.0 event-driven research model

Python **3.12 only**, 2026-11-13. Scope #8, #10, #12.

## Principal quant challenge

An existing `reflexive.research.nautilus` adapter used bar-close
target signals at the **same** bar's event timestamp, implicitly risking
lookahead under immediate order execution. It constructed apparent NAV
from aggregated order reports and posthoc bps costs with no proof that
partially filled / cancelled / rejected orders were correctly accounted
for. Unknown instruments could be silently omitted from the cashflow,
while same-bar-only price marks and fill event clocks were not checked.
The previous tests demanded an arbitrary 0.95 return correlation and
0.35 Sharpe difference from the separate canonical model, which is
neither a fill validation nor justified statistical acceptance test.

## Implemented

- Pin NautilusTrader **1.231.0 stable v1** as an optional extra. Its
  v2 release candidates require Python 3.13+ and have different APIs.
  Refuse accidental 2.x or any unvalidated native version at runtime.
  No Python 3.13/3.14 compatibility is supported or planned in RFA.
- Require every target signal to have been issued strictly **BEFORE**
  the event bar to which the order is attached. Preserve full
  finite/positive ordered price data and typed, aligned nonleveraged
  research weights instead of silently replacing corrupt NaNs by zero.
- Reject aggregate order reports with unknown instruments, malformed
  quantities/price/side, any incomplete/nonfilled order status, fills
  outside the observed market session clock, and order-with-no-fill
  reports instead of fabricating flat NAV. The current adapter remains
  unsuitable for genuine partial-fill accounting: it **blocks** such
  coverage rather than inventing execution events.
- Explicitly label modeled order state, posthoc cost and cross-engine
  differences **research only** and **not parity certified**; no
  broker or signed external paper approval.
- Add dependency-independent tests of malformed order-book data,
  invalid forecasts, partial reports and off-calendar fill, with
  pinned engine integration tests on a separate Python 3.12 CI job.

## Remaining design (picky principal quant architect)

This v1 adapter is not yet a true event-sourced execution ledger:
aggregated order-fill reports are inadequate for partial fills,
cancels, replace races and maker/taker fees. The strategy's account
balance sizing is not independently reconciled to marked equity,
and per-asset EOD bars with identical timestamps cannot model a real
multi-venue synchronized opening/closing auction. Next design must
convert Nautilus on_order_* events and execution report into immutable
per-fill `ts_event` receipts, track reservation and release of cash/
inventory with exact Decimal lots and fees, tradeable quote/volume/
halt/holiday timestamps, settle by venue calendar, and reconcile
to the external broker and canonical research NAV. Only then may
production-candidate modeling be reconsidered after independent
human quant/security/operations approval; source truth and
21-session after-cost OOS alpha remain unproven. Never claim
risk-on authorization from engine similarity.

**Verdict:** #10 PARTIAL, #8/#12 PARTIAL, #9 BLOCKED, #11 experimental.
EPIC #2 open; PR #1 draft. Live broker writes disabled, risk-on paper
authorization disabled.

**First engine CI challenger:** [Actions 43423808628](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43423808628) confirmed both NautilusTrader 1.231.0 and VectorBT 1.2.1 install on Python 3.12, and core tests had 883 passing. The optional suite exposed two unsuitable Nautilus assertions: an arbitrary 0.95 correlation and an assumption that an approved reviewer could override unpassed quantitative gates. The parity threshold was removed and the research promotion test now requires **all** quantitative gates or explicitly asserts a refusal. Separate Ruff mechanical issues were corrected. That failed CI cannot serve as release evidence; require next exact-head green.

**Second optional CI challenger finding:** [Actions 43424180997](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43424180997) found that a legacy trend fixture starts with all-NaN indicator warm-up and later emits a `-1.0` full short target. The old adapter had silently treated missing target as zero and allowed shorting in a margin account with no borrow/locate/liquidation evidence. The new contract explicitly discards wholly missing warm-up rows as *no actionable signal yet*; partial/mixed NaN values and any short targets still refuse. The engine long-only tests use explicit valid target signals, while the registry promotion test now proves a strategy requiring unsupported short exposure fails closed and cannot be promoted merely by human approval. This intermediate failing CI is not accepted. 

**Third CI challenger:** Actions run 43424699346 proved the unsupported short strategy failed before backtest, but the old test still tried to request approval for the rejected candidate. Registry correctly refused to move candidate directly to review. The negative test now asserts the refusal; earlier failed CI runs do not count as accepted.

**Verified P49/P50 code + docs checkpoint:** [GitHub Actions 43425594094](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43425594094) **SUCCESS**, Python 3.12 base suite **892 passed / 2 optional skips**, Ruff, scoped mypy and CLI wiring green; separate optional engine job confirmed **23 passed** using pinned NautilusTrader 1.231.0 and VectorBT 1.2.1. All earlier unsupported short-strategy approval-state and artificial correlation threshold test failures were corrected. Report remains research-only, with genuine fill-event and venue/borrow/settlement limitations recorded for future work.
