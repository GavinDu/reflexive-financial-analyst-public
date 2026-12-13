# EPIC #2 P67 — native order causality and position-read fail-closed challenger

Python 3.12 only; pinned NautilusTrader 1.231.0 and VectorBT 1.2.1.

## Critical defects discovered

1. In `TargetWeightStrategy.on_bar`, two separate reads of
   `portfolio.net_position` swallowed **every** exception and substituted
   `0.0` shares. A transient or corrupt account-state read could therefore
   cause duplicate BUY sizing, a fictitious free portfolio or unwanted SELLs.
2. Native aggregate final-order reports previously passed row-count,
   per-fill funding and known session checks without checking that the
   symbol had **ANY prior eligible EOD target**. A malicious or incomplete
   simulator report could associate an order with a later signal, silently
   score an order prior to the strategy's first valid decision, or repeat
   multiple orders for one issued instruction.

## Repairs and adversarial verification

- Add `_native_position` as the sole typed numeric position-read boundary.
  Native API failure, missing/untyped/bool, NaN, infinity and float overflow
  fail closed, never become a fabricated flat position.
- Add `_validate_native_fill_signal_coverage`. Each native final order
  must have a matching supported instrument and at least one *earlier
  actionable* EOD target, using original observed-session chronology.
  Enforce a cumulative per-symbol bound of at most one native final
  order per eligible target, at EACH actual reported fill day. A later
  signal can never justify earlier filled-order evidence, even when the
  report rows were scrambled. Timestamps must be integral UTC nanoseconds;
  misleading float timestamp precision is rejected.
- Check causal coverage before independent funded NAV reconstruction;
  outputs explicitly mark coarse target coverage as checked and original
  submission/ACK/execution timestamps as **unattested**.
- Core negative tests inject native portfolio read errors, nonfinite and
  untyped holdings, duplicate and orphan fills, late signals, forged
  same-bar orders, and noninteger timestamp values. The pinned native
  engine integration verifies actual output metadata.

## Principal quant challenger decision

**Model integrity only; #6/#7/#10/#12 PARTIAL.** Final native order
summary still aggregates executions, and the signal count bound does
NOT uniquely match original order ID to its submitted instruction. The
native engine and its report remain the same untrusted modeled source.
Do not claim exchange ACKs, partial fill order, queue/impact, timestamp
originality, broker cash or actual alpha.

Next work: signed immutable source-issued target and order IDs, event
stream containing origination, ACK/REJECT/CANCEL/REPLACE, each individual
fill/fee with independent receipt timestamp, venue-specific instrument
and market calendars, plus custodial cash/settlement reconciliation
through one protected paper state machine. Future broker-write boundary
requires external human/risk/security release and separate code hashes.
No live orders, no risk-increasing paper trading, keep PR draft, Epic open.

## Pinned implementation cross-check

The actual NautilusTrader `v1.231.0` Cython portfolio implementation
(`nautilus_trader/portfolio/portfolio.pyx`, annotated tag target
`27a8e54e7ac3c57d6cbf8891f0283dfbaee97317`) defines
`cpdef object net_position` and explicitly documents its return type
`Decimal` and a true flat position as `Decimal('0')`. A missing or
throwing API result is therefore not a legitimate alternative zero
position in this exact pinned integration. Upstream source:
https://github.com/nautechsystems/nautilus_trader/blob/v1.231.0/nautilus_trader/portfolio/portfolio.pyx

The causal validator deliberately verifies only aggregate per-symbol
capacity and first eligible session. It cannot claim unique order-ID to
signal-ID assignment from the final fill table. A future enhancement
must require original per-order submission timestamp and parent target
ID; fail closed when that original linkage is unavailable.


## P67 exact-SHA challenger CI feedback and fix

The initial exact-SHA CI run `43538077413` **FAILED**, not accepted:
core had **1,101 passed, 1 failed, 4 skipped**; pinned native had
**82 passed, 10 failed**. The pure fixture claiming a future-order
chronology violation was actually valid (fill on idx[2] + another on
idx[4], justified by signal dates idx[0] and idx[3]). The corrected
fixture uses two out-of-order reported fills at idx[1], idx[2] where
both predate the second eligible action at idx[4]; it must reject.

Actual pinned NautilusTrader `generate_order_fills_report` returns
**timezone-aware pandas Timestamps** in the native `ts_last` column,
not an integer nanosecond dtype. The validator now accepts native
timezone-aware `pd.Timestamp` converted losslessly to UTC ns, or
explicit integer epoch nanoseconds; it still strictly rejects
timezone-naive, floating, string, boolean, NaT/NaN/invalid evidence.
Added tests for native datetime timezone normalization and invalid
values. The full Python 3.12 native and core CI must pass again at
the *new* exact commit before this slice can be called verified.

## P68 follow-up

The P67 core suite reached 1,104 pass / 4 skipped, and pinned native
suite reached 92 pass. However exact-SHA CI **FAILED** on two Ruff
TRY004 violations (wrong exception class for untyped position and boolean
timestamp). Corrected in the next squashed P68 patch; a new independent
modeled order-initiation timestamp validator closes the remaining
created-before-signal-but-filled-later scenario. See
[EPIC_2_PASS_68.md](EPIC_2_PASS_68.md). The previous P67 sha is NOT
considered green.
