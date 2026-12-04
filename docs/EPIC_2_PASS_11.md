# Epic #2 — Principal Quant Architect Challenger Pass 11

**Date:** 2026-11-12
**Review decision:** KEEP EPIC #2 OPEN; BLOCK LIVE AND PAPER RISK-ON.

The challenger evaluated the existing **single-commit draft PR** against
issue #10's event-driven self-financing invariants, issue #3's approved
paper release boundary, and issue #7's requirement for reproducible
chronology. This is an assistant-run adversarial code review, not a
qualified independent human/security/custodian signoff.

## P11-01 — Future proceeds can fund a past paper order (P0)

**Counterexample:** Account begins with $100 settled and four SPY
shares. SELL of four shares at $111 is filled November 11 at 15:00Z;
the ledger records $443.9112 as an unsettled receivable until
November 12 at 15:00Z. Once `settle(asof=Nov 12)` credits the cash,
the pre-patch ledger accepts a new BUY with `submitted_at=Nov 11
14:59Z`. The event-sourced account therefore uses future proceeds
in a historical order, making any replay P&L and risk exposure suspect.

**Fix:** Versioned chronological state is modeled by a transactional
`paper_event_clock` row storing `latest_event_at`. Every new order,
fill, cancel and settlement event must have a timestamp at least as
recent as the last committed state transition. No-op future settlement
polls also advance the clock. All failures roll back the event clock,
cash, reservations and positions. A later new BUY is accepted only at
or after the settlement event.

**Challenger expectation:** an attempted backdated BUY is refused
even when cash is now sufficient; a valid next-session BUY is accepted;
replaying an identical already-recorded ticket does not alter the clock.

## P11-02 — Fresh signed paper approval can use tomorrow's cash

A separately governed, freshly signed, SELL-only SPY risk-reduction
permit dated November 11 may have a matching $3,000 CASH book, yet
that cash is only available because an earlier TLT sale settled on
November 12. The old guard checked holdings, settled balance, open
orders and pending settlements but **not the ordering of past economic
events** after settlement.

**Fix:** `stage_verified_reduction()` compares its own permit staging
`now` against the durable paper ledger event clock **within the same
transaction**. An earlier timestamp produces stable reason
`paper_event_clock_backdated`; no order, approval nonce or reservation
is committed. The adversarial regression uses a valid signature and
a fully matched book to isolate the time-travel attack, rather than
testing only invalid signatures.

## P11-03 — Cancellation timing and pre-clock migration

The original `cancel(order_id)` had no cancellation timestamp and
could not be faithfully replayed with an event clock. Cancellation now
requires `cancelled_at` with an explicit timezone offset, including
in the CLI JSON payload. After a cancellation, a new older-dated order
cannot be staged. Replaying a previously completed cancellation
remains harmless and does not require a new state transition.

Populated legacy SQLite paper ledgers without the new event-clock
receipt are rejected with quarantine/replay instructions. There is no
defensible way to fabricate original cancellation/settlement event
times from existing balances. Historical empty/uninitialized accounts
remain eligible for their first explicit event.

## P11-04 — Untyped economics and micro-limit breaches

The paper ledger previously accepted `quantity=true` as one share,
numeric strings as amounts, and boolean commissions as integers.
It could also accept a fill price $0.000000005 worse than a signed
BUY limit because of a `1e-8` price tolerance. These are not sound
typed limit-order contracts.

**Fix:** stage and fill require explicit typed numeric cash/quantities
and fees (reject bool/strings/NaN/Inf), stable string identifiers,
exact BUY and SELL limit-price comparisons, and refusal of
an explicitly supplied but unmodeled BUY settlement timestamp.
Tests assert rejected inputs do not mutate order state or reserves.

## Verification scope

Adversarial pytest cases exercise settlement lookahead, a no-op
future settlement watermark, historical cancellation, idempotent
duplicate intents, valid signed but account-clock-stale paper permits,
legacy migration refusal, numeric boolean/string coercion and exact
limit-price compliance. Full regression, scoped type/lint and CLI
wiring checks run in GitHub Actions on the draft branch.

**Limits and external evidence:** The event clock is a local SQLite
watermark, NOT an independently observed event receipt, exchange
calendar, signed broker statement or WORM source. Anyone able to replace
the entire account DB can rewrite the clock. The experiment's simulated
settlement is an assumption, not evidence of T+1 cash receipt.
The system still lacks independent holdings, broker partial fill and
cancel lifecycle, cash/asset interest/borrowing and tax-lot settlement
calibration, external issuer/kill-switch operations and human approval.

## Child issue closure status

| Issue | Verdict | Critical next evidence |
|---|---|---|
| #3 Authorizations | PARTIAL | Protected signer/revocation, independent execution guard, real identity/key custody |
| #4 PIT data | PARTIAL | Original time-attested vendor feeds, corporate actions, release calendars |
| #5 Calibration | PARTIAL | Original ex-ante signed predictions and truth, nested OOS reliability |
| #6 Portfolio risk | PARTIAL | Real independent scenario/liquidity/cash marks and operational kill switch |
| #7 Audit/replay | PARTIAL | External WORM custody, replay of source through broker fills and signed results |
| #8 CLI/API | PARTIAL | Canonical typed contracts and full runtime parity |
| #9 OOS economics | BLOCKED | Preregistered real matched OOS net-cost improvement with multiplicity controls |
| #10 Paper execution | PARTIAL | Venue/broker observed partial fills, cancel/replace, cash+settlement and NAV reconciliation |
| #11 Reflexivity/latent factors | RESEARCH ONLY | Causal falsification, ablations, independent incremental economic value |
| #12 Operations | PARTIAL | Governed policy, incident/rollback/recovery drills, broader typing and audit signing |

### Proposed next safe architecture

1. Capture broker/venue event IDs, original timestamps, partial fills,
   cancels and settlements in an independently signed append-only store.
   Keep the local simulation ledger for stress/replay, not as source truth.
2. Reconcile settled cash **and** receivables/payables, holdings,
   corporate actions and settlement calendars in an independent
   account snapshot, before any new approval.
3. Preregister genuine cross-asset nested, event-cluster-purged OOS
   studies, with matched passive/risk benchmark, realistic fees,
   liquidity and taxes. Report negative/inconclusive studies without
   labeling them alpha.
4. Separate paper-risk-reduction attestation from all live-capital
   authority; require protected signer and independent quantitative,
   security and operations review before an eventual paper pilot.

**Final approval:** No paper risk-on or live broker order is permitted,
and the epic must not be closed solely on synthetic CI evidence.


## P11-05 — nonfinite arithmetic with finite inputs

Double-precision order quantity and limit price can each be finite yet
their product overflow to infinity. Without validating multiplied
notional, a SELL ticket with `1e308` shares at `1e308` dollars
could enter SQLite. Similarly a simulated SELL fill at a better but
enormous price could produce infinite gross proceeds, fees, and a
nonfinite unsettled receivable.

**Correction:** both marked order notional and fee-adjusted buy
reservation must be finite; fills independently enforce finite gross,
commission, and post-fee cashflow before any clock, holdings,
settlement or cash mutation. Overflow rejects atomically. Regression
tests use individually finite extreme inputs and assert no inf cash,
fills, receivables or event clock advancement.
