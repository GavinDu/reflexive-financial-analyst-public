# EPIC #2 — Principal Quant Architect Adversarial Review, Pass 9

**Date:** 2026-11-12

**Formal reviewer verdict: BLOCK PAPER RISK-ON / BLOCK LIVE.**
This is an adversarial assistant/code-level review, *not* independent
human or institutional model-risk, compliance, security or execution approval.

## P0 issue scopes challenged: #3, #6, #10, #12

### Finding P9-01 — untrusted turnover assertion bypasses risk policy

**Precondition:** A fresh Ed25519 paper-only permit signed for a
SELL-only decision, with an independent operator turnover policy.

**Counterexample:** A portfolio contains 70 SPY shares at $100, $3,000
settled cash, NAV $10,000 and a signed SELL order for 20 shares.
The proposal changes SPY from 70% to 50%, cash from 30% to ~50%.
The L1 two-sided turnover is **40% of NAV**. The signed document can
report `gate.turnover=0` and be given a *fresh valid signature*.
Checking only the asserted value would allow a 30% turnover cap to be
bypassed.

**Correction:** Reconstruction of full-fill-at-limit portfolio returns
new `independent_full_fill_turnover` and `signed_gate_turnover`.
The independent value conservatively uses the maximum of (a) sum of
absolute changed weights, (b) 2 × marked share notional / NAV and
(c) 2 × limit proceeds / NAV. Both a policy breach and a material
gate under-report fail closed with machine-readable reasons
`independent_full_fill_turnover_exceeded` and
`signed_turnover_understates_order_plan`.
An allowed reporting discrepancy of 0.005 is a *technical tolerance*,
not a proof of safe trade size. Precision, spreads, settlement and fees
still require further operational calibration.

**Adversarial regression:** freshly re-signed maliciously understated
or negative turnover cannot grant release; an ordinary signed 0.4 L1
reduction remains compatible with the policy.

### Finding P9-02 — operator config can disable quote-age protection

The frozen dataclass `PaperRiskLimits` had runtime annotations, not
type validation. For example, `max_snapshot_age_seconds=Infinity`
passes an ordinary `>0` check and defeats the 15-minute age policy.
We require finite properly numeric risk fields, an actual positive
integer max-age of at most 86,400 seconds, and explicit booleans/strings
for halt/version. Nonfinite, string, bool, fractional or huge invalid
operator limits reject before a signature can be considered.

**Limitation:** A policy set to many hours might remain operationally
unsafe. The risk owner must approve a tighter empirical freshness
budget, a trusted clock and a protected central policy custody service.

### Finding P9-03 — unsettled sale cash invisible to later signed book

The atomic verified staging check reconciled signed *settled cash* and
long-share quantities, and rejected open orders. It did **not** check
completed SELL fills with unsettled proceeds. With 70 SPY shares,
$3,000 settled cash, and an earlier fully filled TLT sale now pending
$100 settlement, a new signed book of SPY/CASH alone could be accepted
despite the extra receivable and materially understated NAV.

**Correction:** `stage_verified_reduction` now refuses *any*
unsettled `paper_settlements` row before consuming a permit or staging
new orders, with reason `unsettled_paper_sale_proceeds`. The entire
transaction rolls back; the new nonce is not staged and the old
receivable remains available for later explicit settlement.

This strict offline rule is deliberately conservative; a later
production-grade account model may net settled/unsettled cash with
full asset custody, receivable liabilities and calendar-aware funds
availability. It must **not** silently drop receivables.

### Finding P9-04 — denied release metrics may contain NaN

A missing self-reported `turnover` must cause a denial, yet including
an IEEE NaN in an audit result can violate strict JSON output.
The checker now exports `signed_gate_turnover=null` while still
emitting a rejection reason. A strict `json.dumps(allow_nan=False)`
regression enforces machine readability for this denial path.

## Challenger acceptance checklist

| Control | Code-level check | Remaining evidence |
|---|---|---|
| Signed sell-only quantities bound to target | Valid signer with forged 0% turnover denied | Protected source snapshots; independent signer/persona custody |
| Operator turnover limit | Independent rebuilt L1 and worst sale notional | Quant-defined policy tolerances and real impact/liquidity checks |
| Operator risk age | Infinite/fractional/config-bool policies denied | Trusted external clock and protected config |
| Paper ledger self-financing | Pending sale receivable blocks another approved batch | Real custodian holdings, financing, exchange settlement |
| Audit payload integrity | Missing gate input denied with JSON-safe metrics | External append-only WORM custody and independently pinned hashes |

## All issues: closure challenge

| Issue | Current verdict | Unfulfilled high-priority criteria |
|---|---|---|
| #3 Authorization | **PARTIAL** | Protected credential store; separated human model/risk approvals, revocation and broker boundary |
| #4 PIT data | **PARTIAL** | Vendor-attested genuine price/news/macro vintages, corporate actions, release calendars and coverage |
| #5 Calibration | **PARTIAL** | Ex-ante signed forecast/outcome provenance, nested event-aware rolling holdouts, independence and drift evidence |
| #6 Portfolio risk | **PARTIAL** | Protected last-moment checks against verified live liquidity/quotes/holdings; stress and kill-switch tests |
| #7 Audit/replay | **PARTIAL** | Complete original signed model/data/dependency records, immutable external tip and full order/fill replay |
| #8 API/CLI semantics | **PARTIAL** | Authoritative typed contracts across all paths; invocation-level parity and controlled migrations |
| #9 Net-cost alpha | **BLOCKED** | Real registered nested OOS after fees/impact/taxes versus strongest practical baseline and multiplicity-aware uncertainty |
| #10 Paper realism | **PARTIAL/BLOCKED** | Broker-observed partial fills, latency/fees, calendar-aware settlement, financing and independently reconciled NAV |
| #11 Hidden/reflexivity | **RESEARCH ONLY** | PIT causal falsification, feature ablation, placebo and incremental OOS economic proof |
| #12 Operations | **PARTIAL** | Managed keys, approved versioned config, service monitoring, alerts, recovery drills and external audit custody |

## Proposed design to resolve remaining gaps

1. **P0 independent evidence service.** Store vendor-signed exchange
   and macro vintage receipts, actual capture timestamps, source
   version and licensed corporate-action calendars. Reconstruct
   the historical book, not merely its self-reported weights.
2. **Protected governance service.** Separately deploy key custody,
   operator risk policy, policy revocation, independent quantitative
   approval and the kill switch. The existing offline permit verifier
   is only a testable authorization contract; no broker privileges.
3. **Controlled real OOS validation.** Preregister horizons, assets,
   features, labels, data clock, purge/embargo, costs, cross-asset
   event clusters, baseline ladder, multiple trials and significance
   methods. Keep all unproved alphas quarantined.
4. **Operational paper-only dry run.** Consume actual venue quote/
   order/partial-fill/settlement receipts with conservative queue and
   latency models; verify NAV/cash/positions and incident recovery.
5. **Independent release board.** Publish hashed manifest, tested
   commit, source audit, full adversarial evidence, clean CI,
   signed risk and security review, and explicit *paper-only* yes/no.
   A separate live-capital decision is out of scope.

**Conclusion:** local engineering hardening alone is insufficient to
resolve the epic. No checked box in this review grants broker execution
or claims profitable real trading.
