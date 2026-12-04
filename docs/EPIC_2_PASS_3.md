# EPIC #2 — Challenger Review Pass 3

**Date:** November 11, 2026 (U.S. Eastern). **Production verdict: BLOCKED.**
This pass covers the implementation after commit `f5c3839` on the one-commit
draft PR #1 branch. It does not waive any P0/P1 issue's acceptance criteria.

## Confirmed defects and implemented corrections

1. **P0 research return accounting error (#9):** the original vectorized
   simulator treated a constant held weight as a free rebalance every day,
   counted turnover only between target vectors, and did not mark holdings to
   market. It is now self-financing: holdings drift, cash earns explicitly
   modeled interest, trades are scheduled, fees reduce NAV before exposure,
   and turnover is measured from current drifted holdings.
2. **Regression discovered by challenger:** weekly trend holds a short SPY
   exposure in some historical folds. A first long-only implementation
   rejected those scenarios. The corrected *research simulator* allows
   fully collateralized bounded gross exposure (<=1), charges modeled
   borrow cost if configured, and refuses leveraged weight vectors. This is
   not a broker margin or stock borrow simulator.
3. **P0 deployment-authority separation (#3/#6):** paper release now has an
   independently supplied risk snapshot and operator policy, exact source
   manifest and final-decision digest, expiration, a one-time-use nonce,
   fresh empirical CVaR, concentration, co-movement and liquidity checks,
   and full RFA gate/order gate recalculation. The reviewer signs with an
   **Ed25519 private key** that is never available to the verifier; the
   consumer uses only an operator-pinned public key. No live broker path.
4. **P0 promoted-feature TOCTOU (#3):** initial human promotion
   checked strategy/report hashes, but the daily `promoted_features()`
   read path never rechecked them. The registry now validates the exact
   source, report, candidate parameters, quantitative gates and safe report
   path on every promoted-feature retrieval. Changed or tampered source
   fails closed rather than being displayed as approved live logic.
5. **P0 vintage data correctness (#4):** generic typed macro/market
   numeric revisions are append-only and include explicit observation,
   published, fetched and trusted recorded times. Historical as-of
   snapshots and a per-bar macro feature frame preserve old vintages
   rather than using revisions published or ingested later. The
   reference assembler requires timezone-aware session cutoffs.
6. **P1 wiring bug (#8):** the CLI safety AST audit omitted `data_loader`
   modules from its reported downstream reachability. The audit now
   includes `data_loader` and checks actual import paths to the vintage
   store, not just `rfa` and `reflexive`.

## Challenger red-team gates

- Tamper with weights, policy, order quantity, gate fields, risk snapshot or
  signer key: a previously signed paper permit must be invalid.
- Reuse an already consumed nonce: deny the second paper release. The
  SQLite ledger is a LOCAL idempotency guard, not a cross-account or
  remote-trader custody service.
- Change operator risk limits after signing: deny due to policy digest.
- Provide no public key, future/expired release, stale/corrupted risk
  source or insufficient trusted scenario observations: deny paper action.
- Daily target that drifts without trades incurs zero new turnover;
  explicit rebalance after drift incurs real cost; a short future-return
  interval loses money on an upward move, and borrow funding lowers return.
- Append macro revision on November 9: November 7 as-of retains prior
  value, including in the per-bar factor frame. Require explicit timezone.
- Attempt live brokerage permission: every returned release document
  carries `broker_execution_allowed=False`.

## Remaining blockers and updated design

**#3/#6 — NOT DONE.** Ed25519 only protects a review artifact when private
keys are protected by an **independent identity/approval service** with
revocation, signed policy changes and audit custody. A public key loaded from
a locally mutable environment/path is not a production KMS/HSM trust anchor.
The risk snapshot source still needs independently sourced market metrics.
No live broker adapter may infer authorization from this paper-only gate.

**#4 — NOT DONE.** `data_loader.vintages` stores explicitly imported
numeric vintages but does not fetch licensed ALFRED/FRED releases, restore
survivorship-free equities or corporate actions, or prove source timestamps
were truthful. Exchange early closes, 24x7 crypto calendars and systemic
macro revisions require a real curated datasource and acceptance replays.

**#5 — NOT DONE.** A new rolling-origin Platt/Brier evaluator now
re-estimates parameters on labels available before each fold, reports
paired block-bootstrap Brier differences against per-fold base rates,
and checks regime sample coverage. It still is not nested model
selection, prespecified outcome labels independently attested, or a
real-world stable forecasting track record. All results remain research-only.

**#7 — NOT DONE.** A content-addressed source snapshot and local hash chain
are not independent immutable storage and do not reconstruct the full
execution context, revisions, model environment and fills.

**#8 — PARTIAL.** New read-only façade commands are wired, but the
`rfa.regime` and core market state semantic divergence remains.

**#9 — NOT DONE.** A new research economic screen now builds
buy-and-hold SPY, equal-weight, prior-window inverse-vol and volatility-
targeted baselines using the same self-financing execution/cost engine.
It compares returns on identical candidate OOS dates and computes
block-bootstrap differences on paired 21-session windows. This is an
engineering screen only: independently proven PIT prices, matched real
universe, selection-adjusted significance, historical corporate actions,
spreads/impact/taxes and executable fills still need evidence.

**#10 — NOT DONE.** A new conservative bar-level paper simulation
provides modeled LIMIT fills only after a complete later bar, checks stale
quotes/halts and limit-price feasibility, caps participation to bar volume,
adds volatility square-root impact and commission, and supports partial
fills without claiming observed queues. Nautilus still lacks attested L2/L3
queue dynamics, real partial-fill reconciliation, settlement, taxes and
calibrated liquidity/impact. A modeled fill is NOT a broker fill.

**#11 — NOT DONE.** HMM/causal DAG and hidden-factor alpha remain
research, and cannot be promoted without independent OOS evidence.

**#12 — PARTIAL, NOT DONE.** A typed Pydantic monitoring contract and
versioned operator configuration now produce replayable, reason-coded
warnings for stale feeds, CVaR budget, high correlation, liquidity
discontinuity, calibration coverage/Brier and unresolved model uncertainty.
It is explicitly observability-only; it must NOT create broker permissions
or silently trust self-reported status fields. News prompt-injection
red-team, complete typed domain contracts, operational alert delivery,
incident drills, external custody and optional Lean safety proofs remain
unfinished.

**Release disposition:** Keep all child issues OPEN and PR #1 a draft.
No assertion that real trades on Nov 4–5 occurred can be made from unit
tests, the repository, or simulated portfolio outputs. A release decision
needs qualified human quant/security risk review plus genuine dataset and
paper-forward performance evidence.
