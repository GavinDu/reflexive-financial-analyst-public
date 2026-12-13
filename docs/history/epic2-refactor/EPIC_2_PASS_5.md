# EPIC #2 — Principal quant challenger pass 5 (release gate)

**Scope:** Adversarial review of the latest RFA architecture branch and
child issues #3–#12. Review by the implementing assistant in a separate
challenge pass; **not an independent human quant, security, model-validation
or compliance certification**.

**Decision: REJECT PRODUCTION, KEEP EPIC OPEN.** The draft PR remains
unmerged and broker execution remains prohibited. A passing fixture suite
validates code invariants, not investible out-of-sample profitability.

## Pass 6 P0 rejection: signed risk-on did not imply calibrated alpha

The challenger authored a valid Ed25519 signature over a proposal that
increased SPY exposure and placed a BUY paper order with a forged
`calibration_eligible: true` flag. The prior paper verifier admitted it
if CVaR and the operator concentration bounds passed. That is an
authorization violation of Epic #2's no-uncalibrated-risk-on requirement.

**Fix:** the currently available paper authority permits only explicitly
declared `risk_intent=risk_reduction` under a separately manifest-bound
prior-weights snapshot. The signed book must reconcile exactly to those
prior weights; every risky target weight must weakly decrease, cash must
not decrease, target CVaR must not worsen, and all orders must be SELL
orders for reduced assets within signed prior holdings. A signed
BUY/alpha plan is rejected regardless of the model's self-reported
calibration flags, and even if a human test key signs it. Risk reduction
requires the other independent portfolio, order and operator-limit checks
to pass as well.

This is **intentionally restrictive**. It prevents the prototype from
calling a raw LLM/heuristic trade an authorized paper risk-on investment.
It does not prove the market/book snapshot is from a trustworthy custodian.
Risk-on paper deployment needs an independently verified historical
calibration report with immutable lineage, human signoff, forward
monitoring and explicit external authority; none is implemented yet.

## Atomic, manifest-bound paper-stage handoff (#3/#10)

The prior offline ledger accepted unapproved simulation-stage tickets and
the separate signer/nonce checker did not atomically reserve the EXACT
approved orders. This could leave an inconsistent partial paper plan or
make an unapproved sandbox order appear equivalent to reviewed paper risk.

`rfa-approved-paper-stage` is now a distinct integration boundary: it
recomputes portfolio and execution gates, verifies the independently
supplied risk snapshot and signed permit, checks the ledger's actual cash
and share balances against the signed book, and atomically stages every
approved SELL order while consuming the permit nonce in the same SQLite
transaction. Each staged order retains its approval nonce; unapproved
sandbox stage tickets have `approval_nonce=NULL`. A reused permit or
pre-existing open order cannot be silently merged into an approved batch.
Any staging failure rolls back all orders and the nonce together.

This is an OFFLINE paper simulation. It requires externally protected
key custody, trusted real account holdings, a reliable clock and an
independent actual broker reconciliation before becoming an institutional
paper workflow. The standby `rfa-paper-ledger` command still allows
unapproved research simulation tickets, but those tickets cannot claim
the signed approval label or authorize broker execution.

## P0/P1 self-financing cash funding correction (#9)

The vectorized evaluator correctly charged drift-adjusted turnover but
mistakenly paid risk-free interest only on *residual* cash. A semantically
equivalent portfolio declaring a `CASH` column earned no funding, and a
user-supplied CASH return series could silently create different results.
The corrected research evaluator now pays one configured annualized cash
yield over eligible residual + explicit cash holdings, capped by net NAV
to avoid double interest on short-sale collateral. A nonzero independent
`CASH` return column is rejected; use `risk_free` as the one source.
Synthetic tests verify zero-fee cash conservation, cash representation
equivalence, and entry-cost-before-cash-interest semantics.

This remains idealized research accounting. The exchange-traded T-bill
fund, Treasury total-return index, money-market fund and actual idle
cash are economically **different assets**; market or portfolio data
must not collapse them into `CASH` without explicit funding policy.
Real broker cash sweeps, funding spreads, margin, borrow and taxes are
unvalidated. No new alpha claim follows from this correction.

## Point-in-time batch import contract (#4)

The vintage store previously provided a correct as-of read API but no
transactional route for real macro/market provider exports. A partial
import after a malformed row could have made history internally inconsistent
under a naive row-by-row caller, and duplicate vendor revision IDs could
create conflicting versions. `VintageStore.import_csv` and
`rfa-vintage-import` now validate explicit observation/publication/fetch
timestamps and immutable revision refs, parse **exactly one copy** of the
provider file bytes, record its SHA-256, and atomically commit all rows with
a transactionally checked ingestion clock. Identical retries are idempotent;
the same vendor revision ref with different contents rejects the whole
batch, preserving earlier as-of versions. An import-batch audit row is
append-only, and no imported event can claim it was ingested historically
before this run.

The provider export remains **untrusted until independently attested**:
the adapter does not invent real ALFRED releases, exchange quote times,
corporate-action cash flows or legal data-usage rights. No source import is
authorized for live or paper risk-on by this feature.

## Reviewed research was mislabeled as a live feature set (#3/#8)

`Registry.finalize_promotion` previously called successful human-reviewed
*research* candidates the "live feature set" consulted by daily. Its
quantitative gates may be based on synthetic data and on non-adjusted,
unvintaged source inputs; passing them is not production model approval.

The registry now records explicit `source_truth_attested=False`,
`economic_alpha_proven=False`, `paper_risk_on_allowed=False` and
`broker_execution_allowed=False` on every research promotion report.
`Registry.production_features()` fails closed for all candidates until a
separate versioned, independently governed deployment certification exists.
The daily briefing displays reviewed ideas under a **research-only** heading,
retains its legacy `live_features` JSON field empty, and explicitly denies
paper or broker trading permission. Existing human review remains useful
for *research visibility*, not position sizing.

## Reason-coded atomic paper staging (#6/#10)

The signed paper batch stage previously collapsed a stale ledger, a
replayed nonce, an already-open unreviewed order, and a missing
signed commission into one generic `atomic_paper_stage_refused` result.
This violates the operational requirement that every risk block have
an actionable reason code. The authority and SQLite transaction are
unchanged; the ledger now raises typed `PaperStageDenied` errors carrying
stable codes including `paper_account_cash_stale`,
`paper_account_position_stale`, `paper_permit_nonce_already_staged`,
`unreconciled_open_paper_orders` and
`signed_order_commission_missing`. The adapter reports those codes
without leaking sensitive account values. New tests assert that an
unapproved sandbox BUY blocks a reviewed sell batch, without consuming
the review nonce or staging any approved order.

The local simulator still lacks trusted broker reconciliation, an
independent time source and operational alert delivery; typed reason
codes are not a production kill-switch service.

## Challenged defects addressed

1. **Misleading Bayesian paper authorization (#3/#5):** heuristic
   `rfa.bayes` had advertised `status=paper_only,max_tilt=0.05` even though
   the proposed likelihoods were not empirically calibrated. It is now
   `research_only`, with zero authorized tilt and explicit denial of
   paper risk-on/broker permission. `rfa.answer` no longer turns raw
   newspaper sentiment into observed likelihood ratios. The Bayesian
   scorer ignores direct `news`/`llm`/`hypothesis` likelihood families
   despite forged `observed=true`. Invalid/NaN/Inf likelihoods and
   non-normalized priors are rejected.
2. **Implicit 16:00 local venue assumption (#4):** a recorded source-
   stamped venue schedule now defines the exchange close per session,
   rejects holidays and unknown/late-recorded calendars, and handles
   DST and shortened sessions. A separate 24×7 UTC crypto convention
   handles weekends. Strict NewsDB feature mode uses the actual close,
   excluding after-close headlines. A legacy 16:00 fallback is still
   present for old research callers and must not certify real PIT results.
3. **Unreconstructable snapshots (#7):** `rfa-replay` records a sealed
   directory with exact input/output JSON, optional archived binary
   input files, per-stage result SHA-256, runtime dependency versions
   and complete local application Python source-tree fingerprint.
   Verification requires a separately pinned manifest digest and reruns
   an allowlisted pure pipeline. Missing/modified files, code drift and
   output divergence fail closed. This covers only pure RFA stages,
   not full backtests or broker-fill state.
4. **Paper ledger timestamp and settlement integrity (#10):** every new
   order needs timezone-aware submission time, fills must occur after
   submission in nondecreasing order, reused fill IDs must have identical
   settlement economics, and legacy rows without submission time are
   quarantined instead of fabricated. Buy reservations and unsettled
   sell proceeds remain isolated in the simulation ledger.
5. **Independent halt-new-risk semantics (#6):** the operator-owned
   signed `PaperRiskLimits` now has a policy version and
   `halt_new_risk` state. Even a valid newly signed permit cannot
   override the halt. There is no operational authority yet to release
   real broker risk or perform automated forced sales.

## Issue acceptance review

| Issue | Challenger result | Next design and evidence |
|---|---|---|
| #3 Research-to-execution isolation | **Partial** | Reviewed research registry is now explicitly not a live feature set; `production_features()` fails closed, and independent paper release is sell-only with atomic signed staging. Still bind full transitive model/data artifacts and calibrated forecast proof into an external identity-authenticated deployment authority with revocation and an independent broker boundary |
| #4 PIT/bitemporal data | **Partial** | New atomic, idempotent provider-CSV vintage import and existing as-of query/calendar capability. Still must supply *actual* independently attested macro release vintages, adjusted security histories incl. delistings, official exchange/crypto calendars, verified original quotes and complete scenario replays |
| #5 Calibration | **Partial** | Historical independently labeled forecast ledger; nested rolling model selection, regime/event sample power, formal drift thresholds and multiplicity-adjusted OOS performance |
| #6 Tail risk/kill switch | **Partial** | Signed operator policy and paper halt exist; require independent liquidity/market data service, order-state reconciliation, alerts/cancel path and separately governed risk-reducing operations |
| #7 Manifest/replay | **Partial** | A sealed deterministic **subset** of stages exists; require full strategy and event-driven re-execution, external WORM signature, as-of source/model version recovery and cross-platform repeatability |
| #8 CLI façade/single truth | **Partial** | CLI research surfaces now reach canonical modules with 1:1 adapter tests; still reconcile semantic RFA/core regime models, typed public contracts and runtime call traces |
| #9 Net-of-cost OOS alpha | **Blocked** | Correct accounting/matched baselines are only synthetic screens; real PIT multi-regime repeated OOS, full spread/impact/tax costs and statistically reliable incremental gain remain unproven |
| #10 Realistic execution | **Partial/blocked** | Paper limits/fills, idempotent settlement ledger and atomic signed sell-only staging now exist. Require external human-key custody, observed L2/L3 or defensibly calibrated bar fills, T+1 venue calendars, partial-fill reconciliation and forward paper observation |
| #11 Reflexive HMM/DAG/latent factors | **Research only** | Preregister 6-state regimes and edge definitions, validate conditional transitions and gain proxies OOS against null/static models; do not substitute a Lean axiom or fox-sweep sizing heuristic for empirics |
| #12 Hardening/formal/operations | **Partial** | Typed operator monitoring, basic prompt-injection boundaries and property tests exist; implement official alert delivery, incident drill, rollback, dependency security, code type checking and optionally Lean proof of deterministic safety invariants |

## Evidence integrity limitations

The source files and test fixtures are not independently attested market
observations. SHA-256 detects ordinary mutation only when a digest is
separately pinned; a local administrator can replace both artifact and
unprotected manifest. An Ed25519 signature has value only with separately
protected private keys, public-key provisioning and revocation. A modeled
bar fill is not an exchange fill; a Brier-score lift on synthetic labels
does not validate a forecasting model; no CI test demonstrates profitability.

A release requires explicit human model-risk, data-provenance, security,
and operational approval, using real independent data and positive
risk-adjusted *net* economic evidence versus the strongest investible
benchmark. **Live-capital authorization is separately scoped and cannot
be granted by closing this epic.**

See the current [architecture and capability matrix](EPIC_2_ARCHITECTURE_STATUS.md)
and [challenger pass 4](EPIC_2_PASS_4.md).
