# EPIC #2 — independent challenger gate review

**Review posture:** adversarial principal quant architect. The author of the
implementation is not permitted to declare the epic production-ready merely
because unit tests pass. Evaluate observed implementation, actual CLI/runtime
reachability, adversarial failure modes, as-of evidence, deployment semantics,
cost realism and matched out-of-sample economic results.

**Current release verdict: BLOCKED for live capital; research/paper simulation
only.** GitHub Epic #2 and its child issues #3–#12 remain OPEN. Draft PR #1
is unmerged. Passing synthetic tests is NOT proof of predictive calibration,
alpha or broker safety.

New subsequent adversarial pass: [Challenger Review Pass 3](EPIC_2_PASS_3.md)
covers self-financing backtest corrections, bounded shorts, Ed25519 paper-only
release, append-only numeric vintages and residual source/trust blockers.

## Implementation review by issue

| Issue | Current status | Verified improvement on draft branch | Unresolved challenger blockers |
|---|---|---|---|
| #3 Research/execution separation | PARTIAL | Bayesian hypothetical observations excluded from posterior, alpha-tagged experimental position proposals blocked by final gate, report and strategy fingerprints validated before promotion; paper execution explicitly disallows broker writes | No trusted runtime authorization service, tamper-resistant approval signatures, full dependency graph/config fingerprint, or enforced allowlist at a real broker adapter. A caller can omit/lie about signal_source. Registry still has misleading 'promoted/live feature' nomenclature. |
| #4 Bitemporal PIT data | PARTIAL | Historical publication/fetched/recorded cutoffs, append-only news_event_revisions, nonretroactive migration, per-session PIT news factor and adversarial late-event/revision tests | Source-fetched timestamps are still upstream claims; no signed feed, FRED release vintages, full corporate-action/delisting history, exchange holiday/early-close-aware cutoff engine, or scalable revision-indexed feature view. 16:00 NY assumption must not be reused for BTC. |
| #5 Calibrated probabilities | PARTIAL | Research-only chronological Platt fit; Brier/log loss, exact Murphy decomposition and ECE; test-fold Brier skill vs training base rate and low-sample fail-closed status; rfa-calibrate | One holdout is insufficient to promote. No nested rolling calibration, pre-registered event labels from the actual prediction ledger, independence/multiplicity adjustment, per-regime minimum skill, model drift alert, or independent proof for an alpha-eligible probability. |
| #6 Risk and kill switches | PARTIAL | Corrected tax/sell LP; hard bounds in optimizer; final empirical CVaR recomputed via canonical risk engine; hard constraints rechecked even when status forged; research alpha blocked by default signal tag | No complete drawdown-probability optimizer, robust dynamic liquidity/stress covariance tail model, independently sourced kill-switch metrics, uncertainty-driven sizing, order/portfolio state reconcile or trusted model identity. Existing final gate remains a RESEARCH decision, not live permission. |
| #7 Reproducible audit | PARTIAL | File-sha256 run manifests, research backtest provenance, hash-linked append-only local SQLite decision audit, report/code hashes | No immutable external custody/WORM attestation, full repository + dependency/config/model artifact binding, deterministic restoration of exact as-of market data and fills, or full replay/incident operational workflow. |
| #8 CLI/reflexive interface | PARTIAL | Thin rfa-backtest/calibrate/forecast/manifest/research adapters use canonical research modules, source-level wiring audit in CI; rfa-research is read-only | CLI and core still have distinct regime and Bayesian semantics; no exhaustive runtime trace or common typed public contracts; per-module reachability not actual invocation. |
| #9 Net-of-cost OOS alpha | BLOCKED | Cost-aware vectorized research, anchored held-position timing correction, win/loss and B0–B2 research engines, report input manifests | No matched real PIT asset universe and adjusted prices, empirically calibrated spread/impact/tax costs, paired OOS intervals/CI across all candidates, or proven positive after-cost incremental results. Unverified Nov 3–9 trade/loss anecdotes cannot be test oracles. |
| #10 Realistic event-driven fills | BLOCKED | Nautilus exists as research integration and paper-only limit-level plan supports independent execution gate | Nautilus still uses market orders + post-hoc bps and optional install, not real observed L2/L3 or validated impact/queue/latency, partial-fill idempotent paper ledger, and independently checked order-funding/fill reconciliation. |
| #11 Reflexive dynamics | BLOCKED | Explicit research isolation for latent factors; future-regime-label leak corrected; optional empirical regime mixtures exposed | No validated six-state HMM, dynamic causal edge identification, proven ODE, uncertainty-set causal falsifiers or incremental OOS economic value. This is scientific research, not a prerequisite to fix safety defects. |
| #12 Operations/security/formal | BLOCKED | Existing unit/integration tests and basic news source/dedup contract; new adverse data/constraint/authorization tests | No end-to-end prompt-injection red-team, durable config schemas and versioned limits, operator observability/alerts, paper order recovery, or Lean proof set for selected deterministic invariants. |

## Critical challenger objections to the implemented code

1. **A code fingerprint is not a trusted promotion authority.**
   The candidate registry hashes the callable source and report bytes. It does
   not currently hash every transitive imported model/calibration dependency,
   or authenticate who modified the candidate registry and approval store.
   An attacker with filesystem write access can manipulate multiple artifacts
   together. Do not connect brokerage writes to this registry directly.
2. **Historical news is partially bitemporal, not wholly PIT.**
   The revised NewsDB records actual system ingestion, but imported legacy
   rows are intentionally not backdated. Its per-session as-of factor uses
   16:00 New York as a *reference* equity session cutoff. This can be wrong
   on exchange early closes and for 24/7 assets. News versions alone cannot
   establish point-in-time FRED, corporate actions or vendor price history.
3. **The new calibration is not calibrated alpha for capital.**
   It fits Platt parameters once on historical, time-eligible labels and tests
   on a later holdout. The scores and event outcomes may be self-reported
   without immutable labels. A Brier skill >0 on one sample is NOT robust
   evidence of a deployable regime-conditioned forecast. It reports
   broker_execution_allowed=False by design.
4. **Final gating must not trust document-declared status.**
   The gate now recomputes portfolio constraints and CVaR, and blocks
   recognized unapproved research-alpha sources. However callers still
   control the signal_source identifier. Production requires an
   independently authenticated decision provenance and authorization service,
   not a field supplied by a document or LLM.
5. **A content hash is not a backtest replication.**
   Backtest input file digests detect mutation, but do not certify whether
   inputs were survivorship-free adjusted vintages, whether trade fills were
   possible, or whether the same environment can reproduce every report.
6. **No claim about November 4–5 trading losses is evidenced.**
   Reconstruct with broker fills, as-of data, market-calendar timestamps and
   logged strategy decisions before declaring a missed trade or realized loss.

## Verified improvements and negative tests

- Late-ingested news cannot appear before its actual recorded_at.
- Old news sentiment versions are returned for historical as-of cutoffs after
  a later sentiment update; old data migration is not silently backdated.
- Historical news factor for earlier trading sessions uses the earlier
  revision, not the latest state retroactively.
- Future-only regime states do not enter an earlier win/loss return pool.
- Human approval does not override failed quantitative gates; report/strategy
  source mutation is rejected.
- Forged proposal constraint_status cannot bypass cash floor; experimental
  LLM alpha is blocked by the research decision gate.
- All research CLI outputs explicitly deny brokerage execution; run manifests
  detect changed input files; audit chain detects local row edits.

## Mandatory next design choices and acceptance evidence

1. **Build one evidence-provenance authority.** Dataset vintage, market
   calendar, label, model code and calibrated forecast version must be bound
   to an immutable externally verifiable manifest and to the promotion case.
2. **Redesign research promotion as staged permission.** Separate
   'passed research test', 'approved for paper trial', and 'approved by
   brokerage operational risk'. Do NOT infer a live permission from
   Candidate.status='promoted' or a Boolean in an RFA JSON document.
3. **Implement a trusted kill-switch service.** Independently calculate data
   freshness, liquidity/participation, correlation/stress dependence and
   risk budgets at the order boundary; halt new risk without blocking
   explicitly governed risk-reducing orders.
4. **Require matched as-of OOS and paper fill economics** before any performance
   promotion: simple baselines, calibrated market impact, corporate actions,
   taxes, multiple-testing control and uncertainty intervals.
5. **Add layered challenger signoff to CI and operations.** Unit/property
   invariants, timestamp leakage tests, full CLI integration replay,
   event-driven paper fill reconciliation and incident/rollback drills.
6. **Keep new HMM/DAG/ODE/Kelly variants in research** until they outperform
   simple and conservative baselines under the same economic assumptions.

## What counts as completing the epic

All ten issues must meet their concrete acceptance criteria with reproducible
evidence and independent approvals, and a separate explicit release decision
must be made. **Until then, the correct issue state is OPEN.** The immediate
engineering next steps are #4 full data vintages and #7 externally attested
replay, followed by #3 / #6 trusted permission and risk service, then #5
rolling calibration and #9 / #10 real OOS/paper-economics tests.
