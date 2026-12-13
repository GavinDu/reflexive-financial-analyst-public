# RFA layered quantitative architecture — design and delivery contract

> **Ported to main on 2026-12-13 (epic #72).** This is the design as written on
> 2026-11-25 on `docs/rfa-layered-quant-architecture-20261125`. Version pins and
> test counts quoted below are historical. The current pins live in
> `pyproject.toml` (NautilusTrader 2.0.0rc10, CPython `>=3.13,<3.14`), and they
> win wherever this text differs.


**Date:** 2026-11-25. **Status:** accepted direction for engineering planning; proposed implementation, not evidence of trading profitability, production readiness or permission to trade. **Scope:** unified successor portfolio. On 2026-11-25 the user explicitly authorized retiring legacy epics #2 and #538 after preserving and migrating all open work; see Section 10 for authoritative ownership. Original issue evidence, acceptance, real dependencies and approval requirements remain unchanged.

## 1. Decision and current evidence

Use one RFA-owned investment intelligence core, three layers, two specialized simulators and one independent mathematical/accounting validator:
- pandas/NumPy (Arrow/Parquet where justified): data, features, analysis and reproducible reporting; not a competing execution engine.
- VectorBT: offline, high-throughput screening, cost-aware parameter exploration and robustness. Never a live broker or order authority.
- NautilusTrader: event-driven validation, eventual shadow/paper/live adapter only after separate approval. Never the default exhaustive sweep.
- Existing canonical RFA backtester: transparent mathematical reference and independent accounting/invariant oracle; not a source of market truth and not a third production execution implementation.

At draft PR #691 head `69d6d675b0187255f086beca6e1cca79dc1869a3` (tree `aa43a337e6a1bb413658e57b99861cab9279e288`), the Replit status report verified 362/362 tracked blobs and recorded CPython 3.13.5 strict pytest 1,804 pass, Ruff 474 findings (480 prior), pip check pass, actual VectorBT 1.2.1 and NautilusTrader 2.0.0rc9 execution, 70-session comparison and native account reconciliation. Cold-cache pgmpy import passed on a copy differing by a documentation blob. A 248-share simulated SPY fill at $101, $12.52 commission, $74,939.48 cash implies $99,987.48 marked NAV; not independently emitted NAV. Explicit assumed volume 1,000,000 is modeled, not observed liquidity. Missing/unknown and zero volume were non-executable. No vendor PIT, settlement, parity, broker or production attestation. Receipt's source base label is parent; source match checked separately. This historical report is not a new test run. The v2 dependency is prerelease; current pins and exact CPython 3.13.5 remain until separately reviewed.

Inspected source: `reflexive/research/engine_comparison.py`, `vectorbt_engine.py`, `docs/RFA_NAUTILUS_V2_MIGRATION.md` at that commit. Existing comparison isolates price/target frames, checks matched sessions and NAV/return arithmetic, compares session weights, fees and turnover, explicitly denies parity/promotion. VectorBT schedules targets one observed bar later with next-close price, target-percent, shared cash and fees; it currently uses zero slippage. Nautilus models daily L1 OHLC, submits on next observed bar callback after bar path, rejects unsupported multi-execution and incomplete orders. No real exchange queue or settlement cycle. Preserve these existing next-close regression semantics until intentionally versioned. Correct the stale Python 3.12 adapter diagnostic when relevant; no additional runtime matrix.

## 2. Architecture and ownership

```mermaid
flowchart TD
 D[Immutable PIT market/news/macro data and features] --> S[RFA strategy specification and decision core]
 S --> V[VectorBT screening and walk-forward]
 V --> F[Frozen candidate manifest]
 F --> N[Nautilus event-driven validation]
 S --> C[Canonical mathematical reference]
 N --> R[Independent accounting and order reconciliation]
 V --> R
 C --> R
 R --> Q[Quant challenger and separate promotion gates]
 Q --> P[Authorized shadow/paper]
 P --> L[Separately authorized controlled live]
 R --> X[Execution evidence for future research]
 X --> S
```

RFA owns reflexivity, beliefs, regimes, alpha, portfolio construction, sizing and risk. One pure deterministic decision implementation (state + as-of observations + config -> intent + reason); adapters translate native events and state without silently changing strategy logic. Shared state-dependent decision function may receive different *actual* engine states; record and attribute divergences, do not force identical later signals when state differs. Research-only default; no adapter or report grants authorization. Keep CLI thin and reuse existing APIs. Preserve original #2 boundaries and existing PIT, calibration, OOS, risk and audit workstreams (#3–#12, #25–#27). Introduce new functionality incrementally, not mass file moves.

## 3. Versioned contracts and data clocks

| Contract | Requirements |
| --- | --- |
| MarketDataContract | instrument/venue/currency, calendar/session, raw/adjusted lineage, vendor source IDs, event time, first-known time, revision, publication/receipt clocks, units, missingness, raw-byte and normalized-schema hash; authorized point-in-time source separate from synthetic fixture |
| StrategySpec | immutable version, alpha/regime/reflexive rules, deterministic signal function and state schema, feature availability, parameter and random seed manifest |
| PortfolioSpec | target weights or quantities, sizing/rounding, currency/cash, leverage, constraints and position state |
| RiskPolicy | concentration, gross/net exposure, leverage, drawdown, liquidity, stale-data, halt-new-risk vs de-risk, decision reasons, independent enforcement |
| ExecutionPolicy | versioned order types, time-in-force, submission, eligibility, next-open/next-close or other actionable event, cancellation, latency, price/lot precision |
| CostModel | units and basis, fee/tier/currency, spread, impact, slippage, borrow/funding/tax where applicable, explicit exclusions and source/calibration provenance |
| OrderIntent | stable run/strategy/config/decision/intent IDs, intended time, instrument, side, quantity, reference price, sizing/risk reasons |
| ExecutionReceipt | original order events, fill IDs, quantities, price, fees/currency, timestamps, source, simulation vs observed, no invented fields |
| ReconciliationReport | coverage, matching, independent ledger and residuals, attribution, evidence flags, no broker or promotion authority |

Manifest binds code commit/tree, data raw and canonical hashes, source/schema/clock versions, calendar, strategy/config/risk/cost policy versions, engine and dependency versions, environment and RNG, date range, universe, starting cash and precision. Stable content hashes, deterministic serialization and adversarial missing/forged metadata tests. Separate data content identity from vendor truth. Freeze inputs for each run; no unobserved days silently inserted. EOD equity and 24/7 asset clocks differ. Corporate actions, dividends, delistings, survivorship, vintage revisions, FX and costs need explicit semantics; unknown is not zero.

Timing: event occurrence <= data availability <= decision <= submission <= order eligibility <= fill, with sequence IDs for equal timestamp events, nanosecond precision and exchange/session mapping. Distinguish known-at from event time, reject late revisions in old as-of decisions. Closed-bar signal must not fill at the same observed triggering close unless a separately proven pre-close policy has the requisite information. Next-open is an explicit optional execution policy, not universal; use actual open/eligible event or resting prior order, never backdate a completed OHLC bar. Preserve next-close regression baseline. Test sparse signals, overnight gaps, missing sessions, DST, halts, duplicate timestamps and future data mutation invariance. Event dispatch does not by itself prevent leakage in upstream features.

## 4. Two validation modes

**A — controlled equivalence:** deterministic fixtures with identical input/clock, fixed intent quantities (or identical explicitly tested sizing), starting cash/currency, mark convention, fill event/price, commission, lot/precision, available capacity, risk, order sequencing and no stochastic microstructure. Independent hand-calculated cash/quantity/fee/NAV oracle; match each intent, actual order/fill and per-session ledger to expected values. Declare tolerances before testing based on currency minor units, native price/lot precision and float error (not arbitrary PnL tolerance); do not coerce output to match, compare exact sessions and reject missing/duplicate events. Negative and boundary tests prove the harness fails on off-by-one timing, fee sign/rounding, reordered IDs, fabricated fills, cash errors, missing sessions. Real pinned engines required for native claims; no canonical fallback. Numerical agreement under this profile is desirable, not suspicious.

**B — execution realism:** keep decision contract and dataset lineage fixed; selectively introduce different realistic assumptions: spread, latency, lot rounding, cash/settlement, participation, partial fills, cancellation/rejection, book/queue/impact where input fidelity supports them, stateful risk. Measure and explain divergence rather than force equality. VectorBT supports modeled order constraints/stateful simulation but not a real exchange queue; verify actual pinned API before enabling. Nautilus's realism is data/model dependent and cannot guarantee live fills. L1/OHLC cannot prove L2/L3 queue or observed spread. Unknown liquidity fail closed or explicit non-authorizing assumption; no fake fills. Sharpe order is not guaranteed. Remaining differences can be implementation defects, not automatically microstructure.

## 5. Normalized ledger and trade matching

Use three linked tables, not a single flattened trade row:
- Intent: run_id, strategy_id, config_id, engine, decision_id, intent_id, instrument, venue, side, intended_ts, eligible_ts, intended_price/reference basis, qty_intended, risk reason.
- Order events: client_order_id, parent_intent_id, venue_order_id (nullable if absent), event_id, event_seq, type (submit/accept/reject/deny/cancel/replace/expire), event_ts, known_ts, requested qty, type/TIF, status and reason, retry lineage.
- Fill: fill_id, parent_order_id, event_seq, fill_ts, known_ts, fill_price, qty_filled, fee, fee currency, liquidity role if available, reference price, source receipt, simulated/observed flag, market context (bid/ask/volume when available).
- Separate snapshots: independently sourced cash, positions, realized/unrealized PnL, marks, fees, settlement/receivables, NAV and account identifier. Preserve native raw reports; reconstruct with independent arithmetic and compare to native reports without calling reconstructed marks independently emitted native NAV.

Deterministic intent IDs first; one-to-many orders and fills, many-to-one aggregation only for reporting, stable event IDs, duplicate and out-of-order handling; preserve zero-fill, failed and unfilled orders and missing counterparts. Explicit coverage including unsupported/missing fields; time/side/qty fallback only with ambiguity detection, not proof of identity. No fabricated ACK, fill, latency or quote. Fill quantities never exceed order remaining. Terminal state, fee and cash/position consistency; separate trade date from actual modeled settlement. Native v2 final-order report is not a subfill ledger.

## 6. Attribution and research metrics

Run matched baseline and sequential counterfactual experiments: timing -> sizing/rounding -> spread/impact -> fees -> liquidity/partial/missed fills -> risk/state -> settlement where supported; fixed versioned ordering, interaction effects and residuals. Use common marks and horizons, cash/FX conventions, external flows and reference prices. Never label all remaining gap microstructure or alpha decay. Explain opportunity cost of unfilled quantity, retain sign, include favorable execution. Signed slippage bps = side sign * (fill - reference)/reference * 10,000 (buy +1, sell -1); mark reference basis and compare quantity-weighted distribution, not infer spread without quotes. Report gross/net PnL and equity, Sharpe/Sortino (frequency/risk-free explicit), CAGR, max drawdown/duration, correlation (diagnostic only), order/intent match rate and unmatched categories, timing lag, qty-weighted fill rate, partial/rejection/cancel rates, latency and effective spread where observable, fees, turnover, cost drag, break-even cost, gross/net exposure, leverage, concentration, time in market, realized vol, VaR/ES where meaningful, capacity vs participation and capital, OOS uncertainty and regime robustness. One-way traded notional/average capital times one-way cost rate; distinguish round trips; avoid double counting spread and slippage. Break-even cost is modeled zero net expectancy (or explicitly defined metric), not universal Sharpe rule. For nonpositive gross PnL alpha retention ratio is undefined/not useful. Report unexplained residual; account equation checked within declared precision.

## 7. Screening and promotion

VectorBT broad search on training windows, frozen parameters/shortlist, chronological purged/embargoed folds where label overlap requires, untouched test periods, trial-count/multiple-comparison accounting, realistic cost/participation stress and simple practical baselines, paired uncertainty and regime sensitivity; no tuning on held-out performance. Route only shortlisted frozen candidates to native validation; continuous account across fold boundaries where prescribed; distinguish model validation from actual investment performance. Use common core functions and independent accounting. Native v2 RC production suitability, broker adapter compatibility, stability and recovery require separate review; no automatic switch or deployment.

Gate matrix:
- Software: exact-head CPython 3.13.5, compile, strict warnings-as-errors, real native dependencies, full pytest no hidden skips, Ruff zero target with reviewed semantic changes; source/temp isolation (no shared hard links), hash-pinned dependency repair, pip check and cold-cache import, artifacts and reproducibility. Preserve #690/#691 integration policy.
- Controlled equivalence: all declared deterministic fixtures pass, all required inputs/intent IDs accounted for, zero unexplained accounting residual beyond declared precision; adversarial tests reject false claims.
- Realistic research: report all model assumptions and unsupported features, explained differences, cost/capacity/risk stress, robust net OOS expectancy vs baselines with uncertainty; thresholds preregistered per strategy and approved, not selected after test. 90% matching, 0.95 correlation and 30% gross-PnL erosion are illustrative investigation triggers ONLY, not universal pass thresholds or causal diagnoses.
- Paper/shadow: authorized original evidence (#25/#26) or explicit unavailable/blocked state, independent broker/custody reconciliation, monitoring, dry-run/restart/idempotency, stale data, kill switch, rollback; no risk-increasing paper activity without separate authorization.
- Live: external independent human model/risk/security/operations go/no-go (#27) bound to exact artifacts, separate explicit live-capital authorization, limits, expiry/revocation; model/test reports, assistant review and GitHub merge do not confer it. All new fixtures and planned work default research-only.

## 8. Delivery roadmap and independence rule

0. Integration epic #727: reconcile outstanding original PR #1 and #690/#691 integration; reviewed lint batches (I001/F401 218; UP017/ISC004 51; TRY004/PLW1510 81; other 124), no blind unused-export or subprocess fixes. Maintain exact-head Free Agent Model-only Replit RFA E2E Testing, CPython 3.13.5; if free mode unavailable stop, no paid model/upgrade or surprise costs. Monitor detailed pipeline receipts and ChatGPT-owned fixes, see #678; branch reconciliation #677 (goal at most five active feature branches, no loss). Existing external evidence and approval gates remain open until independently satisfied.
1. Unified contracts (#694), core investment intelligence (#725) and portfolio risk/tax (#726): shared pure decision, versioned clock/data/config schemas, provenance, calibrated model science and independent risk validation. Reuse #4/#7/#8/#6, do not fork competing APIs. Independent work can proceed in parallel with stage 0.
2. Controlled parity: next-close baseline and independent next-open/eligible-event fixture, precision oracle, deterministic repeat and negative controls.
3. Execution evidence and attribution: intent/order/fill tables, matching, independent accounting, counterfactual attribution.
4. VectorBT screening: cost-aware sweep, walk-forward selection, shortlist manifests, performance/capacity profiling; reuse #9.
5. Nautilus validation: explicit market liquidity, latency/cost, individual fill/lifecycle, risk and settlement models with source-dependent fidelity; reuse #10/#205/#455, no claims beyond data.
6. Reflexive feedback: versioned future-only execution observations into capacity and regime-aware research, OOS falsification versus baseline; reuse #11.
7. Shadow/paper/live readiness: operational/recovery and approval controls; reuse #3/#12/#26/#27; human gates never closed by synthetic evidence.

Order is recommended integration sequencing, not a chain of blocked engineering tickets. Each new atom must be implementable and testable independently from the same reconciled baseline using explicit local fixture contracts or interfaces; no sibling issue must merge first for its narrow acceptance. Integrate production paths separately after interfaces are reviewed; do not duplicate implementations or create parallel competing authorities. Legacy open issue ownership is reassigned under Section 10; closed historical evidence remains archived at its original issue IDs. External source access and live approval are genuine non-code dependencies and must remain blocked if unavailable. Each atom specifies scope, exclusions, observable acceptance, test fixture and adversarial negative cases, related existing issue, no artificial sibling dependency, and a principal quant challenger review with supported/unsupported conclusions. Close verified narrow work independently where repository policy permits; distinguish engineering completion from merge and release readiness. Use a small number of shared integration branches, never one branch per ticket by default.

## 9. Incremental target layout (not a mass move)

```text
reflexive/
  data/{contracts,point_in_time,snapshots}/
  strategy/{reflexivity,alpha,regime,specification}/
  portfolio/{allocation,sizing,risk}/
  research/{canonical,vectorbt,optimization,walk_forward}/
  execution/{contracts,nautilus,cost_models,order_lifecycle}/
  validation/{accounting,controlled_parity,trade_matching,execution_attribution,quant_challenger}/
  operations/{monitoring,reconciliation,promotion}/
```

Existing module paths remain supported; choose actual boundaries by source inspection, avoid duplicating the original backtest, risk, PIT, CLI or paper ledger implementation. Each atomic PR must demonstrate exact source and test evidence, adversarial review and safe integration or document blockers/design alternatives.

**Outcome:** cost-aware alpha discovery, execution-adjusted performance and reproducible research-to-live lifecycle, not artificial three-engine equality.


## 10. Authoritative GitHub delivery index — legacy epic migration

User-approved reorganization, 2026-11-25. All 44 previously open legacy work items were read, classified and reassigned in place with original issue IDs, acceptance, comments, linked PRs, evidence and status preserved. #2 and #538 are superseded as active epic owners, not certified completed. Their historical bodies and completed child tickets remain as archival evidence. In particular, source-only closed tickets with unmerged PRs remain a zero-loss integration obligation in #727/#677. No new broker, paper or live authority.

| Integration stage | Active epic | Focus | New design atoms | Migrated open legacy issues |
| --- | --- | --- | --- | --- |
| 0 | #727 | Integration, Python 3.13 and exact-head release engineering | — | #196, #199, #209, #677, #678, #692 |
| 1 | #694 | Unified strategy, data and execution contracts | #701–#704 | #4, #7, #8, #25 |
| 1 | #725 | Core investment intelligence, calibration and latent-factor integrity | — | #5, #11, #177, #191, #192, #213, #215, #249, #289, #317, #320, #321 |
| 1 | #726 | Portfolio construction, independent risk and tax integrity | — | #6, #17, #217, #223, #225, #227 |
| 2 | #695 | Controlled equivalence and independent canonical accounting | #705–#707 | #203 |
| 3 | #696 | Order/fill evidence, reconciliation, attribution | #708–#711 | #26, #205, #207 |
| 4 | #697 | VectorBT screening and robust OOS selection | #712–#714 | #9, #194, #197, #221 |
| 5 | #698 | Nautilus event-driven execution realism | #715–#718 | #10, #455 |
| 6 | #699 | Reflexive execution feedback and capacity intelligence | #719–#721 | — |
| 7 | #700 | Operational readiness and evidence-bound promotion | #722–#724 | #3, #12, #13, #24, #27, #201 |

Totals: 10 active epics, 24 newly created design atoms and 44 migrated legacy work items (68 tracked open work items at migration). Original parent workstreams #3–#12 remain open; their existing child relationships and substantive acceptance survive the new primary epic assignment. #25 (original vendor PIT), #26 (original broker/custody) and #27 (independent human go/no-go) remain external evidence gates, not engineering fixtures. #194 retains its actual dependency on #191/#192. Old v1-specific #205/#692 are not automatically closed or claimed fixed by the v2 RC; assess applicability and zero-loss migration in #696/#727. #677 has an oversized historical body; new ownership is in title and migration comment, body kept verbatim. All other migrated issue bodies have an authoritative current-owner preamble and preserved original body. Native GitHub sub-issue metadata is unavailable through the connector; reciprocal Markdown issue references/checklists implement ownership.

Recommended work: stage 0 #677/#678/#199/#196/#209/#692 and #722 in parallel with stage 1 fixture-based work; prioritize #4/#7/#25 source integrity, #701–#704 contracts, #5 calibration and #6/#17 risk invariants. Stage 2 #203/#705–#707 and #715 actionable native replay; stage 3 #708–#711 and legacy #205/#207; stage 4 #9/#194/#197/#221 and #712–#714; stage 5 #10/#455 and #716–#718; stage 6 #719–#721; stage 7 #3/#12/#13/#24/#201/#27 and #723/#724. Existing scientific and tax issues progress in independent fixtures at stage 1 without awaiting all new architecture. Sequence is integration guidance, not blanket sibling dependencies. Preserve real implementation and external evidence dependencies.

Release engineering owns PR #1/#690/#691, original #2 final capability matrix and remaining Ruff findings, exact-head Free Agent-only Replit and zero-loss branch consolidation. Operational #700 owns separate approval and readiness, not merge authorization by itself. No claim that old requirements are implemented solely by closing superseded epic containers. Keep all historical closed-ticket evidence and unmerged PR inventory accessible.
