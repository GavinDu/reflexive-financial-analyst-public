# EPIC #2 — Challenger Review Pass 4

**Review method:** adversarial quant architecture and implementation review,
with verified CI regressions and code-path checks. The reviewer is the
assistant taking a separate adversarial pass; this is **not** independent
external institutional audit or compliance approval.

**Date:** November 11, 2026 (US Eastern). **Verdict: REJECT LIVE PRODUCTION.**
Epic #2 and issues #3–#12 remain open; PR #1 stays draft and unmerged.

## Newly found P0 defect: promoted feature cache was not reverified

The initial promotion function checked the test report, source fingerprint,
quantitative gates and human decision at approval time. However the daily
loop reads `Registry.promoted_features()` later. That function previously
selected any candidate with mutable `status='promoted'`, with NO
verification that the implementation, parameters or original report were
unchanged after approval. A changed model could be advertised as approved.

**Correction:** the registry now verifies exact safe report path, checksum,
function source fingerprint, immutable candidate-spec fingerprint and all
quantitative gates on EVERY promoted-feature read, and before requesting or
recording approval. It rejects path-traversal candidate identifiers.
Adversarial tests mutate the source, candidate params and report. The
daily briefing fails closed for invalid promoted evidence.

**Remaining problem:** source fingerprinting only covers the strategy
function body, not transitive imports, interpreter/container dependencies,
scenario generator, labeled data, permissions or the entire artifact graph.
A local registry can be modified by an administrator. A true live deployment
requires a signed full reproducible artifact, trust anchor and revocation
protocol, with a broker-facing execution permission boundary.

## New functionality implemented since Pass 3

- **P0 contract testing**: static audit prevents direct known broker SDK
  imports/order-submission methods in RFA; property-like NAV conservation,
  trade scheduling, bounded gross exposure and no-cost zero-move tests.
- **P1/P2 durable paper ledger**: atomic SQLite cash/long holdings,
  buy-notional and sell-quantity reservations, partial fills, cancellation,
  explicit unsettled proceeds, account reopening and idempotent fills.
  The challenger exposed missing order submission timestamps and duplicate
  fill IDs that accepted altered settlement dates. The ledger now requires
  a timezone-aware submission instant, rejects fills earlier than the
  submitted order or earlier than previous fills for that order, and
  rejects changed settlement terms for a reused fill ID. Legacy order
  rows without original submission timestamps are quarantined, never
  fabricated/backdated. No broker SDK or live trades.
- **P1 RFA paper ledger adapter**: thin `rfa-paper-ledger` CLI for replay and
  simulation only; never accepts a real broker order or returns live permission.
- **P1 research backtest economics**: value-weight self-financing accounting,
  long/short collateral limits, scheduled trades, gross exposure and
  cash interest; realistic impact/tax/lending inputs still missing.
- **P1 bar fills**: quote-timestamp checks, modeled limit feasibility,
  volume participation, synthetic square-root impact and partial fills;
  these estimates are **not** observations of queue priority or actual fills.
- **P2 monitoring**: policy-versioned typed alert conditions for stale inputs,
  CVaR breaches, high concentration/correlation, liquidity discontinuity,
  Bayesian calibration evidence and uncertainty-set stagnation. Advisory only.

## Issue-by-issue challenger verdict

| Issue | Current verdict | Next design and evidence required |
|---|---|---|
| #3 Authorization | PARTIAL | Source-reverified research registry and signed/one-use paper permit exist. Create external identity-bound reviewer signoff, transitive artifact hash graph, revocation, KMS/HSM and independently checked broker-side permit. |
| #4 Bitemporal PIT | PARTIAL | Append-only news + numeric vintages and historical as-of frames; a new explicit source-stamped venue session calendar now rejects unrecorded schedules, holidays/missing dates and future closes, handles NY DST and early closes and specifies a distinct 24/7 UTC crypto bar clock. Strict calendar-aware news factors exclude after-close half-day headlines. Still need licensed official exchange schedules, real FRED/ALFRED vintages, prices/corporate actions/delistings and source attestation. |
| #5 Calibration | PARTIAL | Rolling Platt/Brier and regime coverage added. Challenger found `rfa.bayes` still labeling heuristic posterior `paper_only` with a nonzero `max_tilt`, and `rfa.answer` converting untrusted headline sentiment to `observed=True` likelihoods. Both are now fail-closed: raw news/LLM likelihood families do not alter posterior, heuristic output is research-only with zero authorized tilt, and NaN/nonfinite likelihoods/invalid priors are rejected. Need independently timestamped outcome ledger, nested per-model selection, multiplicity control and forward drift. |
| #6 Risk | PARTIAL | Final-policy/CVaR rechecks and paper independent concentration/correlation/liquidity checks. A separately versioned operator policy now has a signed one-use permit binding and an explicit halt-new-risk switch; the latter blocks even freshly signed paper-risk proposals. Still need independently sourced risk measurements, supervised kill-switch delivery/revocation, an explicitly reviewed risk-reduction path and broker-facing enforcement. |
| #7 Audit/replay | PARTIAL | Local revision/audit history plus a new content-addressed sealed replay now archives source attachments, stage hashes and output, pins Python/package + implementation tree versions, and re-executes only pure allowlisted RFA stages. Verify rejects code/data/output mutations and requires an expected hash pinned separately. Still needs signed external WORM custody, full strategy/model/fill replay, market timestamp attestation and cross-environment reproducibility. |
| #8 CLI architecture | PARTIAL | Canonical RFA research adapters and import audit; no universal semantic regime mapping or runtime call-graph/typed contract reconciliation. |
| #9 OOS profitability | BLOCKED | Self-financing and matched baseline screens are implemented, but no real PIT/data-vintage matched after-cost gains or credible CI; idealized fills/taxes still understate uncertainty. |
| #10 Execution | PARTIAL/BLOCKED | Bar-impact reference and durable paper ledger exist, but neither is calibrated to broker/L2/L3, settlement calendars, auction opens or actual market impact; no integrated signed authorization-to-ledger reconciliation / operational pilot. |
| #11 Dynamic regimes & causal graph | RESEARCH ONLY | Build and validate HMM/edge drift only after baselines with preregistered regimes and falsification. Formal ODE or fox-sweep position scaling is unproven and must not be declared production. |
| #12 Operations | PARTIAL | Typed monitoring and negative broker SDK checks; need real alerts/kill switches, incident on-call drills, prompt injection and dependency security, secret custody and CI type check. |

## Deterministic replay addition (#7)

A local replay archive holds the input RFA JSON document, exact outputs,
optional binary data snapshots and a manifest pinned to a checksum of the
RFA/reflexive/data_loader source tree, dependency versions and per-stage
output hashes. The `rfa-replay` CLI can record a sealed bundle or verify it
against a separately supplied manifest SHA-256, re-running a strictly
allowlisted pure pipeline (`constrain`, `gate`, `execution_gate`, `brief`).

Adversarial tests reject changed archived files, forged manifest contents,
changed dependency or source hashes, unregistered stages and simulated
live-trading permission flags. The archive is LOCAL and its code list is
deliberately narrower than the full research/allocator/event-driven pipeline.
It demonstrates deterministic program behavior, not verified market-data
vintages or a secure external audit ledger. No live broker authorization.

## Venue cutoffs and half-day leakage (#4)

The new `data_loader.market_calendar.VenueCalendar` requires an explicit,
source-stamped schedule per equity/Treasury/FX venue, tracks schedule receipt
time, converts venue local times via IANA timezones and rejects missing or
closed sessions and close timestamps not known by the decision instant.
The separate `CRYPTO_UTC` convention models 24/7 daily bars, including
weekends. NewsDB factor extraction supports a strict calendar mode; it
refuses timezone-naive daily bars with no calendar and excludes events
first known after an early close. A small fixture covers DST spring-forward,
synthetic Thanksgiving closure and shortened Friday session.

The fixture is NOT licensed exchange history. Real production as-of
feature pipelines must use independently sourced and attested calendars;
the existing legacy 16:00 NY fallback remains compatibility-only.

## P0 challenger fix: no paper-risk authority from heuristic Bayes (#3/#5)

The uncalibrated Bayesian hypothesis evaluator previously emitted
`tradeability.status=paper_only` with `max_tilt=0.05`. Although the main
portfolio gate did not automatically consume that field, it falsely implied
paper position sizing was supported by this research posterior.
The evaluator now always returns `research_only`, `max_tilt=0`,
`paper_risk_on_allowed=False` and `broker_execution_allowed=False`.

In addition, `rfa.answer` no longer upgrades a headline's unvalidated
sentiment to `observed=True` with a heuristic likelihood ratio. The
Bayesian update ignores raw `news`/`llm`/`hypothesis` families even if
a caller forges `observed=True`; future calibrated sources require a
separately authenticated evidence family. Priors and likelihoods now reject
nonfinite data. Adversarial article text cannot rewrite policy or grant
a trade through these APIs. This is not a general LLM prompt-injection
proof or external evidence-attestation protocol.

## Independent operator-controlled paper risk halt (#6)

The paper release policy has a versioned `halt_new_risk` flag. A changed
operator policy changes the digest bound into the Ed25519 paper approval,
and an active halt blocks **even a newly signed otherwise valid permit**.
The standalone offline bar simulator and cash ledger remain independent
research tools, not a live execution channel. There is no authorized
risk-reduction exception, remote service, reliable notification, global
order cancellation or externally authenticated kill-switch key yet.

## Acceptance evidence needed for a real production release

1. **As-of observed data**: independently attested vendor recording of
   market prices, corporate actions, cash yield, release/vintage revisions
   and complete exchange/crypto calendars; all deterministic replayable.
2. **Economic evidence**: enough genuinely independent chronological OOS
   periods to demonstrate net-of-cost advantage vs the best investible
   baseline with multiplicity adjustment; `INCONCLUSIVE` cannot promote.
3. **Execution realism**: observed transaction costs/market liquidity
   to calibrate fills, impact, borrow, T+1 settlement, partial orders, and
   capital availability, plus forward paper reconciliation.
4. **Independent control**: reviewer identities, separate HSM/KMS key custody,
   revocation/rotation, versioned policy authorization, kill switches
   enforced by every trusted execution adapter and immutable audit receipts.
5. **Operational proof**: exception/intrusion/stale-data drills, replay
   convergence checks, monitoring alert delivery and rollback/runbook
   test evidence.

**Do not close #2 or merge draft PR #1 merely because test counts grow.**
Synthetic regression pass proves behavior against fixtures; it does not
substitute for raw external source evidence or investible after-cost alpha.
