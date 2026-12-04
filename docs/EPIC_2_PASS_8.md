# Epic #2 — Principal Quant Architecture Challenger, Pass 8

**Review date:** 2026-11-12
**Verdict:** **BLOCK PRODUCTION; KEEP EPIC #2 AND DRAFT PR #1 OPEN**.
**Authority:** engineering/adversarial reviewer only; not an independent licensed
market-data vendor, human quant-risk signoff or operational security assessment.

## Evidence and method

The challenger reviewed original issue acceptance criteria (#3–#12), the
current draft implementation and competing failure paths, then introduced
specific **valid-looking but dangerous counterexamples**. Each accepted
software fix has an automated regression on the PR branch. The patched-tree
GitHub Actions run is
[43210487348](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43210487348):
**283 passed, 1 skipped, 9 warnings**, designated Ruff and mypy checks passed,
and 34 CLI entry points were checked. These are deterministic fixture tests,
not external claims about historical alpha.

## Challenged engineering defects and implemented changes

| ID | Scope | Counterexample | Correction | Pass criterion |
|---|---|---|---|---|
| C8-1 | #5 forecast calibration | Historical model output first *stored after the labeled event* can be retroactively assigned a plausible older `issued_at` and score well on synthetic Brier | Capture forecast `first_recorded_at`, flag `recorded_after_outcome`, count retrospectively ingested predictions and force calibration ineligible despite a forged downstream `holdout_pass` | Adversarial, valid-format ledger cannot yield positive calibration eligibility |
| C8-2 | #9 statistical significance | Paired block bootstrap silently excludes NaN fold losses, allowing complete-case selection to manufacture a `BETTER` verdict | Reject incomplete/nonfinite fold differences and invalid block/replication parameters | NaN/Inf inputs and invalid blocks fail closed instead of returning statistical significance |
| C8-3 | #9 market horizon | A caller requests a 21-session forward outcome every day, creating 20/21 dependent overlap while labeled as nonoverlapping folds | Enforce `step >= horizon` for the nonoverlapping walk-forward comparator | Overlapping step=1 triggers an explicit error |
| C8-4 | #9 economic attribution | A missing OOS trading day is silently skipped and the next 21 observed returns are compounded as if contiguous | Reject gapped candidate date windows relative to the same price-session index | A removed OOS return causes explicit refusal |
| C8-5 | #10 modeled execution | Infinite `max_quote_age_seconds` bypasses stale quote checks because dataclass type annotations do not validate runtime JSON | Require finite fill parameters and strictly positive integer quote-age policy | Inf/NaN/fractional/bool policy inputs fail |
| C8-6 | #10 limit precision | Floating modeled buy price is within limit, but eight-decimal rounding produces a fill price ABOVE client limit | Recheck final rounded fill against signed limit, blocking the marginal fill | No reported simulated fill violates a price limit |

### Residual reviewer concerns found during pass 8

- The ledger `issued_at`, `outcome_at`, `label_source_id` and stored hashes
  are supplied by the caller. Even an early local `recorded_at` is not
  proof of original independent issuance absent a protected clock,
  independently retained receipts and external labels. The hindsight test
  catches only an objectively impossible retrospective case.
- Nonoverlapping fold spacing does not establish the absence of cross-asset,
  regime, event-family or calendar dependence. Event-level clusters, purging,
  embargo, label-maturity and nested model-selection validation are still
  missing from genuine economic studies.
- The baseline comparator requires one continuous OOS session block.
  **Disjoint OOS windows must be evaluated separately** under an explicit
  fold-aware contract; this patch does not substitute stitching or an
  arbitrary forward-fill.
- The paper fill calculator uses a conservative bar-level approximation;
  participation, spread, impact, queue priority, dividends, taxes, settlement
  and actual execution latency are not independently observed. A valid
  modeled limit price is **not** a real broker fill.

## Issue-level status and precise remaining acceptance evidence

| Issue | Review disposition | What an external challenger must obtain to close it |
|---|---|---|
| #3 Research/execution isolation | PARTIAL | Protected independently governed approval issuer/revocation; end-to-end authorization bypass and kill-switch tests; human signoff |
| #4 Bitemporal data | PARTIAL | Licensed/verifiable actual release vintages, market/ETF corporate actions, exchange/crypto calendars, original ingestion receipts |
| #5 Calibrated forecasting | PARTIAL | Contemporaneous attested original predictions and labels; sufficient per-regime/event samples; nested time-purged OOS calibration and drift gates |
| #6 Portfolio risk | PARTIAL | Independently marked live-source ES/liquidity/concentration, stressed gap scenarios, operational halt/de-risk/rollback owner |
| #7 Reproducible audit | PARTIAL | Signed source/model/code/dep manifests and external immutable tip custody; full decision-to-order-to-fill replay |
| #8 Public interfaces | PARTIAL | Runtime/AST parity across all supported CLI/API invocation paths; versioned shared contracts and no conflicting risk semantics |
| #9 Net-cost OOS alpha | **BLOCKED** | Preregistered real-market, matched nested OOS comparisons and best practical baseline with costs, capacity, uncertainty, multiplicity/negative controls |
| #10 Paper execution realism | PARTIAL / BLOCKED | Broker/venue-attested quotes, observed partial fills, orders/cancel recovery, settlement, commissions, impact calibration and ledger reconciliation |
| #11 Latent/reflexive factor research | RESEARCH ONLY | PIT falsifiers, placebo/ablation, event-independent predictive and economic incremental lift over simple baselines |
| #12 Operations hardening | PARTIAL | Versioned policy ownership, trusted alerts, recovery drills, security/typed CI expansion, external audit retention/incident approval |

## Proposed safe next architecture

1. **Evidence custody:** external append-only receipt service for decisions,
   news, macro/market prices and outcome events; attested source timestamps
   and vendor identities; strict event-time vs first-known bitemporal reads.
2. **Verification separation:** independent, protected read-only
   risk/calibration service and human owner, signed immutable approvals
   with revocation. Permit is for paper risk reduction only until a later
   dedicated operational pilot decision; no live order write surface.
3. **Preregistered evidence:** frozen forecast label/asset/horizon protocol,
   rolling nested chronological purged/embargoed splits, event clusters,
   multiplicity-adjusted comparison against the best practical passive and
   risk-target baselines; independent label providers.
4. **Operational paper pilot:** actual venue sessions, spreads and fills,
   order latency, transaction cost decomposition, settlement and positions
   reconciled with an independent account source; incident and kill-switch
   drills; human approval and rollback.
5. **Release packet:** hashed run directory, source custody/quality
   attestations, clean CI, OOS uncertainty and stress results, independent
   security/quant/model review signatures, written paper-only go/no-go.

**Non-negotiable:** synthetic data and assistant-run reviews **cannot**
close the economic/operational approval gaps. Unverified alpha,
risk-on paper order submission and all live broker execution remain blocked.
No child issue or Epic #2 is marked done by this patch.


### C8-7 — missing historical bars and selective skipped folds

The original `ladder_samples` and `walk_forward_ladder` called
`prices.dropna()`. This compresses the horizon (21 *present* rows is
not 21 actual market sessions if some source prices are missing).
The walk-forward ladder also caught invalid IV/price fold errors and
silently continued, potentially reporting significance on the
surviving, better-behaved folds only.

The ladder now refuses invalid/NaN/zero prices rather than reducing the
historical panel, and refuses nonfinite or nonpositive implied-vol
measurements for eligible training windows. A broken fold halts the
statistical screen instead of disappearing from the evidence record.
Regression tests include injected missing prices and a zero-volatility
source row. This is a strict **input integrity** invariant, not proof that
the supplied index contains every actual market trading session.
