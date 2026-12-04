# RFA wiring and independent-review adjudication

**Scope:** source tree including the quant-integrity refactor branch. This is
an import/contract review, not evidence of positive alpha or live-trading
authorization. Generate the source-level inventory with:

    python scripts/audit_wiring.py --check --summary
    python scripts/audit_wiring.py > wiring.json

GitHub Actions also enforces the safety-critical dispatch contracts.

## Actual entry points

Installed console commands are registered in pyproject.toml [project.scripts].
Most rfa-* commands enter rfa.cli.rfa_tools; handlers parse arguments, load
a JSON document, call a named application adapter, and print JSON.
rfa-drive-news and rfa-crypto-network enter data_loader; rfa-anomaly-scan
enters reflexive.platform.jobs.anomaly_scan. Daily briefing is invoked as
python -m reflexive.platform.daily; there is no live-broker rfa daily command.

| Surface | Real code path | Present status |
|---|---|---|
| rfa-question / rfa-answer / rfa-bayes / rfa-explore | rfa.question -> rfa.answer / rfa.bayes / rfa.explore | Uncalibrated heuristic evidence/research; no live alpha permission |
| rfa-allocate | rfa.allocate -> reflexive.research.allocator.cvar_allocate | Canonical CVaR LP, hard constraints enforced in solver |
| rfa-constrain | rfa.constrain | Independent read-only validation, no post-LP weight changes |
| rfa-gate | rfa.gate -> reflexive.research.risk.scenario_cvar_loss | Independently recomputes final risk and fails closed |
| rfa-backtest | rfa.backtest -> reflexive.research.backtest / risk | Research-only EOD signal and anchored walk-forward evaluation |
| rfa-orders | rfa.orders -> reflexive.research.execution.propose_levels | Paper-only limit-level plans, no broker write |
| rfa-execution-gate | rfa.execution_gate | Independent paper order safety, broker execution prohibited |
| Daily briefing | reflexive.platform.daily.run_daily -> core state, mispricing, allocator, ledger, risk and winloss | Daily research briefing and allocation proposal; no broker writes |
| rfa-anomaly-scan | reflexive.platform.jobs.anomaly_scan | Research discovery and persisted event lifecycle |

## Review claims adjudicated

- reflexive.bayes.calibrate still grid-searches hand-encoded evidence
  sensitivities from one labeled case. It is NOT a Platt/Brier calibration
  engine. The new reflexive.research.probability_calibration and rfa-calibrate
  implement a separate chronological Platt/Brier *research-only* evaluator;
  a single holdout does NOT establish production calibrated probabilities.
- reflexive.core.gain is called by core.state.build_state_from_frames.
  It estimates rolling statistical gain proxies; there is no ODE solver or
  formally proved Soros dynamical system.
- reflexive.research.nautilus is an optional research simulator; the current
  implementation uses market orders and post-hoc basis-point costs, not
  validated L2/L3 order-book queues or measured market impact.
- reflexive.bayes.investigate.graph reconstructs evidence provenance and
  rules. reflexive.core.state computes features, not a six-state HMM with
  dynamically estimated causal edges.
- reflexive.research.hidden denotes latent-factor research, explicitly
  isolated pending OOS effectiveness. The directory name is not evidence
  that its implementations are ready for production or secretly bypassed.
- rfa.bayes and reflexive.bayes.mispricing have different probabilistic
  contracts and are not identically named duplicate functions. rfa.regime
  is a heuristic distinct from the core strategy regime labels; this
  conceptual divergence requires explicit contract reconciliation.
- The current RFA CLI has NO demonstrated live broker submission code.
  The independent review's claims about actual Nov 4-5 traded losses cannot
  be inferred from source code or synthetic research runs alone.

A specific duplicate risk implementation has been removed: rfa.gate now
calls reflexive.research.risk.scenario_cvar_loss for independently checking
final portfolio weights. The optimizer retains its own CVaR LP mathematical
formulation; the independent post-optimization check is necessary.

## Historical news revisions and availability guard

NewsDB has an append-only revision table with immutable row triggers. Each
upsert preserves prior versions and records the trusted ingestion clock,
distinct from source published_at and claimed fetched_at. Historical queries
select the latest version available at the decision's as-of instant; legacy
rows migrate as newly recorded instead of being falsely backdated.
Question retrieval, anomaly scan and latent-factor news events supply
decision cutoffs. Historical factor_news_sentiment now builds features
from each equity session's own as-of revision (rather than recalculating old
sessions using today's revised headlines). Adversarial tests cover revisions
and late ingestion.

The correctness-first reference aggregation remains slow on large archives.
It assumes 16:00 New York for timezone-naive equity daily sessions; BTC,
half-days and multiple exchanges need explicit versioned calendars. Upstream
claimed fetched_at, full FRED vintage/revision history and corporate-action-
adjusted security prices also lack independent PIT attestation. This is
NOT a fully validated point-in-time data platform.

## Additional canonical research and audit surfaces

- rfa-forecast -> reflexive.research.winloss: joint regime-mixture 21-session
  reward-to-loss/ES diagnostics with an explicit unverified-label warning.
- rfa-calibrate -> reflexive.research.probability_calibration: chronological
  research Platt calibration, Murphy/Brier diagnostics and holdout Brier skill.
- rfa-research -> reflexive.research.registry: read-only candidate inventory
  and hash-verified reports, no promotion action.
- rfa-manifest -> reflexive.research.provenance: content-addressed input
  manifests and local hash-chained audit events, with caveat that local SQLite
  is not independently tamper-proof.
- rfa-backtest includes market source hashes and optional persisted manifest.
  It is still not a validated source/PIT/fill-quality proof.

See docs/EPIC_2_CHALLENGER_REVIEW.md for current blocking findings per issue.

## Prioritized outstanding engineering gates

1. **P0: Point-in-time evidence.** Immutable first-available, ingested and
   revision times; source IDs/hashes, release calendars, corporate actions,
   adjusted-price method, sessions across 24/7 crypto and ETF markets.
2. **P0: Reproducible research and safety.** Immutable run manifest for
   code/config/data/model versions and hashes, fold boundaries, decision
   timestamps, risk and trade audit events, policy freshness and kill switch.
3. **P0: Evidence-to-alpha separation.** Any LLM or news likelihood is
   untrusted research until externally calibrated, OOS-validated, and
   explicitly promoted. Base risk-budget repair must remain possible without
   pretending that speculative probabilities are calibrated.
4. **P1: Calibrated forecasting.** Brier/log score versus base-rate
   benchmarks, reliability/resolution decomposition, per-regime sample sizes,
   uncertainty and drift; optional Platt/isotonic calibration trained only
   in prior folds. Fixed Brier >0.20 or posterior cap 0.65 is not a universal
   statistical safety bound.
5. **P1: Better sizing and risk.** Conservative vol-target/CVaR baseline,
   joint stress loss, liquidity and concentration controls, drawdown and
   exposure constraints. Naive half-Kelly from estimated mu and covariance
   can amplify forecast error; no arbitrary scaling by count of vague
   regime hypotheses.
6. **P1: Realistic backtest and paper fills.** Cost/fill calibration,
   timestamped bid-ask, participation, price impact, partial fills, taxes,
   cash, settlement; matched chronological OOS comparisons to baselines.
   Event-driven simulation alone does not guarantee realistic fills.
7. **P2: Versioned model/risk contracts.** Single typed APIs for market-state
   and regime definitions, research registry, probability calibration,
   news latent-factor effectiveness, and reproducible paper operations.
   Formal proofs can validate deterministic invariants but cannot prove
   future market profitability, probabilistic calibration or HMM quality.

## Static audit limitations

The JSON report lists installed CLI handlers, potentially import-reachable
modules, critical path assertions and research modules not statically reachable
from any installed console command. Those are review candidates, NOT
automatically dead or duplicated code. Dynamic registry imports, tests and
python -m research/daily workflows are legitimate additional consumers.
Neither the claimed >40% orphan rate nor a <5% arbitrary cutoff is established.

CI rejects direct numeric/simulation imports into the CLI parser module
and enforces the allocation, risk, backtest and paper-order paths; these
static checks supplement and never replace behavioral and integration tests.

The Nov 3-9 acceptance targets proposed in the external review, such as
a particular |S_t| progression or a fixed Thursday position, need verified
as-of inputs and a preregistered replay spec rather than encoding them as
self-fulfilling test assertions.
