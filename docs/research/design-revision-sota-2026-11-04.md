# Design Revision: current RFA design + new features vs SOTA quant practice (2026-11-04)

Repo `Synthetic-RFA/reflexive-financial-analyst` at `086ea41`. Inputs: your project docs (10-20 to 11-04), the repo architecture, `rfa/gate.py`, `rfa/scenarios.py` and the module layout. I did not read every module, so repo-specific points below are limited to what I opened.

**Evidence labels.** [V] = I read the source this session. [B] = my background knowledge of the literature; verify before relying on it. Not investment, tax or legal advice.

## 0. Bottom line

1. The strongest parts of SOTA practice for a small retail book are not new models. They are: forecast the distribution (vol first), calibrate it with conformal wrappers, size from it with robust CVaR, pay attention to costs, and validate with selection-bias-aware tests. Most of that is already in your design or one step away.
2. Do not add foundation models, deep nets or LLM "reasoning" to the capital path. The one SOTA time-series foundation-model study I could read found small, sparse gains over a random walk and the authors themselves call them priors, not alpha [V].
3. Revise the architecture into three tiers with asymmetric authority: a **Core** (vol-targeted, CVaR-constrained, cost-aware allocation), a **Governor** (filters that may only reduce risk), and a **Research sandbox** (news truth, Bayesian graphs, hidden factors, probabilistic tilts: zero capital until they pass the gate).
4. Re-shape your two new ideas: 2.1 becomes decision-theoretic sizing under a calibrated predictive distribution; 2.2 becomes truth discovery over a source graph, with the LLM doing extraction, not judging.

## 1. Diagnosis of the current design

| Area | Observation | Verdict |
|---|---|---|
| Process | Gates, registry, human approve, INCONCLUSIVE = fail, baseline ladder, trial counter, ledger | Keep. Rare for retail and aligned with SOTA hygiene |
| Allocator | CVaR LP with ES budget, turnover cap, no-trade band, refusal when scenarios missing | Keep; make robust (section 2.5) |
| `rfa/gate.py` [V] | Checks proposal status, ES budget, turnover cap, no-trade band. No expected-edge-vs-cost check, although the roadmap requires benefit >= 2x cost | **Gap**: add cost/edge test |
| `rfa/scenarios.py` [V] | Default stress rows are hard-coded: risk_off = -10% on risky names, +5% on TLT/GLD/IAU; inflation = -5%. Gold up in a risk-off stress is an assumption, and your own gold-vs-risk behaviour was never tested | **Fix**: stress must be configured per book, versioned, and include a case where gold and risk assets fall together (liquidity squeeze) |
| Policy universe | Roadmap example universe is SPY/TLT/GLD/HYG; your book is IAU/BTC/cash plus an $800k ARM | Align the policy to the real book; liability enters the loss budget |
| Signal stack | Reflexive/Bayesian/hidden-factor/news layers are large relative to the evidence (S&P-only real-data tests found null or wrong-sign direction signals; vol/tail is where information was) | Demote to sandbox |
| Evidence base | Almost all real-data evidence is S&P 1999-2018, VIX, Brent; no gold or BTC tests yet | Run the ladder on your own assets before building more |

## 2. SOTA ideas worth adopting (and ones to skip)

### 2.1 Volatility first [B, plus your own tests]
HAR-RV-type models plus implied vol are the standard strong baseline; range-based estimators (Garman-Klass, Yang-Zhang) can be built from daily OHLC when intraday data is unavailable. Your 10-24 test found HAR + VIX beat HAR by about 20.6% OOS MSE on S&P. Action: B1/B2 per asset with GVZ (gold) and DVOL or realized vol (BTC); keep it as the benchmark every candidate must beat.

### 2.2 Calibrated distributions via conformal wrappers [V]
A recent paper proposes temporal conformal prediction: gradient-boosted quantile forecasts plus rolling split-conformal calibration over a 252-day window. On S&P 500, BTC-USD and gold (Nov 2017 to May 2025) it reached 95.2%, 95.4% and 94.3% coverage against a 95% target, while quantile regression, ACI and GARCH under-covered (about 82-89%); only the conformal variants passed the Kupiec and Christoffersen tests on the S&P. Caveats from the paper: coverage fell to about 80% during the COVID window; guarantees rest on assumptions checked only indirectly; three assets, one sample. Source: [arXiv 2507.05470](https://arxiv.org/pdf/2507.05470v6).
Action: wrap B1 quantiles with a rolling conformal layer and monitor live coverage; keep an explicit stress overlay because conformal intervals break exactly when regimes break.

### 2.3 Foundation models and LLMs: do not put them in the capital path [V]
A June 2026 study compared pretrained time-series models (TimeGPT, TimesFM-2.5, Moirai-2.0, Chronos variants) with from-scratch nets on five US stocks at a 20-day horizon: pretrained models won 8 of 10 tasks but beat a random walk significantly in only two cases (p = 0.0421, uncorrected for multiple comparisons), measured error not trading results, and the authors describe them as useful priors, not alpha engines. Source: [arXiv 2606.27100](https://arxiv.org/pdf/2606.27100).
Action: optional challenger later for vol/quantile priors; never a signal. LLMs stay in text structuring (claim extraction, tagging with frozen model and prompt versions; 10-24 showed memorization inflates in-sample tests).

### 2.4 Validation that survives selection [B; PBO paper exists: [SSRN 2326253](https://papers.ssrn.com/abstract=2326253), content not read]
Purged and embargoed cross-validation, combinatorial purged CV (CPCV), probability of backtest overfitting (PBO), and the deflated Sharpe ratio (DSR) are the standard answers to selection bias. They need enough data; with a 3-asset monthly book power is low (your 10-23 estimate: about 4.4% minimum detectable CRPS gain at 203 folds). Action: use CPCV/PBO/DSR for strategy-level promotion once candidate count grows; use daily vol targets and a panel for signal tests.

### 2.5 Robust portfolio construction [B]
- Shrink the covariance (Ledoit-Wolf) and the expected returns; resample or bootstrap-average the CVaR solution (optimizers amplify estimation error, your 10-23 demo showed gold flipping from 41% to 1%).
- Use a risk-parity or hierarchical-risk-parity portfolio as the allocation benchmark alongside B1.
- Volatility-managed portfolios: the original evidence was strong in-sample, but later out-of-sample studies were less favourable; treat as a risk-control tool, not alpha, and test net of costs.
- Cost-aware trading: derive the no-trade band from estimated costs (the idea behind partial adjustment toward a target); your current band is a fixed parameter.

### 2.6 Meta-labeling and sizing models [B]
Using a model to decide whether to act on a primary signal (rather than to predict direction) fits your risk-first stance, but needs hundreds of labelled cases. Park until the ledger has data.

### 2.7 Skip for now
Deep RL trading agents, price-direction deep nets, LLM "market view" generation, HFT-style microstructure signals, and large composite reflexivity scores. None fits your data, compute or evidence.

## 3. Revised architecture: three tiers, asymmetric authority

```
Data contract (point-in-time, calendars, vintages)
        |
CORE  (always on; must work with every optional feed missing)
  B1/B2 vol forecast -> conformal quantiles -> joint scenarios (FHS + configured stress)
  -> robust CVaR allocator (shrunk mu, shrunk cov, ES budget, caps, ARM reserve)
  -> cost/edge gate -> no-trade band -> human approve -> ledger
        |
GOVERNOR  (may only REDUCE risk; every action logged with reason)
  scheduled-event multiplier, manipulation/illiquidity filter, shock classifier,
  data-staleness and calibration-drift freeze, loss-budget kill switch
        |
SANDBOX  (zero capital until promoted)
  news truth discovery, Bayesian hypothesis graphs, analog/decay profiles,
  hidden factors, reflexivity components, probabilistic tilts
```

Authority rule: a Governor signal can cut exposure after passing a light check (a false alarm costs little: some foregone return). A Sandbox signal can add risk only after passing G2 (beats B1, CI > 0, after costs, selection-bias controls) plus human approval.

## 4. Feature 2.1 revised: probabilistic allocation as decision theory

My 11-04 simulation showed that a distribution over bets creates profit only if true edge per bet exceeds cost. SOTA framing:
1. Unit of decision = a tilt relative to the Core weight, not a standalone bet.
2. For each candidate tilt, produce a predictive distribution of net excess return (not a point forecast) with parameter uncertainty (hierarchical pooling across assets/event types, Beta-Binomial or Bayesian regression shrinkage).
3. Choose size by maximizing expected log growth (or a certainty equivalent) under that distribution, fractional Kelly (<= 0.5), subject to the ES budget; if edge/cost < 2 or the credible interval for edge includes zero, size = 0.
4. Ledger records probability, size, outcome; score with log score, Brier, CRPS; track calibration drift; freeze on drift.
5. Evaluate with the "does total profit come out positive" question as expected log growth after costs, with block-bootstrap CI and the minimum-detectable-edge check done up front.

## 5. Feature 2.2 revised: truth discovery, not LLM debate

For conflicting information from both sides, SOTA is closer to **truth discovery**: jointly estimate source reliability and claim truth from many conflicting sources, with explicit modelling of source dependence/copying [B: Dawid-Skene-style EM, TruthFinder, copy-detection literature; verify]. Design:
1. LLM: extract and normalize claims (entity, assertion, time, verbatim span, primary vs secondary). Frozen model id and prompt version. No adjudication.
2. Source graph: syndicated copies collapse; each source has a reliability prior updated by outcomes (the S3 ledger).
3. Truth posterior per claim from the reliability-weighted evidence, with `insufficient_evidence` allowed; external ground truth (official data, filings, corrections) dominates; price reaction is supporting evidence only.
4. Adversarial role = red-team pass that must produce the strongest contradicting evidence with citations; a deterministic checker verifies spans and timestamps.
5. Reuse `reflexive/bayes/investigate` (hypotheses, SUPPORTS/CONTRADICTS, null hypothesis, rules).
6. Evaluate: Brier/log-loss against source-majority and market-reaction baselines on a hand-labelled set of 100-200 resolved disputes; then test incremental value for vol/tail vs B1. Stays in Sandbox, with risk-reducing use (Governor) first.

## 6. Prioritized changes (mapped to the repo)

| P | Change | Where | Done when |
|---|---|---|---|
| P0 | Add edge-vs-cost test (benefit >= 2x cost) and a reason code `edge_below_cost` | `rfa/gate.py` | Test: proposal with small benefit is blocked |
| P0 | Replace hard-coded stress with versioned per-book config; add a "gold and risk assets fall together" scenario | `rfa/scenarios.py` | Stress set listed in every briefing |
| P0 | Align policy universe to the real book; put ARM reserve and loss budget in policy | `rfa/policy.py` | Policy validates against the book |
| P1 | Run B0/B1/B2 on IAU/BTC/SPY/TLT with GVZ/DVOL; reproduce B1 numbers | `reflexive/research/baselines.py` | Calibration table checked in |
| P1 | Conformal wrapper around B1 quantiles + coverage monitor + freeze | `reflexive/research/risk.py` | Live coverage line in the briefing |
| P1 | Robust CVaR: shrunk covariance and mean, resampled solutions, cost-derived band | `reflexive/research/allocator.py` | Weight stability test across resamples |
| P1 | Ledger fields for forecast probability, size, outcome; scoring rules | `reflexive/bayes/ledger.py` | First calibration report |
| P2 | CPCV/PBO/DSR in the registry for strategy-level promotion | `reflexive/research/registry.py` | Reported in promotion output |
| P2 | Truth-discovery module over the investigation store; gold set first | `reflexive/bayes/investigate` | Brier vs baselines on gold set |
| P2 | Move hidden-factor, reflexivity composite and accelerator labels to a `sandbox` label in docs and gates | README / registry | No Sandbox item reaches the allocator |

## 7. Honest expectations

SOTA does not remove the efficiency constraint: for a three-asset retail book the dependable gains are premia you choose to hold, low costs and taxes, loss avoidance, and not paying liability-hurdle regret on the ARM. The stop rule stands: if nothing beats B1 after costs, ship Core + Governor + reporting.

## 8. Limitations
Repo review limited to the architecture file, `gate.py`, `scenarios.py` and the file layout. The two papers were read via fetched text, one short sample each. Background-knowledge items [B] are unverified here. No gold or BTC data has been tested.
