# Epic #2 atomic #23 — falsifiable regime/HMM experiment (Python 3.12 only)

This is a **pure offline methodological experiment**: no call to a broker,
a market data provider, live policy/config, or trading engine is made.
Actual market-regime promotion and true original-data historical alpha require
#25 and #9, and this library **does not claim either**.

## Frozen hypotheses and experiment design

- The two-class label ontology is a **forward 21-session drawdown of at
  least five percent** (yes/no). Outcome/feature source truth is not
  independently proven here; label construction and benchmark choice must
  be validated separately. An HMM's two *latent* states are not assumed
  to be market regimes, economically identifiable, or ordered.
- \`RegimeProtocol\` freezes source panel SHA, claimed source revision,
  calendar version, feature names, train/test fold indices, horizon,
  data/label first-known times, HMM seed/iterations, model-selection trial
  count, evaluation clock, block uncertainty settings and minimum evidence.
  Per-row feature-known time must be no later than decision time; outcomes
  must not appear before the entire forward window has matured.
- A strict **21-session embargo** separates train cutoff and test start,
  train models and scalers fit only features up to each train cutoff, and
  state-to-event mapping / transparent threshold / logistic regression fit
  only labels *known by that train cutoff*. Evaluation labels are read
  **only after test forecasts have been issued** in the algorithm.
- Candidate: regularized 2-state diagonal Gaussian HMM (forward-backward EM,
  pseudocount transitions, variance floors, deterministic seed), with
  **filtered** (not retrospectively Viterbi-smoothed) test state estimates.
  Train-only frequency mapping from hidden states to the binary event uses
  smoothed labels and flags unidentifiable/collapsed states UNKNOWN.
- B0: unconditional beta-smoothed prior event probability; B1: simple
  train-median trailing-volatility threshold with shrinkage; B2:
  train-only L2 regularized logistic classifier. ALL three candidates
  score the **same chronological test decisions**; test feature gaps and
  delayed/unknown label availability are explicitly reported and excluded,
  never forward-filled with fabricated observations.

## Falsification and promotion boundary

Paired test-set Brier and log loss over every eligible period, Bonferroni
adjusted for 3 baselines x 2 metrics x preregistered trial count; fixed-seed
circular block bootstrap of paired deltas with minimum block size of **21
sessions**, matching the overlapping forecast horizon to allow serial dependence.
If any baseline clearly beats the HMM, verdict **REJECTED**; low label
availability or unresolved margins yields **INCONCLUSIVE**; a pass is
\`LOCAL_PREDICTIVE_LIFT\` and still **research-only**. No realized return,
fee, spread, financing, transaction cost, after-cost alpha or broker fill is
modeled by this experiment. Thus \`economic_lift_verified=false\`,
\`market_predictive_lift_verified=false\`,
\`strategy_promotion_authorized=false\`,
\`new_risk_authorized=false\`, and
\`broker_execution_allowed=false\` in every report.

Principal quant challenger demands a null-label synthetic experiment, exact
state-switch permutation invariance, future-label perturbation not affecting
past-fold forecasts, strictly delayed/late-known outcomes, missing-feature
UNKNOWN behavior, embargo and source-time manipulation rejection, and a
deterministic hash of all declared input and output artifacts.

**Limitations and follow-up:** calendar is a claimed version, not a verified
exchange holiday session source; source SHA is a self-declared fingerprint;
no vendor-signed first available observations; no pre-registration custody
beyond the mutable input spec; HMM initial state may be locally optimal,
models may be weakly identified, and bootstrap blocks may not capture all
21-session overlapping-horizon dependence. A regime model should not be
promoted without **real** out-of-sample robustness, horizon-aware
autocorrelation/bootstrapping, economic costs, independent source custody
and a separate human approval. Keep broad parent #11 and #9 open.
