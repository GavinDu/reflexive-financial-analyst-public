# Strategy Funnel: continuous convergence toward profitable strategies (2026-11-04)

Goal (yours): funnel capital toward strategies that make money and suppress those that don't, continuously. Repo `Synthetic-RFA/reflexive-financial-analyst` at `086ea41`. Evidence labels: [S] = my simulation this session (assumptions in section 6); [B] = background knowledge, verify before relying; [R] = read in the repo. Not investment advice.

## 0. Bottom line

1. **Fast convergence is the failure mode, not the goal.** At realistic Sharpe ratios, a single strategy needs about 16 years of track record to reach t = 2 at annual SR 0.5, and about 36 years to reach t = 3 [S, analytic]. Any rule that "learns" quickly is mostly chasing noise.
2. In my simulation (30 strategies, 3 real at SR 0.5, 27 null, costs included), picking the recent top performers **lost money** (Sharpe -0.08 at 10 years, versus +0.27 for plain equal weight). The best practical rules only moved capital from 10% on real strategies to about 35-45% after 10 years and about 50-60% after 20 years, and the risk-adjusted gain over equal weight was small at 10 years [S].
3. So design the funnel as **slow, probabilistic, prior-driven and cost-aware**: shadow-track everything for free, give real capital only through small capped probation slots, let posterior evidence move weights gradually, and keep the Core (vol-targeted, CVaR-constrained allocation) as the default home for capital.
4. The repo's registry promotes once and never demotes [R]. The funnel needs states, shadow returns, decay monitoring and weights.

## 1. What the simulation says [S]

Setup: 30 independent monthly strategies, each 10% annual vol; 3 real with annual SR 0.5, 27 null; 24-month warm-up; 20 bps cost per unit of allocation turnover; 1,500 runs; results over months 25 onward. "Weight on real/null" is average gross weight (the remainder is cash).

| Rule (10-year horizon) | Return %/yr | Vol % | Sharpe | Weight real | Weight null |
|---|---|---|---|---|---|
| Equal weight | 0.48 | 1.8 | 0.27 | 0.10 | 0.90 |
| Greedy top-3 by 12-month mean | -0.47 | 5.7 | -0.08 | 0.20 | 0.80 |
| Hedge (exponential weights), slow (eta 0.1) | 0.95 | 2.7 | 0.33 | 0.23 | 0.77 |
| Hedge, fast (eta 0.3) | 1.75 | 6.1 | 0.24 | 0.43 | 0.57 |
| Bayes spike-slab, half Kelly | 1.41 | 4.4 | 0.29 | 0.35 | 0.64 |
| Bonferroni gate (promote only if t > 2.94) | 0.49 | 2.8 | 0.01 | 0.13 | 0.04 |
| Oracle (knows which are real) | 4.93 | 5.7 | 0.87 | 1.00 | 0.00 |

At 20 years the slow Hedge rule reaches Sharpe 0.42 (weight real 0.39 vs null 0.61), Bayes 0.42 (0.49 vs 0.51), fast Hedge 0.36 (0.62 vs 0.38), equal weight stays 0.27, greedy stays -0.09, the Bonferroni gate 0.16 (invested only about 31%). Oracle 0.86.

Other runs:
- **Misspecified prior** (assuming 50% of strategies are real instead of 10%): Bayes Sharpe 0.34 at 10 years, so the rule tolerated an optimistic prior in this setup.
- **Real strategies decay to zero at the half-way point** (20 years): every rule collapses toward equal weight (Bayes 0.08, slow Hedge 0.07, equal weight 0.10); the oracle halves to 0.38. Funnels do not rescue decaying edges; they only slow the bleeding.
- **Years of track record needed** per strategy for t = 2 / t = 3: SR 0.3: 44 / 100; SR 0.5: 16 / 36; SR 0.8: 6 / 14; SR 1.0: 4 / 9.

Readings:
1. Performance chasing (greedy top-k) is worse than doing nothing.
2. Faster learning raises capital on real strategies but also variance; the learning rate is a risk dial, not a free improvement.
3. A strict significance gate is safe (almost nothing on nulls) but leaves most capital idle for a decade: it protects against false positives by being slow.
4. The practical improvement from any funnel here is modest. The large gains sit in knowing which strategies are real beforehand, which is prior quality.

## 2. Design

### 2.1 Lifecycle states (extends `registry.py` [R], which has candidate -> backtested -> in_review -> promoted | rejected and no demotion)

```
IDEA -> SHADOW -> PROBATION -> ACTIVE -> WATCH -> RETIRED(shadow again)
```
- **SHADOW (zero capital).** Every candidate and every retired strategy keeps producing counterfactual net returns in a shadow ledger, forever, at zero capital cost. Evidence keeps accumulating for suppressed strategies, so suppression is reversible by evidence, not by mood.
- **PROBATION.** Entry needs: pre-registered hypothesis, economic rationale tier (section 2.2), power check (minimum detectable edge computed), cost-adjusted edge >= 2x cost, human approve. Capital: a small capped risk budget (cap set by you).
- **ACTIVE.** Weight from the posterior (section 2.3). Human approval for entering.
- **WATCH.** Decay alarm fired: weight cut to the probation cap until evidence recovers.
- **RETIRED.** Back to shadow; revival only through the same entry gate.

### 2.2 Evidence engine
1. **What is scored.** Net excess return over the Core (B1-sized) benchmark, not raw return; for Governor-type filters, loss avoided minus foregone return. Raw returns mostly measure beta and hide whether the strategy adds anything.
2. **Spike-and-slab posterior per strategy.** Each strategy is either null (mean 0) or real (mean drawn from a slab). The posterior probability that it is real comes from the Bayes factor and a prior probability by **rationale tier** (my proposal, to be pre-registered): Tier A, mechanism with prior literature and a risk-premium or constraint explanation; Tier B, plausible mechanism; Tier C, data-mined. Tier priors should be small for C. This is where the simulation says the leverage is.
3. **Pool evidence.** Test the mechanism on many assets or event types (panel, daily vol targets) rather than the whole strategy on one 3-asset book; fit the share of real strategies by empirical Bayes across the pool.
4. **Forgetting.** Discount old observations (for example a half-life of 2-3 years, to be tuned in pre-registration) so evidence decays when regimes change.
5. **Online false-discovery control.** Extend the existing trial counter [R] to online FDR control (alpha-investing or e-value based always-valid tests) [B], which allows continuous monitoring without inflating false promotions.

### 2.3 Allocation rule
- Allocate **risk budget**, not capital. Weight_i = min(cap, half-Kelly x posterior mean / variance), scaled so total strategy risk stays within the sleeve budget; the remainder stays in the Core or cash. Zero floor; no rank-based top-k.
- **Rate limit** on weight changes per month (untested parameter: choose in pre-registration) and a turnover cost netting step: only move if the expected improvement exceeds cost.
- **Cluster duplicates:** strategies with highly correlated excess returns share one slot, so the funnel does not stack the same bet.

### 2.4 Suppression, in priority order
1. Posterior shrinkage (automatic).
2. Hard gates: edge-vs-cost, data quality, ES/loss-budget kill switch, human approve.
3. Decay alarm (CUSUM or Page-Hinkley on standardized shadow excess returns) [B]. In the decay simulation every rule collapsed, so the alarm limits damage but cannot create edge.
4. Cluster cap.

### 2.5 Convergence diagnostics (report monthly)
Posterior probability real and credible interval per strategy; estimated years to a decision; capital share by state; realized vs expected excess return; calibration of the "real" probabilities (of retired strategies, how many were nulls?); turnover and cost drag; fraction of risk sleeve idle.

## 3. What this means for your platform

- Your pool today: five legacy strategies, the Phase 3 candidates (C1-C7), surveillance filters (S-series), shock rules (R-series). Realistic evidence on a 3-asset book is slow (10-23 and 10-24 power results), so expect long stretches where nearly all risk sits in the Core. That is a correct outcome, not a failure.
- Levers that actually shorten convergence: (a) fewer, mechanism-backed candidates (raises prior quality); (b) pooled panel evidence; (c) shadow tracking from day one; (d) risk-reducing Governors, which need less evidence than return-seeking tilts; (e) larger true edges. Cost and tax discipline rank above all strategy selection for dollar outcomes (earlier review: ARM hurdle dominates).
- Set the sleeve for funnel-managed risk small until paper trading (Phase 8 of the plan) passes.

## 4. Implementation map

| Change | Where | Done when |
|---|---|---|
| Extend status machine: shadow/probation/active/watch/retired with demotion paths and audit reasons | `reflexive/research/registry.py` | Illegal transitions raise; every transition logged |
| Shadow ledger: daily counterfactual net excess returns for every candidate | `reflexive/bayes/ledger.py` | Retired strategies keep logging |
| `funnel.py`: spike-slab posterior, weights, forgetting, decay alarm, cluster cap | `reflexive/research/funnel.py` (new) | Unit tests below pass |
| Funnel section in the briefing: diagnostics from 2.5 | `rfa/brief.py` | Table shows states, posteriors, years-to-decision |
| Regression test on the synthetic pool (3 real of 30 at SR 0.5): null-weight stays below pre-registered bound; funnel Sharpe not below equal weight at 20 years; decay case triggers WATCH | `tests/` | Green in CI |
| Truncation test: posteriors at t unchanged by data after t | `tests/` | Green in CI |

## 5. Pre-registration checklist (before building)
Rationale tiers and priors; forgetting half-life; probation cap; rate limit; learning rate; decay-alarm thresholds; online-FDR method; what counts as a decision. Fix them before looking at results, and count each variant as a trial.

## 6. Limitations of the simulation
Strategies are independent and Gaussian with known, constant volatility; the Bayes rule uses the true volatility and an informed slab scale; only the allocation turnover is costed (not strategy-level trading costs); one parameter setting per rule, not tuned; 3 of 30 real at SR 0.5 is one configuration; null strategies have zero mean before costs (real nulls often have negative net returns). Results show mechanisms and orders of magnitude, not market estimates. Online-FDR, always-valid tests and CUSUM-style alarms are cited from background knowledge and not tested here.
