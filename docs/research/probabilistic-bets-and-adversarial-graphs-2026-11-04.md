# Repo sync, probabilistic-allocation idea (2.1), adversarial information graphs (2.2) (2026-11-04)

Repo: `Synthetic-RFA/reflexive-financial-analyst` at `086ea41` (main, 2026-11-04). 107-ish tests pass locally (nautilus excluded; I did not read the count line, only that all passed). Illustrative research goal: improve risk-adjusted long-term returns while controlling drawdowns. Not investment advice.

## 1. Repo state since the 10-23 review (from commit messages; I did not re-audit each fix)

Landed 10-23 to 10-25: shock-day vol term disabled; Strategy 1 short-bias fix; hashlib registry IDs; README drift; regime triggers in scale-free units and `None`-style honest regime when macro is missing; point-in-time macro; repricing window in days; baseline ladder + trial counter; ledger stores portfolio forecasts; CVaR allocator; daily allocation proposal; decision gate on net return; pyproject + CI; synthetic liability terms supported in the briefing.

New 11-03 to 11-04: composable `rfa/` tools (book, policy, regime, scenarios, strategic, allocate, constrain, gate, brief), Drive news source into `NewsDB`, `PROFITABILITY_ROADMAP.md`, Phase 2 specs (news price-truth, Bayesian hypothesis evaluation), crypto network research plugin.

Still to verify by running on real data (not done here): that the new baseline ladder reproduces B1 on your IAU/BTC/SPY/TLT; that the Drive news sample is large enough for any test (the roadmap itself says it is too short).

## 2.1 "Treat allocations as probability distributions; can total profit be positive?"

Short answer: a probability distribution over bets does not create profit. Expected profit is Sum(size x edge) - costs, so it is positive only if (a) calibrated edge per bet exceeds cost, (b) sizing is not wildly above Kelly, (c) there are enough roughly independent bets. Randomizing or "spreading guesses" with zero edge loses exactly the cost.

Simulation (my design; independent bets, edge known to be constant, 4 years of daily periods, each bet moves +/-2% on its stake, full turnover each period; 1,500 runs). Edge = P(win) - 50%.

| Scenario | Leverage | Log growth / yr | P(4y profit) |
|---|---|---|---|
| Zero edge, random direction, 20 bets, 5 bps | 1.0 | -12.8% | 0% |
| Zero edge but believes +2pt, half Kelly | 1.0 | -12.9% | 0% |
| True +2pt, calibrated, half Kelly, 20 bets, 5 bps | 1.0 | +7.3% | 98% |
| Same, only 3 bets | 1.0 | +6.0% | 74% |
| Same, 20 bets, cost 30 bps | 1.0 | -55.8% | 0% |
| True +0.5pt, calibrated, 20 bets, 5 bps | 0.3 | -1.9% | 1% |
| True +2pt, believes +6pt, full Kelly (3x cap), 20 bets, 5 bps | 3.0 | +20.1% | 97% |

Readings:
1. Believing you have an edge changes nothing; only the true edge matters (rows 1-2).
2. Cost is decisive: the same +2pt edge goes from +7%/yr to a wipe-out at 30 bps (BTC-like costs), and +0.5pt edge loses at 5 bps.
3. Breadth helps, but fewer bets still worked when the edge was large and known; in practice edge is small and unknown, so a 3-asset book has little breadth (see 10-24 A1: ~4,400 periods to detect IC 0.03 at N=3).
4. The last row is flattering: it assumes independent bets and a constant true edge, which real markets do not give. Overconfidence plus leverage plus correlated bets is the classic blow-up path; do not read it as safe.

What is worth building from the idea:
- Express every forecast as a distribution plus a calibration record (ledger L1), and size by distribution, not by point call. This already matches the CVaR allocator.
- Gate each "bet" on expected edge >= 2x cost (already in the roadmap) and on a calibrated probability that beats the market-implied one.
- Prefer premia that do not require beating anyone (risk premium, insurance, liquidity) as the base; treat any directional tilt as a challenger.
- Test plan: pre-register; compute minimum detectable edge for your sample; record every forecast probability; score Brier/log-loss vs the no-edge baseline; promote only if calibrated edge x size > cost after block-bootstrap CI.

## 2.2 Adversarial information graphs with an LLM

Fit with the repo: `reflexive/bayes/investigate` already has hypothesis/evidence/relationship nodes, SUPPORTS/CONTRADICTS links, rules that require evidence on every link, a null hypothesis, contradiction retention, scorecards and a proposer that treats LLM output as untrusted. Extend it; do not build a parallel system.

Design:
1. LLM collects and extracts claims from both sides (claim, who said it, quote span, time, primary vs secondary). Verbatim span must exist in the source text.
2. Nodes: claims, sources, events; edges: supports, contradicts, derives-from (syndication/same wire), contradicted-later (correction).
3. Independence handling: copies of one wire story count once; independence is a property of the source graph, not article count.
4. Truth scoring is external, not LLM opinion: official data, primary documents, later corrections, and market reaction (abnormal return/volume/implied vol vs baseline, per the Phase 2 price-truth spec). Output is a posterior for "claim holds," with `insufficient_evidence` allowed.
5. Adversarial role split: one pass argues each side with citations; a separate deterministic checker verifies citations and temporal order. The LLM never sets the probability.

Risks:
- LLM consensus is not truth; correlated sources and one-sided retrieval bias it. Debate-style setups help only when a ground-truth check exists.
- Memorization contaminates any backtest on pre-cutoff text (10-24 A3); tag forward only, store `model_id` and `prompt_version`.
- Price confirmation is weak evidence (many causes; reverse causality) and cannot be the only verifier.

Test plan (pre-register):
- Gold set: 100-200 resolved disputes (claim later confirmed or refuted by official data/corrections), hand-labelled before running.
- Metrics: Brier and log-loss of graph posterior vs (a) majority-of-sources, (b) market-reaction-only, (c) plain LLM answer; calibration curve.
- Value test for investing: does the graph posterior add to forward vol/tail forecasts beyond HAR + implied vol (B1)? Hundreds of events needed; INCONCLUSIVE fails.
- Use case first: conflict/geopolitical events, where risk (vol, gold/oil tails) matters more than direction.

## Suggested next steps
1. Run the baseline ladder on real local data and confirm B1 reproduces (gate for everything).
2. Add a `forecast_probability` field to the ledger and start recording calibrated probabilities now (cheap, builds the dataset 2.1 needs).
3. Build the gold set for 2.2 before writing graph code.
