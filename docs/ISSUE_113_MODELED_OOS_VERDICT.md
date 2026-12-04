# Epic #2 atomic #113 — synthetic statistical evidence is not verified OOS alpha

## Principal-quant finding

The OOS matched-fold research module computes fixed-seed block-bootstrap confidence intervals with registered (but self-asserted) multiple-trial Bonferroni adjustment. Previously, a **caller-supplied synthetic fold series** could produce `performance_verdict = EVIDENCE_OF_LIFT` even while `market_pit_provenance_attested = false` and `economic_lift_verified_on_original_market_data = false`. UI or downstream rule consumers could mistake a model-only statistical pattern for a proved economic excess return after real fills, funding, slippage and taxes.

## Narrow research-only contract

The source-free evaluator still computes identical per-fold after-cost returns, benchmark comparators, tail/drawdown stats, deterministic bootstrap CI and paired differences. But the **authoritative economic `performance_verdict` stays `INCONCLUSIVE`** since this API never independently sees actual provider first-publication evidence, real tradeable market history, broker fills or an independent experiment registry. A distinct descriptive `modeled_paired_verdict` reports `POSITIVE_MODELED_PAIRED_LIFT`, `NEGATIVE_MODELED_PAIRED_LIFT`, `UNCERTAIN_MODELED_PAIRED_LIFT`, or `INSUFFICIENT_MODELED_FOLD_EVIDENCE` on precisely the same self-asserted folds. The report always records `original_pit_and_execution_returns_not_attested`, `fold_scores_independently_attested = false` and `trial_registry_independently_attested = false`. Positive/negative synthetic diagnostic reason codes are preserved as supporting detail, never as capital release.

Adversarial tests explicitly submit massive fabricated positive scores with tight paired bootstrap confidence intervals and require `performance_verdict=INCONCLUSIVE`, `broker_execution_allowed=false`, `promotion_authorized=false`. Negative, flat, shuffled, cost-sensitivity, trial-count, source-SHA and undersized-fold controls remain deterministic. Python 3.12 only; NautilusTrader native event flow and vectorbt screen are separately pinned modeled comparators.

## Remaining empirical acceptance

Original versioned market/news/macro provider publication and correction receipts #25, original broker and custody account-level order/fill/fee/settlement bytes #26, genuine point-in-time walk-forward folds with source-consumption manifests #18/#9, independent registered-trial audit and human quant/model-risk/security signoff #27 are still required. This statistical reporting safeguard does NOT by itself estimate true after-cost alpha or justify paper/live risk-on execution. Parent #9/#5/#27 and Epic #2 remain OPEN.
