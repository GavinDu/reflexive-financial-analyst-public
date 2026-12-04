# Epic #2 atomic #52 — observed-only Bayesian likelihood ledger

**P0 bug:** \`rfa.bayes._score\` used \`observed=false\` hypothetical
evidence in its original posterior and family counterfactuals. A model or
user could create a seemingly very confident posterior by adding an
unobserved event with a high likelihood ratio — despite no outcome receipt.
This issue separates prediction requests (counterfactuals) from verified
*local observations* (still not independently witnessed upstream truth).

Fixes:
- End-to-end `rfa.answer` integration: news from local/unattested retrieval and hypothetical crash **assumptions** are `observed=false` for Bayesian arithmetic. The prior answer layer used `observed=true` for these synthetic scenarios and unverified publisher sentiment, creating fabricated high-confidence posterior evidence. These now remain only candidate VOI requests, never observed data.
- Only explicit \`observed=true\` rows enter current Bayesian posterior and
  family-removal counterfactuals; VOI temporarily activates exactly one
  hypothetical observation in an **isolated copied** data set.
- Strict finite typed likelihood and reliability bounds, explicit
  observed Boolean, bounded evidence IDs, reject unknown/executable fields
  and duplicate IDs; no NaN/Infinity/negative/bool LR.
- **News syndication is always capped to one unverified news family** for
  \`news:\`, \`news/\`, \`news\` or explicit source-family tags. No publisher
  name is treated as independently verified corroboration.
- Stable log-sum-exp posterior computation avoids silent float overflow and
  product underflow when many synthetic independent evidence families exist.
- All Bayesian outputs remain \`heuristic_bayesian\`, research-only,
  \`human_review_required\`, and do not authorize a broker or risk increase.

## Quant challenge / residuals

A self-declared \`observed=true\` or unfamiliar bogus family label **is not
source custody**. This module validates shape and model arithmetic only.
Source-family independence, original vendor snapshots/clock/receipts,
statistically calibrated likelihood-ratio estimation and dependence testing
remain parent #5/#24/#25. The frozen proof of concept does not establish
reliable posteriors, market alpha, or permission to trade. In particular,
with 125 synthetic observations, the model may report very high posterior
confidence but **must not** promote these to production without externally
verified evidence and walk-forward calibration.

Adversarial Python and installed \`rfa-bayes\` CLI cases check actual vs
hypothetical, 1-family rebroadcast, numerical malformations, unknown tool
fields and immutable value-of-information calculation. Python 3.12 only.
