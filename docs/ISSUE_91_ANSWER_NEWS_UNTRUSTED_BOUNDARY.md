# Epic #2 atomic #91 — untrusted news as bounded unobserved research context

## Reproduced trust and numerical gap

The existing historical question loader (#50) emits bitemporal local news records with a single unverified source-family label and explicit `model_evidence_eligible=false`. The direct `rfa.answer.apply` public API, however, accepted arbitrary `question.retrieved_news.events` and silently coerced sentiment, severity and reliability with `float()`. A boolean or numeric string could become a quantified likelihood request. Nonfinite/out-of-range values could leak into the Bayesian VOI layer or the JSON output. The first 50 entries were silently selected regardless of input length, and arbitrary unknown nested keys could be copied into `answer.sources.news`.

## Independently testable implementation

The direct answer boundary now requires a bounded data-only news envelope and at most 50 typed events, with unique stable event IDs, bounded source/headline/receipt text and entities, and finite non-boolean numerical sentiment [-1,1], severity [0,1], reliability [0,1]. Unknown nested tool/policy/approval fields and affirmative model-evidence/broker/independence claims fail closed; numeric bool-equivalent values cannot masquerade as true/false authority flags. All malformed rows reject **before** Bayesian calculation or installed-CLI output. Valid text, including prompt injection strings, is preserved unchanged and never executed. Each news observation remains `observed=false`, `news_unverified_single_family`; its heuristic model signal contributes *value of information*, not observed posterior movement.

Direct `rfa.answer.apply` adversarial tests and real installed `rfa-answer` subprocess tests exercise invalid metrics, metadata, duplicate/oversize records, no output on failure and valid Bayesian prior/VOI invariants. Python 3.12 only.

## Principal quant/security caveat

A locally well-formed news event, source-family label, and claimed receipt timestamp do **not** prove independently witnessed publication or first availability; source provenance #25 is still external. A restrictive in-process data schema does not substitute for agent/tool execution reachability or genuine source-family dependence modeling, still parent #24/#13. Model posterior calibration and risk-increasing paper/live release remain unproven (#5/#9/#27), and original broker fills #26 remain unavailable. No new order, tool, external news retrieval, or broker-write capability is added. Pinned NautilusTrader is still the genuine native **modeled** event engine and vectorbt the vectorized research baseline.
