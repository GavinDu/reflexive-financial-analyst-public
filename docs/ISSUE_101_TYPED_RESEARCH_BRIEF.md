# Epic #2 atomic #101 — last-mile research brief type safety

## Identified reporting contract defect

The independently recomputed final-target advisory gate (#87) rejects malformed policy controls, but `rfa.brief.apply` still dereferenced caller-owned research sections without verifying mapping structure. A malformed regime/book/proposal/tax object could raise an uncontrolled exception while formatting. Worse, using `float()` on total book value, tax estimates and percent scalars silently turned `True` into 1, string numbers into verified-looking amounts, or allowed `nan`/Infinity in a human-facing decision report. This is not execution authorization, but it can undermine model-risk review and reproducibility.

## Narrow implementation and tests

The display boundary now accepts only actual dictionaries for any present `regime`, `book`, `proposal`, `tax_costs`, `order_plan` and nested tax `evaluation` sections. Missing optional sections remain allowed. All displayed monetary and percentage values must be genuinely typed finite Python numerics, not bool/string/nested or nonfinite. Monetary amounts cannot be negative. Unknown optional numbers remain modeled zero or `n/a` per the existing report contract. Rendered gate and paper-screen flags are still independently recomputed; `HOLD` remains the only decision and no order submission is enabled.

Direct Python and real installed `rfa-brief` CLI adversarial cases reject malformed sections, injected boolean/string/nonfinite numbers and invalid tax/total NAV with explicit errors and no partial report. Valid cases check unchanged input and text/CLI parity. Python 3.12 only; pinned genuine NautilusTrader and vectorbt comparator jobs remain independent backtest regressions.

## Skeptical quant architect limits

This patch is strictly *reporting input hygiene*, not a complete sanitization of Markdown from research news and text, so hostile narrative text remains untrusted data that downstream consumers must not execute or treat as approval. A valid amount is not reconciled custody NAV; estimates lack original venue fees, tax lots and independently witnessed quotes. True first-known source evidence #25, authenticated broker order and cash receipts #26, independent release #27, complete #8/#12/#17 and net-after-cost OOS proof #9 remain OPEN. The rendered report never grants real paper/live trading permission.
