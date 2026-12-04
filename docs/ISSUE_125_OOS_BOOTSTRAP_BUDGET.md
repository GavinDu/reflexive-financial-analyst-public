# Epic #2 atomic #125 — bounded modeled fold-bootstrap work and finite economics

## Principal-quant numerics/resource findings

`evaluate_matched_folds` consumes user-supplied model scores to construct paired 21-session OOS fold comparisons. This **source-free synthetic evaluator** already reports independently unverified economic alpha as `INCONCLUSIVE` (#113), but allowed an arbitrarily large input fold array with `bootstrap_resamples<=100000`. Its Python moving-block resampler has work roughly proportional to fold count × resamples, allowing a valid research manifest to schedule unreasonable CPU time. A `FoldEngineScore.gross_return` was only bounded below at -100%; a finite but enormous modeled positive return (e.g. 1e308) could overflow the compounded NAV/CVaR/CI computations and yield NaN/Inf or late JSON-hash exceptions.

## Scoped safety and methodology contract

A deterministic workload preflight now limits models to 10,000 matched OOS folds and 20 million bootstrap fold-resample draws *before* expanding/validating all submitted fold objects or starting a bootstrap. `FoldEngineScore` strictly rejects an absurd modeled simple 21-session gross return above +1,000,000 (already far beyond a plausible unlevered investment return; this is **only a numeric envelope, not a data authenticity test**). Net-of-cost fold output and compounded modeled equity explicitly reject nonfinite results before statistics or serialization. Bounded legitimate synthetic positive/negative, cost-sensitive, CI and deterministic SHA behavior remain the same, including intentionally forged +100 simple-fold-return tests from prior #113.

Adversarial tests cover too many malformed fold rows (outer bound checked before Pydantic validation), enormous resampling work checked before the bootstrap function is called, extreme finite gross scores, repeated large finite returns overflowing compounded modeled equity, and valid deterministic yet unauthorizing positive synthetic fold comparisons. Python 3.12 only; pinned genuine NautilusTrader and vectorbt remain independent model-comparison CI, not source of original fills.

## Residual skeptical quant blockers

This **does not** change the bootstrap method into an independently validated statistical study. Fold independence, stationarity, chronological first-known features, registered trial count, actual fills/cash/fees and sources remain self-asserted. Historical 21-session extreme outcomes should be inspected as bad data rather than normalized away; sample power and selection bias require separately preregistered evidence. #9 genuine matched net-after-cost OOS validation, first-known vendor #25, original broker/custody #26, independent human release #27 and Epic #2 stay OPEN. `performance_verdict` remains `INCONCLUSIVE`, with no broker or risk-increasing paper authorization.
