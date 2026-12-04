# Epic #2 atomic #67 — heuristic regime input completeness and finite values

## Independent finding and change

The old local `rfa.regime.classify` substituted zero for every absent core
indicator: `{"trend": 0.9}` was interpreted as low volatility and no credit
stress and labelled **expansion**; `{"unknown": "text"}` could be labelled
**stable** with an apparent nonzero "confidence". String and boolean values
could be coerced into real numeric readings; NaN/Infinity could create
uninformative/incorrect labels. Separately `rfa.strategic.apply` converted
a zero governor to 1.0 through `or 1.0`.

This focused fix requires **three explicit finite numeric core indicators**
(`trend`, `volatility`, `credit_stress`) and permits the optional
`real_yield_change`. Missing required data yields `unknown`, scalar
0.0, confidence 0.0, and deterministic failure reason; invalid *present*
readings fail closed. A valid observed numerical zero stays zero. Unknown
caller metadata cannot boost confidence. An explicit zero governor is
preserved by strategic sizing, while invalid governor values fail.

## Principal quant challenge and boundaries

- This is a fixed coarse heuristic, **not** a statistically calibrated
  regime posterior or independently useful HMM. Reported confidence counts
  provided fields, NOT empirical reliability.
- Core feature units, normalization, as-of source availability, vintage
  provenance and calibration are still external/parent research work. A
  malformed semantic measurement of the right numeric type is not
  detectable by this input contract.
- `rfa.strategic.apply` remains a research prior, not a trading gate.
  Neither a valid regime nor a caller-supplied numeric governor is a release
  decision. The independent final-target risk screen and separate human
  approval must remain mandatory.
- Parent #8/#11/#12, first-known market evidence #25, and independent
  release #27 stay **open**. No broker actions, alpha or paper-risk increase.
