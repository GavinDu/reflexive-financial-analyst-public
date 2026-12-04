# Evidence-parameter calibration

Calibrated against the labeled Oct-2026 Hormuz/Ukraine energy-shock
case (`events/oct2026_hormuz_ukraine.md`) via
`reflexive/bayes/calibrate.py`.

## Method

Grid-searched 2700 sensitivity x weight combinations.
Scored on sign-correctness: real_yield evidence > 0 (rates channel
dominated), inflation evidence > 0 (oil -> expectations), plus a
dominance bonus when the rates signal exceeds the inflation signal.
Ties broken conservatively toward the pre-existing defaults.

Baseline (pre-calibration defaults) score: 5.
Best score: 5.

## Parameters (smoke test — NOT calibrated)

> Honest label (2026-10-23): the grid search below scored the baseline
> and the best candidate identically (5 = 5) on the single labeled case,
> so the "calibrated" values are the pre-calibration defaults. Treat this
> file as a smoke test of the calibration machinery, not as fitted
> parameters. Real calibration needs a labeled episode library
> (≥30 episodes) or the prediction ledger's scored outcomes.

```python
EVIDENCE_PARAMS = {
    "inflation": {"sens": 0.15,
               "weights": {
                   "weekend gold fear (PAXG)": 1.0,
                   "inflation expectation gap": 1.0,
               }},
    "real_yield": {"sens": 0.2,
               "weights": {
                   "real 10y yield level": 1.0,
                   "rates-channel pressure": 0.75,
               }},
    "growth": {"sens": 0.25,
               "weights": {
                   "growth composite": 1.0,
                   "equity trend 63d": 0.5,
               }},
    "credit": {"sens": 25.0,
               "weights": {
                   "HY spread z": 1.0,
                   "HY spread velocity": 0.5,
               }},
    "vol": {"sens": 2.0,
               "weights": {
                   "realized vol z": 1.0,
                   "vol acceleration": 0.5,
               }},
}
```

## Limitations

- ONE labeled case: this is a sign-correctness smoke test, not a
  statistical fit. Re-run as more labeled cases accumulate.
- The case narrative is hand-encoded as factor z-scores; the
  calibration inherits that encoding's judgment calls.
- `_channel_pressure_z` only measures the rates channel, so it
  fires positive by construction once the import works. Its
  weight tunes how much that (crude) signal matters, not whether
  rates genuinely dominated.

## Checks

- real_yield positive (+2)
- inflation positive (+2)
- real_yield dominates inflation (+1)
