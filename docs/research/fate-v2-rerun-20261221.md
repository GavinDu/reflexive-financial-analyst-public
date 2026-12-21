# paper-fate/2 on the 20 Dec paper batch (synthetic)

Rerun of the 20 Dec batch (docs/research/paper-batch-20261220.md) under `paper-fate/1` and `paper-fate/2`: same 18
synthetic worlds, 10 specs, rule-check grade only (mechanics, not market evidence). Five specs that resize the same book
were declared overlays before the rerun and given their 20 Dec comparators.

| Overlay | Vol vs comparator | Max DD gain, raw | Max DD gain, matched vol | Log growth gap, matched | Credited |
|---|---|---|---|---|---|
| fhs-es-target (skewed-ES sizing) | 0.75x | +8.3 pts (18/18) | +0.7 pts (13/18) | 0.00%/yr | 0/18 |
| recal-var-target | 1.12x | -2.6 pts (0/18) | +0.5 pts (15/18) | +0.12%/yr | 0/18 |
| regime-gate-binary | 1.21x | -4.4 pts (5/18) | +0.1 pts (9/18) | -0.49%/yr | 0/18 |
| regime-gate-soft | 1.10x | -2.1 pts (6/18) | +0.2 pts (7/18) | -0.47%/yr | 0/18 |
| es-risk-parity | 1.16x | -2.8 pts (7/18) | +0.0 pts (9/18) | -0.92%/yr | 0/18 |

The skewed-ES sizing's drawdown cut is lower exposure: scaled to the same volatility, plain Gaussian ES sizing has the
same drawdown, ES and growth. No overlay was credited; 6 of 90 runs had both raw p-values below 5%, none after Holm.

Return strategies: no decision changed between the two versions.

Run outputs: project files `fate-v2-rerun-20261221/` (not in the repository).
