# exploration/2: exposure matched inside condition buckets

`exploration/1` compared every condition bucket with a baseline at the strategy's average exposure. A strategy that holds
more in calm, rising markets then "beat" the baseline there only by holding more. `exploration/2` scales the baseline to the
exposure the strategy had in that bucket (docs/research/strategy-exploration-module.md, section 5).

## Known-answer check (200 made-up worlds, 2,520 days)

| World | Calm bucket marked `supports`, /1 | /2 |
|---|---|---|
| no edge, the book holds 0.99 when calm and 0.5 in stress | 53% | 3.5% |
| the same book with a true +5 bps a day when calm | 100% | 100% |

## Reruns, same inputs under both versions

`exploration/1` gave every earlier decision again (180 paper-batch runs, 24 synthetic news runs, 14 real-price specs).

| Run | `evolve_and_retest` under /1 | Changed under /2 |
|---|---|---|
| Real prices, 10 price-only specs, 2005-2026 | regime-gate-binary, regime-gate-soft, powerlaw-kelly | all 3 now `keep_watching` |
| Real news and prices, 4 specs | none | none |
| Synthetic paper batch, 180 runs | 30 | 6 now `keep_watching` (4 regime-gate runs, 2 recal-var-target), 2 new |
| Synthetic news, 24 runs | 4 | none |

The 2 new ones are recal-var-target and fhs-es-target in one no-effect world, both in falling markets: chance, or sizing
inside the bucket, which this check does not remove. In the no-effect worlds `evolve_and_retest` went from 4 of 60 to 3 of 60.

Run outputs: project files `condition-fix-rerun-20261223/` (not in the repository).
