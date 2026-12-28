# Fate rule on compounded value, and where the Rust core lives (decided 2026-12-20)

This document records two design decisions and what each changes. It changes no code. The code changes it describes come in later PRs, each against the reference noted here.

Standing rule: this repository defines contracts and schemas; it does not collect or store market data. Real prices reach a run through a data provider and the data contracts (`PriceBar`), never through a fetch inside the research stack.

## 1. Compounded holding value in the fate rule: blend

**Decision.** Compounded holding value takes part in the fate decision, and the statistical tests stay in place. Value does not replace the rule, and it is not only reported next to it.

**What "holding value" means here.** The value of the main-flow book after every reallocation, with all previous allocation actions combined: the candidate's net returns are layered on the main flow at the policy's `integrate_weight`, and the result compounds from one day to the next. It is not the candidate run as a separate portfolio.

**What changes in `papers/fates.py` (new policy version `paper-fate/2`).**

| Step | `paper-fate/1` (today) | `paper-fate/2` |
|---|---|---|
| 1-3: holdout, replication, cost stress | unchanged | unchanged |
| 4: standalone edge (deflated Sharpe, excess over the B1-sized baseline, Holm) | unchanged | unchanged |
| 5: INTEGRATE | mean of `blended - main` > 0, block bootstrap, Holm across the day's family; drawdown no worse than the limit | mean of `log(1 + blended) - log(1 + main)` > 0, same block bootstrap and Holm; drawdown limit unchanged. This is the compounded growth of the book with the candidate layered on against the book alone |
| 6-7: KEEP_INDEPENDENT, REDUNDANT_WITH_MAIN | unchanged | unchanged |

New metrics reported with every `paper-fate/2` recommendation:

- `value_main_final`, `value_blended_final`: compounded value of each path from 1.0;
- `value_ratio_final`: `value_blended_final / value_main_final`;
- `log_growth_incremental`: the step-5 bootstrap result on the daily log-growth difference.

Why the tests stay: one final compounded number from about a year of sessions cannot tell skill from luck. In the Dec 17 simulation, a planted effect of 0.05 was recovered in only 2 of 12 seeds. The sum of daily log growth is the log of the final value ratio, so testing its mean tests the compounded value with the same block bootstrap and multiple-testing control as the rest of the rule.

**What does not change.**

- `EvidenceBundle`, `StrategyReturns` and their schemas. Daily gross returns, turnover and cost are enough to compound the value path.
- Market-neutral candidates are still judged against cash.
- `paper-fate/1` recommendations keep their version and stay valid; nothing is re-decided retroactively.
- `exploration` reuses the fate rule, so it picks up `paper-fate/2` without its own change.

**Status (2026-12-21).** Implemented in `reflexive/research/papers/fates.py`; `FatePolicy(version="paper-fate/1")` still gives the old rule. Since `paper-fate/3` (2026-12-23) the fake-skill checks can stop an approval after the same numbers ([research/skill-checks.md](research/skill-checks.md)). Since `paper-fate/4` (2026-12-23) a main book that nobody supplied decides nothing in steps 5 to 7 ([research/no-main-book.md](research/no-main-book.md)). Since `paper-fate/5` (2026-12-24) news that a model scored after the fact can't be judged on ([research/news-sources-and-scoring.md](research/news-sources-and-scoring.md)). The default is now `paper-fate/6` (2026-12-25), where the reported trading must be enough for the positions ([research/reported-trading.md](research/reported-trading.md)). `tests/test_fate_rule_v2.py` checks that the value metrics equal the product of `1 + r` and agree with `simulation.holding_value` (PR 128).

### Risk overlays (added 2026-12-21, part of `paper-fate/2`)

The 20 Dec paper batch found that the rule could not credit a sizing overlay: the skewed-ES sizing cut drawdown at the same Sharpe but scored "no usable edge", because step 4 asks for a return edge. An overlay does not claim one.

**Contract.** `EvidenceBundle.overlay_comparator` (optional): the same book under the sizing the overlay would replace, as daily gross return and turnover on the bundle's dates and cost. In `exploration.explore`, pass `overlay_comparators={spec_id: StrategyReturns}` (role `baseline`, same cost and evidence kind as the candidate). A bundle without it hashes as before.

**Rule for an overlay.** Steps 1-2 are unchanged. Steps 3-6 are replaced:

| Step | Overlay test |
|---|---|
| Matching | Scale the comparator to the overlay's realised volatility. Cutting exposure alone then earns nothing. |
| Risk | Downside semivariance (mean squared loss on losing days) lower than the matched comparator's: paired block bootstrap, percentile p-value. |
| Same return | Mean daily log growth no more than `overlay_growth_margin` (0.5% a year) below the matched comparator's: non-inferiority, same bootstrap. |
| Drawdown | Max drawdown no deeper than the matched comparator's (point estimate). |
| Cost | If the growth gap is inside the margin at the assumed cost but outside it at the stressed cost: `COST_FRAGILE`. |
| Family | The larger of the two p-values is Holm-adjusted across the day's overlays (its own family). |

All hold: INTEGRATE (`RISK_OVERLAY_LESS_DOWNSIDE_SAME_GROWTH`), meaning replace the sizing, after human approval. Otherwise DISCARD with `NO_USABLE_EDGE` and the failed parts named. An overlay is never KEEP_INDEPENDENT.

**Why downside semivariance and not max drawdown is the tested statistic.** Max drawdown is set by one or two episodes. In a check with 2-state crash worlds (5 years) and sizing that ignored the crash state, a block-bootstrap test on max drawdown at matched volatility credited 20-23% of those overlays at a 5% gate. The downside-semivariance test credited 5% (200 worlds), and found a planted state-aware overlay in 52% of worlds. Max drawdown and 97.5% ES are still reported, and drawdown must not be worse.

**Open item.** The layering uses a fixed weight, rebalanced daily, as step 5 does today. Layering on the candidate's own reallocation dates instead would need the reallocation path in the contract. That is a later decision.

## 2. The Rust core lives in this repository

**Decision.** The Rust core is built inside this repository, not in a separate one.

**Layout.**

```
crates/
  Cargo.toml          workspace
  rfa-core/           numeric core: portfolio series, net returns, compounded value path, drawdown and risk
  rfa-py/             PyO3 bindings, compiled into `rfa_core/_native` by `pip install`
  rfa-cli/            batch CLI for seed and parameter sweeps
```

**Rules.**

- Rust is required (owner, 2026-12-26: "Require Rust"): each rule lives once, in Rust. When a rule moves, its Python version goes to `tests/python_reference.py`, where a test compares every result with it.
- `pip install` compiles the extension, so installing needs a Rust toolchain. Without a build, or with one from older source, `import rfa_core` stops and names the command that fixes it.
- An approval records the core version it was judged with, next to the hash of the candidate's file. When the core version changes, the approval stops being live, as it already does when the candidate's file changes.
- Only the `rfa_core` package loads the extension. It is its own group, `core`, in `docs/MODULE_BOUNDARIES.md` and `tests/test_module_boundaries.py`, and imports nothing else from the project.
- The Rust core reads and writes contract records only; it fetches no data.

**What changes in the build and CI.** The Python package keeps setuptools, and `setuptools-rust` compiles `crates/rfa-py` as part of it. Every CI job that installs the project builds the extension, one job also lints and tests the Rust code, and the security audit covers `crates/Cargo.lock`.

**Status (2026-12-23): step 1 is done, and the port waits.** One 12-seed sweep (the 15 Dec news simulation: 2 worlds x 12 seeds x 3 ideas, one process) took 31 seconds. About 70% of that was two Python loops, `selection_bias.block_bootstrap_pvalue` and `skill_checks.slide_pvalue`, not the backtest or the value path, which were about 4%. The causal check took about 0.01 seconds per idea; only `regime_gate`, which fits its market states day by day, was slow (16 seconds). The slow loops are now rewritten in Python, and `tests/test_faster_loops.py` keeps the old ones as the reference. The sweep now takes about 8 seconds, and a Rust trial of the same two loops took about the same. Look at the port again if a run that is repeated often still takes over 10 minutes and most of that is number loops, or if intraday data comes in.

**Status (2026-12-25): the core library is ported for coherence, not only speed.** The owner decided that the port does not wait on timings: its purpose is one coherent core library, implemented once in Rust (`crates/rfa-core`) and used through the PyO3 extension (`rfa_core_native`) and the batch CLI, so the core rules live in one place. The Python implementations stay the reference, pinned by parity tests, and the default when the extension is not built. Speed is a side result: computing the evaluator's world hash and holdings series once per world took the 500x20 sweep from 10.7 s to 7.6 s.

**Status (2026-12-26): one door, and the same floats.** With the extension installed, every daily news record got another evidence fingerprint than without it, because three Rust functions added up or divided in another order than Python (differences near 1e-16; no decision changed). Plain Python had the same problem: pandas 3.1.2, which the project pins, adds up in another order than the 3.0.5 behind the stored runs. The order is now written out in both languages, it is the one behind the fingerprints on file, and `tests/test_core_exact.py` compares every bit. All callers take the extension from `rfa_core`, which refuses a build of another version.

**Status (2026-12-26, later): Rust is required.** The Python copies of the value path, the news weights, the status steps and the snapshot choice inside the wrappers are gone from the package. The other rules that Rust already holds move next. The Rust linear program for the allocator is removed: nothing used it, it gave slightly different weights than SciPy, and it brought in most of the outside Rust code.

**Status (2026-12-26, luck tests).** The block bootstrap, the overlay's downside test, the volatility match and the drawdown run in Rust, and every stored verdict keeps its fingerprint. Python draws the random block starts, so a seed keeps its p-value. The overlay's growth test stays in Python for now: Rust's `log1p` gives another last digit than NumPy's, which would change the metrics on file.

**Status (2026-12-26, simulator).** `backtest_from_returns` checks its inputs and builds its report in Python, and the day-by-day simulation runs in Rust. Every float and every error message is the one the Python loop gave.

**Status (2026-12-26, tax, snapshots and status steps).** Tax brackets, the netting of gains, the choice of snapshots, the axiom steps and the candidate's status steps run in Rust, and the wrapper module `rust_core.py` is gone. Rust's copy of the snapshot choice was still at `snapshot-selection/1`; it now knows the producer, as `/2` does. The two steps of the paper pipeline (`discard`, `integrate`) were missing from the status rule and are in it now.

**Status (2026-12-26, fake-skill statistics).** The calendar slides, the least trading, Holm and the cost stress run in Rust, with every stored fingerprint unchanged. Still in Python, because moving them would change last digits on file: skew and kurtosis (NumPy's power), log growth and the overlay's growth test (NumPy's `log1p`), the deflated Sharpe built on them, and the scenario CVaR (a BLAS product). NumPy already gives those digits by chip.

**Status (2026-12-26, rules).** The fate rule, the exploration decision, the Bayes update of `rfa.bayes`, and the tax lots (holding period, which lots to sell, wash sales) run in Rust. The Lean check compares its proofs with the exploration decision as the project runs it, so now with Rust. `resolve()`, which settles hypotheses, stays in Python until the last frozen row is settled in July 2027: the locked scoring rules call it. The allocation solver stays with SciPy.

**Status (2026-12-27, the last statistics).** The Sharpe ratio with its skew and kurtosis, the deflated Sharpe, log growth and the overlay's growth test, the expected shortfall, the correlation with the main book, and the losses and limits of the final risk check run in Rust. The exponential, the logarithms and the error function come from the `libm` crate instead of the system's math library, so these numbers no longer depend on the computer. The price is a one-time change of the last digits of the reported statistics on file. No decision and no evidence fingerprint changes. The statistics of the pandas risk report (`risk_report`, walk-forward) and the planning figures that say how large an edge a test could find stay in Python.

**Order.**

1. Time one full 12-seed sweep and the causal check path. Nothing is ported before this; if vectorized Python is fast enough, the port waits.
2. Port the backtest and the compounded value path, with parity tests.
3. Port the fate rule only after `paper-fate/2` has landed in Python, so the port has one reference. The checks of `paper-fate/3` are a separate step after it (`papers.skill.apply_checks`).
4. Ledgers, the snapshot reader and as-of selection, the allocator and tax follow if the timings justify them.
