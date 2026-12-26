# Rust core timings: paper simulation sweep (step 0)

Measured with `scripts/profile_paper_sweep.py`: 12 seeds (0-11) for every configuration. The default 6x1 case retains the original one-event-per-ticker workload; larger configurations use six months of synthetic news covering every ticker. Each candidate is evaluated against the same world, with the same news sentiment weights and a distinct threshold.

## Environment

- Machine: arm64 Darwin 27.2.0
- Python: 3.13.18 (CPython)
- pandas: 3.1.2

## Measured timings

All values are aggregate seconds across 12 seeds. The sweep total is `build_world + evaluation`.

| workload (tickers x candidates) | build_world | weights | check_causal | portfolio_series | evaluation | whole sweep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6x1 | 0.270 | 0.020 | 0.024 | 0.011 | 0.062 | 0.332 |
| 50x1 | 0.274 | 0.034 | 0.035 | 0.023 | 0.100 | 0.374 |
| 50x20 | 0.291 | 0.677 | 0.682 | 0.442 | 1.937 | 2.227 |
| 500x1 | 0.502 | 0.205 | 0.171 | 0.172 | 0.568 | 1.070 |
| 500x20 | 0.561 | 4.030 | 3.394 | 3.238 | 11.134 | 11.694 |

Note: `weights` is separately instrumented and its time is included in `check_causal`, which recomputes weights on truncated panels, as well as in `evaluation`. `portfolio_series` is called three times per evaluation. Consequently, these stage timings overlap and must not be added together to derive the sweep total.

## 500x20 cProfile

The separate cProfile pass uses the same 12-seed workload. The highest-own-time (`tottime`) functions were:

| function | calls | own time (s) |
| --- | ---: | ---: |
| `_hashlib.HASH.update` | 2,160 | 1.935 |
| NumPy ufunc `reduce` | 45,564 | 1.481 |
| pandas `expressions._where_standard` | 3,840 | 1.196 |
| pandas `missing._isna_array` | 13,680 | 1.032 |
| pandas `blocks.apply` | 6,960 | 0.600 |
| `_operator.mul` | 1,920 | 0.460 |
| `_operator.truediv` | 1,920 | 0.441 |
| `_operator.sub` | 2,400 | 0.410 |
| NumPy ndarray `round` | 720 | 0.286 |
| pandas `missing._pad_2d` | 240 | 0.286 |
| `numpy.ascontiguousarray` | 720 | 0.272 |
| NumPy `numeric.roll` | 1,440 | 0.243 |
| pandas `nanops._get_values` | 5,040 | 0.197 |
| `_operator.ge` | 2,640/1,920 | 0.175 |
| pandas `algorithms.diff` | 720 | 0.172 |

The profiler recorded 14,570,245 calls (14,338,477 primitive) in 13.073 seconds. The table lists all 15 functions ranked by own time.

## Interpretation

The original 6x1 workload takes 0.332 s across 12 seeds, correcting the earlier paragraph's inconsistent 0.321 s claim. At 500x20, the latest sweep takes 11.694 s, with evaluation accounting for 11.134 s and world construction 0.561 s. The separately instrumented weights, causal-check and portfolio-series paths become material at this scale, although their times overlap with evaluation and with one another.

The profile shows a mix of hashing, NumPy reductions and pandas/NumPy array operations. `_hashlib.HASH.update` is the largest own-time entry (1.935 s), followed by NumPy ufunc reduction (1.481 s), pandas conditional masking (1.196 s), missing-value detection (1.032 s), and block application (0.600 s). The top two consume 3.416 s, about 29.2% of the 11.694 s measured sweep; the top five consume 6.244 s, about 53.4%. These are profile own-time figures from a separate cProfile pass (13.073 s total profiled runtime), so the percentages are indicative rather than direct attribution of the unprofiled sweep. The profile does not establish that a Rust rewrite would eliminate these costs: hashing and native NumPy operations are already implemented below application-level Python, while pandas operations may involve Python dispatch and native array work. First investigate repeated hashing, reductions, DataFrame work and allocations, especially in weight calculation and causal checking. Per section 2 of `docs/FATE_VALUE_AND_RUST_CORE.md`, defer the Rust port until profiling and optimization show that vectorized Python is no longer sufficient.
