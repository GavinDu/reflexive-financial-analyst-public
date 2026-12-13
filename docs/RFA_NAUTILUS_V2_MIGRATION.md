# RFA NautilusTrader 2.x migration — research-only, not production certified

> Ported into main for epic #72 (2026-12-13) as a record of the NautilusTrader 2.x adapter boundaries. Its pins and run notes are historical: main pins `nautilus_trader==2.0.0rc10`, takes pgmpy from a fixed git commit, and runs its native engine jobs in GitHub Actions. `pyproject.toml` and `.github/workflows/tests.yml` on main win wherever this page differs.

**Status (2026-11-25): isolated PR #691 repair passed CPython 3.13.5 compilation and the full strict pytest suite (1,804 passed, no skips). Full Ruff remains at 474 findings, six fewer than the 480-finding baseline, with no new semantic findings.** This research-only repair remains on the draft stack; no merge, deployment, broker order, or production authority is implied.

## Exact dependency policy

- CPython **3.13.5 only** for RFA testing and branch integration. Do not add another Python runtime matrix.
- `nautilus_trader==2.0.0rc9` is a **pre-release** of the Rust + PyO3 v2 engine, published 2026-11-10. Python 3.13 wheels are available. An unqualified `pip install nautilus_trader` selects stable v1 and is invalid for this API.
- `vectorbt==1.2.1` remains the vectorized **research** engine; do not claim engine execution/fee equivalence.
- `pandas==3.1.0` remains pinned as RFA's data/report dependency and to satisfy vectorbt >=3.0.3. The official rc9 v2 wheel declares **zero mandatory runtime dependencies**, unlike the old Nautilus v1 wheel. V2's optional visualization extra pulls pandas and plotly, but RFA does **not** need it for ordinary DataFrame reports because pandas is a direct RFA dependency.
- `pgmpy==1.0.0` and all dependency pins remain unchanged. Its cold-cache invalid-escape failures are handled by the exact-source repair below; warnings are not filtered or suppressed.

Official vendor sources:
- <https://pypi.org/project/nautilus-trader/2.0.0rc9/>
- <https://github.com/nautechsystems/nautilus_trader/blob/v2.0.0rc9/MIGRATION_V2.md>
- <https://github.com/nautechsystems/nautilus_trader/blob/v2.0.0rc9/docs/getting_started/quickstart.py>
- <https://github.com/nautechsystems/nautilus_trader/blob/v2.0.0rc9/docs/concepts/backtesting/bar-execution.md>
- <https://github.com/nautechsystems/nautilus_trader/blob/v2.0.0rc9/docs/concepts/reports.md>

## Implementation boundaries

The local RFA `reflexive/research/nautilus.py` adapter now:
1. Checks `importlib.metadata.version("nautilus_trader") == "2.0.0rc9"` before initializing the native engine. A v1 install fails rather than exercising incompatible Cython imports.
2. Constructs `Equity`, `Bar`, `BarType`, `Money`, and related domain types from the **v2 `nautilus_trader.model` module**, using USD whole-share stock constraints, external DAY/LAST bars and original observed timestamps.
3. Uses `StrategyConfig` + `Strategy` from v2's public modules; targets are observed at a prior source session and emitted once at the **next observed source bar**. It does NOT invent a next-bar-open executable quote.
4. Creates a native `BacktestEngine` from `nautilus_trader.backtest`; selects `BookType.L1_MBP` and **`bar_execution=True`**, required for native OHLC execution in v2. `on_bar` fires after the OHLC path, so a new market order is submitted against the resulting **same next-bar close** in the no-latency model. The simulated price is not a witnessed exchange quote.
5. Supplies `MakerTakerFeeModel` at **venue initialization**, rather than storing fee metadata on the v1-style Equity; retains independent cash and fee checks.
6. Preserves the distinction between missing/unknown volume and an observed zero. Both are non-executable; close-only tests can proceed only with an explicit constant model capacity, labeled as an assumption and never sourced liquidity.
7. Uses **`BacktestEngine.generate_orders_report()`** (all orders, original native `ts_init`/`ts_last` nanosecond fields) and native fill/account/position reports. It rejects incomplete order coverage, failed orders, multi-execution orders, cash deficits and native-vs-reconstructed cash/position/fee mismatches. Do **not** replace it with `generate_order_fills_report()` alone: that filters never-filled orders and transforms timestamps.
8. Keeps `broker_execution_allowed=False`, `promotion_authorized=False`, `parity_certified=False` and source/PIT/broker ACK/partial-fill attestations false. The simulator does **not** model a T+ settlement cycle.
9. Uses one continuous backtest account for walk-forward test folds, without restarting the engine or manufacturing extra bars.

## Pinned pgmpy 1.0.0 strict-warning repair

The exact upstream pgmpy v1.0.0 source (tag commit `d1c4923674c430a61986dfcfe59f72fc8bbf79e8`) contains invalid Python string escapes in 15 lines across seven package files. The installed originals were SHA-256 matched against the tag's raw GitHub files. `scripts/patch_pgmpy_1_0_0_invalid_escape.py` verifies CPython 3.13.5, the installed `pgmpy==1.0.0` metadata version, and each complete original file hash before making only those line-level string-literal changes. It then checks each resulting file hash; `--check` is read-only and idempotent.

Apply the repair to the isolated test environment after dependency installation and before strict imports/tests:

```sh
python scripts/patch_pgmpy_1_0_0_invalid_escape.py
python scripts/patch_pgmpy_1_0_0_invalid_escape.py --check
```

This does not upgrade or repin pgmpy, change inference algorithms, or install warning filters. It fixes TeX escapes in docstrings, preserves the intended LaTeX table `\hline` output, and makes vendored ANSI regex strings raw. If any upstream file hash differs, the script refuses to patch.

The obsolete `patches/nautilus_trader_v1_231_0_pandas3_timestamp_utc.patch` is retained as historical v1 diagnostic evidence only. It does not apply to the Rust/PyO3 rc9 package and **MUST NOT be executed** in the v2 test environment. Never describe this source patch as a compiled fix.

## Free Agent Model only — integration verification gates

Use the **existing Replit RFA E2E Testing project** in Free Agent Model only. No model switch, paid tasks, background agents, new branches, GitHub Actions or broker/paper/live orders.

1. Verify exact committed PR #691 source, tree, branch base and all tracked Git blob hashes. Store immutable source copy separately from the app checkout.
2. Verify CPython 3.13.5 and perform full `python3.13 -m compileall -f -q .`. Fail closed for any compilation error.
3. Preflight **effective filesystem quota**, not just `df -h`. Avoid reinstalling full Torch/CUDA/Rust dependencies already present in the verified complete environment. The official rc9 binary wheel is large (~78 MB on Linux x86-64) but requires **no source rebuild** and no Rust/Cython compilation. Test v2 in an isolated, clearly identified environment/target; do not modify or mislabel the official v1 wheel.
4. Verify `version("nautilus_trader") == "2.0.0rc9"`, `python -m pip check`, v2 imports, original pandas/vectorbt/pgmpy versions, and the wheel's SHA-256/provenance, not just package metadata.
5. Apply and check the hash-pinned pgmpy repair. Run `tests/test_nautilus_v2_contract.py`, `tests/test_nautilus.py`, `tests/test_tri_engine_atomic.py`, `tests/test_engine_comparison_contract.py`, all other strict native tests and complete `pytest -W error` without importorskip/skips/xfail/mocks for native claims.
6. Compare full Ruff JSON by code, path, message and line against the saved **478-finding** baseline (at commit `4916a5d30f3c473ffefb2c746f81e92b620a9d1a`). All newly introduced violations must be investigated. Existing findings are not waived by a new version.
7. Audit actual v2 orders and events, `ts_init` and `ts_last`, total orders vs full report rows, modeled cash/fees/NAV, zero unaccounted order states, complete session coverage and deterministic two-run replay. Review any changed partial-fill, book, broker fee or cash semantics *as differences*, not parity.
8. If a native ABI/API mismatch or notebook timeout occurs, return complete traceback and the actual value types/field names, exact source lines, model version and log paths, then stop **without green claims**.
9. Quant challenger: judge no lookahead, source-vs-model timestamps, cash solvency, fee attribution, note missing original broker ACK, fill sequence, settlement and vendor PIT source. No production/paper capital authorization from E2E.

### Previous evidence before v2

On v1.231.0 + pandas 3.1.0, full strict Python 3.13.5 pytest had **1,786 passed / 11 failed**, all upstream `Pandas4Warning` for `Timestamp.utcnow()`; full Ruff **478 findings**. A separate warning-visible diagnostic used actual v1 native simulation and passed, but was never a strict pass. **None of those results are v2 test evidence.**

Replit quota and pgmpy cold-cache warning may remain independent failures; identify and triage them separately.
