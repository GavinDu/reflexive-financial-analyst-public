# RFA CI and Simulation Performance Baseline

**Baseline snapshot:** 2026-12-08  
**Platform:** GitHub-hosted `ubuntu-24.04`, Linux x64, CPython 3.13.18  
**Dependency manifest SHA-256:** `88d09e6a6ad3ce308802b0bd55e2b95f5c06fed2f0de3593c04c5da4baaba0f8`  
**Workflow:** [RFA Offline E2E and Qualification](../../.github/workflows/tests.yml)

This report records the original slow qualification observation and the first instrumented warm-cache measurements. It is a baseline, not a claim that the instrumentation change itself accelerated dependency installation. The workflow already used `actions/setup-python@v7` with `cache: pip` and `cache-dependency-path: pyproject.toml`.

## Executive summary

- The original slow job reported dependency installation at approximately **40m 17s of 40m 23s**. GitHub job metadata shows that the install step never completed before the job failed; its exact internal pip sub-operation was not recoverable from the retained job log.
- Instrumented warm-cache pytest runs completed dependency installation in **30.64s** and **31.10s**.
- The full pytest suite completed in **127.85s** and **130.46s**, respectively, with warnings treated as errors.
- The final exact-HEAD qualification run passed all required jobs.
- The canonical synthetic simulation benchmark now runs on every offline core-E2E qualification and produces repeatable fixture and output hashes.

The observed difference between the original stalled run and the later warm-cache runs is substantial, but it is **not a controlled cold-versus-warm experiment**. The original cache state and detailed pip logs are unavailable. Do not attribute the original 40-minute stall to one dependency or assume that a new Docker image is necessary.

## Original slow-run observation

| Field | Value |
|---|---|
| Workflow run | [47968351144](https://github.com/GavinDu/reflexive-financial-analyst-public/actions/runs/47968351144) |
| Job | [147468646494 — Full original pytest suite](https://github.com/GavinDu/reflexive-financial-analyst-public/actions/runs/47968351144/job/147468646494) |
| Branch / commit | `feat/epic12-source-vintage-issue20` / `3ce6cf11e2ba71d163ce62cb8247152a556d6b4a` |
| Reported install duration | Approximately 40m 17s |
| Reported total job duration | Approximately 40m 23s |
| Job API metadata | Install step started at 12:51:07Z and remained `in_progress` when the job failed at 13:36:01Z |

The original report identified a pgmpy VCS install from immutable revision `9f61170f42cbbe72b597823c236c53cd46fae7f8`. The raw job log was not available for a reliable per-command breakdown, so the cause of the long stall remains unproven. In particular, the workflow already had pip caching configured; the evidence does not support saying that no pip cache existed.

## Instrumented full-pytest measurements

### First instrumented warm-cache run

Workflow run [48088045130](https://github.com/GavinDu/reflexive-financial-analyst-public/actions/runs/48088045130), commit `ec54197086da9aae070dd93fb513518212b6174c`.

The setup-python log explicitly reported a cache hit for the primary key.

| Phase | Duration |
|---|---:|
| pip upgrade | 2.008s |
| editable install `.[dev]` | 30.636s |
| `pip check` | 0.216s |
| installed package inventory | 2.029s |
| full offline pytest command | 130.045s |

Pytest result: **2,136 passed, 10 skipped** in 127.85s. The job's overall workflow attempt failed only because Ruff reported EXE001 for an unused shebang on the new helper; the shebang was removed in a follow-up commit. The test, dependency, package, native-engine, accounting and security jobs passed.

### Final exact-HEAD run

Workflow run [48088854777](https://github.com/GavinDu/reflexive-financial-analyst-public/actions/runs/48088854777), commit `722f67ad6da666b6043d5fe92dd7080ba0522155`.

The setup-python log again reported a cache hit.

| Phase | Duration |
|---|---:|
| pip upgrade | 1.184s |
| editable install `.[dev]` | 31.097s |
| `pip check` | 0.207s |
| installed package inventory | 0.748s |
| full offline pytest command | 132.300s |

Pytest result: **2,137 passed, 10 skipped** in 130.46s. Ruff, compilation, dependency validation, synthetic E2E, native VectorBT, native NautilusTrader, cross-engine comparison, quant accounting, dependency audit, package build and exact-HEAD qualification all passed.

## Core offline E2E and simulation benchmark

The same final run measured the core-E2E job independently:

| Phase | Duration |
|---|---:|
| editable install `.[dev]` | 43.984s |
| `pip check` | 0.335s |
| offline synthetic E2E | 6.245s |
| deterministic simulation benchmark command | 2.625s |

The offline synthetic E2E completed all stages and independently verified its evidence archive. The simulation benchmark ran with OS-level network isolation and used:

- 2,520 synthetic business sessions and 3 fictional symbols
- Fixed seed `20261206` and as-of `2026-12-04T21:00:00Z`
- 3 warm-up iterations and 15 measured repetitions
- CPython 3.13.18, NumPy 2.5.5, pandas 3.1.2
- Canonical pandas/NumPy backtest, 5 bps costs and 2% annual risk-free rate

| Benchmark phase | Median | p95 | Min | Max | Std. dev. |
|---|---:|---:|---:|---:|---:|
| Fixture build + validation | 45.681ms | 70.233ms | 44.520ms | 70.233ms | 6.162ms |
| Canonical backtest | 60.588ms | 62.070ms | 60.336ms | 62.070ms | 0.541ms |

Stable identifiers:

- Fixture SHA-256: `eb118abd26c19d7572d27c7fa2b77b7eae90ee5cc9f41c1a2eddfab83fb362ae`
- Simulation output SHA-256: `4c6f1ae58fd15306cd4fd1be62b375ef46dd26a09cd02ffde6ebdbea5e9044e3`

These are baseline timings, not evidence of a before/after hot-path optimization. The benchmark verifies that fixture and simulation output hashes remain identical across repetitions.

## Interpretation and decisions

1. **Keep the existing pip cache.** It was already enabled and produced explicit cache hits. Warm installs measured around 31–44 seconds.
2. **Do not adopt a prebuilt Docker baseline yet.** The warm path is already far below the 5-minute target. A container image would add build, registry, provenance and refresh complexity without a demonstrated warm-run benefit.
3. **Investigate the original cold/stalled path separately.** A true cache-miss run is still needed to separate dependency-source latency, downloads, VCS clone/build and install work.
4. **pgmpy remains a VCS dependency.** In the first instrumented warm run, pip still cloned the exact pinned SHA and built a wheel. The observed clone/resolve and wheel-build operations were each only a few seconds; that alone does not explain the original 40-minute stall.
5. **Keep pytest and simulation measurements separate.** The final full pytest run was about 130 seconds; the canonical simulation benchmark was about 61ms median for the backtest phase.

## Follow-up work and closure status

- [Issue #39 — Dependency provisioning and pgmpy wheel reuse](https://github.com/GavinDu/reflexive-financial-analyst-public/issues/39): **closed as not planned** after a true no-cache install completed in 40.325s and `pip check` in 0.264s. The exact pinned pgmpy revision cloned and built successfully; no separate wheel pipeline, dependency substitution or container baseline is justified by the measurements.
- [Issue #40 — Simulation throughput and hot-path optimization](https://github.com/GavinDu/reflexive-financial-analyst-public/issues/40): **closed as not planned** because the deterministic canonical backtest measured 60.588ms median / 62.070ms p95 and native-engine tests remained within measured ranges; no safe optimization beyond the noise band was identified.
- [Issue #45 — Independent quant and CI/platform review](https://github.com/GavinDu/reflexive-financial-analyst-public/issues/45): **open; sole remaining Epic #36 closure gate**. Qualified independent reviewers must explicitly record PASS verdicts before the epic can close.
- Parent epic: [#36 — Accelerate offline E2E dependency provisioning and simulation throughput](https://github.com/GavinDu/reflexive-financial-analyst-public/issues/36).

No dependency versions, native-engine versions, test selection, warning policy, offline isolation or live-data boundaries were changed to produce this baseline.

## Native-engine and qualification timing

The final qualification run also recorded the following job-level step durations. These are observed wall-clock step durations from the same GitHub-hosted runner family; they include the actual test/engine invocation but exclude job queue time.

| Job phase | Dependency install | Actual engine/test phase |
|---|---:|---:|
| NautilusTrader 2.0.0rc10 | 34s | 10s |
| VectorBT 1.2.1 | 58s | 19s |
| Same-input cross-engine comparison | 64s | 26s |
| Quant accounting/reconciliation | 62s | 2s |
| Full pytest | 35s | 132s |
| Core synthetic E2E | 46s | 6s |

The dominant repeatable overhead in the independent matrix is per-job dependency installation (31–64 seconds), not the native engine test execution. The canonical backtest itself is approximately 61ms median for 2,520 sessions and three synthetic symbols.

## Hot-path optimization decision

No safe simulation hot-path code change is justified by this baseline:

- The canonical backtest is already approximately 60.59ms median / 62.07ms p95 for the fixed 2,520-session workload.
- Native VectorBT and NautilusTrader qualification invocations completed in 19s and 10s, respectively.
- Cross-engine comparison completed in 26s.
- The benchmark hashes remained stable across repetitions.

Optimizing financial accounting or native-engine behavior without a profiled bottleneck would introduce correctness risk for negligible measured benefit. Retain the benchmark as a regression guard and revisit only if a representative production-scale workload or future CI trend identifies a hot path beyond the current noise band. Do not replace native engine execution with mocks or reduce test coverage to improve timings.


## Latest exact-HEAD qualification after probe workflow cleanup

The main-branch run [48092830089](https://github.com/GavinDu/reflexive-financial-analyst-public/actions/runs/48092830089) completed successfully on commit `ad880a5f54f1e7cb3f23f785314c3628b9b2f323`. All 12 jobs passed, including full pytest, Ruff, offline synthetic E2E, native VectorBT, native NautilusTrader, cross-engine comparison, accounting, dependency audit, package build, compilation and exact-HEAD evidence archive. Ten qualification artifacts were retained for this exact SHA.

## Latest documentation-commit exact-HEAD qualification

The subsequent main-branch qualification run [48137706056](https://github.com/GavinDu/reflexive-financial-analyst-public/actions/runs/48137706056) passed all 12 required jobs on the documentation commit `cd65718d81e7022d376037f7d5ffc253fb2f6937`. All ten evidence artifacts were present and unexpired at verification time. This confirms that the corrected baseline report itself is included in a fully qualified main-branch HEAD.

## Controlled true cold-cache probe

A separate branch-gated diagnostic disabled setup-python's pip cache entirely (not merely a different cache key). This avoids setup-python's restore-key fallback and provides a genuine no-cache installation sample.

| Field | Value |
|---|---|
| Workflow run | [48090529912](https://github.com/GavinDu/reflexive-financial-analyst-public/actions/runs/48090529912) |
| Platform | ubuntu-24.04, Linux x64 |
| Python | CPython 3.13.18 |
| pyproject SHA-256 | `88d09e6a6ad3ce308802b0bd55e2b95f5c06fed2f0de3593c04c5da4baaba0f8` |
| pip cache | Disabled; no cache restore |
| Editable dev install | **40.325s** |
| `pip check` | **0.264s** |

The exact pinned pgmpy Git revision was cloned and built successfully. In this no-cache run, clone/resolve took approximately 12 seconds and wheel build approximately 0.59 seconds. This does not justify a separate pgmpy wheel pipeline or a GHCR baseline image.

The controlled no-cache result is only about 9.2 seconds slower than the final warm-cache editable install (31.097s). Thus, a normal cold install is also comfortably below the five-minute target. The original approximately 40-minute stall remains unexplained and could not be reproduced; the raw original log is unavailable. It should be treated as an anomalous transient failure rather than evidence that a baseline container is required.

Two earlier probes used a unique cache-dependency path but still restored the normal cache via setup-python's restore-key fallback. The final probe explicitly disabled pip caching, so its cold result is valid.
