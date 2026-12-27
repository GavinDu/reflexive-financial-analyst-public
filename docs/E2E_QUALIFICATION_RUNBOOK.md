# RFA Offline Simulated-Data E2E Qualification Runbook

## Scope and status

This runbook describes the GitHub Actions qualification candidate introduced for EPIC #2. It qualifies deterministic research simulations and paper-only application paths. It does **not** establish production readiness, live-market-data correctness, broker connectivity, or executable trading capability.

The authoritative CI workflow is `.github/workflows/tests.yml` (RFA Offline E2E and Qualification). GitHub Actions results for the exact tested commit are authoritative; a local pass is diagnostic only.

## Supported runtime and native engines

- CPython **3.14.10** on Ubuntu 24.04 in the current workflow. Python 3.15 is excluded because VectorBT 1.2.2 declares Python <3.15.
- VectorBT **1.2.2** (`.[vectorbt]`).
- NautilusTrader **2.0.0rc10** (`.[nautilus]`). This is a 2.x release candidate, not a stable 2.0 release.
- pgmpy is pinned to upstream commit `9f61170f42cbbe72b597823c236c53cd46fae7f8` to avoid an import-time deprecation in the latest published release; replace this VCS pin when a stable release includes the fix. `google-genai` is pinned to **3.7.0**. The synthetic workflow makes no LLM calls.
- The combined native-engine extra is `.[backtest_engines]`. The direct runtime dependency pins in `pyproject.toml` are the single source of truth; `requirements.txt` is only a compatibility entry point that delegates to `-e .`. The direct pins are kept at the latest compatible published releases: NumPy 2.5.5, pandas 3.1.2, Pydantic 2.14.4, NetworkX 3.7, SciPy 1.18.1, yfinance 1.8.0, fredapi 0.5.2, PyYAML 6.0.4, google-genai 3.7.0, and OpenAI 3.65.0. Development pins are pytest 9.2.0, pytest-cov 7.0.0, and Ruff 0.17.6. pgmpy remains pinned to a reviewed upstream commit while its latest published release still triggers the import-time deprecation that breaks the warnings-as-errors gate.

The package metadata supports CPython `>=3.14,<3.15`; CI pins the exact interpreter patch to 3.14.10. Recheck the exact interpreter and dependency versions in every qualification job before treating a run as valid.

## Clean local installation

Installing compiles the Rust core, so install Rust first ([rustup.rs](https://rustup.rs)). Then, from a clean CPython 3.14.10 environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pip check
python -c "import sys; assert sys.implementation.name == 'cpython' and sys.version_info[:3] == (3, 14, 10)"
```

Install optional native engines only when needed:

```bash
python -m pip install -e ".[dev,vectorbt]"
python -m pip install -e ".[dev,nautilus]"
python -m pip install -e ".[dev,backtest_engines]"
```

## Deterministic synthetic E2E

The canonical fixture uses seed **20261206** and as-of **2026-12-04T21:00:00Z**, defined in `rfa/e2e/fixtures.py`. Do not substitute live market data or silently fall back to a provider.

Run the same application-level E2E command used by CI:

```bash
bash scripts/ci/run_offline_e2e.sh --output-dir artifacts/e2e --timeout 90
```

Direct module invocation (Python-level network guard only; no OS firewall):

```bash
python -m rfa.e2e.runner --output-dir artifacts/e2e --timeout 90
```

This direct invocation is diagnostic only. For the strict offline guarantee, always use the wrapper command above; it blocks IPv4 and IPv6 outbound traffic.

The runner creates a clean temporary workspace, checks the installed package and CLI entry points, builds canonical synthetic fixtures, executes the research backtest, exercises the composed `rfa-question -> rfa-answer` document pipeline, executes the synthetic strategy application, and validates the fail-closed paper-only gate. It records stage-level evidence and creates a SHA-256-manifested archive, then verifies that archive before returning success.

The cross-engine comparison supplies an explicit deterministic synthetic per-bar volume assumption to the Nautilus adapter. This is a test fill-capacity input, not observed exchange liquidity or a claim about real-world execution.

The runner installs the Python-level guard in both its own process and child processes. CI additionally executes `scripts/ci/run_offline_e2e.sh`, which requires IPv4 and IPv6 firewall tooling, blocks all outbound traffic for the duration of the E2E process, and removes the firewall rules before artifact upload. If the firewall prerequisites are unavailable, the wrapper fails closed rather than claiming an offline pass.

## Test and lint commands

```bash
ruff check .
python -m compileall -q reflexive data_loader rfa rfa_core tests reflexive_macro_strategy.py
bash scripts/ci/run_offline_e2e.sh -- python -m pytest -W error -q
```

Warnings are escalated for pytest itself. Do not set a process-wide `PYTHONWARNINGS=error` during editable installation: setuptools emits an informational editable-install warning that is unrelated to application tests.

## GitHub Actions matrix

The workflow runs independent diagnostic jobs for:

1. CPython and dependency validation.
2. Full-repository Ruff lint.
3. Python compilation.
4. The complete original pytest suite with warnings as errors.
5. Core offline synthetic application and document-pipeline E2E.
6. Native VectorBT.
7. Native NautilusTrader.
8. Cross-engine comparison.
9. Quant accounting and reconciliation.
10. Rust core and Python parity.
11. Dependency audit.
12. Package build and clean installation.
13. Exact-HEAD qualification and evidence archive.

The final qualification job checks the checkout SHA against the tested event SHA, captures workflow/run identity and job/step receipts, reruns the offline E2E, and uploads diagnostics and qualification artifacts. The evidence collector must preserve pagination metadata; a receipt that cannot prove complete job enumeration is not a qualification. Independent diagnostics are not chained behind lint.

One more independent job, "Lean proofs and Python parity", proves the hypothesis rules and compares them with the Python code; see [lean/README.md](../lean/README.md).

## Evidence and retries

The E2E runner writes structured stage results, canonical fixture and output files, stdout/stderr, execution identity, and the verified archive under the selected output directory. In GitHub Actions, workflow metadata includes repository, branch, tested checkout SHA, workflow identity, run ID, attempt, event, jobs, and steps.

Artifacts are uploaded even when diagnostic jobs fail. A failed or incomplete run is not qualification evidence. A workflow run permits at most **three attempts** (the initial attempt plus two retries). An attempt above three cannot qualify. Every attempt is a distinct immutable evidence record; preserve earlier attempts rather than overwriting them. Qualification artifacts are named by run ID and attempt and retained for 90 days.

## Failure diagnosis

- **Interpreter setup:** verify CPython 3.14.10 and Ubuntu 24.04; do not fall back to Python 3.15 while VectorBT 1.2.2 excludes it.
- **Dependency installation:** inspect the complete pip output and exact wheel availability; do not infer native compatibility from import success.
- **Ruff:** the strict full-repository gate is authoritative. Review and resolve every finding; no automatic lint bypass is permitted.
- **Dependency audit:** an advisory with no released fix may be ignored only by its exact ID, with an end date, in the audit step of `tests.yml`. The one current exception is CVE-2026-137940 (pillow), which ends on 2027-01-16; delete it once pillow 13.1.0 is released.
- **Native engines:** verify the exact installed version and execute native integration tests. Missing required engines must fail their dedicated job.
- **E2E:** inspect `e2e-failure.json`, stage receipts, stdout/stderr, and the archive verification result.
- **Qualification:** reject mismatched SHAs, attempts, incomplete job/step receipts, unknown conclusions, or missing artifacts.

## Research-simulation safety

All fixtures are fictional and deterministic. The research engine's fills, fees, slippage, clocks, and settlement assumptions are model assumptions for testing and must not be represented as live venue behavior. The paper-only gate must keep broker execution disabled. Passing this workflow is evidence of a reproducible simulated test path only; it is not a production-readiness certification.


## Evidence archive contents and retention

The qualification archive includes `environment.json` with the exact CPython version, platform, and installed dependency versions. The GitHub qualification job also downloads immutable receipts from the independent full-pytest, VectorBT, NautilusTrader, cross-engine, quant-accounting, and dependency-audit jobs. These include test stdout/stderr summaries, coverage XML, and native engine version receipts. Missing required test receipts prevent qualification; failure runs retain diagnostic archives with explicit missing-file records.

Test-evidence and qualification artifacts are retained for 90 days. Core E2E and package-distribution artifacts are retained separately for 30 days. Each artifact name includes the workflow run ID and attempt.

The local runner accepts subprocess timeouts from 1 through 900 seconds (default 90). It requires CPython 3.14.10, matching the authoritative GitHub Actions interpreter.
