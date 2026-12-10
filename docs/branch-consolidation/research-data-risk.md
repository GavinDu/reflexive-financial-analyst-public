# Research, data provenance, and risk content reconciliation

This record compares source and category file contents directly. Commit ancestry and comparisons against `main` are not used as evidence that behavior is represented.

## Reviewed snapshots

- Destination: `consolidation/research-data-risk` at `c9ca14b` before this note update.
- Source: `reconcile/qualification-767-core-20261209` (open PR #64), at `14d0d2835acd819a2e76abdfe4470a88c2714f7f`.

The source snapshot's engine-owned paths are not missing from the five-category set. These six implementation files and six matching test files are byte-identical in `consolidation/engine-paper-execution`:

- `execution_schedule.py`;
- `nautilus_reference_receipts.py`, `nautilus_reference_sequence.py`, and `nautilus_reference_strategy.py`;
- `vectorbt_account.py` and `vectorbt_reference.py`;
- the corresponding execution-schedule, Nautilus-reference, and VectorBT-reference tests.

The four paper action/snapshot test paths also exist in the engine category, but their file contents differ. Compare their assertions and fixtures before treating the source versions as redundant.

The unresolved research-specific differences are in `final_target_risk.py`, `event_car.py`, `factors.py`, and `walkforward.py`, plus `local_replay.py` and associated tests. The category retains distinct final-target overflow, subnormal-risk, and latent-PCA tests that are absent from the source snapshot. These paths need focused contract and behavior review; neither snapshot should replace the other wholesale.

## Disposition

- The engine-owned modules and six byte-identical tests are represented in the engine category; no additional port is needed for those files.
- Preserve PR #64 and its source branch because the research-core differences and four differing paper tests are unresolved, and the PR is active.
- Keep the category's distinct overflow, subnormal-risk, and latent-PCA tests while reviewing source changes.
- Do not retire any branch from this review. Do not merge a category branch into `main` in this stage.

## Qualification evidence

At the latest check poll, PR #66's exact category head was run `48442378878`: Ruff, compilation, offline E2E, native VectorBT and NautilusTrader, cross-engine comparison, package build, and dependency audit passed; full pytest and quant accounting were still pending.

PR #64's source-head run `48226642262` passed Ruff, compilation, offline E2E, native VectorBT and NautilusTrader, cross-engine comparison, package build, dependency audit, and quant accounting. Its full pytest and exact-head qualification jobs failed. Neither run establishes that the differing research-core files are reconciled.
