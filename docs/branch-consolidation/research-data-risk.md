# Research, data provenance, and risk content reconciliation

This record compares the category and source file snapshots directly. Commit ancestry and comparisons against `main` are not used as evidence that research or risk behavior is represented.

## Reviewed snapshots

- Destination: `consolidation/research-data-risk` at `602fdd10c59ef6913832db78df080e198971961f`.
- Source: `reconcile/qualification-767-core-20261209` (open PR #64), at `14d0d2835acd819a2e76abdfe4470a88c2714f7f`.

The snapshots are not interchangeable. The source snapshot contains implementation paths absent from the category snapshot, including:

- `reflexive/research/execution_schedule.py`;
- three `nautilus_reference_*.py` modules;
- `vectorbt_account.py` and `vectorbt_reference.py`;
- tests for the execution schedule, Nautilus reference modules, VectorBT references, and paper action snapshots.

The category snapshot also has distinct tests absent from the source snapshot, including final-target overflow, subnormal CVaR, and latent-PCA rank coverage. The snapshots change `final_target_risk.py`, `event_car.py`, `factors.py`, and `walkforward.py`; these need focused behavioral comparison and test mapping. A path or similarly named test is not sufficient evidence that the implementation is covered.

## Disposition

- Preserve both the category and `reconcile/qualification-767-core-20261209`. PR #64 is open, and the unique source modules and tests have not been ported or shown redundant.
- Do not merge the source snapshot wholesale. Review each absent implementation and its test with its neighboring interfaces before porting it.
- Keep the category's distinct overflow, subnormal-risk, and latent-PCA tests while reviewing the source snapshot.
- No branch in this review is eligible for retirement. Do not merge this category branch into `main` as part of this stage.

## Qualification evidence

PR #66's category-head run `48321566789` passed Ruff, compilation, offline E2E, native VectorBT and NautilusTrader, cross-engine comparison, package build, dependency audit, and quant accounting. Full pytest and exact-head qualification failed.

PR #64's source-head run `48226642262` passed Ruff, compilation, offline E2E, native VectorBT and NautilusTrader, cross-engine comparison, package build, dependency audit, and quant accounting. Full pytest and exact-head qualification failed. The failure causes have not yet been reconciled; neither branch is marked qualified by this audit.
