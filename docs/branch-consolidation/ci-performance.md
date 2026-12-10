# CI and branch-maintenance content reconciliation

This note compares file contents between the category and source snapshots. Commit ancestry and comparisons against `main` do not establish whether work is represented.

## Reviewed snapshots

- Destination: `consolidation/ci-performance` at `3468a8175a47959f4d391f673efa85d7fea3765f`.
- Source: `ops/branch-retirement-automation-20261209` (open PR #63), at `d2fb78b49306dcd2eae7c8504ab02110a266e509`.

The source snapshot does not add a stronger retirement guard to the category. Compared with the category snapshot, it removes 80 lines from `scripts/ci/branch_retirement.py`, removes 143 lines from `tests/test_branch_retirement.py`, removes this category's reconciliation note, and changes `scripts/ci/branch_tree_reconciliation.py` by four lines. Keep the category guard and its broader adversarial tests. Review the four-line reconciliation-tool change separately before deciding whether it adds useful inventory behavior.

## Disposition

- Keep `ops/branch-retirement-automation-20261209` and PR #63 while its source changes receive focused review. The source branch is active and is not proven redundant as a whole.
- Do not port the source retirement-guard or test reductions into this category.
- Do not delete any branches as part of this audit note. A cleanup candidate still needs content-level reconciliation, a checked-in SHA-pinned retirement record, and no active PR dependency.
- Do not merge this category branch into `main` as part of this stage.

## Qualification evidence

PR #70's category-head run `48298866690` passed its listed qualification matrix: full pytest, exact-head qualification, Ruff, compilation, offline E2E, native VectorBT and NautilusTrader, cross-engine comparison, package install, dependency audit, and quant accounting.

PR #63's source-head run `48225632110` passed full pytest, package install, dependency audit, native engine, cross-engine, offline E2E, and quant accounting. Exact-head qualification and Ruff failed. The separate audit workflow run `48225632105` passed its audit job and skipped retirement. This evidence supports keeping the audit and retirement mechanisms separate; it does not authorize deleting source branches.
