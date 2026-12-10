# Branch consolidation status — 2026-12-09

## Current scope

The five `consolidation/*` branches are the only destinations for this stage:

- `consolidation/research-data-risk`
- `consolidation/engine-paper-execution`
- `consolidation/source-governance`
- `consolidation/ci-performance`
- `consolidation/cross-cutting`

Reconcile source branches by comparing their actual code, tests, configuration, documentation, and behavior with the appropriate destination. Branch ancestry, ahead/behind counts, and comparison to `main` are not evidence that content is represented. Do not rebase or merge a category branch into `main` in this stage.

Retire a source branch only after its unique behavior is present in its assigned category, the relevant tests pass on the category head, and no active PR or other branch depends on it. Preserve the five category branches.

## Current review results

| Category | Current work | Qualification evidence | Source disposition |
|---|---|---|---|
| Engine and paper execution | Updated its reconciliation note after reviewing shared paper/VectorBT files against PR #62. The category files retain stricter typed-input, settlement, and replay snapshot validation. | PR #68 run `48442143016` passed the full listed matrix on updated head `fa5085df1c607d8d03c17c4a32a3caa15007ddb1`. | Keep PR #62 and its source branch; unique tests and neighboring changes remain under review. |
| CI and performance | Updated its note after reviewing the branch-retirement guard and tests against PR #63. The category retains 80 more guard lines and 143 more test lines. | PR #70 run `48442226352` passed the full listed matrix on updated head `5b038566ecf3cc4b1e5d5b749732c49d6a5d73cf`. | Keep PR #63 and its source branch; audit and Ruff failed on the source head. |
| Research, data, and risk | Updated its note after checking PR #64 across categories. Six engine modules and six tests match byte-for-byte in the engine category; four paper snapshot tests differ only by import spacing. Research-core files still differ. | Latest PR #66 run `48442915645` on head `33ab3b0ddb70f272a1f9bd9a10f8da6cf8db6c97` has Ruff, compilation, offline E2E, and dependency audit passing; full pytest, native engine, cross-engine, and quant jobs are pending. | Keep PR #64 and its source branch; reconcile its unique implementations and tests before retirement. |
| Source governance | Updated its note after the v5 source snapshot showed weaker local receipt checks and thinner regression coverage than the category snapshot. Two other source branches still need focused review. | Latest PR #69 run `48443579312` on head `2263f7d70102aa6fbc4b90d7f6f733f4a0e64e4e` has Ruff, compilation, offline E2E, native engines, cross-engine, package, security, and quant checks passing; full pytest is pending. | Keep PR #59 and source branches; PR #59 is active and not fully qualified. |
| Cross-cutting | This document records the current stage rules and audit state. | Latest PR #71 run `48443602551` on head `67923278e45755d211062fcdf49402d17c7d40da` is queued; no qualification result is available yet. | No source retirement decision recorded here. |

## Source branches reviewed in this pass

- `feat/issue20-price-vintage-profile-v5` (open PR #59): the compared source code relaxes local source-version/revision requirements, concatenates provider identity fields, uses repeated pandas row access, and lacks two regression tests present in the category. Keep it while PR #59 remains open; do not port its weaker variants over the category implementation.
- `reconcile/feature-snapshot-ports-20261209` (open PR #62): shared paper modules are present in the category with stronger validations, but distinct tests and neighboring changes remain. Do not port the whole snapshot or delete the branch.
- `ops/branch-retirement-automation-20261209` (open PR #63): the source reduces retirement-guard and adversarial-test coverage. Keep its branch for focused review; do not port the reductions.
- `reconcile/qualification-767-core-20261209` (open PR #64): six engine implementation files and six matching tests are byte-identical in the engine category. Its research-core differences remain unresolved; the four paper snapshot tests are semantically represented in the engine category. Preserve the branch and compare the research files before retirement.
- `feat/epic12-source-vintage-issue20`: content reviewed; its differences weaken source-vintage, news-rights, E2E, and test coverage, with no added paths or open PR dependency. Treat it as a retirement candidate only after source-governance passes full tests/E2E. `feat/issue20-source-vintage-profile` remains pending file-level review of its remaining changes.

## Cleanup state and next work

No source branches were deleted in this pass. Every source PR listed above remains open, and research-core and governance content is unresolved. Engine and CI/performance are qualified on their updated category heads. Source-governance still awaits full pytest, while research and cross-cutting checks are running or queued. The five category PRs remain open and unmerged.

Continue with file-level review of the remaining unique source implementations, port only behavior that is still valid into its category, and run focused plus full tests on the resulting exact category head. Before deleting any ref, verify the exact source head and tree, category coverage, test evidence, active PR references, and branch protection; use an exact-head lease for the deletion.

The current `scripts/rfa_branch_cleanup.py` selector relies on merged-PR/`main` criteria. Do not use it for this stage; those criteria do not implement the content-based category workflow above.
