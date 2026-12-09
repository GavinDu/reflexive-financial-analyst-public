# Branch Consolidation Plan

Inventory date: 2026-12-09
Default branch: `main`
Inventory size: 348 refs: 346 non-default refs plus `main` and historical `master`.

## Classification

The 346 non-default refs have been assigned once to the following first-pass workstreams using branch names and known work context. Counts are routing buckets, not verified code ownership; mixed-purpose branches must be reclassified after inspecting their actual file/blob changes.

| Category | Refs | Consolidation target |
|---|---:|---|
| Research, data provenance & risk (Epic 2) | **247** | `consolidation/research-data-risk` |
| Engine adapters, paper execution & engine lifecycle | **83** | `consolidation/engine-paper-execution` |
| Source-vintage governance | **2** | `consolidation/source-governance` |
| CI, qualification & performance | **9** | `consolidation/ci-performance` |
| Architecture, docs & cross-cutting | **4** | `consolidation/cross-cutting` |
| Manual triage | **1** | `consolidation/cross-cutting` |
| **Total non-default refs** | **346** | **5 staging branches** |

Additional family-level facts:
- 257 `fix/*` refs: 182 `fix/epic2-*`, 67 `fix/epic538-*`, and 8 other fixes.
- 59 `feat/*` refs: 49 `feat/epic2-*`, 7 `feat/issue20-*`, and 3 other feature refs.
- 12 `epic-2/*` refs.
- The remaining 18 refs span docs, feature, ops, qualification, reconcile, test, chore, CI, integrate, perf, rebase, and refactor families.

## Consolidation workflow

1. Use `main` as the integration base. The five staging branches are working buckets, not merge candidates for `main` yet.
2. For each source ref, compare its tree against `main` and against other refs in its category. The audit found 331 root-snapshot refs with no Git parents; these cannot be safely reconciled by commit ancestry.
3. Group identical file/blob content, identify shared-path conflicts, and distinguish additions, modifications, and deletions. A changed-path-only report is insufficient to establish equivalence.
4. Port unique, still-valid features into the matching staging branch. Do not copy stale snapshots wholesale or overwrite newer implementations.
5. Preserve cross-category dependencies. In particular, research/data contracts feed engine and paper-execution code; lifecycle and source-vintage rules affect both.
6. Run targeted tests after each logical port. Then run full offline simulated-data qualification on each completed category branch.
7. Only after consolidation, reconcile each category branch with current `main`, open a focused PR, qualify the exact PR head, and merge.
8. Delete original source branches only after their unique changes are demonstrably represented in a staging branch or `main`, and after checking open PRs, protection, and references. Do not delete the five staging branches until their consolidated work has been merged or otherwise safely preserved.

## Known blockers

- PR #62 (paper execution / VectorBT) currently has 63 pytest failures. Do not treat it as qualified.
- PR #64 has 15 collection ImportErrors and depends on shared modules from PR #62. Settle the shared contract before porting both.
- PR #59 (source-vintage governance) lacks passing full-suite qualification on its current head; previous successful E2E evidence was for a different SHA.
- The branch audit found 0 branches identical to `main`, 0 duplicate-tree groups, and 0 automated safe-retirement candidates. The 330 root snapshots compared in the tree audit require content-level reconciliation; no bulk deletion is safe yet.

## Staging branches

- `consolidation/research-data-risk`
- `consolidation/engine-paper-execution`
- `consolidation/source-governance`
- `consolidation/ci-performance`
- `consolidation/cross-cutting`

All five were created from `main`. Their initial commits are clean staging points; no source feature code has yet been consolidated into them.
