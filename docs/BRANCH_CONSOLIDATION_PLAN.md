# Branch Consolidation Plan

Inventory date: 2026-12-09
Default branch: `main`
Inventory size: 348 refs (346 non-default/historical refs plus `main` and `master`).

This is a first-pass classification by branch name and known workstream. It is a routing map, not a merge/deletion authorization. Root-snapshot branches have no Git parent history, so each must be reconciled by file/blob content and tests before its changes are ported or the ref is retired.

## Primary categories

| Category | Branches | Consolidation target |
|---|---:|---|
| Research, data provenance & risk (Epic 2) | 210 | `consolidation/research-data-risk` |
| Engine adapters & paper execution (Epic 538 / engine) | 110 | `consolidation/engine-paper-execution` |
| Source-vintage, lifecycle & governance (Epic 12) | 10 | `consolidation/source-governance` |
| CI, qualification & performance | 8 | `consolidation/ci-performance` |
| Cross-cutting / manual triage | 6 | `consolidation/cross-cutting` |
| Architecture, docs & branch-maintenance | 2 | `consolidation/cross-cutting` |
| Protected/default refs (`main`, `master`) | 2 | Do not consolidate/delete as ordinary feature branches |

## Consolidation rules

1. Keep `main` as the integration base; do not merge these empty staging branches into `main`.
2. Inventory source branches within each category and group them by changed-path/blob identity, not by age or branch prefix alone.
3. Port only unique changes into the matching consolidation target. Resolve overlaps by retaining the newest correct implementation and its tests/docs, not by blindly merging snapshots.
4. Preserve cross-category dependencies explicitly. In particular, engine/paper-execution work may depend on research/data contracts; source-vintage governance may affect research inputs and qualification.
5. Run targeted tests after each logical port, then full offline simulated-data qualification on the completed category branch.
6. Only after category consolidation is complete, reconcile each category branch against current `main`, open a focused PR, qualify the exact PR head, and merge.
7. Delete source branches only after their unique changes are represented in a consolidated branch or already in `main`, and after open-PR/protection checks.

## Current blockers / known sequencing

- Engine/paper-execution work: PR #62 is not qualified (63 pytest failures); fix and qualify before merging its work.
- Research/execution integration: PR #64 has 15 pytest collection ImportErrors and depends on modules currently allocated to PR #62. Consolidate after the shared engine contract is settled.
- Source-vintage governance: PR #59 does not have passing full-suite qualification on its current head; prior successful E2E evidence is for a different SHA.
- Branch retirement audit: no identical-tree duplicates or automated safe-retirement candidates were found. 330 root snapshots require content-level reconciliation; do not bulk-delete them.

## Staging branches created

- `consolidation/research-data-risk`
- `consolidation/engine-paper-execution`
- `consolidation/source-governance`
- `consolidation/ci-performance`
- `consolidation/cross-cutting`

These are intentionally created from `main` as clean staging targets. No source feature branch has been merged or deleted by this classification step.
