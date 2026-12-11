> **Current scope:** follow [the 2026-12-09 status and content-reconciliation rules](BRANCH_CONSOLIDATION_STATUS_20261209.md). The historical audit notes below are retained for context and are not current instructions for comparing category branches, qualifying content, or retiring feature refs. In this stage, the five `consolidation/*` branches are destinations; main-based comparisons and branch ancestry do not establish coverage.

# Branch Consolidation Plan

Inventory date: 2026-12-09
Default branch: `main`
Inventory size at audit: 348 refs: 346 non-default refs plus `main` and historical `master`.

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

Family-level counts:
- 257 `fix/*` refs: 182 `fix/epic2-*`, 67 `fix/epic538-*`, and 8 other fixes.
- 59 `feat/*` refs: 49 `feat/epic2-*`, 7 `feat/issue20-*`, and 3 other feature refs.
- 12 `epic-2/*` refs.
- The remaining 18 refs span docs, feature, ops, qualification, reconcile, test, chore, CI, integrate, perf, rebase, and refactor families.

## Consolidation workflow

1. Use `main` as the integration base. The five staging branches are working buckets, not merge candidates for `main` yet.
2. For each source ref, compare its tree against `main` and against other refs in its category. The audit found 331 root-snapshot refs with no Git parents; these cannot be safely reconciled by commit ancestry.
3. Group identical file/blob content, identify shared-path conflicts, and distinguish additions, modifications, and deletions. A changed-path-only report is insufficient to establish equivalence.
4. Port unique, still-valid features into the matching staging branch. Do not copy stale snapshots wholesale or overwrite newer implementations.
5. Preserve cross-category dependencies. Research/data contracts feed engine and paper-execution code; lifecycle and source-vintage rules affect both.
6. Run targeted tests after each logical port. Then run full offline simulated-data qualification on each completed category branch.
7. Only after consolidation, reconcile each category branch with current `main`, open a focused PR, qualify the exact PR head, and merge.
8. Delete original source branches only after their unique changes are demonstrably represented in a staging branch or `main`, and after checking open PRs, protection, and references. Do not delete the five staging branches until their consolidated work has been merged or otherwise safely preserved.

## Work completed in this pass

- `consolidation/engine-paper-execution`: ported 18 additive files from PR #62 (four implementation modules, one merge-plan script, and 13 tests) using source blob identities. The original branch diverged from `main` by 11 commits, so only the 18-file additive set was ported; the original branch remains necessary until non-additive changes are ruled out.
- `consolidation/source-governance`: fast-forwarded the one-commit-ahead source-vintage PR #59 branch into this staging branch.
- `consolidation/ci-performance`: fast-forwarded the five-commit-ahead branch-retirement audit PR #63 into this staging branch.
- `consolidation/research-data-risk`: awaiting PR #64 because it contains cross-category paper/engine dependencies and has collection failures. It will be ported after the shared engine contract is settled.
- `consolidation/cross-cutting`: holds this classification and consolidation plan.

Each of the three populated staging branches has a consolidation log under `docs/branch-consolidation/`. These are consolidation steps, not approvals to merge to `main`.

## Known qualification blockers

- PR #62 (paper execution / VectorBT): 63 pytest failures (2,515 passed, 11 skipped) on the audited exact head.
- PR #64 (research/execution qualification): 15 collection ImportErrors; imports include a helper absent from current `main` and VectorBT modules supplied by PR #62.
- PR #59 (source-vintage governance): full-suite qualification failed on its current head; earlier successful E2E evidence referenced a different SHA.
- PR #63 (branch-retirement audit): audit artifacts were generated, but the overall PR qualification did not establish a pass.
- The branch audit found 0 branches identical to `main`, 0 duplicate-tree groups, and 0 automated safe-retirement candidates. The 330 root snapshots compared in the tree audit require content-level reconciliation; no bulk deletion is safe yet.

## Staging branches

- `consolidation/research-data-risk`
- `consolidation/engine-paper-execution`
- `consolidation/source-governance`
- `consolidation/ci-performance`
- `consolidation/cross-cutting`

All five were created from `main`. Three now contain source work as described above; research/data/risk remains unpopulated pending dependency analysis. No original source branches have been deleted. The available GitHub connector supports branch creation and ref updates but does not expose a branch-delete action; deletion must wait for an authorized supported route. No DELETE request has been attempted.


## Update — research dependency consolidation and draft qualification PR

- Research staging now contains 163 additive paths from PR #64 without merging its source history.
- Added the missing `_require_one_source_session_per_utc_day` guard to `reflexive/research/hidden/event_car.py` from the Epic 2 integer-precision branch.
- Added `_frozen_fold_audit_identity` to `reflexive/research/hidden/walkforward.py` from the fold-audit source-seal branch, preserving the current main implementation.
- Added the four paper/VectorBT contract modules already staged in the engine category so the research tree contains its import-time dependencies.
- Draft PR #65 was opened solely as a qualification container. It is not merge-ready. The repository workflow did not start for the draft PR (zero workflow runs reported for the branch), so no new qualification result exists yet.
- Latest category comparisons against main: research 5 commits / 170 files; engine 2 commits / 19 files; source governance 2 commits / 24 files; CI/performance 6 commits / 4 files; cross-cutting 3 commits / 1 file. All are ahead-only and main remains unchanged.
- Source branch deletion remains blocked pending content-level reconciliation, passing qualification, successful merge, and an available supported branch-delete action.


## Qualification PR correction

- Draft PR #65 was closed after the initial import/lint-fix iteration.
- PR #66 is the active qualification PR for `consolidation/research-data-risk`: https://github.com/GavinDu/reflexive-financial-analyst-public/pull/66.
- Latest research branch head is `b3b8967a63c5e1ec3a127fe112474ca271054719`. The prior run on `8b5a9c4` passed Ruff, Python compilation, package build, and dependency metadata validation, but the broader pytest/E2E/native-engine jobs were cancelled when the branch was updated. A run for the latest head is queued; therefore no full-suite pass is claimed.
- Do not merge PR #66 or delete source branches until the latest-head run completes successfully and all five category trees have been reconciled together.


## Update — typed walk-forward API reconciliation

- Exact-head qualification at research head `b3b8967` produced 690 failed, 3,349 passed, 10 skipped, and 75 errors. The dominant shared failure was a missing `factor_basis` keyword on the staged `walk_forward_event_score` API.
- Identified the owning source as `feat/epic2-typed-frozen-local-replay-358` and ported only its `reflexive/research/hidden/walkforward.py` implementation plus missing `reflexive/research/local_replay.py` into the research staging branch. No full historical branch merge was performed.
- The research staging head is now `a21bbc4cb5c0b61a3955c8462a9ed56845fd00d7`. PR #66 remains a qualification PR, not approved for merge. Exact-head run #48293102666 is pending at this update; the earlier run was cancelled as the branch advanced.
- Branch deletion: the available GitHub connector exposes branch search/create/update but no branch/ref delete operation. No source branches have been deleted; do not attempt deletion through the GET-only fetch action.


## Category qualification PRs

- PR #66 — research/data/risk consolidation, head `a21bbc4cb5c0b61a3955c8462a9ed56845fd00d7`; latest-head workflow queued while the prior code-head run is being finalized.
- PR #68 — engine/paper-execution consolidation, head `2b04654c3edab5916a52d3ad655194dc38082bf9`; offline E2E, Ruff, compilation, dependency audit, packaging, accounting, VectorBT, and NautilusTrader checks passed; full pytest still running.
- PR #69 — source-vintage governance consolidation, head `d1f018e9bd52a0f3d3934549b435d5478f09659e`; qualification queued.
- PR #70 — CI/performance and branch audit tooling, head `e4f04abb402aa6aed810a269eac56d2475f3a849`; qualification queued. Retirement manifest is stale and must be regenerated after final category merges.
- None of these PRs is merged. Main remains at `6f6bb4898a51a2c885cb361f247a14398b5ad975`.


## Follow-up: implementation owners ported from Epic 2 snapshots

The engine staging run on the previous head isolated 63 failures into five missing implementation groups. The tests were not weakened; ownership was traced and the source implementations were ported into the appropriate category:

- Research staging PR #66 now includes `final_target_risk.py` from `feat/epic2-final-target-scaled-cvar-subnormal-362` and `hidden/factors.py` from `feat/epic2-latent-pca-identifiability-371`, plus their owning tests.
- Engine staging PR #68 now includes `backtest.py` from `feat/epic2-canonical-eod-clock-365`, and `vectorbt_engine.py` plus `vectorbt_order_records.py` from `feat/epic2-vectorbt-source-schedule-binding-369`. The canonical EOD and VectorBT tests remain with the engine category.
- This is a selective source-file port, not a wholesale merge of any historical branch. The source branches remain intact.
- Updated staging heads: research `5839d5c4ff3b4d88481a4368813480d6b34a1b33`; engine `0a6457d7059bf6642978dc3e94f5f090ab578ea1`. New exact-head workflows are required; earlier results do not qualify these updated heads.


## Category boundary verification and CI lint correction

- Recomputed GitHub comparisons for all five staging branches against main. Current changed-file counts: research 171, engine 18, source governance 24, CI/performance 4, cross-cutting 1. All are ahead-only (zero behind) and have **zero overlapping changed paths** between categories.
- Engine PR #68's previous exact-head run had 63 failures; the five implementation owners were identified and their fixes ported. The updated head `0a6457d` has all non-pytest gates passing; full pytest is running.
- Source-governance PR #69 has all non-pytest gates passing; full pytest is running.
- CI/performance PR #70 passed full pytest and all other gates except one Ruff `PERF402` finding in `scripts/ci/branch_tree_reconciliation.py`; changed the result collection to `list(pool.map(...))`. A new exact-head qualification run is required.
- Research PR #66 is queued on the latest head after category boundary cleanup. No category PR has been merged.


## Engine category qualification result

- Updated engine head `0a6457d7059bf6642978dc3e94f5f090ab578ea1` passed the full original pytest suite: **2,513 passed, 11 skipped**.
- On that same head, Ruff, Python compilation, dependency security, package build/clean install, offline synthetic E2E, native VectorBT, native NautilusTrader, cross-engine comparison, and quant accounting/reconciliation all passed.
- Exact-HEAD qualification/evidence archive job was still running at this update. Do not mark PR #68 fully qualified until that final job succeeds.
- PR #70 latest head `dc4d7a6` has the Ruff PERF402 fix; its new qualification run is in progress.


## Engine category fully qualified

- PR #68 exact head `0a6457d7059bf6642978dc3e94f5f090ab578ea1` completed workflow run #48294343583 successfully.
- Full pytest: 2,513 passed, 11 skipped. All required independent gates and exact-HEAD evidence archive passed.
- PR #68 is qualified but intentionally unmerged until research, source governance, CI/performance, and cross-cutting documentation categories are also qualified. No source branches have been deleted.


## CI/performance category fully qualified

- PR #70 exact head `dc4d7a63fb721f58dd9a20ff9a5f2657cafda383` completed workflow run #48294756737 successfully.
- Full pytest, Ruff, compilation, package build/installation, security audit, offline E2E, native VectorBT, native NautilusTrader, cross-engine comparison, quant accounting, and exact-HEAD evidence archive all passed.
- PR #70 remains unmerged pending qualification of all other categories. Its retirement manifest is intentionally not executable yet; it must be regenerated against the final main SHA after category merges.


## Updated category boundaries after engine/research split

The five staging branches have been compared against the unchanged main branch again. Their changed-path sets are disjoint (zero overlapping paths), and all are ahead-only:

| Category branch | Changed paths vs main | Ahead commits | Behind |
|---|---:|---:|---:|
| `consolidation/research-data-risk` | 163 | 33 | 0 |
| `consolidation/engine-paper-execution` | 26 | 22 | 0 |
| `consolidation/source-governance` | 26 | 11 | 0 |
| `consolidation/ci-performance` | 6 | 12 | 0 |
| `consolidation/cross-cutting` | 1 | 12 | 0 |

The VectorBT account/reference adapters and their qualification tests were moved from research into engine because they import the engine-owned `vectorbt_order_records` contract. Four paper snapshot qualification tests and their three paper ledger/replay/settlement modules also remain together in engine. The resulting category path sets have no overlap.

## Latest qualification state

- CI/performance PR #70 exact head `3468a8175a47959f4d391f673efa85d7fea3765f`: all qualification jobs and exact-head evidence archive passed. It now includes path/blob-proven `content_reconciled` branch-retirement support and positive/negative tests.
- Research PR #66: latest head moves VectorBT-specific adapters/tests out to engine; fresh qualification is pending.
- Engine PR #68: latest head includes the expanded paper snapshot and VectorBT tests plus boundary revalidation, Decimal-context independence, and settlement snapshot invariants; fresh qualification is pending.
- Source-governance PR #69: latest head includes fail-closed source revision/receipt fixes, float-typed macro vintage output, vectorized Parkinson volatility, and regression tests; fresh qualification is pending.
- Cross-cutting PR #71 remains documentation-only; it is intended to become the final integration branch after the four code categories are stable.

No category PR has been merged into main. No source branches have been deleted.
