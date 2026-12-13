# EPIC #72 — Qualification PR overlap and ownership review

Snapshot date: 2026-12-11 (UTC)  
Repository: `GavinDu/reflexive-financial-analyst-public`

## Current qualification PRs

| PR | Destination branch | Changed paths | Purpose |
|---|---|---:|---|
| #66 | `consolidation/research-data-risk` | 202 | Research, data provenance, and risk qualification |
| #68 | `consolidation/engine-paper-execution` | 77 | Engine adapters and paper execution qualification |
| #69 | `consolidation/source-governance` | 41 | Source-vintage governance qualification |
| #78 | `consolidation/cross-cutting` | 2 | Branch inventory and reconciliation documentation qualification |

All four PRs target `main` only to obtain exact-head qualification evidence. They are not authorized to merge into `main` under EPIC #72.

## Changed-path overlap

The three implementation PRs are not path-disjoint:

| Pair | Shared changed paths |
|---|---:|
| #66 and #68 | 42 |
| #66 and #69 | 19 |
| #68 and #69 | 10 |
| Unique paths shared by at least two PRs | 51 |

Do not merge these PRs wholesale or infer that their overlapping files are equivalent. Compare exact file contents and tests, then assign an owner for each shared implementation.

## Exact-blob checks completed

| Path | Observed content relationship | Disposition |
|---|---|---|
| `reflexive/research/_clock_precision.py` | Byte-identical in engine, research, and source destinations after the precision fix | Shared helper; retain identical content |
| `reflexive/research/paper_fills.py` | Byte-identical in engine and source after fail-fast precision validation; research still has the earlier blob | Engine owns paper fill contract; research copy needs review if its test surface requires it |
| `reflexive/research/decimal_context.py` | Engine and research byte-identical; absent from source destination | Engine/research shared dependency |
| `reflexive/research/execution_schedule.py` | Engine and research byte-identical; absent from source destination | Engine/research shared dependency |
| `reflexive/research/execution_sizing.py` | Engine and research byte-identical; absent from source destination | Engine/research shared dependency |
| `reflexive/research/nautilus_reference_receipts.py` | Engine and research byte-identical; absent from source destination | Engine-owned adapter dependency |
| `reflexive/research/nautilus_reference_sequence.py` | Engine and research byte-identical; absent from source destination | Engine-owned adapter dependency |
| `reflexive/research/independent_risk_guard.py` | Research and source byte-identical; engine differs | Research/risk owner; engine variant unresolved |
| `reflexive/research/final_target_risk.py` | Research and source byte-identical; engine differs | Research/risk owner; engine variant unresolved |

## Divergent shared paths requiring semantic reconciliation

1. `data_loader/consumed_panels.py`: research has the local content-bound receipt v1 contract; source has receipt v2 with source/version/revision and license metadata, receipt integrity, and redistribution checks. Source-governance is the natural owner. Porting the richer contract into research must include its tests and verify callers.
2. `data_loader/market_calendar.py`: source adds source-version, revision, license, and availability metadata; research retains a smaller calendar contract. Source-governance is the natural owner. Reconcile the source receipt and calendar tests before removing either variant.
3. `reflexive/core/factors.py`: engine, research, and source blobs differ. The source branch's vectorized Parkinson calculation and its test currently use a denominator that must be checked against the documented (4\ln 2) Parkinson normalization. Do not treat the existing test as proof of the correct estimator until that contract is corrected.
4. `reflexive/research/hidden/events.py`: research adds validated price-shock returns; engine/source carry a different implementation. Preserve the research-specific behavior and test it before choosing a shared owner.

These are focused review findings, not deletion decisions. Other overlapping paths among the 51 have not yet received a complete blob-and-behavior review.

## Destination baseline

The current main tree SHA is `64264d16d3a59443f44ab9261f499b205f870381`. The `consolidation/ci-performance` tree has the same SHA as main; its 14-commit lead is not additional file content. Keep the governed destination until the source-to-carrier ledger establishes whether its assigned scope is already represented elsewhere.

## Guardrails and next actions

- Finish exact-head unit tests and offline qualification on the current branch heads.
- Resolve the divergent shared paths above by behavior and test contracts, not commit history.
- Complete blob/tree comparison and semantic review for the remaining source refs.
- Keep unreviewed source branches marked `needs_review`.
- Do not delete source branches or merge topic branches into `main` until the retirement manifest has exact heads, tree identities, active-PR checks, and reviewed dispositions.
