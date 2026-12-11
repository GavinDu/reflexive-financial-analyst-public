# Paper-execution source reconciliation — 2026-12-11

Repository: `GavinDu/reflexive-financial-analyst-public`

## Selected source branches

| Source branch | Snapshot head | Reconciled behavior |
|---|---|---|
| `fix/epic2-paper-bar-identity-395` | `67c0a51ca12d41295a6f247609587cba723ad698` | Require the observed bar symbol to match the modeled order symbol; reject missing or mismatched symbols. |
| `fix/epic2-prebar-clock-397` | `dbda0a8fe1e680959711cb14e50360a6258b8ed7` | Require order submission and quote observation strictly before the bar opens. |
| `fix/epic2-paper-fill-quote-end-age-451` | `6606442eb63e660e90d7cf54f1ad78c50839e6bf` | Enforce quote freshness through the end of the bar, not merely at its open. |
| `fix/epic2-paper-ledger-inventory-snapshot-500` | `0d8cf9d467f7b097b9fa616d589f8ba9aa0652e3` | Preserve Decimal inventory/ledger semantics and bounded deterministic synthetic event IDs for long order identifiers. |

These are content sources, not deletion authorizations. Their complete path-level and semantic diffs still require review before any source branch can be retired.

## Consolidated destination and shared dependencies

The selected behavior is integrated into the five-branch plan through these shared paper-execution modules:

- `reflexive/research/paper_fills.py`
- `reflexive/research/paper_event_ledger.py`
- `reflexive/research/paper_fill_event_bridge.py`
- `reflexive/research/paper_bar_source_windows.py`
- `reflexive/research/_clock_precision.py`

The primary destination is `consolidation/engine-paper-execution`. The same dependency surface is carried into `consolidation/research-data-risk` and `consolidation/source-governance` because their full offline test suites import and exercise these shared modules.

## Regression coverage

The engine destination includes the paper feature tests:

- `tests/test_paper_bar_symbol_395.py`
- `tests/test_paper_prebar_clock_397.py`
- `tests/test_paper_bridge_long_order_id_399.py`
- `tests/test_paper_fill_quote_age_end_451.py`
- `tests/test_native_iso_clock_migration_767.py`
- `tests/test_modeled_clock_precision_migration_767.py`
- `tests/test_paper_fill_model_atomic_157.py`
- `tests/test_paper_fill_event_bridge_atomic_159.py`

The 157/159 fixtures were aligned with the symbol-bound bar contract. The research destination additionally has deterministic Bayesian family-cap ordering and historical revision-receipt rejection regressions.

## Exact-head qualification checkpoint

| Destination | Head | Latest qualification |
|---|---|---|
| `consolidation/engine-paper-execution` | `6e9f3dcfe6f27b1d50f0d13edcf204ade0ef60ca` | Run #865 pending |
| `consolidation/research-data-risk` | `f1d205a021347fd39002b22a55b9448785226f6b` | Run #867 pending |
| `consolidation/source-governance` | `648f8c9e560913ff8994d6cf443bc5b5884099cc` | Run #862 pending |

Earlier exact-head runs exposed fixture, import-order, clock-helper, and dependency integration failures. Those failures are not counted as successful qualification. The current heads must pass the full unit suite, Ruff, package/security validation, and offline E2E before qualification is recorded.

## Retirement status

- No source branch is marked deletion-ready by this reconciliation note.
- No source branch has been deleted.
- Before retirement, refresh each source head, compare all changed paths and blob/tree identities, check active PRs and branch protection, and record its final destination and approval in the retirement manifest.
- Do not merge any staging destination into `main` as part of EPIC #72; the five destinations remain governed workstreams pending the epic's reconciliation checkpoint.
