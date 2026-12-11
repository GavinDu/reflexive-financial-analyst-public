# Source-vintage governance content reconciliation

This record compares file snapshots directly. Commit ancestry is not used to decide whether functionality is represented.

## Reviewed source snapshots

- Destination: `consolidation/source-governance`, reviewed at `2263f7d70102aa6fbc4b90d7f6f733f4a0e64e4e` before the qualification fix below.
- `feat/issue20-price-vintage-profile-v5` (PR #59, closed without merge), reviewed at `70f7d2fc50fcbb44c0c7ebf32871faf66b76612c`.
- `feat/issue20-source-vintage-profile`, reviewed at `18bdd3cce89e83e926325895ffbf6375a7c571aa`.
- `feat/epic12-source-vintage-issue20`, reviewed at `3ac1d4c0c3ab7bf641ff725b55773de949080ce6`.

## Decision: keep the category implementation

The v5 snapshot does not add a behavior that should replace the current category implementation. Its differing source-vintage code:

- allows locally observed records with unknown source-version or revision identifiers;
- uses a concatenated string for provider receipt identity where the category uses a structured identity;
- reads each price cell through repeated pandas row selection instead of the category's NumPy-backed panel access;
- omits the category's macro-vintage alignment dtype regression test and vectorized-factor regression test.

The category snapshot keeps stricter source identity checks, the broader regression coverage, and the panel validation performance instrumentation. These differences are content findings; no merge or rebase conclusion is inferred from branch history.

## Branch disposition

- PRs #59, #55, and #27 are closed without merge. The three source branches still require a final ref disposition after the destination's full test and exact-head qualification pass; no active source-vintage PR remains open.
- Keep the stricter destination implementation. Do not copy any source snapshot wholesale: their trees include weakened identity checks, rights checks, and unrelated older files.
- Do not merge this category branch into `main` as part of this reconciliation stage.

## Qualification evidence

The previous category run `48443579312` reached the 45-minute full-suite limit. Local exact-version Python 3.13.18 diagnosis found repeated deep copies of large source receipt lists in pandas attrs during factor calculations. The fix retains those attrs on returned state frames while removing them from temporary factor operations. The focused vintage, news-license, and state-provenance tests pass (36 tests); Ruff passes. `tests/test_research.py::test_walk_forward_produces_oos_returns` now passes in 2.30 seconds, with factor calculation dropping from about 5.8 seconds to 0.006–0.007 seconds per state build. The full workflow and exact-head qualification are pending on the new destination head.

## Additional source review: `feat/epic12-source-vintage-issue20`

Reviewed source head: `3ac1d4c0c3ab7bf641ff725b55773de949080ce6`.

Compared with the destination snapshot, this branch has no added file paths; its differing files remove or weaken existing behavior:

- Macro vintage alignment drops missing-timestamp and canonical series/event-identity checks.
- Venue-calendar lookup no longer enforces ingestion time for every source quote.
- News briefing output bypasses the rights-checked distribution query and drops license/availability metadata; the source snapshot also removes the redistribution regression tests.
- Local source receipts accept unknown source-version/revision values, and its price-panel validation uses repeated pandas row access.
- The volatility calculation changes the Parkinson normalization, while the destination retains the `4 * log(2)` denominator and regression coverage.
- The E2E runner removes streamed timeout diagnostics; the offline firewall script loses bounded noninteractive lock waits and is no longer executable in the source tree.
- Its test workflow removes performance evidence collection and qualification checks present in the CI/performance category.

The source branch is unprotected and has no open PR as head or base. Its changes are classified as superseded or regressive by the reviewed snapshots, with the workflow change owned by CI/performance. Retire this ref together with the other fully reviewed source-vintage snapshots after the destination's full test and exact-head qualification pass.

## Final category qualification disposition

The old source-vintage tests that used `source_version="unknown"` and `revision_id="unversioned"` were corrected to use a known local source identity while still omitting vendor publication and availability clocks. The macro alignment dtype test now supplies the required decision-as-of index and explicitly enables synthetic vintages. News test fixtures carry a known local source identity so their license assertions reach the rights checks. State tests assert that price and macro receipts remain attached to the returned frames after the performance fix.
