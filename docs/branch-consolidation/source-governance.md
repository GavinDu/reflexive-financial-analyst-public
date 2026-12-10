# Source-vintage governance content reconciliation

This record compares file snapshots directly. Commit ancestry is not used to decide whether functionality is represented.

## Reviewed source snapshots

- Destination: `consolidation/source-governance`, reviewed at `8cedb4d734a1b0866641b7fb09d503a957b13c08`.
- `feat/issue20-price-vintage-profile-v5` (open PR #59), reviewed at `70f7d2fc50fcbb44c0c7ebf32871faf66b76612c`.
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

- Keep `feat/issue20-price-vintage-profile-v5` and PR #59 for now. The PR is open and its exact-head full-suite and qualification checks currently fail; it is not safe to retire while the source PR remains active.
- Keep `feat/issue20-source-vintage-profile` and `feat/epic12-source-vintage-issue20` pending separate file-by-file review of their macro-vintage, news-license, and test changes. Their whole snapshots differ in unrelated current files, so they must not be copied wholesale.
- Do not merge this category branch into `main` as part of this reconciliation stage.

## Qualification evidence

The category branch's PR #69 exact-head run (GitHub Actions run `48300032081`) passed Ruff, Python compilation, offline synthetic E2E, native VectorBT, native NautilusTrader, cross-engine comparison, package install, dependency audit, and quant accounting. Its full pytest job reached the 45-minute limit, and its exact-head qualification job also failed (the failure reason still needs log review). PR #59 has the same pattern on run `48226148740`; its remaining listed jobs passed. These run results are not treated as proof that either branch is fully qualified.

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

The source branch is unprotected and has no open PR as head or base. Its changes are classified as superseded or regressive by the reviewed snapshots, with the workflow change owned by CI/performance. Keep the ref until the current source-governance category head passes its full test and E2E qualification; do not retire it while that verification is incomplete.
