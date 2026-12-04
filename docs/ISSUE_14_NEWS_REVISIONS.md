# Atomic #14 — append-only news revisions and historical first-availability

This focused code slice preserves original publication time, source fetch
time and locally ingested revision time separately, with stable dedup identity,
payload hash, envelope receipt binding and SQLite triggers preventing
revision UPDATE/DELETE. Queries with `available_asof` return the latest
revision that **actually existed at that cutoff** and whose publication
and retrieval time precede that cutoff. A later corrected story never
changes an earlier view.

## Principal quant adversarial acceptance

- Story originally published Nov 4 but first fetched/imported Nov 7
  remains **absent** from Nov 5 replay, even if a later as-of query includes it.
- Revised sentiment/story on Nov 7 cannot rewrite a recorded Nov 5 prior
  snapshot; exact source availability receipt remains the earlier version.
- Repeated identical source event remains idempotent; batch ingestion atomic.
- Current mutable table tampering, revision receipt changes, backwards
  ingestion clock and offset-naive publication/fetch dates fail closed.
- Python 3.12 exact-commit core tests and a focused squash merge into main
  are required. Historical original upstream publication/receipt truth is
  **not** independently attested by a self-hashed SQLite database.

This issue closes the local news-revision subsystem only. Original
market/FRED vintages, exchange quote availability, vendor sign-off, archive
WORM custody and every PIT downstream feature remain separately tracked
in parent #4 and external #25. Do not infer alpha or order authorization.
