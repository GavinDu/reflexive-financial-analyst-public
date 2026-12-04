# Epic #2 atomic #55 — anomaly scan historical news PIT integrity

Confirmed leak: \`rfa-anomaly-scan --asof ... --news-db ...\` previously called
\`NewsDB.query(until=asof)\` to filter *publication* time, without
\`available_asof\` or immutable revision selection. Retrospective imports,
corrected headlines and future-fetched events could therefore alter an
earlier anomaly scan. #14 and #50 solved related core/question paths, but the
anomaly CLI remained an unpatched entrypoint.

The scanner now requires an explicitly offset-aware \`--asof\` when
\`--news-db\` is used; \`load_news_asof\` calls
\`NewsDB.query_with_receipts(available_asof=cutoff)\` on the exact UTC
cutoff, and exports selected revision \`revision_recorded_at\` as
\`available_at\` (in addition to \`published_at\`/\`fetched_at\`), along with
local payload and identity/time-bound receipt SHA-256. Existing detectors
use this cutoff to exclude future news context, without rewriting
history as a future editorial revision arrives.

All headline text is data-only; story similarity clusters syndicated
articles but do not constitute independent confirmation, a calibrated
likelihood or a market cause. Scan results explicitly set
\`new_risk_authorized=false\`, \`broker_execution_allowed=false\`,
\`news_source_truth_independently_attested=false\`. Zero source matches,
malformed/naive clocks and corrupted local historical receipts fail
closed rather than silently consulting today's mutable news.

## Principal quant skeptical review limitations

Local SHA receipt proves integrity against ordinary accidental edits, not
independently witnessed vendor publication, embargo or first-known time.
A privileged actor may recreate the whole store; source-family corporate
independence cannot be established from two publisher labels. Online
yfinance/fetched quote point-in-time custody, exchange calendar, market
split-adjustment proof and source-retention remain parent #4/#25. It is
research-only anomaly screening, not a broker adapter or proven alpha.

Tests check actual installed CLI and direct helper, late imports,
post-decision revisions, forged recorded_at receipts, malicious headline,
same-text syndicated copies and future market bars, all under Python 3.12.
