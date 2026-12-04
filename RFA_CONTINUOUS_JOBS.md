# RFA continuous research jobs (research/paper only)

This release adds **two separate processes**. Nothing in either process can
submit an order to a broker. Jobs must run on a host with network access,
correct UTC time, persistent storage and an external scheduler. A GitHub
checkout/CI runner's ephemeral SQLite database is **not** durable.

## Job A: online anomaly and news-event discovery

```
# every 15 minutes on a persistent worker, for example via cron:
*/15 * * * 1-5  cd /srv/rfa && .venv/bin/rfa-anomaly-scan --online \
  --tickers SPY,VOO,GLD,IAU,TLT,UUP,HYG,BTC-USD \
  --period 10d --interval 5m \
  --db /srv/rfa-state/anomalies.sqlite3 \
  --news-db /srv/rfa-state/news.sqlite3 \
  >> /srv/rfa-state/anomaly-scan.jsonl 2>> /srv/rfa-state/anomaly-errors.log
```

Use `--prices historical_closes.csv --asof 2026-10-21T15:00:00Z` for an
offline replay. The input CSV uses a timestamp index and one adjusted-close
column per ticker. Only completed bars whose timestamps do not exceed `asof`
are considered. A fetch with missing tickers fails closed, rather than
presenting a partial scan as a complete one. A ticker's relative anomaly
requires a simultaneous benchmark return; missing bars are never forward
filled. Scanner outputs are observations, not verified event causes.

The scanner writes event candidates to **its own** SQLite lifecycle store.
`NewsDB` remains unchanged and read-only for this job. Near-duplicate news
headlines form lexical candidate clusters; source count is NOT independent
verification and does not become a Bayesian likelihood. Repeat scans are
idempotent, and reviewed statuses survive re-detection. Lifecycle status
transitions (`unexplained -> investigating -> monitoring/resolved`) need a
reason and are auditable; the scan itself does not declare causal proof.

The 5-minute Yahoo Finance feed is best-effort, delayed/incomplete at times,
and cannot guarantee live coverage. For operational monitoring, replace the
loader with a licensed intraday feed; keep the same analysis interfaces.
The prototype lacks a push notification transport, a durable queue and a
calibrated false-alarm budget. Do not treat polling frequency as alert SLA.

## Job B: target allocation, then paper limit-order proposal

Use the existing `rfa-book -> rfa-policy -> rfa-regime -> rfa-scenarios ->
rfa-strategic -> rfa-allocate -> rfa-constrain -> rfa-gate` pipeline. After a
valid target is gated, pipe the resulting `rfa/1` document through:

```
rfa-orders --quotes /secure/quotes_utc.json |
  rfa-execution-gate |
  rfa-brief
```

The input must contain `asof` and `book.asof` as timezone-aware ISO-8601
instants, up-to-date positions with actual sellable quantities, current
`CASH` market value, candidate allocation weights, and `gate.act=true`.
The `quotes` field is a mapping from symbol to `{bid,ask,asof}` with optional
`tick_size`, `lot_size` and `historical_returns` (uniform-frequency completed
return observations; minimum 60). Quotes supplied via the `--quotes` JSON file
replace only the `quotes` key, not the underlying book or allocation.

Orders are divided across indicative 4-, 24-, and 72-hour windows; these
windows are **not** exchange session guarantees. The output uses DAY limit
instructions as **paper suggestions** only. `historical_returns` permits an
uncalibrated iid-bootstrap *touch* estimate, NOT a fill probability. With no
history, levels use labeled heuristic offsets. Level sizes are rounded down
to whole lots, unused cash is retained, and new buys may use only existing
free cash above the required cash floor; hypothetical sell proceeds never
fund buys. Outstanding orders supplied as `open_orders` are reconciled
conservatively: symbols with existing outstanding quantities are blocked
from duplicate suggestions; their pending buys reserve cash. After a partial
fill, refresh the book and pending orders and re-run the pipeline.

A second independent `execution_gate` checks proposed order IDs, quantities,
existing sellable shares and fully reserved buys. Missing quotes, stale
books, unknown positions, invalid spreads and blocked target trades prevent
approval of a complete paper rebalance. Even when checks pass,
`broker_execution_allowed` is always `false`.

### Example quote input

```json
{
  "SPY": {"bid": 500.01, "ask": 500.03,
          "asof": "2026-11-06T15:00:00Z", "tick_size": 0.01,
          "lot_size": 1},
  "GLD": {"bid": 100.00, "ask": 100.02,
          "asof": "2026-11-06T15:00:00Z", "tick_size": 0.01,
          "lot_size": 1}
}
```

This is a schema example, **not market data or a trading recommendation**.

## Release and research gates

The new scan and ladder modules reside in `reflexive.research` until
point-in-time, chronological out-of-sample testing shows improvements against
price-only anomaly detectors and immediate/heuristic/no-trade order baselines.
Measure duplicate reports, detection delay, precision/recall, abnormal
return forecasting, calibration of touch probabilities, *actual* partial-fill
and fill outcomes, missed-trade opportunity cost, and net portfolio
improvement after fees. `INCONCLUSIVE` is not a pass. Never calibrate on
post-event information or infer that a price touch implies a fill.

Tests: `python -m pytest -q tests/test_discovery_and_orders.py`.
No broker API, automatic execution, or new standing risk budget is provided.
