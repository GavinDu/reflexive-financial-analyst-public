# Phase 2 specification: news price-truth and credibility engine

## 1. Objective

Phase 2 does not predict prices from headlines. It evaluates whether the market's reaction is consistent with the claimed importance and direction of a news event.

For each event affecting an investable sleeve, the engine answers:

1. Was the event available before the observed market reaction?
2. Did the affected asset move abnormally relative to its sector, market, or beta benchmark?
3. Was the move supported by unusual volume and, where available, options repricing?
4. Did the reaction persist, reverse, or fail to materialize?
5. Is the event sufficiently confirmed to permit a bounded risk tilt, or should the system only log it?

The default behavior is conservative:

- **Strong news with no market confirmation is not a buy signal.**
- **Weak or stale confirmation does not justify adding risk.**
- **Divergence can reduce or freeze risk, but does not automatically authorize a short.**
- **Missing intraday or options data produces `insufficient_data`, never a fabricated score.**

Phase 2 remains research-only until it passes the promotion protocol in `ARCHITECTURE.md` using chronological walk-forward tests and realistic costs.

## 2. Scope and non-goals

### In scope

- Point-in-time joining of canonical `NewsEvent` records to prices and market context.
- Event windows at 1-hour, 4-hour, and next-session horizons.
- Abnormal return and beta/sector-adjusted reaction.
- Volume confirmation against a rolling baseline.
- Realized-volatility response.
- Optional implied-volatility response.
- A deterministic credibility state and score.
- Research-only RFA evidence output and audit records.
- Event-study evaluation against a no-news baseline.

### Out of scope for the first implementation

- Automatic trading directly from sentiment.
- LLM-generated trade decisions.
- Shorting solely because a positive event was not confirmed.
- Full options-surface modeling.
- High-frequency execution or sub-minute event detection.
- Fundamental statement embeddings; those belong in the later filing-divergence extension.
- Use of private, restricted, or employment-derived information.

## 3. Existing boundaries to preserve

The implementation must follow the repository's ownership rules:

- `data_loader` owns external data acquisition, normalization, and persistence.
- `data_loader.news.NewsDB` remains the only news-event read/write contract.
- `reflexive.core` consumes normalized observations but must not fetch Drive, SEC, or news feeds.
- `reflexive.research` owns event studies, credibility evaluation, and promotion tests.
- `rfa/` receives compact evidence documents and produces bounded proposals; it does not scrape or fetch external data.
- The engine must degrade gracefully when intraday, options, sector, or macro data is unavailable.

Recommended modules:

```text
data_loader/
  intraday.py       point-in-time bars and data-quality metadata
  options.py        optional IV snapshots and quality metadata
reflexive/research/
  news_truth.py     event joins, abnormal returns, credibility scores
  event_study.py   matched chronological evaluation
rfa/
  evidence.py       document adapter for Phase 2 evidence
```

The first implementation may use local CSV/JSON fixtures and existing price data before adding a production intraday provider.

## 4. Canonical input contracts

### 4.1 News event

The source is the existing `NewsEvent` model in `data_loader/news.py`:

```json
{
  "id": "91979fc70da0e14e",
  "published_at": "2026-10-23T22:15:00+00:00",
  "source": "reuters",
  "url": "https://…",
  "headline": "Brent Crude Settles at $116.72…",
  "summary": "…",
  "entities": ["BZ=F", "CL=F", "XLE", "SPY"],
  "event_type": "energy",
  "sentiment": -0.55,
  "severity": 0.85,
  "reliability": 0.92,
  "fetched_at": "2026-11-02T12:01:02.727918+00:00",
  "dedup_key": "reuters|2026-10-24|…"
}
```

`published_at` is the event-time boundary. `fetched_at` is never used as the market-reaction start time.

### 4.2 Instrument mapping

News entities must be mapped to the investable universe and to a benchmark:

```yaml
instrument_map:
  SPY:
    asset_class: equity
    sector_benchmark: SPY
    market_benchmark: SPY
  TLT:
    asset_class: rates
    sector_benchmark: TLT
    market_benchmark: SPY
  GLD:
    asset_class: commodity
    sector_benchmark: GLD
    market_benchmark: SPY
  HYG:
    asset_class: credit
    sector_benchmark: HYG
    market_benchmark: SPY
  BZ=F:
    asset_class: energy
    sector_benchmark: XLE
    market_benchmark: SPY
```

A news event can mention many entities, but only mapped investable instruments receive executable evidence. Unmapped entities remain in the audit record.

If an event maps to both an underlying future and an ETF, the underlying is the event instrument and the ETF is a tradable proxy. The mapping must record that distinction rather than silently substituting one for the other.

### 4.3 Price bars

Every bar needs:

```json
{
  "ticker": "SPY",
  "bar_start": "2026-10-23T14:30:00+00:00",
  "bar_end": "2026-10-23T14:35:00+00:00",
  "open": 680.10,
  "high": 680.35,
  "low": 679.90,
  "close": 680.25,
  "volume": 1250000,
  "source": "provider",
  "asof": "2026-10-23T14:36:00+00:00"
}
```

Requirements:

- All timestamps normalized to UTC.
- Exchange calendar and timezone retained in metadata.
- No bar with `asof` after the decision timestamp may be used in a pre-trade evaluation.
- If only daily bars exist, 1-hour and 4-hour fields must be `null` with `data_quality="daily_only"`.

### 4.4 Optional options snapshot

```json
{
  "ticker": "SPY",
  "observed_at": "2026-10-23T14:30:00+00:00",
  "iv_30d": 0.184,
  "iv_rank_1y": 0.62,
  "put_call_volume": 1.14,
  "source": "provider",
  "asof": "2026-10-23T14:31:00+00:00"
}
```

Options fields are optional. The engine should use IV only when a pre-event snapshot and a post-event snapshot exist within a defined tolerance.

## 5. Event-time and look-ahead rules

The engine must create an explicit event-time record for every observation:

```text
news_event_time = published_at
reaction_start   = first eligible bar whose bar_end > published_at
pre_event_end    = last eligible bar whose bar_end <= published_at
```

If `published_at` falls outside the regular session:

- The first regular-session reaction window begins at the next eligible session open.
- The event is tagged `off_session_event`.
- No previous-day close is treated as an intraday reaction unless the event-time convention says so explicitly.

If publication time is only date-level rather than timestamp-level:

- Do not compute 1-hour or 4-hour abnormal returns.
- Use next-session measures only.
- Set `timing_precision="date_only"` and reduce credibility confidence.

No future revisions, closing prices, later articles, or post-event classifications can alter the original evidence record.

## 6. Baselines

Baselines are calculated using only data available before the event.

### 6.1 Return baseline

For instrument `i` and benchmark `b`:

```text
r_i,h = log(close_i[t+h] / close_i[t])
r_b,h = log(close_b[t+h] / close_b[t])

abnormal_return_h = r_i,h - beta_i,b * r_b,h
```

The beta is estimated from a trailing 60-session window with a minimum of 40 valid observations. If beta is unavailable, use a simple benchmark difference and mark `beta_quality="fallback_difference"`.

For an ETF with a sector benchmark:

```text
abnormal_return_h = r_asset,h - beta_sector * r_sector,h
```

The output must retain raw and adjusted returns. A large absolute raw return with a small adjusted return means the move may be broad-market rather than event-specific.

### 6.2 Volume baseline

For each instrument, compute pre-event rolling statistics over the last 60 eligible sessions or 60 comparable intraday time buckets:

```text
volume_ratio = event_window_volume / median_baseline_volume
volume_z = (log(volume) - mean(log(volume_baseline))) / std(log(volume_baseline))
```

Use median and MAD where possible because volume distributions are heavy-tailed. The minimum usable baseline is 20 observations.

### 6.3 Volatility baseline

```text
realized_vol_pre  = annualized std of trailing 20 daily returns
realized_vol_post = annualized std of returns in the selected post-event window
realized_vol_ratio = realized_vol_post / realized_vol_pre
```

At intraday frequency, use a comparable-window realized measure and retain the aggregation method.

### 6.4 Options baseline

When available:

```text
iv_change = post_event_iv_30d - pre_event_iv_30d
iv_change_pct = post_event_iv_30d / pre_event_iv_30d - 1
```

The engine must distinguish `iv_change_pct=0` from `iv_unavailable`.

## 7. Reaction windows

Each event/instrument pair should produce these windows where data permits:

| Window | Definition | Primary use |
|---|---|---|
| 1h | First 12 five-minute bars after reaction start | Immediate confirmation |
| 4h | First 48 five-minute bars after reaction start | Initial repricing |
| 1d | Next eligible exchange session close | Daily implementation |
| 5d | Five eligible sessions after reaction start | Persistence/reversal |
| 20d | Twenty eligible sessions after reaction start | Drift and decay research |

The production Phase 2 gate uses 1d by default when only daily data is available. Intraday windows are evidence enrichment, not a requirement for all events.

Each window contains:

```json
{
  "window": "1d",
  "available": true,
  "raw_return": -0.021,
  "benchmark_return": -0.009,
  "beta": 0.95,
  "abnormal_return": -0.012,
  "volume_ratio": 2.4,
  "realized_vol_ratio": 1.7,
  "iv_change_pct": 0.18,
  "data_quality": "complete"
}
```

## 8. Credibility scoring

### 8.1 Separate dimensions

Do not collapse all information into one opaque score. Store four interpretable dimensions:

1. **Direction confirmation:** did the adjusted return have the expected sign?
2. **Magnitude confirmation:** was the adjusted move large enough for the event severity?
3. **Participation confirmation:** did volume/volatility/options support the move?
4. **Persistence:** did the move persist beyond the initial reaction rather than immediately reverse?

The event's `sentiment` supplies the expected direction, while `severity` supplies the expected magnitude. Neither is treated as truth.

### 8.2 Direction score

For horizon `h`, define:

```text
direction_score_h = sign(sentiment) * abnormal_return_h / baseline_sigma_h
```

Clamp to `[-3, +3]` for reporting. For near-neutral sentiment (`abs(sentiment) < 0.10`), direction confirmation is `not_applicable` and the engine focuses on magnitude/participation.

### 8.3 Magnitude expectation

Use a conservative severity-to-sigma prior:

```text
expected_sigma = 0.50 + 1.50 * severity
```

This is not a learned price target. It only defines an initial plausibility check. It must be calibrated later on a training set and frozen before each walk-forward test.

```text
magnitude_ratio = abs(abnormal_return_1d / baseline_sigma_1d) / expected_sigma
```

### 8.4 Participation score

Starting deterministic components:

```text
volume_component = clip((volume_ratio - 1.0) / 1.0, -1, 1)
vol_component    = clip((realized_vol_ratio - 1.0) / 1.0, -1, 1)
iv_component     = clip(iv_change_pct / 0.25, -1, 1)  # only if available
```

When IV is unavailable, renormalize over the available components and report the missingness.

### 8.5 Persistence score

For expected direction `s`:

```text
persistence_score = s * abnormal_return_5d / max(abs(abnormal_return_1d), baseline_sigma_1d)
```

This measures whether the initial move remains directionally present, not whether it continues monotonically.

### 8.6 Credibility state

The initial rule-based state is:

| State | Requirements | RFA meaning |
|---|---|---|
| `confirmed` | direction score ≥ 0.75, volume ratio ≥ 1.5 or volatility participation ≥ 1.25, and complete timing | Evidence may support a bounded research tilt |
| `weak_confirmation` | direction score ≥ 0.25 but participation or timing incomplete | Log only; no new risk |
| `stale_or_not_confirmed` | `abs(sentiment) ≥ 0.30` but direction score < 0.25, or magnitude ratio < 0.50 | Do not buy on the headline; freeze/additional-risk block |
| `divergent` | direction sign conflicts materially with sentiment and data quality is complete | Reduce or hold risk pending review; never auto-short |
| `insufficient_data` | no usable benchmark, event timing, or minimum baseline | No inference; no tilt |
| `not_applicable` | neutral sentiment or non-directional event | Use participation and risk classification only |

Thresholds are configuration, not hidden constants. Every output records the threshold version.

## 9. Recommended initial action mapping

Phase 2 is a risk gate, not a trade generator:

```text
confirmed             -> research_tilt_eligible=true, max_tilt=5%
weak_confirmation     -> research_tilt_eligible=false, action=hold_target
stale_or_not_confirmed -> research_tilt_eligible=false, action=block_additional_risk
 divergent             -> research_tilt_eligible=false, action=review_or_reduce
insufficient_data     -> research_tilt_eligible=false, action=hold_target
not_applicable        -> research_tilt_eligible=false, action=pass_to_shock_classifier
```

The `5%` cap is relative to the sleeve target, not total portfolio capital. It must still pass the Phase 1 turnover and cost gates. A confirmed event cannot override a stale-data, compliance, kill-switch, or cost block.

## 10. Output contract

### 10.1 Event evidence record

Persist research outputs separately from `news_events`; do not add columns to `NewsEvent` for derived market observations.

Recommended SQLite table or JSON record:

```json
{
  "evidence_id": "sha256(news_event_id|ticker|asof|version)",
  "news_event_id": "91979fc70da0e14e",
  "ticker": "SPY",
  "proxy_ticker": null,
  "published_at": "2026-10-23T22:15:00+00:00",
  "reaction_start": "2026-10-26T13:30:00+00:00",
  "event_type": "energy",
  "sentiment": -0.55,
  "severity": 0.85,
  "reliability": 0.92,
  "timing_precision": "timestamp",
  "direction_score_1d": 1.42,
  "magnitude_ratio_1d": 0.91,
  "participation_score_1d": 0.68,
  "persistence_score_5d": 0.83,
  "credibility_state": "confirmed",
  "research_tilt_eligible": true,
  "max_tilt": 0.05,
  "data_quality": "complete",
  "threshold_version": "phase2-v1",
  "computed_at": "2026-10-27T12:00:00+00:00"
}
```

### 10.2 RFA document section

The composable document should receive only compact, point-in-time evidence:

```json
{
  "evidence": {
    "schema": "rfa/evidence/1",
    "asof": "2026-10-27T12:00:00+00:00",
    "research_only": true,
    "by_asset": {
      "SPY": {
        "event_ids": ["91979fc70da0e14e"],
        "credibility": "confirmed",
        "direction_score": 1.42,
        "participation_score": 0.68,
        "persistence_score": 0.83,
        "tilt_eligible": true,
        "max_tilt": 0.05,
        "data_quality": "complete"
      }
    }
  }
}
```

The allocator should ignore `evidence` until an explicit research promotion flag is set. The initial RFA gate may use it only to block an unsupported tilt, not to create one.

## 11. Audit requirements

Every computed evidence record must make it possible to reproduce the result:

- News event ID and dedup key.
- Raw `published_at` and `fetched_at`.
- Price-provider name and data snapshot/version.
- Benchmark and beta window.
- Exact bar timestamps used for each horizon.
- Missing-data reasons.
- Threshold/configuration version.
- Computation timestamp.
- Whether the result was used for paper trading, research, or an approved decision.
- The final RFA gate decision and reason code.

Do not overwrite a prior evidence record when data is revised. Create a new calculation version and preserve the original result.

## 12. Data-quality rules

The engine must return explicit statuses rather than silently filling values:

- Missing publication timestamp: reject the event for price-truth analysis.
- Date-only timestamp: daily-only mode.
- Fewer than 40 beta observations: benchmark-difference fallback.
- Fewer than 20 baseline volume observations: `insufficient_data` for participation.
- Stale price snapshot: `blocked_data` for execution and `insufficient_data` for evidence.
- Market holiday/weekend: use next eligible session and tag `off_session_event`.
- Duplicate event: analyze once by `news_event_id`/`dedup_key`.
- Multiple events within the same window: preserve each event but add `overlap_group_id`; do not attribute the entire move to one event without an overlap adjustment.

## 13. Testing plan

### Unit tests

1. UTC conversion and session-boundary handling.
2. Event at open, during session, after close, weekend, and holiday.
3. Abnormal return with known beta and benchmark.
4. Fallback difference when beta history is insufficient.
5. Volume ratio and robust baseline calculations.
6. Missing-IV behavior versus zero IV change.
7. Each credibility state boundary.
8. Neutral sentiment producing `not_applicable` direction status.
9. Duplicate events analyzed once.
10. No future bars used in pre-event features.
11. Explicit `insufficient_data` on missing inputs.
12. RFA evidence serialization preserves research-only status.

### Integration tests

- Drive `NewsDB` event → price fixtures → evidence record.
- Multiple affected entities and proxy mapping.
- Overlapping news events on the same session.
- Evidence → `rfa-gate` cannot increase a portfolio weight when evidence is weak, stale, divergent, or insufficient.
- Cost gate still blocks a `confirmed` event when expected benefit is less than 2x estimated cost.

### Research validation

The Phase 2 report must include:

- Number of events and affected asset pairs.
- Coverage by event type and regime.
- Number of complete versus incomplete observations.
- Credibility-state frequencies.
- Next-day, 5-day, and 20-day returns by state.
- Fold-level results in chronological walk-forward evaluation.
- Turnover and cost drag from any simulated tilt.
- Comparison with a price-only and Phase 1 risk-budget baseline.

A positive average return in `confirmed` events is not sufficient. The result must be robust across folds, event types, assets, and thresholds, with uncertainty reported.

## 14. Initial acceptance criteria

Phase 2 is ready for paper-only integration when:

- All point-in-time and audit tests pass.
- No future data enters pre-event features.
- At least 90% of outputs have a clear data-quality status.
- The engine never creates a trade by itself.
- Every proposed tilt is bounded and cost-gated.
- The event-study report is reproducible from stored inputs.
- The evidence output can be consumed by RFA without changing the existing `NewsEvent` schema.

Phase 2 is not ready for live promotion until a later walk-forward report demonstrates incremental value over the Phase 1 baseline after transaction costs. If the sample is too short or the confidence intervals overlap zero, the correct result is `INCONCLUSIVE`.
