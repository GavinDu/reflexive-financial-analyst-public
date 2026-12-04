# Epic #2 — principal quant architecture challenger pass 12

**Date:** November 12, 2026

**Verdict:** Keep Epic #2 open and draft PR #1 unmerged. Research-only
safety improvements; **do not claim production readiness or alpha**.
The skeptical challenger here is an assistant-run code and synthetic
fault-injection reviewer, **not** an independently appointed human,
market-data custodian, security auditor, or broker examiner.

## P12-01 — publication is not knowledge (issues #4 / #7)

**Counterexample:** An anomaly on Nov 5 is paired with a Nov 4 headline
that was not imported until Nov 7. The prior source-aware discovery
used `story.available_at or story.published_at`, including when no
first-seen receipt existed. That could turn a retrospective explanation
into a purported contemporaneous news signal.

**Change:** A shared `news_known_at` requires `published_at` plus at
least one explicit availability/reception timestamp. All supplied
clocks must have real timezone offsets. The **latest** of publication,
fetched, ingested, recorded and caller-available times governs
admissibility. Both free-standing discovery and attached price-anomaly
context use this same rule; neither can infer ingestion from publication.
The anomaly-scanner now passes the actual NewsDB revision receipt
rather than silently omitting it.

**Challenger tests:** publication-only, late-received and eligible
news items linked to the same asset. Missing/late items cannot appear
as news event clusters or contemporary price-context links.

## P12-02 — revision-dependent historical event responses (issues #4 / #11)

**Counterexample:** A story is published Nov 4, first recorded Nov 4
with one headline and materially corrected Nov 6. At Nov 9 a
news-augmented research routine could attach the **Nov 6 revision**
to Nov 5 market response by using only its Nov 4 publication date.
A separately imported Nov 7 story about Nov 4 could do the same.

**Change:** `NewsDB.query_with_receipts(available_asof=...)` returns
the same selected as-of revision as the historical query, paired with
that *exact revision's* local `recorded_at`. The NY-equity next-session
event mapper now permits an event-response label only if its selected
version was known by the putative next trading session's 09:30 NY
research-model opening time. Late imports and late corrections remain
archived but cannot retroactively become causal event-response inputs.
This is a declared **research calendar approximation**, not a
source-verified venue open or vendor timestamp attestation.

**Challenger tests:** early recorded original is accepted at the
earlier cutoff; later corrected revision is absent at earlier cutoff
and is rejected as an older session response at later cutoff.
A Nov 4 article first ingested Nov 7 is rejected even in a Nov 9
historical event-library build.

## P12-03 — incomplete event response labels (issue #11)

The hidden walk-forward research routine previously waited
`t - Timedelta(days=horizon)`, confusing calendar time with observed
exchange sessions. New `event_response_matured` verifies the
event-day response window contains the full horizon of **observed**
price sessions by the training cutoff. Fault injections exercise
weekend spans and incomplete market-session windows. The source
session index still needs independent completeness and venue checks.

## P12-04 — direct unverified LLM evidence enters price-response library

`run_mvp(news_events=[...])` previously transformed any in-memory
news claim into a dated historical event based on `published_at`,
without any original write receipt. A synthetic backdated LLM article
could therefore acquire *realized* forward market response and
event-conditioned weights. Direct source-free news now remains a
contextual pressure hypothesis and **cannot be used to label historical
event response**. Attested research news requires explicit ingestion
through the archived NewsDB revision pathway. The run explicitly
records `unverified_direct_news_excluded_from_event_library`,
`source_truth_attested=false` and `promotion_authorized=false`.

## P12-05 — effective-looking alpha from duplicate or missing folds

The hidden-news incremental research score previously made an inner
date merge without asserting unique keys, exact match coverage,
chronology or finite scores. One duplicated candidate date can
multiply comparisons; a missing bad fold gets silently dropped.
An ordinary unadjusted 1.96-SE interval over correlated regimes or
several same-day assets was labeled `EFFECTIVE`, which is not
a defensible model-validity determination.

**Change:** Both baseline and candidate must supply identical,
chronologically ordered, unique date keys and finite paired scores.
Any missing/duplicate/nonfinite fold blocks the comparison instead
of selecting the survivors. An approximate per-asset interval is
retained for **diagnostic inspection only** as
`screening_direction`; all reports say
`verdict=RESEARCH_ONLY_UNVALIDATED` and
`economic_edge_proven=false`. The aggregate verdict no longer
pools repeated SPY/VOO date scores into artificial sample size or
claims production-level empirical effectiveness.

**Challenger tests:** duplicate fold, missing fold, NaN score and
three cloned cross-assets with identically positive synthetic scores.

## Remaining closure gates by issue

| Issue | Outcome | Independent evidence still required |
|---|---|---|
| #3 Permission separation | Partial | Protected key/permit custody and revocation, independent human final authority |
| #4 PIT source history | Partial, software hardened | Vendor-attested first-known records, genuine revisions, exchange and corporate-action calendars, offsite trust |
| #5 Forecast calibration | Partial | Original forecast issuance and truth, nested event-family OOS, drift/reliability |
| #6 Portfolio risk | Partial | Independent live marks and stressed risk/liquidity, protected kill-switch and recovery |
| #7 Replay/audit | Partial | External WORM receipts and full decision-source-order-fill recovery |
| #8 Public API/CLI | Partial | Domain-wide typed semantics, runtime parity, migration coverage |
| #9 OOS economic proof | Blocked | Preregistered repeated matched after-cost alpha over strongest independent baselines and multiple-trial adjustment |
| #10 Execution | Partial/blocked | Exchange/broker quote, cancel, fill, settlement and cash/positions reconciliation |
| #11 Hidden/reflexive causal factors | Research only | Real PIT provenance, factor/placebo ablation, independent cluster OOS and incremental economic proof |
| #12 Operations | Partial | Key/clock custody, broad CI, monitoring, full incident/rollback/restoration and signed human approvals |

## Proposed production architecture / next experiments

1. **Trusted evidence service:** append signed acquisition receipts for
   original publication, local first seen, every revision and matching
   market/corporate-action session. Quarantine ambiguous timezones,
   retrospective news and missing source coverage before feature extraction.
2. **Point-in-time dataset registry:** predeclare all assets, source
   revision lineage, venue calendars, daily vs 24/7 BTC clock, event
   family and maturity rules; enforce available-asof in every research
   consumer and prove byte-identical replay after later imports.
3. **Preregistered causal falsification:** compare factor-neutral,
   price-only, macro-only and news-conditioned forecasts on the same
   purged, embargoed, cluster-balanced nested held-out trials; include
   shuffled headlines, publication-time/placebo shifts and
   per-asset/event-family negative controls, with corrected uncertainty.
4. **Net-cost economic go/no-go:** use verified after-cost returns,
   turnover, impact, capacity, tails, taxes and independent practical
   benchmarks, followed by an observed broker paper dry run.
5. **Human review:** independent data, security, quant-risk, execution
   and operator owners must sign source/trial/run evidence. No local
   code fixture or assistant verdict substitutes for their approval.

**Release decision:** Block live capital and risk-increasing paper
execution. Keep the epic and all unfinished children open. A green CI
validates local software invariants, not market alpha or broker truth.
