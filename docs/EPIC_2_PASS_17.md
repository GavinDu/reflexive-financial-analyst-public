# EPIC #2 — Principal quant architecture challenger pass 17

**Date:** November 12, 2026. Independent qualified human audit: **not
performed**. Review is a skeptical assistant-driven code/fault-injection
assessment, not external quant/security/model-risk signoff.

## P17-01 — historical news view can consume post-decision edits (#4/#5/#11)

The current-facing `daily_sentiment(db, start, end)` filtered each
story by *publication date* but read the most recent current DB row.
A November 8 reclassification from bearish -0.8 to bullish +0.6
could thus rewrite a November 5 analysis of a November 4 story.
This violates the point-in-time claim even when a calendar-date
window was supplied.

**Repair:** a historical start/end filter now requires an explicit
time-zone-aware `available_asof` cutoff. This selects exactly the
archived revision observed by that cutoff and forbids using a
post-end as-of snapshot to impersonate ex-ante knowledge.
`daily_sentiment(db)` without historical filters remains a
current-news summary. For a *series* of historical decision dates,
call `point_in_time_sentiment` with a genuine versioned
venue calendar: a single cutoff only proves one snapshot, not
each earlier day in that snapshot.

**Falsification fixtures:** revised November 4 story ingested
November 8 does not change November 5 view, a November 7
late import is absent November 5, naive/missing cutoffs fail,
current snapshot reflects later revisions.

## P17-02 — missing latent-factor responses forged zero return (#4/#11)

`hidden.events._forward_response` previously used
`window.fillna(0).prod()`. Missing factor-neutral returns were
transformed into *observed zero returns*. For events too close to the
end of a research panel the 5-session event response was silently
computed on 1–4 observed sessions and labeled as if complete.

**Repair:** require exactly the requested horizon's event-inclusive
session rows, do not coerce any missing/nonfinite per-asset return to
zero, and preserve asset-level NaNs in the event-response matrix.
Do not treat these research proxy returns as executable P&L.

**Adversarial checks:** one missing GLD response in a fully mature
window must remain NaN while independently observed SPY remains
valid; an immature 5-session event is NaN for all assets even
when one-day response exists; infinite values cannot be reported
as valid return responses.

## Remaining issue acceptance gaps

| Issue | Challenger decision | Remaining independent proof |
|---|---|---|
| #3 | PARTIAL | external identity, revocation, approval/kill switch custody |
| #4 | PARTIAL | original PIT vendor revisions and original prices/corporate actions |
| #5 | PARTIAL | independently issued truthful labels and nested calibration |
| #6 | PARTIAL | real-world stress/liquidity/operational risk governance |
| #7 | PARTIAL | externally anchored decision/source/order replay |
| #8 | PARTIAL | full typed and runtime verified API equivalence |
| #9 | BLOCKED | preregistered realistic matched net-cost OOS lift |
| #10 | PARTIAL | broker-attested fills/cancel/settlement |
| #11 | RESEARCH ONLY | independent regime/causal factor lift and falsification |
| #12 | PARTIAL | production incident recovery, monitoring, human signoffs |

**Release:** Epic #2 stays OPEN; existing PR #1 stays DRAFT.
Broker writes and risk-increasing paper orders remain disabled.
Tests of synthetic/locally constructed fixtures do not establish
market-data provenance, profitable strategies, or external approval.

## P17-03 — fabricated historical scenario coverage (#6/#9)

`rfa.gate._verify` previously only rejected an explicit historical
count of zero. A missing, Boolean, string, negative, oversized or
contradictory count could accompany 60 synthetic rows and still clear
the local risk threshold if the reported CVaR and turnover were
otherwise valid. The risk stage now requires a positive integer
historical row count, a nonnegative integer stress count if supplied,
and exact coverage of the complete matrix. Contradictions fail
with `inconsistent_historical_scenario_coverage`.

**Boundary:** A self-reported positive historical count is not
original market-data provenance. It makes local arithmetic consistent
but still requires provider-attested row digests, venue calendars
and independently governed risk approval before any actual trading.

## CI hardening addendum

The expanded Ruff coverage of the news and event-research modules
caught preexisting deprecated `timezone.utc` references and an
import-order issue, plus an incorrect invalid-type exception in
the new event response helper. These were corrected rather than
excluding the modules or relaxing the rules. The final squashed
commit requires a fresh 3.11/3.12 matrix before its status is
declared verified.

## P17-04 — hidden synthetic mixture reintroduced zero-imputation (#11)

Even after preserving missing asset responses in event records, the
`synthetic_event` mixture used Pandas `.sum()` with skip-na semantics.
A BTC asset with ZERO valid historical event responses could be reported
as a **0% estimated synthetic return**, and partially covered assets
had their means suppressed toward zero by unobserved weights.

**Repair:** each asset's response uses only actually observed finite
event outcomes; the normalized observed kernel mass is reported in
`asset_response_coverage`. Completely unavailable responses stay
`NaN`. The event-library matrix and synthetic generator also refuse
unimplemented response horizons such as `21d`, which previously
silently defaulted to `1d` return columns. Kernel confidence,
positive bandwidth and top-k arguments are validated and output
remains research-only, not a tradeable probability.

**Open research design:** peer grouping still imputes some missing
standardized z-scores, and the model lacks a verified 21-session
forward outcome and adequate sample/cross-event calibration. Neither
synthetic analogy nor source-verified market evidence justifies
risk-increasing orders.

The expanded news lint also correctly identified legacy
`datetime.fromisoformat(value.replace("Z","+00:00"))`.
Python 3.11+ natively parses UTC `Z`, so this redundant replacement
was removed and the original strict offset validator remains active.
The final exact commit must be tested on both supported interpreters.
