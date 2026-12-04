# RFA architecture and deployment capability matrix — EPIC #2

**Status:** Draft architecture evidence, November 2026. **LIVE CAPITAL BLOCKED.**
This document describes implemented code surfaces versus independently
validated investment claims. The supported runtime for the current draft is
**Python 3.12.x only** (`>=3.12,<3.13`), verified by one CI job; multi-Python
version matrices are intentionally unsupported. All modules listed here are research or offline
paper simulation; no brokerage permissions follow from a green unit test.

## Current architecture (solid = implemented, dashed = required control/evidence)

```mermaid
flowchart TD
  subgraph Data["Data ownership — data_loader"]
    V["Numeric macro/market vintages"]
    N["News revision store"]
    C["Strict venue session calendar"]
    M["Actual vendor PIT + corporate actions\nNOT PROVIDED / NOT ATTESTED"]
    M -. "required evidence" .-> V
    M -. "required evidence" .-> N
    C --> F
  end
  subgraph Research["Research only — reflexive"]
    F["PIT news/price features"]
    H["Hypothesis & Bayesian research\nheuristic; no authorized tilt"]
    P["Rolling Platt / Brier research"]
    W["Regime-mixture reward/loss"]
    B["Self-financing OOS + baselines"]
    Y["Research registry: report/source checks"]
    D["HMM / dynamic causal edges\nnot empirically validated"]
  end
  N --> F
  V --> F
  F --> H
  F --> P
  F --> W
  F --> B
  H -. "NOT a calibrated alpha permission" .-> P
  D -. "candidate only" .-> W
  B --> Y
  P --> Y
  subgraph Decisions["RFA decision + paper safety"]
    O["Candidate portfolio allocation"]
    G["Constraint / CVaR risk recomputation"]
    L["Paper limit order proposal"]
    E["Independent paper execution check"]
    S["Ed25519 signed one-use paper permit\nexternal signer required"]
  end
  O --> G
  G --> L
  L --> E
  E --> S
  Y -. "not tied to trustworthy deployment\nauthority yet" .-> O
  subgraph Operations["Offline audit, no brokerage"]
    X["Bar-level paper fill approximation"]
    Z["Transactional paper cash / fill ledger"]
    R["Sealed local deterministic stage replay"]
    T["Typed monitoring & alerts (advisory)"]
  end
  S -. "permission NOT enforced by standalone offline simulator" .-> X
  X -. "simulated; not broker-observed fills" .-> Z
  G --> R
  E --> R
  Z --> T
  V -. "archived source only if supplied" .-> R
  N -. "archived source only if supplied" .-> R
  subgraph Missing["Not implemented / not authorized"]
    AUTH["Independent approval identity + key custody"]
    BROKER["Trusted broker-facing guard + real broker connector"]
    COST["Empirically calibrated fills and observed PIT OOS economics"]
    WORM["External WORM audit custody & operational incident drills"]
  end
  AUTH -.-> S
  COST -.-> B
  COST -.-> X
  WORM -.-> R
  S -. "NO EXECUTION PATH" .-> BROKER
```

## Capability and evidence matrix

| Capability / source | Implemented | Fixture-validated | Research-only | Externally approved for paper | Unresolved gate |
|---|---|---|---|---|---|
| Revisioned NewsDB and historical feature snapshots | Yes | Yes | Yes | No | Trusted feeds, collection-time proof, vendor references |
| Numeric macro/market vintage archive and atomic provider-CSV import | Yes | Yes | Yes | No | Independently attested ALFRED/FRED releases, verified corporate actions and survivorship |
| Strict exchange/crypto cutoff calendar | Yes, opt-in | Yes | Yes | No | Official archived venue calendars; legacy fallback remains |
| Heuristic hypothesis/Bayes reasoning | Yes | Yes | Yes | No | No observed calibrated likelihoods; raw news cannot confer tilt |
| Rolling Platt/Brier research | Yes | Synthetic | Yes | No | Independent outcomes, drift, nested selection, multiplicity |
| Typed immutable forecast/outcome ledger and as-of calibration adapter | Yes | Synthetic adversarial tests | Yes | No | Actual contemporaneous issuance, independent outcome truth/source custody, clustered validation and externally signed provenance |
| Regime-mixture reward/loss | Yes | Synthetic | Yes | No | Real PIT regime labels, dependence and tail calibration |
| Self-financing backtest and matched baseline screen | Yes | Synthetic | Yes | No | Actual PIT asset universe, executable costs, net-alpha lift |
| Allocation constraint/CVaR gates | Yes | Synthetic | Yes | No | Independent asset data/risk source and risk-on lineage |
| Signed one-use paper release (sell-only reductions) | Yes | Synthetic | Yes | No | Independent account source, reviewer identity, protected keys, policy custody/revocation; all paper risk-on blocked |
| Bar-based limit fill, atomic approved paper stage and transactional paper ledger | Yes | Synthetic | Yes | No | Separately sourced holdings, reviewer key custody, real fills, broker/cash reconciliation |
| Local sealed deterministic replay (allowlisted pure stages) | Yes | Synthetic | Yes | No | External signed manifest custody, full event-driven replay |
| Locally verified hash-chained audit with optional externally pinned tip | Yes | Synthetic tamper tests | Yes | No | Actual trusted external tip publication/WORM custody and signed full-run reconstruction |
| Typed monitoring / local alerts | Yes | Synthetic | Yes | No | Operator alert delivery, on-call procedures, trusted live feed |
| Scoped CI lint and type checks for immutable forecast evidence | Yes | Yes | N/A | No | Extend to all safety APIs/CLI, dependency lock, code/security scan and supported-platform CI |
| Reviewed research-briefing promotion (NOT deployment) | Yes | Synthetic | Yes | No | Verified transitive model/schema/dependency hashes, real data/performance evidence and external deployment approval |
| Regime-conditioned HMM/DAG/ODE and factor alpha | Research fragments | Not investment-validated | Yes | No | Pre-registered falsification and independent matched OOS gain |
| Lean deterministic safety invariants | Not certified | No | N/A | No | Optional proof surface with zero unproved placeholders |
| Broker order submission | Intentionally absent | N/A | N/A | No | Separately scoped authorization; **out of this epic** |

"Fixture-validated" means tests for a supplied synthetic case, not an
independent finding about historical or future financial markets.

## Single-source-of-truth contracts

1. Data publication and ingestion clocks live in `data_loader`, not in CLI.
   Without a trustworthy source stamp, no feature is certified as point-in-time.
2. Canonical risk, reward/loss, economic screening and calibration engines
   live under `reflexive`. CLI commands parse JSON, invoke a single research
   API, and print results. The existing `rfa.regime` and core-state semantics
   still differ and must be reconciled before a single stable versioned model.
3. A forecast score or Brier result from a retrospectively ingested file
   does **not** certify its historical point-in-time provenance. The new
   research evidence ledger records forecasts and labels separately using
   actual ingestion time, with typed immutable schema and as-of exports.
   The legacy Bayesian prediction ledger cannot establish first-available
   truth/issuance and must not be used as a production calibration source.
   Historical calibration and repeated-event confidence require external
   source attestation and independent, clustered OOS validation. Neither
   ledger can authorize a trade.
4. Human-reviewed candidate promotion means **approved research feature**,
   not an executable risk-on decision. Post-approval code/report integrity is
   rechecked at consumption time, but transitive dependency proof is missing.
5. For paper-only plans, the portfolio/constraint gate and order gate must
   both be recomputed by the separate paper-release adapter. A separately
   approved Ed25519 permit is one-use, expiration-bound and cannot grant
   broker permission. **Only separately checked sell-only risk reductions
   are paper-release-eligible; new alpha/risk-on orders are blocked.**
   The independent prior-weights snapshot and signed book must agree;
   no increased risky holdings or worsened CVaR are permitted. Operator
   key storage and identity are not established.
6. A positive OOS study, a calibrated score or a formal proof cannot by
   itself certify the investment thesis or justify deployment.

## Epic release decision

**Decision: REJECT production / KEEP EPIC OPEN.** No qualifying real-data,
real-cost, independent human-reviewed net-alpha or full operational
reconstruction package exists yet. The draft PR remains unmerged.
The policy owner, human quant reviewer, security reviewer, exact release
artifact SHA-256 and approval date must be populated *only after* qualified
signoff. Fields are intentionally blank:

| Required signoff field | Present evidence |
|---|---|
| Independent investment-model validation | Not provided |
| Independent data-provenance audit | Not provided |
| Security/key-custody review | Not provided |
| Broker/paper operations risk owner approval | Not provided |
| Real matched OOS net-of-impact alpha evidence | Not provided |
| Verified full backtest + order/fill replay | Not provided |
| External immutable audit manifest digest | Not provided |

Refer to [Challenger Pass 5](EPIC_2_PASS_5.md), the
[original issue acceptance criteria](https://github.com/Synthetic-RFA/reflexive-financial-analyst/issues/2)
and the [draft implementation PR](https://github.com/Synthetic-RFA/reflexive-financial-analyst/pull/1).


### Latest challenger status — pass 7, November 12, 2026

The experimental `ForecastEvidenceLedger` and `rfa-calibrate --ledger-db`
provide local source/label timestamps, content hashes, deduplication and
as-of temporal isolation. Duplicate forecasts of one event even with
different horizons reject rather than inflate sample size. The legacy
Bayesian outcome ledger now rejects conflicting replacements, but it
remains research-only and lacks original as-of label provenance.

The portfolio research backtester rejects negative explicitly labeled
`CASH` sleeves instead of treating synthetic short cash as unmodeled
funding. The local audit chain may be verified against a separately
supplied trusted tip digest. CI includes narrow Ruff/mypy checks as well
as the existing pytest suite and CLI wiring checks.

**Release signoff remains intentionally blank**. A green code suite is not
independent market-data, predictive-alpha, fill, key-custody, incident or
human model-risk proof. Refer to [Pass 7](EPIC_2_PASS_7.md).


### Principal quantitative challenger pass 8 — statistical completeness

The candidate and baseline screening API **previously dropped NaN bootstrap
folds**, allowing selectively complete folds to yield a falsely significant
"BETTER" verdict. It now rejects any nonfinite paired comparison. A
non-overlapping 21-session walk-forward validation refuses `step<horizon`.
The baseline net-of-cost comparison also refuses to compound nonconsecutive
observed quote sessions into one false monthly test interval.

The forecast evidence ledger now labels historical predictions written
into the local database **after their outcome** as hindsight, exposing
`n_retrospective_forecasts`, the actual first-recorded time, and a reason.
Even an apparent positive Platt/Brier holdout from those records is ineligible
for calibration; this prevents a backfilled spreadsheet from masquerading as
ex-ante skill. It does not authenticate any external source timestamp.

The paper-only fill approximator rejects nonfinite or fractional quote-age
policies, which could effectively disable stale-quote refusal. A marginal
hypothetical LIMIT fill is now blocked if price rounding would cross the
customer's true limit.

**Pass verdict:** these are engineering controls verified against adversarial
fixtures, not real-market alpha, licensed PIT coverage, authenticated fills,
human risk authorization or independent security signoff. Epic #2 and child
issues #5/#9/#10 remain open; broker trading stays prohibited.


### Pass 8B baseline-horizon correction

Reference `ladder_samples` no longer drops missing daily price values,
which could shorten and mislabel the forecast's 21-market-session
return horizon. Missing/nonpositive implied-volatility input or a
failed walk-forward fold now blocks the entire significance screen rather
than selectively skipping unsuccessful observations. Independent venue
calendars and attested market sessions are still required to prove a
complete historical index.


### Pass 9 independent PAPER safety checks — Nov 12, 2026

The principal-architect challenger reconstructed actual hypothetical
SELL quantities using the manifest-bound NAV/marks and discovered that
the signed `gate.turnover` field was not independently tied to the
paper order economics. A human-signed but economically misleading
turnover report could pass an operator-owned limit. We now report a
conservative two-sided turnover bounded below by (1) full-fill weight
changes, (2) twice marked sale value/NAV and (3) twice limit sale
proceeds/NAV. Exceeding the separately governed operator limit, or
materially understating this calculation in the signed gate, blocks the
paper release. Missing turnover produces strict JSON-safe null metrics.

`PaperRiskLimits` now rejects untyped/nonfinite numerical config,
infinite/fractional/bool maximum risk snapshot age and unreasonable
ages above one day (hard validation bound, **not** data-driven proof of
safe latency). A second risk-reduction batch cannot stage while earlier
sell proceeds remain unsettled; the prior book's settled cash and
remaining shares alone would omit that receivable and misstate NAV.

**Risk review decision:** the above P0 paper controls pass deterministic
adversarial tests but are only local/offline checks. Signed independent
source custody, live broker cancel/fills, reliable settlement/calendar
observations, real net-cost OOS alpha and independent human approval are
still absent. Epic and child issues remain OPEN. See
[Pass 9](EPIC_2_PASS_9.md).


### Pass 10 — as-of news archive transaction/clock controls

Adversarial tests found that `NewsDB.upsert()` recorded independent
historical revisions but did not enforce monotonically ordered actual
ingestion timestamps, leaving retrospective clock rollback able to
alter an already reproduced prior decision. A transactional writer now
uses `BEGIN IMMEDIATE`, strictly checks last revision's recorded_at
against the real process clock, revalidates typed Pydantic records
against unchecked `model_copy` mutations, and commits current rows and
append-only revisions atomically. `upsert_many()` is all-or-nothing;
conflicting source identity, impossible publish/fetch chronology,
and malformed source fields reject before changing either table.
Exact revision retries do not manufacture a new event. Offset-aware
latest-news queries now filter UTC timestamps and entity selection
before applying `limit` instead of using lexicographic SQL ISO strings.

**Limitation:** a privileged operator can still replace both the
SQLite DB and local clock source. External trusted timestamp receipts,
authenticated news suppliers and immutable offsite snapshot custody
are required for production historical provenance. No proposed
headline gains authority to modify policy or trading permissions.


### Challenger pass 10 — immutable news and macro vintage write-order integrity

- `NewsDB` keeps current news as a convenient materialization, but
  **revision ingestion is now serialized in one transaction** and ordered
  by the actual recorded UTC clock. The previously possible clock rollback
  after a later article could inject an event into an earlier Nov 5 replay.
  Historical read-only reopen remains possible at an earlier evaluation
  timestamp; only mutation and legacy migration are clock-monotone.
- `upsert_many()` is now all-or-none instead of committing valid items
  before rejecting an invalid later row. Unchecked Pydantic object copies,
  changing a dedup event's stable ID and impossible publication/fetch
  chronology fail closed. Exact provider retries do not fabricate revisions.
  News source timestamps must carry explicit UTC offsets, not silently
  assume UTC for date-only or naive local times.
- Latest-event lookup no longer compares differently offset ISO timestamps
  lexicographically or truncates before entity filtering.
- Numeric `VintageStore` now respects **batch receipts** when checking
  the monotone ingest clock (including all-idempotent batches), not just
  the last new observation row, and revalidates typed events on commit.
- Adversarial tests exercise time rewind, late source import, atomic batch
  rollback, original/revised record replay, duplicate retries, typed-copy
  schema corruption, timezone offsets, and read-only historical reopen.

**Remaining production gaps:** no independent original news/macro/ETF
provider signatures, trusted ingest clock, external WORM source custody,
complete historical corporate actions or license-backed exchange calendars.
Local integrity tests are not real-world source attestation. See
[Pass 10](EPIC_2_PASS_10.md).


### Challenger pass 11 — chronological settlement, paper cash and cancellation

The local paper simulation ledger previously allowed an explicit
`settle(asof=Nov 12)` to credit cash, then an order with
`submitted_at=Nov 11` to spend the already-settled proceeds. Worse,
a *fresh, otherwise valid human-signed* Nov 11 SELL-only permit could
be staged against a Nov 12 settled cash balance when positions and
cash happened to match the old signed book. The current SQLite ledger
had no state-level event-time boundary.

A new transactional one-row `paper_event_clock` watermark advances
under `BEGIN IMMEDIATE` on new staged paper tickets, simulated fills,
explicitly timestamped cancellations, approved paper batches and even
no-op settlement checks. A state-changing request with an earlier
timestamp fails before mutating cash, positions or consuming any signed
approval. A byte-for-byte replay of an already committed order/fill
or completed cancellation remains read-only/idempotent. Signed paper
staging returns `paper_event_clock_backdated` when otherwise-valid
approval decisions conflict with the account clock.

The cancellation API now requires caller-provided UTC-offset
`cancelled_at`, rather than silently imputing an event time.
Historical populated ledgers lacking this watermark and original
action timestamps must be quarantined, not silently migrated.
Paper order/fill amounts are explicitly numeric (no bool/string
coercions), and exact customer LIMIT prices are enforced without a
hidden sub-cent tolerance. A BUY fill supplying settlement metadata
is rejected instead of silently discarding it.

These deterministic accounting invariants remain **research-only**:
`paper_event_clock` is not a protected hardware clock or broker
observation; actual T+1 settlement, exchange holidays, cancellations,
fill prices, margin, corporate actions and custody require independent
evidence. See [Pass 11](EPIC_2_PASS_11.md).


**Pass 11 numerical challenger:** finite input quantities and prices
can produce infinite products. Both order notional/reservation and
fill gross/fee/net cashflow now reject arithmetic overflow
transactionally, protecting unsettled receivables and cash balances
from nonfinite values. These are synthetic fault injections, not
observed extreme market events.


### Challenger pass 12 — news-derived causal research provenance

The general discovery/price-anomaly paths previously used news
`published_at` as an availability fallback, whereas research
`hidden.events_from_newsdb` used publication date alone to bind
headlines and revisions to historical price responses. This allowed a
Nov 7 import of a Nov 4 article, or a later material correction, to be
associated with Nov 5's return after the fact. Both now require
local revision availability proof before attributing a session response.
The archive `query_with_receipts` preserves the actual recorded time
of the **selected as-of revision**, not just the first story version.

A shared `news_known_at` validator requires explicit timezone-aware
reception stamps and takes the latest available evidence clock,
refusing missing/ambiguous provenance. The anomaly-scan CLI supplies
actual DB receipts; unverified direct news supplied to hidden-factor
MVP no longer generates historical event-return labels. The hidden
walk-forward filter counts **trading sessions** for label maturity,
not calendar days.

The research effectiveness test also rejects duplicated, missing,
unordered and nonfinite matched folds. Aggregate cross-asset results
now describe per-asset diagnostics rather than pooling strongly
dependent same-day SPY/VOO samples into a claimed significant
`EFFECTIVE` verdict. Positive diagnostics are tagged
`RESEARCH_ONLY_UNVALIDATED`; no economic approval is issued.

**Open #4/#9/#11:** NY 09:30 open is still an explicit research-only
assumption; venue-specific published calendars, source custody,
external signed time/provenance, independently observed PIT labels,
cluster-purged nested OOS and execution-cost evidence are missing.
See [Pass 12](EPIC_2_PASS_12.md). These fixes do not authorize
any paper risk-on or live broker activity.



### Quant challenger pass 14 — entry-clock correction (Nov 12, 2026)

The prior vectorized EOD target model and anchored walk-forward could enter at
an interval's start using its *ending close* as a hypothetical price. A signal
formed at closing t was credited with t->t+1 price movement even when modeled
execution was only at the later close. This is a lookahead P&L attribution
error, not just optimistic slippage. It especially inflates strategies before
gap moves and first OOS returns.

The canonical return engine now declares `interval_start` (requires target
actionability before the bar) versus `interval_end` (mark previous positions
first, then book next-close trade and fee). Public EOD backtest and anchored
walk-forward use `interval_end`. This preserves conservative one-close
latency; live broker fills, intraday session calendars and actual executable
prices are **not** established. All downstream backtest figures are
non-comparable with those from previous code and must be regenerated.
No alpha/model promotion is automatically permitted.

The pass-14 CI hardening expands Ruff checks to backtest, risk,
paper-execution and adapter entry points, with Python 3.11/3.12 test jobs.
Narrow mypy evidence checks remain scoped; production-wide typing
and platform coverage are still incomplete.


### Principal quant challenger pass 15 — first-bar loss and calibration coverage

Issue #6/#9: `risk_report` and canonical backtest drawdown previously used
only observed equity highs, omitting the **initial unit NAV** from the
watermark. A first-session 50% loss could be reported as 0% max drawdown,
understating the loss constraint and artificially helping promotion.
The risk gate now anchors drawdown at initial NAV=1 and explicitly
rejects incomplete/nonfinite/unrealizable return observations instead
of dropping them. Peak-to-trough session counts include a virtual
initial point when the first return is adverse.

Issue #5/#9: rolling probability calibration previously omitted folds
without enough already-known training labels or class balance and
bootstrapped only the remaining favorable folds. It also discarded
partial final holdout observations with no eligibility consequence.
Both failures now block the calibration screen and report exact
scheduled/valid/skipped fold and unscored forecast counts. Duplicate
nonblank case/event IDs in direct forecast cohorts are refused until
a clustered, preregistered OOS protocol exists.

All are deterministic code/fixture safety controls, **not** external PIT
attestation, ex-ante prediction issuance, actual alpha or human signoff.
Older max drawdown / probability calibration reports must be recalculated.

Pass 15 also rejects nonfinite CVaR arithmetic despite finite scenario
inputs and nonfinite untrusted turnover/no-trade policies, self-reported
turnover and book weights. This prevents NaN comparisons from becoming
silent approvals in the local policy gate. Human-owned limits and
authenticated scenario/mark sources remain missing.


### Principal quant challenger pass 16 — unmodeled book exposure and vanished hard bounds

`rfa.allocate` previously treated the final `assets` column as 100% cash
when no reliable holdings existed, even if that column was BTC or another
risky security. It also rescaled prior exposures using only securities
in the proposed universe, silently discarding outside holdings and
understating turnover. Independent `rfa.gate` did the same. The
`rfa.constrain` cash-floor test only examined present CASH rows,
so dropping CASH from an all-invested allocation could bypass a
positive required cash floor.

A shared `rfa.portfolio_contract.validated_prior_weights` now requires
typed, finite, uniquely identified holdings summing to one, rejects
positive off-universe exposure, and preserves exact book-to-scenario
asset order. All allocation/gate paths refuse missing or unreconciled
prior exposure. The constraint stage also rejects omitted assets
with positive configured minimum weight, including CASH.

These are LOCAL numeric/metadata checks. They neither prove
that original holdings came from a broker nor authorize risk-on
paper or live execution. See Pass 16 for additional limitations.

Pass 16 additionally hardens the independent paper-only order-plan
gate: already-open BUY orders reserve cash and pending SELLs reserve
shares. Malformed/nonfinite book or plan evidence is blocked rather
than being interpreted as free buying power. This does not replace
broker-observed open-order, share, or settlement custody.


### Principal quant challenger pass 17 — revision-safe historical sentiment and honest event maturity

- `data_loader.news.daily_sentiment` previously interpreted
  `start/end` publication filters against **today's current materialized
  news revisions**. A November 8 edited sentiment could be assigned to
  a November 4 story in a November 5 retrospective analysis. Historical
  requests now require an explicit UTC-aware `available_asof`; an as-of
  cutoff later than the historical requested end is refused. Callers
  constructing **per-session** historical features should continue to
  use `point_in_time_sentiment`, not a single as-of aggregate.
- `reflexive.research.hidden.events._forward_response` previously used
  `fillna(0)` on missing factor-neutral asset returns and implicitly
  accepted truncated response windows as if the requested 5-session
  horizon had matured. The builder now marks incomplete or nonfinite
  responses as NaN. Downstream empirical event/effectiveness validation
  must treat missing labels as missing rather than an arbitrary zero.
  These changes add adversarial revision, late-import, missing-price,
  overflow and horizon-boundary tests.

No historical vendor custody, observed exchange execution, calibrated
latent-factor lift or independent model-risk approval is established.

Pass 17 also strengthens the independent CVaR gate: historical
scenario row counts must be positive integers and reconcile
exactly with any policy-stress rows and the total scenario matrix.
Missing/malformed counts no longer pass via a nonempty synthetic
matrix alone. Provider authenticity remains unverified.

Pass 17 additionally forbids the latent-event adapter's silent
`21d` -> `1d` mapping and publishes per-asset effective observed
kernel coverage in synthetic mixtures. All-NaN event responses no
longer turn into invented flat market moves. Peer grouping and
real 21-session calibration remain research-only/unvalidated.


### Principal quant challenger pass 18 — paper ledger overflow and false buying power

In #10/#6, two individually finite modeled sale receivables can sum to
infinity (SQLite `SUM`/Python float) and be credited into `paper_account.cash`.
Prior code would then report infinite cash and could pass subsequent
unreserved-cash comparisons. A BUY fill could likewise overflow its
durable position quantity when adding to an already very large share
balance. The paper ledger now rejects nonfinite/unreconciled balances and
quantities, validates every pending settlement before aggregation using
`math.fsum`, and rejects any prospective infinite cash or position
balance before mutation. Rejected settlements/fills roll back atomically;
they cannot advance the event clock or consume fills. Offline paper
authority remains unverified and `broker_execution_allowed=false`.

Pass 18 also verifies that durable outstanding BUY order commitments
exactly reconcile to `reserved_cash`, preventing a corrupted/stale
cash counter from authorizing a second simulated spend. The ledger
still requires external custodian attestations and governance.


### Principal quant challenger pass 19 — receipt-time binding for bitemporal sources

Local news revisions and macro/market vintages previously hashed only
source **payloads**, not the separately stored local `recorded_at`
timestamp or identity columns. Metadata-only edits could backdate
first-observed information while preserving the old payload checksum.
A shared local receipt envelope now binds the schema, observation
identity, actual recorded time and payload hash on ingestion and as-of
read. Populated unbound legacy archives are quarantined, rather than
fabricating historical receipt signatures. Local hash binding is not
vendor-authenticated source truth, an external trusted timestamp or
WORM archival custody.

Pass 19 also tightens local deterministic replay (issue #7):
archived source files must be hash-bound to the original input
decision document's `replay_source_receipts`. Replay v2 rejects
unbound/mismatched inputs and unsupported old archive formats.
This is a local source-declaration and byte-integrity check, not
proof that calculations consumed the attachment or that sources
were market-true. External source attestation and full DAG replay
remain missing.

Pass 19 further verifies append-only decision audit event chronology
and canonical payload types; a correctly computed SHA over a backdated
or malformed event cannot pass local verification. Append refuses an
already damaged chain rather than adding another apparently valid tip.
These controls do not provide an externally anchored WORM audit trail.


### P30–P33 reviewer checkpoint — November 12, 2026 (Python 3.12 only)

These **local engineering capabilities are implemented and fixture-validated**
on the draft PR. No capability is externally paper-approved or broker-enabled.

| Area | Implementation status | Adversarial proof | Still NOT validated |
|---|---|---|---|
| Paper terminal chronology (#7/#10/#12, P30) | Persist actual local cancellation and modeled settlement-completion timestamps; reconcile with all fills and the event watermark | Backdated/replayed/corrupted terminal events and unverifiable legacy migrations fail closed | External broker cancel/settlement receipts, WORM clocks, authentic cash custody |
| BUY cash safety (#6/#8/#10, P31) | New and pending LIMIT BUYs require explicitly modeled commission-bps; planner and independent gate compute full unrounded principal+fee reservations | Gross-affordable/fee-insolvent orders, missing/nonfinite fees and pending commitments fail closed | Independently sourced venue tariffs, taxes/FX, impact, trusted final release/kill switch |
| Opening-book reconstruction (#7/#10/#12, P32) | Original locally hashed cash/inventory genesis and independently reconstructed settled cash/positions from modeled fills and settled receivables | Finite unearned cash, forged untraded holdings, corrupt genesis and populated legacy accounts fail closed; restart test | Source-signed broker opening book, external event journal/WORM anchor, exact Decimal currency/tax-lot accounting |
| Practical baseline completeness (#9/#12, P33) | Reject incomplete/nonfinite price histories, missing/degenerate rolling benchmark folds, nonnumeric/impossible candidate returns and invalid costs | Null price, flat-vol benchmark, -120% loss, fake numeric labels, missing history, CLI blocked-screen tests | Verified original PIT, matching 21-session net-cost economic lift, trial/multiplicity adjustment, human statistical review |

**Observed code verification:** [P32 SHA `a90c137`: 610 passed, 1 skipped](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43366092006);
[P33 SHA `a62f49a`: 626 passed, 1 skipped](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43366932779).
Both are Python 3.12-only checks, with scoped Ruff/mypy and CLI static-safety checks.
An earlier P32 intermediate CI failure and P33 CLI integration failure were
diagnosed and corrected rather than counted as accepted.

**Independent quant-architect challenger verdict (assistant-run review, not
independent qualified human signoff):** #3–#8/#10/#12 PARTIAL; #9 BLOCKED
without original independent PIT matched after-cost OOS proof; #11 RESEARCH_ONLY
until causal and economic ablation validation. All PR outputs stay offline,
`broker_execution_allowed=false`, and approved PAPER RISK-ON and LIVE
deployment remain BLOCKED. The final release signoff fields above remain blank.


### Principal quant-architecture challenger passes 34–35 — November 12, 2026

**P34 (#6/#8/#10/#12)**: The independent paper-only execution gate
previously reconciled only the CASH sleeve and headline NAV, leaving an
unrelated malformed/negative/nonfinite or omitted holding quantity/value
capable of coexisting with `paper_plan_valid=true`. It now validates all
holdings with finite nonnegative market values, nonnegative numeric long
quantity, and market-value components summing to the reported NAV within
binary64 rounding tolerance. Explicit malformed open-order inventories
(including falsy `0`, `None`, `False`, and `{}`) now fail closed in
both the order planner and execution gate instead of becoming no pending
orders. [P34 report](EPIC_2_PASS_34.md). Exact-code [P34 CI run 43367998060](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43367998060)
**648 passed, 1 skipped**.

**P35 (#3/#6/#12)**: `RiskPolicyV1` now rejects implicit numeric/bool
coercion, nonfinite policy values and blank policy owner. The separate
independent risk screen enforces hard absolute limits for quote age,
gross leverage, concentration, scenario-CVaR, order participation,
turnover and nonnegative minimum cash; negative settled cash cannot
be laundered by a forged negative floor. The screen itself **always**
returns `new_risk_authorized=false` and
`broker_execution_allowed=false`. [P35 report](EPIC_2_PASS_35.md).
Exact-code [P35 CI run 43368362254](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43368362254)
**668 passed, 1 skipped**, Ruff, scoped mypy and CLI routing green.

**Principal quant architect challenger (assistant-run engineering review,
not external qualified signoff):** These P34/P35 safeguards make data
and policy manipulation harder to hide inside one research document,
but they do not independently authenticate vendor quotes, custodian
positions, fees, risk-policy owner or signed release credentials.
The policy still lacks genuine issuer-signed and externally archived
lineage, protected key rotation/revocation, independent human approvals,
venue/currency/FX/funding/lot receipts and incident drills.
The economics still lack genuine 21-session PIT net-of-cost OOS lift.
All #3/#6/#8/#10/#12 issues remain PARTIAL, #9 BLOCKED,
#11 RESEARCH_ONLY; Epic #2 remains OPEN and PR #1 DRAFT/UNMERGED,
with no live broker write or approved risk-increasing paper execution.


### Principal quant architect review passes 36–37 — November 13, 2026

**P36: correlated practical-baseline comparison integrity (#9, #8, #12).**
The matched 21-session OOS economic screen now reports a simultaneous
candidate-vs-*all* practical baselines diagnostic using synchronized moving
block bootstrap indices and a conservative one-sided familywise 95%
maximum-error lower confidence bound. A comparison with fewer than 8 folds
or 200 bootstrap replications cannot claim joint statistical superiority.
Incomplete final 21-session OOS periods now make the overall verdict
INCONCLUSIVE instead of allowing omission of bad outcomes. Too-short
candidate OOS series receive typed incomplete-evidence errors; low-N
descriptive per-baseline confidence intervals render JSON-safe nulls.
No synthetic numerical superiority attests PIT market source data,
candidate-search multiplicity or net-of-real-cost economic alpha.
[P36 report](EPIC_2_PASS_36.md); [verified P36 CI](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43370120564)
**690 passed, 1 skipped**.

**P37: identifiable, typed binary forecast/outcome evidence (#5, #3, #12).**
The calibration core rejects coerced numeric text/boolean forecast scores,
boolean/text labels, malformed regimes and explicit non-string/blank
event IDs. A single missing forecast event/case identifier among otherwise
excellent synthetic observations makes both rolling and one-shot OOS
`calibration_eligible=false`; unidentifiable events must not be treated as
statistically independent. Event identities still need real source family
clustering and external signer custody. Existing synthetic fixtures now
specify independent event IDs; no new risk-on permission was granted.
[P37 report](EPIC_2_PASS_37.md); [verified P37 CI](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43370485992)
**712 passed, 1 skipped**.

**Principal quant challenger disposition (engineering review only, NOT
independent licensed statistical/security signoff):** #5 and #9 remain
PARTIAL and BLOCKED respectively (the latter missing real PIT net-after-cost
OOS superiority). #3/#8/#12 remain PARTIAL. #11 is RESEARCH_ONLY_UNVALIDATED.
These guards do NOT authenticate an issuer's first-known time, realized label,
venue trade price, real fees/settlement, source/approval keys or outside audit
custody. A pre-registered repeated nested PIT evaluation and protected human
operator risk/kill switch remain required. Keep Epic #2 OPEN, PR #1 DRAFT,
`broker_execution_allowed=false` and paper risk-on authorization disabled.


### P38–P40 principal quant challenger checkpoint — November 13, 2026 (Python 3.12 only)

| Workstream | Implemented engineering correction | Verified regression evidence | Still incomplete for production |
|---|---|---|---|
| P38 — #4/#7/#12 | Validate **ALL** numeric vintage rows and batch receipts before any filtered as-of read or append. Check canonical typed value, row identity, local UTC recorded chronology, duplicate original revision, future observation and no hidden off-filter damage | [P38 report](EPIC_2_PASS_38.md); [P38 SHA `a56cd0c` CI](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43406682339): 720 passed, 1 skipped | Source issuer first-known clocks and original payload custody, corporate actions, FRED/ETF/BTC calendars, per-import batch members and off-host signed/WORM receipts |
| P39 — #6/#10/#12 | Bar-paper fills commission the **displayed rounded executable price** rather than theoretical unrounded quote; apply a fee floor of the original ticket and scenario policy; require original and already-filled quantity to respect exact Decimal lot-size multiples | [P39 report](EPIC_2_PASS_39.md), `tests/test_paper_fill_rounding_lots.py`, updated `test_paper_sizing_challenge.py` | Venue/asset-specific tick/lot and original actual fees, broker/queue reality, canonical shared order/ledger Decimal fee and settlement policy |
| P40 — #8/#10/#12 | Reject duplicate simulated order IDs and duplicate nested JSON bar keys, malformed falsy order/plan/assumption containers, non-paper order lists and unmatched quote IDs; missing bar remains an explicitly blocked candidate; CLI/Python refusal parity tested | [P40 report](EPIC_2_PASS_40.md), `tests/test_paper_simulation_boundary.py` | Externally authenticated order/bar provenance, full versioned typed SDK/CLI contracts, real broker/venue receipts, final independent risk-on authorization and operator incident signoff |

**Exact-code verification:** [P38–P40 combined SHA `aa29e84`: GitHub Actions 43408030383](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43408030383) **SUCCESS: 757 passed, 1 skipped, 9 warnings**, Ruff, designated mypy and 34 CLI safety checks. P38 and P39 initially exposed compatibility/test-fixture/style regressions; all were addressed before this successful run. The assistant-run picky principal-quant challenger regards the deterministic code changes as **locally verified only**. It has not independently authenticated source truth, original executed fills, regulated custody, actual incremental 21-session net-cost OOS alpha or independent human model-risk/security/operator approval.

**Issue disposition unchanged:** #3–#8/#10/#12 PARTIAL; #9 BLOCKED; #11 RESEARCH_ONLY_UNVALIDATED. Epic #2 remains OPEN and draft PR #1 remains UNMERGED. No approved paper risk-on or live broker writes.


### P41–P42 principal quant challenger checkpoint — November 13, 2026 (Python 3.12 only)

| Workstream | Implemented and checked in offline software | Remaining proof gap |
|---|---|---|
| P41 — #4/#7/#12 | Import every numeric vintage row with durable ordered batch membership (original event ID, ordinal, inserted/idempotent status, payload/receipt digests). Rebuild and verify entire original batch digest before any as-of read or write; quarantine legacy populated batches without original members. [P41 reviewer report](EPIC_2_PASS_41.md); [P41 CI 43416722800](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43416722800): **767 passed, 1 skipped** | Signed original vendor bytes/first-seen timestamps; complete deletion detectable only with off-host anchored tip; scalable Merkle/WORM; ETF/FRED/BTC calendar and action truth |
| P42 — #7/#8/#12 | Require canonical content-addressed replay folder, ordinary private single-link manifest/input/output/source files, no symlink/hardlink archive substitution, exact expected artifact inventory; verify original externally pinned manifest SHA and all stage/output hashes. [P42 reviewer report](EPIC_2_PASS_42.md); [P41+P42 combined CI 43417091411](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43417091411): **774 passed, 1 skipped** | Concurrent hostile host filesystem/TOCTOU, signed external WORM/key custody and original issuer source-to-calculation provenance, protected operator review and real settlement |

**Principal quant adversarial review (assistant-run, NOT independent qualified human signoff):** P41's first run exposed nine legacy integration failures; eight were older specific receipt error contracts masked by a generic exception, and one assumed a new append could replace a deleted original imported event. Both have been corrected and verified; the store now fails BEFORE replacement. P42 negative tests reject same-byte but externally linked archive files/directories and hidden extra files. Neither change can prove independent vendor PIT/source release truth or actual broker/performance evidence. **#3–#8/#10/#12 remain PARTIAL; #9 remains BLOCKED for real matched after-cost OOS lift; #11 remains RESEARCH_ONLY_UNVALIDATED.** Keep Epic #2 OPEN, PR #1 DRAFT/UNMERGED, broker writes and approved risk-increasing paper disabled.

**Python runtime:** only `>=3.12,<3.13`; no other versions supported.


### P43–P45 principal quant architect challenger — November 13, 2026 (Python 3.12 only)

| Workstream | Implemented offline engineering control | Evidence and remaining acceptance |
|---|---|---|
| P43 — #7/#8/#12 | Descriptor-pinned replay archive read/write (`O_NOFOLLOW`, `O_DIRECTORY`, `O_NONBLOCK`, `O_EXCL`) checks exact regular single-link FD and stable inode/size/time before/after bounded reads, along with canonical directory inventory | [P43 reviewer report](EPIC_2_PASS_43.md); [P43 CI 43419344030](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43419344030) **781 passed, 1 skipped**. Still lacks an independently anchored manifest tip, original source bytes, secure WORM and privileged host/concurrency proof |
| P44 — #5/#8/#12 | Typed Brier/Murphy public API rejects coerced strings/bools, invalid probabilities/labels/bins; strict label availability **before** each evaluation forecast and bounded calibration settings; <200 rolling bootstrap draws block numerical eligibility | [P44 reviewer report](EPIC_2_PASS_44.md); [P44 CI 43419742392](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43419742392) **811 passed, 1 skipped**. Original source-issued forecast/truth, event-family independence, model trial search, real PIT/after-cost calibration remain unproven |
| P45 — #3/#8/#12 | RFA regime/return forecast adapter rejects duplicate or coercible portfolio weights, malformed sim/seed/horizon types, blank regimes and forged inherited broker permission; tests CLI/Python equivalent refusal | [P45 reviewer report](EPIC_2_PASS_45.md); [P43–P45 CI 43420415050](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43420415050) **837 passed, 1 skipped**, Ruff/scoped mypy/CLI audit passed. Still needs independently sourced market/regime PIT truth, observed fee/FX/venue/economic evidence and external human release |

**Principal reviewer verdict (assistant-run skeptical software review, NOT independent qualified human statistical/security/model-risk signoff):** #3–#8/#10/#12 remain PARTIAL. #9 remains BLOCKED on genuine original-source PIT, matched 21-session after-cost nested OOS lift and model-family trial correction. #11 remains RESEARCH_ONLY_UNVALIDATED until causal/reflexive hidden-factor incremental economic evidence is independently reproduced. These stronger research-only boundaries make *false* numeric success harder to claim; none create an approved source, WORM, broker settlement, signer/kill switch or release permit. Epic #2 remains OPEN and PR #1 DRAFT/UNMERGED. All live broker writes and approved paper risk-on remain prohibited. `pyproject.toml` requires **>=3.12,<3.13** only.


### P46/P47/P49/P50 — Python 3.12 engine and evidence integration

| Workstream | Implemented | Verified and missing external evidence |
|---|---|---|
| P46 #5/#7/#12 | Reconcile every original forecast and paired outcome across whole evidence archive, including source ID, event definition, time ordering and asserted label availability before cutoff filtering | [P46 report](EPIC_2_PASS_46.md), [CI 43422098649](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43422098649) **844 passed / 1 skipped**. Still no original signer/attested first receipt or true issuer label |
| P47 #3/#5/#8/#12 | Strict calibration original JSON parses; reject duplicated forecast fields and forged execution flags, source NaN/Infinity and wrong timestamp/policy types | [P47 report](EPIC_2_PASS_47.md), [CI 43422466036](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43422466036) **871 passed / 1 skipped**. Still no source-signed history or original independent outcomes |
| P49 #8/#9/#10/#12 | Optional pinned VectorBT 1.2.1, `rfa-backtest --engine vectorbt`, next-close orders only, deterministic independent NAV comparison against canonical, no automated parity/promotion | [P49 report](EPIC_2_PASS_49.md), [backtest engine guide](RFA_BACKTEST_ENGINES.md); [P49/P50 pinned-engine CI 43425594094](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43425594094): 892 base passed, 2 skipped; 23 real native-engine tests passed |
| P50 #8/#10/#12 | Stable NautilusTrader 1.231.0 only; strictly prior EOD targets, nonshort/no-leverage contract, fail-closed missing/partial/off-calendar/unknown fills, no unsupported Sharpe correlation or model-promotion assertions | [P50 report](EPIC_2_PASS_50.md), [backtest engine guide](RFA_BACKTEST_ENGINES.md); [P49/P50 pinned-engine CI 43425594094](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43425594094): 892 base passed, 2 skipped; 23 real native-engine tests passed |

Assistant-run adversarial quant challenger found false legacy expectations for same-close execution, short borrowing, arbitrary correlation/Sharpe equivalence and automatic synthetic candidate research promotion. **Blocking those paths is not an engine regression.** Original signed PIT, broker fill costs, partial event history, real net-of-cost matched 21-session OOS lift and independent qualified human review remain unsatisfied. Epic #2 remains OPEN, PR #1 DRAFT/UNMERGED. Only Python 3.12 is supported.


### P48 — independent paper-only nonce replay (Python 3.12)

The direct `rfa.paper_release.apply` adapter now denies positive
paper-release eligibility when a durable nonce-ledger path is omitted,
blank, symlinked or a directory. It reuses a single evaluation time for
permit verification and nonce consumption, refuses non-`rfa/1` schema
and rejects duplicate JSON properties or NaN literals in original signed
permit, risk, manifest and operator-policy files. Regression tests prove
the same signed risk-reducing *paper-only* permit can be eligible at most
once; nothing permits broker writes or approved risk-increasing paper.
[Challenger pass 48](EPIC_2_PASS_48.md). **Independent signer and
off-host WORM nonce ownership remain missing: #3/#6/#8/#10/#12 PARTIAL.**

The pinned VectorBT 1.2.1 and NautilusTrader 1.231.0 Python 3.12
integration was fully verified on [CI 43425594094](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43425594094):
**892 base passed / 2 optional skips**, and **23 real third-party
engine integration tests passed**, with scoped lint/type/wiring green.
[Full backtest engine guide](RFA_BACKTEST_ENGINES.md).


### P48 final acceptance — Python 3.12 only

The [P48 principal-architect correction](EPIC_2_PASS_48.md) now separates a shared *private read-only* signed permit/risk/gate preflight from **two distinct and noninterchangeable** durable nonce consumption boundaries. The public paper-release API must consume its own nonce before returning positive eligibility. The approved sell-only stage reuses the preflight source/evidence but consumes its **own** nonce, exact SELL order IDs, cash and inventory together in a single `PaperLedger` transaction, refusing extra preconsumption and retaining `broker_execution_allowed=false`. Strict JSON parsing rejects duplicate permit/policy/source properties and NaN/Infinity. **Verified code CI:** [Actions 43427036805](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43427036805) SUCCESS, **896 passed / 2 skipped**, optional **23 real VectorBT/Nautilus tests**, Ruff/mypy/CLI audit green. Intermediate P48 CI initially failed 5 legitimate atomic stage tests and later 2 Ruff rules; both were diagnosed and corrected, not waived.

**Picky reviewer:** This is strictly modeled **risk-reducing** paper authority; locally sourced nonce storage is not an independent WORM or KMS operator, and original broker/custody positions, fee/borrow/tax/FX/settlement, first-known venue quotes and model alpha remain unverified. #3/#6/#8/#10/#12 PARTIAL, #9 BLOCKED, #11 RESEARCH_ONLY_UNVALIDATED; Epic #2 OPEN and PR #1 DRAFT/UNMERGED. Python requirement remains `>=3.12,<3.13` without other-version support.


### P51–P52 principal-architect challenger — Python 3.12 only (Nov 13, 2026)

| Pass | Implemented deterministic control | Exact-code CI and remaining blockers |
|---|---|---|
| P51 #8/#9/#10/#12 | NautilusTrader 1.231.0 integrated into public `rfa-backtest --engine nautilus` for prior-issued frozen EOD targets; native UTC session-key and close-index reconciliation, reject duplicated bars/nonfinite marks/off-calendar fills, CASH/NETTING rather than MARGIN funding, reserve modeled fees before capped BUY | [P51 report](EPIC_2_PASS_51.md), [CI 43440045706](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43440045706) **899 core passed/3 skipped, 39 real native tests passed**; older MARGIN engine initially failed negative-cash assertions and was replaced rather than waived. Still lacks observed granular fills/quotes, exchange calendars, tax and settlement |
| P52 #6/#10/#12 | Pure event state machine supports risk-reducing only `REPLACE` for outstanding remainder, new immutable event ID, no size increase or looser limit without fresh authority, and recalc all cash/inventory reservations after every partial fill/cancel/replace | [P52 report](EPIC_2_PASS_52.md), [CI 43440783135](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43440783135) **912 core passed/3 skipped, 39 real optional tests passed**; still no native granular order-report mapping, independent clock receipts or broker settlement |

**Principal picky reviewer:** Independent source-vendor PIT first-known, corporate-actions and session truth, full native `on_order_*`/partial/cancel-replace/latency/queue model, broker cash/lot/fee/settlement reconciliation, empirical nested 21-session after-cost OOS alpha, off-host WORM keys and qualified model-risk/security/human approval remain unprovided. The new event replay refuses unsupported risk increases. #6/#8/#10/#12 PARTIAL, #9 BLOCKED, #11 RESEARCH_ONLY_UNVALIDATED, Epic #2 OPEN; the draft PR stays unmerged. No live or approved risk-increasing paper orders.


### P53–P56 principal-quant-architect accepted local engineering — Python 3.12 only

| Pass / child issues | Code improvement and negative challenger | Exact-code CI / remaining acceptance |
|---|---|---|
| **P53 #6/#7/#10/#12** | `PaperEvent` now distinguishes **CANCEL_REQUEST/ACK/REJECT** and **REPLACE_REQUEST/ACK/REJECT** with immutable request-ID correlation, in-flight fill tolerance and reservation protection until ACK. Mixed legacy immediate CANCEL/REPLACE with pending request refuses | [P53 report](EPIC_2_PASS_53.md), [CI 43490916038](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43490916038) **926 core passed, 3 skipped, 39 real native passed**. Missing authentic exchange ACK and order-cancel race receipts |
| **P54 #3/#8/#9/#10/#12** | Public `rfa-backtest` refuses duplicate original CSV asset headers *before* Pandas symbol mangling, absent/forged schema or inherited execution/promote/risk-on permission, malformed finite cost policy; API and CLI refusal match | [P54 report](EPIC_2_PASS_54.md), [CI 43491859157](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43491859157) **948 core passed, 3 skipped, 39 native passed**. Source CSV still not issuer-signed original PIT truth |
| **P55 #7/#8/#9/#12** | Original EOD target/header/numeric data now parsed from **one bounded 128-MiB byte snapshot** and cross-checked against separately captured run-manifest SHA-256; mutation between calculation and manifest hashes fails closed | [P55 report](EPIC_2_PASS_55.md), [CI 43492762471](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43492762471) **953 core passed, 3 skipped, 39 native passed**. Not source-time notarization, privileged-host WORM or immutable issuer data |
| **P56 #7/#10/#12** | Opt-in `clocked_ack_protocol` requires timezone-aware original/source and first-local-received timestamp, strictly increasing local receive order and **explicit ACK** (no local CANCEL/REPLACE shortcut); never marks source or ACK attested | [P56 report](EPIC_2_PASS_56.md), [CI 43493557358](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43493557358) **964 core passed, 3 skipped, 39 native passed**. Still no venue nanosecond source signatures, actual broker ledger or settlement |

All four stages also passed Ruff, designated mypy and CLI safety wiring (34 commands, 121 modules). The **skeptical reviewer is the assistant**, not an independently qualified human quant/security/model-risk authority. These controls neither infer original signed market/news/corporate-action timestamps nor establish authentic venue L2/L3 partial/cancel/replace, issuer-clock custody, fees/FX/borrow/tax/lot settlement or credible event-family-purged matched 21-session net-after-cost OOS alpha.

**Disposition:** #3–#8/#10/#12 PARTIAL, #9 BLOCKED, #11 RESEARCH_ONLY_UNVALIDATED. Epic #2 stays OPEN, PR #1 stays DRAFT/UNMERGED, original main unchanged; Python is strictly `>=3.12,<3.13`. No live broker writes or approved risk-increasing paper trading. Any final docs-only squashed commit requires exact-head CI.
