# Reflexive Financial Analyst

**Supported Python runtime: 3.12.x only.** The package requires
`>=3.12,<3.13`; CI tests only Python 3.12. Python 3.11, 3.13 and other
minor-version compatibility are not maintained. Development setup:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
```

Soros-style reflexivity modeled as a state-dependent control system:

```
Beliefs -> Actions -> Prices -> Fundamentals -> Beliefs
```

Design principle: don't build one reflexivity indicator. Build a state-space
of independent forces, then measure how strongly they reinforce or oppose
each other.

## Additional research and paper-only safety surfaces

```bash
# Query numeric macro/market vintages that this process actually recorded by
# the decision timestamp. Research store: not independently vendor-attested.
printf '{"schema":"rfa/1","asof":"2026-11-11T16:00:00-05:00"}\\n' |
  rfa-vintages --db research/vintages.sqlite3 --kind macro --series CPIAUCSL

# Verify (do NOT sign) a separately human-approved paper-only batch.
# The verifier receives only the PUBLIC key from operator-controlled config.
export RFA_PAPER_VERIFIER_PEM=/protected/config/reviewer-public-key.pem
rfa-paper-release --manifest research/risk-manifest.json \\
  --risk-snapshot research/risk.json --permit research/signed-permit.json \\
  --operator-policy /protected/config/paper-risk.json \\
  --nonce-ledger research/consumed-paper-permits.sqlite3 \\
  --in research/fully-gated-paper-decision.json
```

The signing PRIVATE key is never accepted by RFA CLI. The paper verifier
recomputes portfolio and order gates, checks independently supplied
risk data, matches the source manifest and Ed25519 signature, enforces
expiry and consumes each nonce once. A versioned independent operator
`halt_new_risk` switch rejects even otherwise valid signed permits.
The paper release now requires a **sell-only, independently cross-checked
risk-reducing plan**; alpha/risk-on paper orders are denied until a separately
qualified and governed calibrated model exists.
**It never enables broker writes.**
A production approval service must separately provide authenticated
reviewer identity, protected public-key distribution and external audit.

## Research review is not deployment authority

A candidate shown in the daily briefing has passed a **research-only**
review. `Registry.promoted_features()` remains a backwards-compatible
research-visibility query, while `Registry.production_features()` always
raises until an independent, attested execution approval protocol exists.
The daily report's legacy `live_features` field is empty; approved ideas
are labeled `reviewed_research_features`. Even a passing synthetic
backtest and a named human reviewer cannot authorize risk-on orders.

## EPIC #2 architecture and release decision

See the [current architecture diagram and capability matrix](docs/EPIC_2_ARCHITECTURE_STATUS.md)
and [latest adversarial challenger review](docs/EPIC_2_PASS_29.md).
That matrix distinguishes implemented functions, synthetic regression tests,
research-only surfaces, missing external evidence and paper approval status.
**No feature is approved for real-money or externally connected paper trades.**
This draft implementation does not demonstrate profitable OOS alpha.

## Bayesian research never authorizes a paper risk tilt

`rfa-bayes` and `rfa-answer` produce heuristic, uncalibrated hypothesis
assessments. They now return zero authorized position tilt, never mark
raw news/LLM source claims as calibrated observed evidence, and never grant
paper risk-on or broker permission. Source text, even if stored by the
bitemporal news loader, is not an empirically calibrated likelihood ratio.
Use the separate `rfa-calibrate` rolling research protocol and a fully
reviewed promotion contract before considering economic forecasts.

## Import time-stamped provider vintages atomically

```bash
printf '{"schema":"rfa/1"}\\n' |
  rfa-vintage-import --db research/vintages.sqlite3 \\
    --provider-csv data/provider/revision_export.csv
```

The CSV must contain `kind,source,series,observation_time,published_at,
fetched_at,value,revision_ref` with explicit timezone-aware timestamps;
optional `unit` and `adjustment` fields are supported. An import is
all-or-nothing, exact retries are idempotent, conflicting revisions fail,
and the actual ingestion time **cannot be backdated by the CSV**. The
source file SHA-256 is bound to the import record, but this does not make
an unauthenticated CSV into official FRED/ALFRED vintage data. External
source validation and exchange session correctness remain mandatory.

## Venue-specific market session cutoffs

`rfa-calendar` is a strict, source-stamped read-only reference for an
explicit venue schedule. Example:

```bash
printf '{"schema":"rfa/1","asof":"2026-11-27T19:00:00Z"}\\n' |
  rfa-calendar --calendar research/venues.json \\
    --venue XNYS --session-date 2026-11-27
```

`data_loader.market_calendar` enforces record-time availability, DST-local
session timestamps, missing-session/holiday rejection, early closes and a
separate 24/7 UTC crypto daily bar convention. The news-factor loader can
accept `session_calendar` and `strict_calendar=True` to prevent post-close
headlines on short trading days. Without that strict option the legacy
16:00 NY assumption remains for compatibility, and must **not** be used to
certify point-in-time investment results. Schedule truth must be verified
against an authoritative vendor/exchange feed.

## Deterministic local decision replay (research only)

```bash
# Record an offline pure-stage decision and optional frozen data files.
rfa-replay --mode record --directory research/replays \\
  --steps constrain,gate,execution_gate \\
  --files research/attached_sources.json \\
  --in research/input_decision.json

# Verify against the manifest SHA-256 stored OUTSIDE the writable archive.
rfa-replay --mode verify --bundle research/replays/<manifest_sha256> \\
  --expected-sha256 <manifest_sha256>
```

`reflexive.research.replay` preserves the exact input/output JSON bytes,
archives selected source-file bytes, hashes the full application Python
source tree and runtime package versions, and re-executes only allowlisted,
deterministic stages. An archived bundle can be tampered with by a privileged
local user; its expected checksum must come from separate protected custody.
For `--files`, the inventory must map a logical name to the exact
source file, for example `{"prices":"research/inputs/prices.csv"}`.
The input RFA/1 decision must already declare the same file bytes in
`"replay_source_receipts": {"prices": "<lowercase SHA-256 of prices.csv>"}`.
Replaying with an unbound, changed or missing attachment fails closed.
The CLI and direct Python research APIs are tested for identical bundles.
A self-declared digest proves **only attachment-to-decision linkage**,
not that the strategy actually consumed those bytes, and not that the
market/vendor data were genuine or known by the claimed event time.
Existing unbound v1 replay archives are deliberately **not upgraded**
to a false proof of historical source linkage.

It is **not** a complete live strategy, broker-fill or independently attested
point-in-time data replay.

## Atomic approved sell-only paper staging

The standalone `rfa-paper-ledger` stage operation is deliberately an
**unapproved** simulation. To stage a human-signed **sell-only risk reduction**
in an existing preinitialized paper account, use the distinct command:

```bash
export RFA_PAPER_VERIFIER_PEM=/protected/reviewers/public-key.pem
rfa-approved-paper-stage \\
  --ledger research/paper_ledger.sqlite3 \\
  --manifest research/risk-manifest.json \\
  --risk-snapshot research/risk.json \\
  --permit research/signed-permit.json \\
  --operator-policy /protected/config/paper-risk.json \\
  --in research/recomputed-pure-paper-decision.json
```

The command rechecks `rfa.gate` and `rfa.execution_gate`, verifies the
signed risk-reduction permit and independently sourced prior weights, then
atomically records the permit nonce **and** stages its exact SELL orders.
The ledger's cash/shares must match the signed book; stale positions or
already-open orders block the batch. Every approved order carries its
`approval_nonce`, while ad-hoc sandbox orders remain explicitly
unapproved. Rejections carry stable machine-readable reason codes for
stale cash/positions, replayed nonces, unreviewed in-flight orders and
missing signed costs. This is local offline paper accounting: no broker
calls, external approval identity or real fill verification are provided.

## Durable offline paper cash and settlement replay

```bash
# The input payload is explicitly paper-only and has NO live broker actions.
printf '{"schema":"rfa/1"}\\n' |
  rfa-paper-ledger --db research/paper_ledger.sqlite3 \\
    --operation init --payload account_initial.json

printf '{"schema":"rfa/1"}\\n' |
  rfa-paper-ledger --db research/paper_ledger.sqlite3 \\
    --operation stage --payload simulated_buy_ticket.json

printf '{"schema":"rfa/1"}\\n' |
  rfa-paper-ledger --db research/paper_ledger.sqlite3 --operation snapshot
```

The canonical `reflexive.research.paper_ledger` requires a
timezone-aware `submitted_at` on every staged paper ticket, enforces
simulated buy cash reservations, existing long sellable holdings,
one-use fill IDs with stable settlement terms, and rejects fill timestamps
earlier than order submission or previously applied fills. It handles
partial fills, limit-price constraints, cancellations and explicitly
unsettled sell proceeds. Old ledger rows without submission timestamps
cannot be silently backdated; an explicit archival replay is required.
**Event-time watermark (Pass 11):** a staged order, fill, cancellation
or settlement may not precede the latest committed paper account event.
This prevents a completed *future* settlement from financing a historical
BUY or allowing a freshly signed but backdated approved SELL batch.
Successful exact-ID retries remain idempotent and do not advance the
watermark. Every cancellation must provide `cancelled_at` as an explicit
timezone-aware timestamp (also in `rfa-paper-ledger --operation cancel`
JSON payload). A settlement poll advances the ledger clock even when
no cash matures. The latest clock is visible in the paper snapshot.
Pre-existing populated ledgers without trustworthy event timestamps
are refused and must be quarantined and replayed rather than
backfilled with invented times. A separate settlement event is required
before sale proceeds can fund a subsequent purchase. **This is a research-only
cash/position accounting model; it does NOT authenticate exchange fills,
perform margin, send orders, or provide trusted brokerage permission.**
See [Challenger Review Pass 4](docs/EPIC_2_PASS_4.md).

## Typed research risk monitoring

```bash
printf '{"schema":"rfa/1","asof":"2026-11-11T14:05:00Z"}\\n' |
  rfa-monitor --snapshot research/monitor_snapshot.json \\
    --policy config/operator_monitor_policy.yaml
```

The monitor uses validated, versioned operator thresholds and produces
reason-coded alerts for stale inputs, daily CVaR budget breaches, concentration,
liquidity, calibration coverage and stagnant regime uncertainty. It is an
**observability-only research surface**. Alerts do not substitute for the
independent order release authority or external market-data attestation.

## Conservative paper-only fill screening

```bash
# Simulates fills only after each complete future bar is observable;
# no positions or cash are mutated, and no broker SDK is used.
printf '{"schema":"rfa/1","asof":"2026-11-11T14:00:00Z", "order_plan":{"mode":"paper_only","orders":[]}}\\n' |
  rfa-paper-sim --bars later_bar_quotes.json \\
    --evaluated-at 2026-11-11T16:00:00Z
```

The canonical `reflexive.research.paper_fills` reference model applies a
volume participation cap, a conservative bid/ask and square-root volatility
impact assumption, and a limit-price rejection rule. It can simulate partial
fills but has **no L2/L3 queue, real execution, borrow, settlement or tax
ledger**. It remains explicitly research-only and cannot approve an order.

Backtest screening now uses self-financing NAV accounting: risky holdings
drift between explicit scheduled trades, a trade pays turnover costs before
holding returns, and optional annual borrow bps penalize fully
collateralized short sleeves. Explicit zero-return `CASH` sleeves and
residual cash earn the same configured risk-free yield exactly once,
with short-sale collateral funding capped by NAV. `CASH` may not have
a second separately supplied price-return stream. Idealized interval-start fills are NOT
validated real execution; Nautilus/paper-fill evidence remains required.
See [Challenger Review Pass 3](docs/EPIC_2_PASS_3.md) for open blockers.

## Deployment status and EPIC #2

**Research and paper simulation only.** There is no approved live brokerage
execution pipeline, no demonstrated out-of-sample net-profit advantage, and
no claim that a unit test establishes forecast calibration or PIT market
data provenance. See [Epic #2](https://github.com/Synthetic-RFA/reflexive-financial-analyst/issues/2)
and the [challenger gate review](docs/EPIC_2_CHALLENGER_REVIEW.md).
All uncompleted child issues remain open.

The draft refactor adds append-only NewsDB revision history (with
system-recorded ingestion times), a correctness-first per-session historical
news factor, empirical single-holdout Platt/Brier research, independent
policy/CVaR rechecks, report/source fingerprints, source-file hashed
backtests, and a chain-audited local research manifest. These are not
independent source attestation, a full bitemporal macro/price warehouse,
nested calibration, realistic market impact, or deployment approval.

### RFA research integrations

Installed editable package: `pip install -e ".[dev]"`. All commands accept
an RFA JSON document on stdin or `--in` and append a section.

```bash
printf '{"schema":"rfa/1"}\n' |
  rfa-calibrate --forecasts historical_forecasts.json

printf '{"schema":"rfa/1"}\n' |
  rfa-forecast --prices close.csv --regimes point_in_time_regimes.csv \
    --weights weights.json --horizon 21 --n-sim 4000

printf '{"schema":"rfa/1"}\n' |
  rfa-backtest --prices close.csv --weights targets.csv \
    --cost-bps 5 --manifest-dir research/manifests

printf '{"schema":"rfa/1"}\n' |
  rfa-research --registry-root research

printf '{"schema":"rfa/1","asof":"2026-11-11T16:00:00-05:00"}\n' |
  rfa-manifest --files source_files.json --manifest-dir research/manifests \
    --audit-db research/decisions.sqlite3

python scripts/audit_wiring.py --check --summary
```

`rfa-forecast` takes **unverified** historical regime-label CSVs and rejects
future-labelled rows; its outputs are not calibrated trading probabilities.
`rfa-calibrate` requires scores, binary outcomes and time-eligible labels.
Pass `--rolling --test-size 20` to run multiple chronological Platt/Brier
folds with per-regime adequacy checks. This is not nested model selection
or a production promotion proof.

`rfa-backtest` also reports a research-only net-of-assumed-cost economic
baseline screen (SPY buy-hold, equal weight, inverse vol and vol targeting)
using matched candidate dates and self-financing turnover. A positive
statistical comparison is not a claim of genuine alpha until point-in-time
prices and realistic market execution costs are independently validated. `rfa-manifest`
detects local mutation; external immutable custody is still required.

## Layout

```
data_loader/
  __init__.py    public ingestion API
  market.py      yfinance, FRED, synthetic bars, off-hours prices
  news.py        validated NewsEvent schema, SQLite persistence, query API
  drive_news.py  read-only Google Drive news source plugin -> NewsDB
reflexive/
  __init__.py    intentionally small public API
  utils.py       shared numerical utilities
  core/          production market-state calculations
    config.py    universes, FRED series, 24/7 tickers, shock templates
    state.py     MarketState and state builders
    factors.py   the 10-factor state space
    gain.py      reflexive-gain estimation
    events.py    shock/decay studies and channel decomposition
    strategies.py  horizon strategies
  bayes/         Bayesian reasoning and causal investigation
    mispricing.py  prior/posterior updates and mispricing
    cases.py       human-gated case workflow
    investigate/   evidence graph, rules, persistence, Bayesian analysis
  research/      experiments only; no implicit production promotion
    registry.py   promotion protocol
    risk.py       risk reports and gates
    backtest.py   vectorized backtester
    nautilus.py   NautilusTrader evaluation
    hidden/       experimental latent/event-response news factors
  platform/      orchestration and portfolio-facing outputs
    daily.py      daily briefing pipeline
    portfolio.py  holdings and net-worth calculations
tests/            tests for the canonical packages only
reflexive_macro_strategy.py  CLI entry point
```

There are no parallel flat-module implementations or compatibility shims.
Imports should target the owning package shown above.
## Quick start

```bash
pip install -r requirements.txt
python reflexive_macro_strategy.py --synthetic   # offline demo, no network
python reflexive_macro_strategy.py               # online market data only; no broker trading
python reflexive_macro_strategy.py --no-fred     # live prices, price-only factors
```

A free FRED API key (export `FRED_API_KEY`) unlocks the macro factors.
Everything degrades gracefully without it.

## Continuous anomaly and paper-order jobs (experimental)

The independent `rfa-anomaly-scan --online` worker detects price and
benchmark-relative surprises, clusters recent news events from the existing
NewsDB without rewriting it, and persists a reviewable SQLite event lifecycle.
A separate `rfa-orders | rfa-execution-gate` stage adds 4/24/72-hour
**paper-only** buy/sell limit proposals to an already-approved allocation.
It requires timestamped bid/ask quotes and actual holdings. It never submits
orders. See [RFA_CONTINUOUS_JOBS.md](RFA_CONTINUOUS_JOBS.md) for cadence, safety,
replay, schemas and examples.

## Historical news availability

Historical RFA questions, news-backed hidden-factor research and anomaly
scans now require a publication/ingestion as-of cutoff. A backdated
article fetched after the decision time is excluded even if its publication
date predates the decision. This is a fail-closed **partial** PIT guard,
not a replacement for immutable news revisions or point-in-time
corporate-action, macro and price histories.

## CLI-to-engine wiring audit

The source inventory is reproducible and distinguishes **import-reachable**
from **actually called** functionality. Run the static safety check:

    python scripts/audit_wiring.py --check --summary

The full JSON audit (without --summary) includes entry points, potential
reachability, research modules not linked from console commands, and verified
critical routing contracts. It does NOT claim that unimported research is dead
code or that import reachability proves production execution. CI runs the
check. See [the independent-review adjudication](docs/RFA_WIRING_AUDIT.md)
for the verified code-level findings and unfulfilled release gates.

## Research-only backtesting through the RFA CLI

The `reflexive.research` package owns return evaluation, risk analytics,
and anchored walk-forward validation. The `rfa` package now exposes these
engines rather than implementing another simulator:

```bash
# End-of-day target weights are modeled filled at the NEXT observed close.
# The entry day's close-to-close move is not collected (research approximation).
printf '{"schema":"rfa/1"}\\n' |
  scripts/rfa-backtest --prices prices.csv --weights signals.csv \\
    --cost-bps 5 --benchmark SPY

# Anchor on a trailing training window and evaluate contiguous frozen
# out-of-sample folds; no same-day feature or return exposure.
printf '{"schema":"rfa/1"}\\n' |
  scripts/rfa-backtest --prices prices.csv --strategy weekly-trend \\
    --train-days 756 --test-days 63 --cost-bps 5
```

Both variants append one `backtest` section and always return
`status=research_only`, `promotion_authorized=false`, and
`broker_execution_allowed=false`. The CSV must use strictly ascending,
unique datetime rows and positive finite close prices. Sparse signal
timestamps are forward-filled; a signal observed on date t cannot earn
that date's return. A walk-forward test charges entry cost at its first
out-of-sample interval and uses the last training close as the price
anchor for that interval.

**Do not mistake this for a production-ready trading approval**:
point-in-time adjusted data licensing, corporate actions, intraday
execution/slippage, walk-forward performance against multiple baselines,
and the independent approval registry still need evidence. Research-only
hidden news factors remain gated.

### Allocation invariants

The CVaR solver now enforces cash floors, weight limits, and fixed-position
rules **inside** the optimization. `rfa-constrain` verifies the output and
never repairs weights after the LP has run. `rfa-gate` independently
recalculates CVaR and turnover from the final weights, scenarios, and
portfolio. Missing or inconsistent proof blocks the decision. Human
approval cannot promote a research candidate whose quantitative gates
failed. Paper-only order plans remain separate and never connect to a
broker.

## Composable RFA tools

The `rfa/` package adds a Unix-style document pipeline. Each tool reads one
`rfa/1` JSON document from stdin (or `--in`) and writes one JSON document to
stdout, replacing only its own top-level key. The initial slice contains
`rfa-book`, `rfa-policy`, and `rfa-allocate`; the complete pipeline also adds
`rfa-regime`, `rfa-scenarios`, `rfa-strategic`, `rfa-constrain`, `rfa-gate`,
`rfa-brief`, `rfa-hypotheses`, and `rfa-bayes`. Allocation adapts the existing
CVaR research solver without moving it into the daily production loop.

The tax-and-costs layer adds `rfa-tax --mode prepare` before allocation and
`rfa-tax --mode evaluate` before the gate. It loads versioned law data,
tax-profile assumptions, and lot basis from `portfolio/`; it charges tax only
on hypothetical sales, blocks sales with missing lot data, and keeps all
outputs paper-only. See `docs/TAX_AND_COSTS.md`.

After installing the project, the tools are available as console commands. In
a source checkout, the equivalent wrappers are under `scripts/`:

```bash
printf '{"schema":"rfa/1"}\n' \
  | scripts/rfa-book --holdings portfolio/holdings.csv \
  | scripts/rfa-policy --file portfolio/portfolio.yaml \
  | scripts/rfa-regime --file regime.yaml \
  | scripts/rfa-scenarios --returns returns.yaml \
  | scripts/rfa-strategic \
  | scripts/rfa-tax --mode prepare \
  | scripts/rfa-allocate \
  | scripts/rfa-constrain \
  | scripts/rfa-tax --mode evaluate \
  | scripts/rfa-gate \
  | scripts/rfa-brief
```

`rfa-allocate` returns `proposal.status=not_ready` rather than inventing a
trade when scenarios or an ES budget are missing. `rfa-gate` returns
`gate.act=false` when the ES budget is missing or exceeded, turnover exceeds a
configured cap, or a proposal is inside the no-trade band. The contract and
pure functions live in `rfa/`; CLI wrappers contain no business logic.

The Bayesian news-to-market phase is also composable:

```bash
printf '%s\n' '{"schema":"rfa/1","context":{"case_id":"NEWS-001"},"evidence":{"observations":[]}}' \
  | scripts/rfa-hypotheses --proposal hypotheses.json \
  | scripts/rfa-bayes
```

`rfa-hypotheses` validates untrusted LLM output and requires competing
hypotheses, including a null/transient explanation and falsifiers. It strips
posterior, approval, tradeability, and order fields from the proposal.
`rfa-bayes` performs deterministic family-capped likelihood scoring, reports
posteriors, counterfactuals, and value of information, and always returns
`paper_only`/human-review status for this heuristic phase. The LLM proposes;
the evaluator scores; neither tool claims causal proof or creates a live trade.

The optional `rfa-crypto-network` research plugin normalizes timestamped
exchange, stablecoin, liquidation, exploit, withdrawal, bridge, and proof-of-
reserves signals. It includes only signals available before a declared market
reaction start, scores rolling anomalies when history exists, and appends
`family=crypto_network` evidence for the hypothesis/Bayesian tools. It is not
part of the default daily pipeline and has no live execution path:

```bash
scripts/rfa-crypto-network \
  --input examples/crypto_network_binance_case.json \
  --asof 2026-10-29T20:20:00Z \
  --reaction-start 2026-10-29T20:20:00Z
```

To append it to an existing `rfa/1` document and continue through the Bayesian
tools, add `--in context.json` and pipe the result to `rfa-hypotheses` and
`rfa-bayes`.

See `CRYPTO_NETWORK_RESEARCH_PLUGIN.md` for the signal contract, replay rules,
and promotion criteria.

The question-driven layer runs the inverse workflow: user question → intent and
entity extraction → evidence requests and local NewsDB retrieval → competing
hypotheses → Bayesian verification → conclusion summary. Use
`scripts/rfa-question --question '...' | scripts/rfa-answer`. It maps gold to
`IAU/GLD`, SPX to `SPX/SPY`, and BTC to `BTC-USD/BTC`, reports missing evidence,
and keeps the result `paper_only`. See `QUESTION_DRIVEN_RFA.md` for the source
boundaries and supported outlook, theme-risk, and crash-scenario question
patterns.

The optional `rfa-explore` stage uses the built-in structured-output LLM to
improve the question decomposition before evidence collection. It asks for
competing hypotheses, a null/transient explanation, nominal-versus-real
decomposition, 10/20/30-year windows when relevant, regime breaks, hidden
factors, falsifiers, follow-up questions, and evidence requests. Its output is
validated as untrusted input: it cannot set a posterior, approve a trade, or
bypass the deterministic Bayesian evaluator. The complete question workflow is:

```bash
printf '%s\n' '{"schema":"rfa/1","asof":"2026-11-05T00:00:00Z"}' \
  | scripts/rfa-question --question "Why has gold permanently repriced?" --no-retrieve \
  | scripts/rfa-explore --model gpt-6.1-sol --effort medium \
  | scripts/rfa-answer
```

```python
from reflexive import *

state = build_state(["SPY", "TLT", "GLD", "UUP", "HYG"], period="10y")
w   = strategy_weekly_trend(state)
res = backtest(state.close[["SPY"]], w, cost_bps=5)

# 24/7 gold sentiment ("暗盘黄金")
oh   = fetch_offhours(["PAXG-USD", "BZ=F"])
state = attach_offhours(state, oh["close"]["PAXG-USD"])
wf    = state.factors["offhours"]["weekend_fear"]   # Monday-dated fear gauge

# which channel drove gold today: rates, haven, or energy?
contrib, dominant = decompose_gold_move(gold_ret, d_real_yield=d_ry, d_vix=d_vix)
```

## 24/7 gold (暗盘黄金)

PAX Gold (PAXG) is a Paxos-issued token: 1 token = 1 fine troy ounce of LBMA
vault gold, trading 24/7 on crypto venues. When COMEX and the Shanghai Gold
Exchange close for the weekend, PAXG prints the only continuous gold price —
Chinese retail media call this the "dark market" (暗盘) quote.

The framework treats it as a pure expectations-channel read:

- `weekend_drift()` — Friday-close → Sunday-close PAXG move, dated Monday.
- `weekend_fear_gauge()` — z-scored drift; spikes when off-hours gold
  reprices aggressively while traditional venues sleep.
- `factor_offhours_sentiment()` / `attach_offhours()` — merges the gauge
  into Factor 4 (expectations/narrative).

TradingView equivalents: `PAXGUSD`, `XAUUSD`, `GC1!`, `AUTD`, `BRENT`,
`DXY`, `US10Y`.

## Bayesian mispricing + investigation (the edge pipeline)

Thesis: every price embeds an *implied prior* over market assumptions.
Edge = posterior − implied, where the posterior updates that prior on the
10-factor evidence. Two edges: (1) the market's assumptions are wrong about
fundamentals; (2) the market's assumptions are about to *change* — predict
the repricing itself.

```
market prices ──> implied prior (Fed path, inflation, growth, vol, credit)
10-factor state ──> evidence likelihood ──> posterior (Gaussian conjugate)
                                              │
                        edge_z = (posterior − implied) / posterior_std
                        bet_score = edge_z × P(repricing)
                                              │
                        material edges ──> investigated CASES
                                              │
                        competing hypotheses + evidence tracing + audit
                                              │
                        human approval ──> tradeable edge
```

- `bayes.py`: `extract_implied_prior`, `evidence_for_assumption`,
  `mispricing_report`, `repricing_probability`. Wide posterior → no trade.
- `cases.py`: each material edge becomes a case — HYP-A "assumption wrong,
  expect repricing" vs HYP-B "evidence transient, assumption stands" —
  with the factor readings as evidence nodes and the stable implied read
  retained as the contradicting null.
- `investigate/`: the causal engine (NetworkX MultiDiGraph, Pydantic
  contracts, SQLite + audit). Approval is scoped to the reviewed hypothesis;
  the chain is never auto-marked proven.

### Bayesian causal evaluation (`investigate/bayes.py`, pgmpy)

The investigation graph becomes a discrete Bayesian network so beliefs are
*computed*, not just asserted:

- **Mapping**: observation/hypothesis nodes → binary variables; parallel
  edges collapsed with noisy-OR; edge weight = confidence × mean evidence
  reliability (provenance flows into the math); cycles broken by dropping
  the weakest edge (logged, never silent); CPDs = noisy-OR over supporters
  with multiplicative inhibition from contradictors plus a small leak.
- **`belief_state`** — P(hypothesis | observations), with every update
  recorded in a `belief_snapshots` history table: the belief-state trail of
  the multi-step investigation.
- **`counterfactual`** — P(hypothesis | do(evidence = x)) via do-calculus:
  the interventional "what if this evidence were invalidated?", distinct
  from merely observing it.
- **`value_of_information`** — ranks unobserved evidence by max belief
  shift: what to investigate next.
- CLI: `belief CASE-001 --observe OBS-001=true,OBS-002=true [--do ...]
  [--voi]`

On the demo case: prior P(wash-trading) = 0.43 → 0.58 after matched volume
+ common owner; the contradicting market-maker registration ranks #1 by VOI;
do(OBS-001=false) drops it to 0.32.

## Decoupled news pipeline

News fetching is **decoupled** from the analyst core. A separate news agent
owns fetching + extraction and writes to a SQLite DB; the core only reads.

```
news agent  ──fetch/extract──>  news/news.sqlite3  ──read──>  core analyst
   (writes)      NewsEvent rows      (the only channel)      (factors,
                                                             briefing)
```

- **Contract**: `NEWS_AGENT_CONTRACT.md` — schema, writer API, extraction
  rules (dedup, sentiment framing, severity/reliability calibration),
  cadence (daily before 7:30 AM ET, intraday for severity ≥ 0.7).
- **Schema**: `data_loader/news.py` — `NewsEvent` Pydantic model (the source
  of truth): published_at, source, headline, summary, entities (tickers),
  event_type (macro/policy/geopolitical/energy/earnings/credit/
  market_structure/tech), sentiment [-1,1] (market-impact framing),
  severity [0,1], reliability [0,1], dedup_key. `NewsDB.upsert` dedups on
  the key; `query` filters by time/entity/type/severity.
- **Validator**: `validate_news_events(raw_dicts)` batch-checks extracted
  data against the contract (types, required fields, score bounds, enum,
  unknown fields rejected) and returns a `ValidationReport` that never
  raises — the agent fixes `report.invalid` and writes `report.valid`.
  CLI: `python -m data_loader validate events.json` (exit 0 = clean).
- **Core reads**: `factor_news_sentiment` → Factor 4 (`news_sentiment`,
  merged into expectations — fills the old extension point);
  `top_news_events` → the briefing's Events section. Missing or empty DB
  degrades gracefully; the news agent is never on the briefing's critical
  path.

### Google Drive source plugin

`data_loader.drive_news` adds a read-only adapter for daily news files stored
in a Google Drive folder. It uses the enabled `gws` CLI to list the folder,
download JSON files, export Google Docs as text, normalize producer aliases
(`publication_time`/`tickers`) into the canonical contract, validate the full
batch, and upsert valid events into `news/news.sqlite3`. Drive file IDs and
producer-local numeric IDs are never used as database primary keys; the
existing `dedup_key` remains authoritative.

Configure the folder with `GOOGLE_DRIVE_NEWS_FOLDER_ID`, or pass it directly:

```bash
python -m data_loader.drive_news \
  --folder-id <drive-folder-id> \
  --db news/news.sqlite3
```

Use `--dry-run` to list, normalize, and validate without writing. A Drive
outage, empty document, or malformed individual file is reported in the sync
summary and does not prevent the core analyst from reading an existing local
database. The installed console equivalent is `rfa-drive-news`.

## Channel-conflict framework

A shock is not the signal — *which channel won* is. `decompose_gold_move`
attributes gold's daily moves to three competing channels via rolling betas:

- **rates** — real-yield + USD moves (hawkish-repricing drag)
- **haven** — VIX-driven safe-haven flow (geopolitical bid)
- **energy** — oil-driven inflation channel

`liquidation_signature` flags a fourth possibility: forced selling
(oil shock + gold down + volume spike + wider credit spreads), which reverses
fast (`absorb`) rather than persisting like a genuine repricing (`persist`).

See `events/oct2026_hormuz_ukraine.md` — the Oct 2026 Hormuz/Ukraine episode
as a labeled template: Brent +5% intraday to $105, touching $110, while
off-hours gold *fell* because the expectations channel overpowered haven flow.

## Hidden news factors (`reflexive/research/hidden/`)

Research module for the synthetic team's research idea: similar products share
hidden factors for similar events. Groups are built from **event-response
signatures**, never from correlation or ETF labels.

It lives under `research/` deliberately: effectiveness must be proven
(`python -m reflexive.research.hidden.effectiveness`) before any of its
output informs the portfolio.

```
prices -> PCA latent factors -> factor-neutral returns (market move stripped)
  -> event library (price shocks + newsdb + labeled)
  -> Event x Asset response matrix (the central data structure)
  -> peer groups (hierarchical clustering on signature cosine distance)
  -> conflicts (news -> economic-factor pressures; who pulls whom apart)
  -> synthetic event (kernel-weighted historical events by state distance)
  -> conditional return distributions, KL(conditional || unconditional)
  -> bull/base/bear scenarios for GLD/VOO (distributions, not targets)
```

- `factors.py` — PCA via numpy SVD; trailing-window betas (no look-ahead).
  `factor_neutral_returns` strips only the broad market factor by default:
  neutralizing against the full PCA basis would erase event-specific
  factor moves — the signal being measured.
- `events.py` — `EventRecord` (response vectors at 1d/5d + factor state);
  shock detection; news-DB ingestion.
- `groups.py`, `conflicts.py` — signature clustering; per-asset factor
  conflict detection ("which factor is dominating").
- `synthetic.py` — `synthetic_event` (E = Σ w_k E_k, w_k ∝ exp(-d²/2σ²))
  plus `contradictory_events`: similar state, divergent outcomes — the
  scent of a hidden factor.
- `distributions.py` — KL divergence between conditional and unconditional
  return distributions; scenario mixtures.
- `backtest.py` — anchored walk-forward: does event conditioning beat the
  unconditional density forecast (log-likelihood gain)? 
- `hidden.py` — `unexplained_events` + `propose_candidate_factors`: the
  recursive loop (similar events → different outcomes → missing variable).
- `mvp.py` — `run_mvp()` ties it together; `print_mvp()` renders the readout.

Research question it tests: can historical cross-asset event responses
reveal latent factors invisible directly, transferred via synthetic events?
12 tests in `tests/test_hidden.py`, all green on structured synthetic data
(injected gold/equity shocks recovered; peer groups exact).

## The 10-factor state space

1. Fundamental state — level, velocity, acceleration (transitions live in d²)
2. Valuation — always as valuation × reflexive gain, never alone
3. Price/trend — multi-speed vol-scaled momentum (5/21/63/126/252d)
4. Expectations — revisions, surveys, breakevens + 24/7 gold sentiment
5. Positioning/flow — crowding × price sensitivity (CFTC is the next feed)
6. Liquidity — Amihud, price-impact elasticity and its derivative
7. Credit/leverage — BIS credit-to-GDP gap, spreads, debt-service ratios
8. Financial conditions — NFCI family; trade d(NFCI), d²(NFCI), price-per-unit
9. Volatility — state variable, not just risk; convexity stress detector
10. Fragility — 1 / distance-to-constraint; liquidation signature lives here

## Strategies

| # | Horizon | Idea |
|---|---------|------|
| 1 | 1–5 days | reflexive shock continuation, sized down by fragility |
| 2 | 1–4 weeks | `0.35·T21 + 0.35·T63 + 0.20·FC − 0.10·Vol` |
| 3 | 1–3 months | continuous macro-regime rotation across SPY/TLT/GLD/UUP/HYG |
| 4 | 3–12 months | financial-accelerator state machine (expansion/late/inversion/recovery) |
| 5 | 1–3 years | risk-budget governor (0.25/0.5/0.75/1.0) |

Plus `shock_decay_study`: every large shock classified as **absorb**
(transient), **persist** (fundamental repricing), or **amplify** (reflexive).

## Research order

1. Transparent features (z-score, velocity, acceleration, interactions)
2. Reflexivity proxies (rolling betas per partial gain)
3. Regime detection (stable → expansion → reflexive → overheated →
   constraint → inversion → recovery)
4. Strategy (state → signal → sizing → execution)
5. ML only after structure works (HMM, Kalman, change-point detection)

## Limitations

- No institutional feeds yet (CFTC, ETF flows, options skew/gamma) — v1
  proxies are labeled honestly; extension points marked in code.
- Valuation is a pressure proxy without an earnings feed.
- Backtester is vectorized: no intraday slippage, no borrow costs.
- Synthetic mode validates plumbing, not edge.
- Research scaffold, not a production trading system.


## Immutable forecast evidence (Epic #2, research-only)

The older `reflexive.bayes.ledger` retains its existing research metrics,
but does **not** establish point-in-time issuance/label provenance. The
separate `reflexive.research.forecast_ledger` accepts typed
`ForecastEvidence` and `OutcomeEvidence` through
`ForecastEvidenceLedger.append_forecast()` and
`append_outcome()`. It records actual local ingestion time and refuses
conflicting outcome replacements. Each forecast includes a stable event ID,
specified horizon/outcome, model version, and feature snapshot hash; each
outcome includes its independent-label source identity and hash. The
provider truth/source statements are **not cryptographically attested**.

To calibrate only evidence available by a decision cutoff, run
`rfa-calibrate --ledger-db path/to/forecast_evidence.sqlite3` with an
`rfa/1` JSON document on stdin containing a timezone-aware `asof`
field. `--ledger-db` and legacy `--forecasts` are mutually exclusive.

For example, with a **synthetic test ledger**:

```bash
echo '{"schema":"rfa/1","asof":"2026-12-06T14:00:00Z"}' \
  | rfa-calibrate --ledger-db examples/forecast_evidence.sqlite3
```

The path above is illustrative; no example database or vendor-attested
historical labels are shipped. Both the calibrated outputs and imported
evidence remain **research-only**, with no model-promotion, paper risk-on,
or broker-write authorization. See
[the current architecture status](docs/EPIC_2_ARCHITECTURE_STATUS.md)
and [principal quant challenger pass 7](docs/EPIC_2_PASS_7.md).


## Point-in-time anomaly and hidden-news studies — challenger pass 12

The research anomaly/news detector will **not infer first-seen time from
`published_at` alone**. News candidates need an explicit timezone-aware
`available_at`, `fetched_at`, `ingested_at`, or `recorded_at`. If several
times are provided, the most conservative (latest) known time is used.
The `rfa-anomaly-scan --news-db` reader now supplies the **revision's
local ingestion receipt** from `NewsDB.query_with_receipts(...)`,
alongside original publication and fetched times.

For the NY-equity next-session *research* event library, the exact
news revision must have been received **before the intended next
session's modeled 09:30 New York open**. A Nov 4 headline imported on
Nov 7 is archived but cannot explain a Nov 5 response as if observed
in advance; a revised headline cannot inherit the prior revision's
first-seen time. This remains a conservative **research approximation**:
NYSE half-days, futures, Treasury instruments and 24/7 crypto require
actual signed venue calendar/receipt evidence before a trading study.

In-memory `run_mvp(news_events=[...])` claims are retained only as
research **pressure hypotheses**; they are not written into the historical
event-response library without the revision archive. Historical
walk-forward studies require complete observed session-length labels
rather than interpreting elapsed calendar days as return maturity.

Hidden-news log-score comparisons now demand exact one-to-one,
chronological, finite, complete matched folds. The output
`screening_direction` is descriptive, **not** validated alpha:
`verdict=RESEARCH_ONLY_UNVALIDATED` and
`economic_edge_proven=false` regardless of the unadjusted interval.
Duplicating SPY/VOO or resampling correlated event folds cannot turn
the descriptive screen into an independent significance result. See
[principal-architect challenger pass 12](docs/EPIC_2_PASS_12.md).


## Backtesting engines — VectorBT and NautilusTrader (Python 3.12 only)

RFA now supports the canonical self-financing next-close research backtester
and an optional **VectorBT 1.2.1** independent EOD portfolio comparison.
The existing event-driven NautilusTrader path is pinned to stable
**NautilusTrader 1.231.0**. Nautilus 2.x rc requires newer Python and is
**not** compatible with the project's Python 3.12-only architecture.

Use `pip install -e ".[dev,backtest_engines]"` from Python 3.12 to
install both pinned research-only engines. To replay an original
end-of-day target CSV:

```bash
echo '{"schema":"rfa/1"}' | rfa-backtest \
  --prices historical_closes.csv --weights issued_eod_targets.csv \
  --engine vectorbt --benchmark SPY --cost-bps 5
```

The engine deliberately models execution **at the next observed close**
after each signal and returns a measured comparison against the
canonical EOD model—**not** a verified venue fill or alpha certificate.
NautilusTrader is also available through `rfa-backtest --engine nautilus`
for explicitly supplied EOD targets; its genuine Python 3.12
NautilusTrader 1.231.0 native event-bar model uses a **cash-only**
simulation account, strictly prior signal availability, reconciled UTC
session marks and fee-buffered cash-limited BUY sizing. Its generated
`nautilus_comparison` describes measured model disagreement from the
canonical RFA accounting; it does **not** certify real auction or venue
fill equivalence. Public strategy-name walk-forward remains on the
canonical engine.

The pure offline `replay_events` paper event state machine now supports
partial `FILL`, `CANCEL` and **risk-reducing-only `REPLACE`**,
with distinct event IDs and per-transition cash/inventory
reservations. This does not imply Nautilus aggregated fill reports
are verified individual broker fills or that settlement/borrow
is available.

**Verified Python 3.12 regression:**
[P51 CI](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43440045706)
899 core passed/3 skipped and 39 real engine integrations;
[P52 CI](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43440783135)
912 core passed/3 skipped and 39 real engine integrations.
All production-candidate venue/source and approval gates stay closed.

See [engine architecture, installation, event flow and limits](docs/RFA_BACKTEST_ENGINES.md)
and the [Epic #2 quantitative evidence matrix](docs/EPIC_2_ARCHITECTURE_STATUS.md).
All broker writes and approved risk-increasing paper execution remain disabled.


### P53–P56: event acknowledgement and backtest-source consistency

The **offline** `PaperEvent` replay now distinguishes a request from a
confirmed cancellation or conservative replacement. Cash/position
reservations remain intact until the correlated ACK; original orders
can still fill in-flight. An optional
`replay_events(..., clocked_ack_protocol=True)` mode rejects
unacknowledged/locally immediate venue lifecycle shortcuts, missing
source/receipt timestamps and reordered local receipts. These clocks
are **caller supplied and not source-attested**; no broker client is
used. See [P53](docs/EPIC_2_PASS_53.md) and [P56](docs/EPIC_2_PASS_56.md).

`rfa-backtest` rejects duplicate original raw CSV asset columns and
forged execution flags, then analyzes *one bounded original byte
snapshot* per source file. The parsed bytes must agree with the
separately captured run-manifest source SHA-256; if a file changes
before manifest capture, the analysis refuses to return success.
This is **local snapshot consistency, not original PIT vendor truth**.
See [P54](docs/EPIC_2_PASS_54.md) and
[P55](docs/EPIC_2_PASS_55.md).

Latest verified P56 code checkpoint:
[Python 3.12 CI 43493557358](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43493557358):
**964 core tests passed / 3 skipped; 39 pinned native
VectorBT 1.2.1 + NautilusTrader 1.231.0 tests passed**.
No risk-increasing paper or live broker execution authority was enabled.
