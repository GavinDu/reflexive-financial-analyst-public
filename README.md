# Reflexive Financial Analyst

Soros-style reflexivity modeled as a state-dependent control system:

```
Beliefs -> Actions -> Prices -> Fundamentals -> Beliefs
```

Design principle: don't build one reflexivity indicator. Build a state-space
of independent forces, then measure how strongly they reinforce or oppose
each other.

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
## Python runtime

RFA supports **CPython 3.13.5 only** (exact patch), recorded in
`.python-version` and enforced by `pyproject.toml`, the static/runtime
audits, and all three CI jobs. This replaces the previous Python 3.12-only
policy; earlier archived issue reports describe the old environment, not the
current acceptance target. Do not use a multi-version test matrix.

The optional backtest engines remain pinned separately:
`nautilus_trader==1.231.0` for event-driven research execution simulations,
and `vectorbt==1.2.1` for vectorized research and comparisons. Both support
CPython 3.13, but a **successful actual native CI run** is required to verify
this project's installed paths. Modeled fills are not real exchange fills,
and research results cannot authorize live or risk-increasing paper orders.

## Quick start

```bash
uv python install 3.13.5
uv venv --python 3.13.5 .venv
source .venv/bin/activate
uv pip install --python .venv/bin/python -e ".[dev]"
python reflexive_macro_strategy.py --synthetic   # offline demo, no network
python reflexive_macro_strategy.py               # live: yfinance + FRED
python reflexive_macro_strategy.py --no-fred     # live prices, price-only factors
```

For real native backtest-engine tests, also install `.[dev,backtest_engines]`.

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
  shock detection; historical news requires verified local revision receipts,
  recorded-at first-known clocks, complete price-source receipts, an explicit
  versioned venue calendar, and a common asset/venue response session.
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
- `mvp.py` — `run_mvp()` ties together **price-only** descriptive
  research by default; it never silently downloads today's mutable news as
  historically available evidence. Explicit caller news labels are unverified
  hypotheses, not independent market receipts or execution permission.
  `print_mvp()` renders the research-only readout.

Research question it tests: can historical cross-asset event responses
reveal latent factors invisible directly, transferred via synthetic events?
Synthetic fixture examples in `tests/test_hidden.py` are engineering tests,
not independently witnessed historical alpha. The news-augmented historical
walk-forward pipeline is **INCONCLUSIVE** until the independent source,
five-observed-session maturity and post-decision entry-clock gates
(#25, #177 and #194) pass.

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
