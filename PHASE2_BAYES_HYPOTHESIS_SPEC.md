# Phase 2 Bayesian hypothesis evaluation for news and market products

## 1. Purpose

For each material news event and affected market product, RFA should create an auditable Bayesian investigation case.

The division of labor is strict:

```text
NewsDB + market evidence
          |
          v
Context builder
          |
          v
LLM proposes competing hypotheses
          |
          v
Contract validation + deterministic rule checks
          |
          v
Bayesian evaluator updates beliefs
          |
          v
Counterfactuals + value of information
          |
          v
Human review / paper-only decision
```

The LLM is a **hypothesis generator and evidence-planning assistant**. It is not the judge, does not set posterior probabilities, and cannot mark a hypothesis proven.

The Bayesian evaluator is a **belief updater and consistency checker**. It can determine that a hypothesis is better supported, contradicted, or unresolved under the supplied model and evidence. It cannot establish market causality from observational data alone.

The allowed final states are:

- `supported_for_research`
- `contested`
- `weakly_supported`
- `contradicted`
- `insufficient_evidence`
- `inconclusive`
- `human_approved_for_paper_only`

`proven` should not be a production status. If the word is used in a UI, it must mean “best supported under this model and evidence,” never causal proof.

## 2. Fit with the existing RFA code

The repository already provides most of the evaluator:

- `reflexive.bayes.investigate.models` validates cases, nodes, evidence, relationships, reviews, and proposer links.
- `reflexive.bayes.investigate.llm` treats proposer output as untrusted and validates it through Pydantic.
- `rules.validate_case` checks evidence references, support links, temporal order, dangling nodes, and contested hypotheses.
- `graph.py` produces evidence paths, support/contradiction scorecards, and competing-hypothesis views.
- `investigate.bayes` computes belief states, counterfactuals, and value of information.
- `cases.py` already creates a null hypothesis and applies human-scoped approval.

The required extension is a news-market case factory plus a richer proposer contract. Existing `NewsEvent` remains unchanged.

Recommended additions:

```text
reflexive/bayes/
  market_cases.py             news + product case factory
  hypothesis_proposer.py      structured LLM proposal contract
  evaluation.py               posterior/status/action synthesis
reflexive/research/
  news_truth.py               price-truth observations consumed as evidence
```

## 3. Unit of analysis

The basic unit is an `EventProductCase`:

```text
one canonical news event
+ one mapped market product or proxy
+ one predeclared reaction horizon
+ one point-in-time evidence snapshot
= one Bayesian investigation case
```

If an event affects five products, create five product cases or one explicitly declared multi-product case with separate product nodes. Do not pool all price reactions into one hypothesis without preserving product-level provenance.

The case must be created with an `asof` timestamp. Only information with `available_at <= asof` may enter the context.

## 4. Context supplied to the LLM

The LLM receives a compact, immutable context packet, not unrestricted database access.

```json
{
  "schema": "rfa/news-market-context/1",
  "case_id": "NEWS-20261023-91979-SPY",
  "asof": "2026-10-27T12:00:00+00:00",
  "news_event": {
    "id": "91979fc70da0e14e",
    "published_at": "2026-10-23T22:15:00+00:00",
    "source": "reuters",
    "headline": "Brent Crude Settles at $116.72…",
    "summary": "…",
    "event_type": "energy",
    "entities": ["BZ=F", "CL=F", "XLE", "SPY"],
    "sentiment": -0.55,
    "severity": 0.85,
    "reliability": 0.92
  },
  "product": {
    "ticker": "SPY",
    "proxy_for": null,
    "sector_benchmark": "SPY",
    "market_benchmark": "SPY"
  },
  "market_observations": {
    "pre_event_return": -0.004,
    "abnormal_return_1d": -0.012,
    "abnormal_return_5d": -0.008,
    "volume_ratio": 2.4,
    "realized_vol_ratio": 1.7,
    "iv_change_pct": 0.18,
    "credibility_state": "confirmed",
    "data_quality": "complete"
  },
  "regime": {
    "label": "risk_off",
    "vix_level": 28.4,
    "credit_state": "tightening",
    "yield_curve_state": "flat"
  },
  "constraints": {
    "investable": true,
    "current_weight": 0.32,
    "max_tilt": 0.05,
    "research_only": true
  }
}
```

The context packet must include provenance references for every numerical field. The model may reason over the packet, but it cannot invent missing fields.

## 5. LLM hypothesis proposal contract

The LLM must return structured JSON only. A proposal contains at least three competing hypotheses:

1. **Primary mechanism:** the event caused a persistent repricing through a stated channel.
2. **Null/transient explanation:** the move is noise, already priced, or temporary.
3. **Alternative mechanism:** another channel explains the same price reaction.

Example output:

```json
{
  "schema": "rfa/hypothesis-proposal/1",
  "case_id": "NEWS-20261023-91979-SPY",
  "proposer": {
    "name": "configured-llm",
    "model": "model-id",
    "prompt_version": "news-hypotheses-v1",
    "generated_at": "2026-10-27T12:00:03+00:00"
  },
  "hypotheses": [
    {
      "id": "H1",
      "label": "Energy supply shock creates persistent inflation and equity repricing",
      "claim_type": "mechanism",
      "direction": "bearish",
      "target_product": "SPY",
      "prior": 0.35,
      "mechanism": [
        "energy_supply_disruption",
        "inflation_expectations",
        "rates_or_margin_pressure",
        "equity_repricing"
      ],
      "predictions": [
        {
          "observation_id": "O1",
          "expected": "energy and credit stress persist over 5 sessions",
          "direction": "positive_for_hypothesis"
        },
        {
          "observation_id": "O2",
          "expected": "SPY abnormal return remains negative after benchmark adjustment",
          "direction": "positive_for_hypothesis"
        }
      ],
      "falsifiers": [
        "energy shock reverses within one session",
        "SPY abnormal return mean-reverts while credit remains stable"
      ],
      "rationale": "The event is severe and the first-day move is benchmark-adjusted and volume-confirmed.",
      "source_refs": ["news:91979fc70da0e14e", "truth:91979fc70da0e14e:SPY:1d"]
    },
    {
      "id": "H2",
      "label": "The initial equity move is a temporary liquidity shock",
      "claim_type": "null_or_transient",
      "direction": "neutral",
      "target_product": "SPY",
      "prior": 0.40,
      "mechanism": ["forced_deleveraging", "temporary_liquidity_gap"],
      "predictions": [
        {
          "observation_id": "O3",
          "expected": "SPY recovers a substantial portion of the initial decline within 5 sessions",
          "direction": "positive_for_hypothesis"
        }
      ],
      "falsifiers": ["negative abnormal return persists with worsening credit conditions"],
      "rationale": "The event occurred during a stressed but potentially reversible liquidity regime.",
      "source_refs": ["news:91979fc70da0e14e", "regime:2026-10-27"]
    },
    {
      "id": "H3",
      "label": "The move is primarily a broad market risk-off response, not event-specific",
      "claim_type": "alternative",
      "direction": "bearish",
      "target_product": "SPY",
      "prior": 0.25,
      "mechanism": ["common_risk_factor", "deleveraging"],
      "predictions": [
        {
          "observation_id": "O4",
          "expected": "sector and broad-market benchmarks explain most of the raw SPY move",
          "direction": "positive_for_hypothesis"
        }
      ],
      "falsifiers": ["large abnormal return after beta adjustment"],
      "rationale": "A raw market decline is not by itself evidence of event-specific repricing.",
      "source_refs": ["truth:91979fc70da0e14e:SPY:1d"]
    }
  ],
  "uncertainties": [
    "The news archive has limited historical analog coverage.",
    "Intraday options data is unavailable for this event."
  ]
}
```

### Proposal restrictions

The proposer must not be allowed to:

- write directly to the investigation store;
- set posterior probabilities;
- mark a hypothesis approved, proven, or tradeable;
- cite evidence IDs that are not in the supplied context;
- create a hypothesis without a falsifier;
- create only one explanation when a null and alternative are required;
- use future observations as if they were available at the case `asof`;
- output a direct order or a position size.

All proposals must pass Pydantic validation and deterministic rules before storage.

## 6. Graph construction

The market case factory converts the proposal into the existing graph model:

```text
ISSUE: observed news event and product reaction
  |
  +--> OBSERVATION: news severity/reliability
  +--> OBSERVATION: abnormal return
  +--> OBSERVATION: volume confirmation
  +--> OBSERVATION: volatility/IV confirmation
  +--> OBSERVATION: persistence or reversal
  |
  +--> H1: persistent fundamental repricing
  +--> H2: temporary liquidity shock
  +--> H3: broad-market risk-off alternative
```

Each observation becomes a typed node with:

- exact value and units in the description;
- `occurred_at` equal to the relevant market timestamp;
- evidence node pointing to the underlying stored data record;
- reliability inherited from data quality and source provenance.

Each proposed prediction becomes a relationship from observation to hypothesis:

- `SUPPORTS` when the observed value matches the prediction;
- `CONTRADICTS` when it falsifies the prediction;
- no relationship when the observation was not available or is ambiguous.

The LLM's rationale is retained as untrusted explanation metadata. The evaluator's relationship type is determined by the observed value and the predeclared prediction, not by prose alone.

## 7. Priors

Priors must not be silently invented by the LLM.

Initial v1 options, in order of preference:

1. **Calibrated historical prior:** frequency of the hypothesis class in matched historical events.
2. **Reference prior:** a configured prior by event type and regime, with versioned YAML.
3. **Neutral prior:** equal prior among competing hypotheses when no calibration exists.

Every case records:

```json
{
  "prior_method": "reference_by_event_type_regime",
  "prior_version": "news-priors-v1",
  "priors": {"H1": 0.35, "H2": 0.40, "H3": 0.25},
  "prior_warning": null
}
```

If LLM-suggested priors differ from configured priors, retain them as `llm_prior_suggestion` for audit but do not use them in Bayesian inference.

## 8. Bayesian evaluation

The existing `investigate.bayes` evaluator can be reused, with one important extension: observation nodes need calibrated likelihood relationships rather than only generic noisy-OR confidence.

For each observation `O` and hypothesis `H`, define a likelihood ratio:

```text
LR = P(O | H) / P(O | not H)
```

Posterior odds are updated as:

```text
posterior_odds(H) = prior_odds(H) * product(LR_i)
posterior(H) = posterior_odds(H) / (1 + posterior_odds(H))
```

One observation is used once, however many hypotheses it names. "Not H" contains
the rivals, so an observation with ratio `LR` that supports one side `S` and
contradicts another side `D` moves the odds of `S` against everything else by
`LR` and the odds of `D` by `1 / LR`, and no further. Between two rivals those
are the same statement: 3 to 1 stays 3 to 1 and does not become 9 to 1.
`docs/BAYES_SINGLE_USE.md` gives the formula for any number of hypotheses.

The first implementation can preserve the existing graph-to-BN machinery and map calibrated relationship confidence/reliability to bounded likelihood ratios. A later calibration phase should estimate LRs from historical event outcomes.

Important safeguards:

- Correlated observations must not be multiplied as independent evidence. For example, abnormal return, negative close, and 5-day persistence share price information.
- Group related observations into evidence families: `news`, `price`, `volume`, `volatility`, `macro`, `options`.
- Apply a family cap or dependency adjustment so one market move cannot count five times.
- Retain both raw evidence and adjusted evidence in the audit.
- If likelihood calibration is absent, label the result `heuristic_bayesian`, not calibrated.

### Required evaluator output

```json
{
  "schema": "rfa/bayes-evaluation/1",
  "case_id": "NEWS-20261023-91979-SPY",
  "method": "graph_bn_v1",
  "calibration_status": "heuristic_bayesian",
  "hypotheses": {
    "H1": {
      "prior": 0.35,
      "posterior": 0.61,
      "shift": 0.26,
      "status": "weakly_supported",
      "supporting_observations": ["O1", "O2"],
      "contradicting_observations": ["O4"]
    },
    "H2": {
      "prior": 0.40,
      "posterior": 0.28,
      "shift": -0.12,
      "status": "contested",
      "supporting_observations": ["O3"],
      "contradicting_observations": ["O1", "O2"]
    },
    "H3": {
      "prior": 0.25,
      "posterior": 0.21,
      "shift": -0.04,
      "status": "inconclusive",
      "supporting_observations": ["O4"],
      "contradicting_observations": ["O2"]
    }
  },
  "winner": "H1",
  "winner_margin": 0.33,
  "dropped_cycle_edges": [],
  "warnings": ["price observations grouped to reduce double counting"],
  "counterfactuals": [],
  "value_of_information": [],
  "tradeability": {
    "status": "paper_only",
    "reason_codes": ["heuristic_bayesian", "human_review_required"],
    "max_tilt": 0.05
  }
}
```

The evaluator must report uncertainty, evidence conflicts, calibration status, and warnings. A numeric posterior without those fields is not a valid evaluation.

## 9. Counterfactual and value-of-information phase

After the first posterior update, run two follow-up analyses.

### Counterfactuals

Use the existing `counterfactual()` function to ask:

- What would the posterior be if the abnormal-return observation were invalidated?
- What would the posterior be if volume confirmation were absent?
- What if the event were treated as broad-market rather than event-specific?
- What if the news sentiment sign were reversed?

Counterfactuals identify dependence on fragile evidence. They do not prove the opposite world occurred.

### Value of information

Use the existing `value_of_information()` function to rank the next investigation:

- sector benchmark reaction;
- credit-spread confirmation;
- next filing or official announcement;
- insider transaction data;
- options IV term structure;
- additional historical analogs;
- recovery/persistence over the next horizon.

The LLM may explain why a high-VOI item matters, but the ranking must come from the deterministic evaluator.

## 10. Human review and action policy

The existing `review_hypothesis()` flow should remain the only path to approval.

Approval is scoped to:

- one case;
- one hypothesis;
- one evidence snapshot;
- one reviewer;
- one review decision.

Approval must not cascade to other events, tickers, or hypotheses.

Recommended action mapping:

| Evaluation | Action |
|---|---|
| Highest posterior below 0.55 | No tilt; insufficient separation |
| Highest posterior 0.55–0.70 | Research note or paper-only review |
| Highest posterior above 0.70 but heuristic/un-calibrated | Human review; paper-only |
| Highest posterior above 0.70, calibrated, margin >0.15, cost passes | Eligible for bounded paper tilt |
| Contested hypotheses | No automatic tilt; request evidence via VOI |
| Contradicted winner | Reduce/hold risk only if independent risk gates agree |
| Missing or stale evidence | `blocked_data`; do not infer |

Even a human-approved hypothesis cannot bypass:

- cost gate;
- turnover cap;
- stale-data gate;
- compliance exclusion;
- drawdown or volatility kill switch;
- manual execution approval.

## 11. Example end-to-end case

For the stored Brent event:

```text
NewsEvent:
  sentiment = -0.55
  severity = 0.85
  reliability = 0.92
  entities = BZ=F, CL=F, XLE, SPY

Market evidence:
  - BZ=F moved sharply and volume expanded
  - SPY moved lower, but benchmark-adjusted attribution must be calculated
  - energy and credit conditions provide independent or correlated confirmation
```

The LLM should propose at least:

- persistent energy/inflation repricing;
- temporary liquidity shock;
- broad-market risk-off move unrelated specifically to the event.

The evaluator then tests those hypotheses using predeclared observations. It should not conclude “Brent caused SPY to fall” merely because the headline and price move share a timestamp. It should report which explanation has the highest posterior under the supplied graph, what evidence is doing the work, what contradicts it, and what additional evidence would most change the result.

## 12. Tests and acceptance criteria

### Contract tests

- Invalid LLM JSON is rejected.
- Unknown evidence IDs are rejected.
- Missing null hypothesis is rejected.
- Missing falsifier is rejected.
- Priors outside `[0,1]` or not summing to one are rejected or normalized under an explicit rule.
- The LLM cannot set `approved`, `posterior`, `tradeable`, or `proven` fields.
- Context packets exclude data after `asof`.

### Evaluator tests

- Known synthetic evidence shifts the correct hypothesis.
- Contradicting evidence lowers posterior.
- Correlated price observations are grouped or capped.
- Counterfactuals differ from observational conditioning where expected.
- VOI ranks the missing evidence that can change the decision most.
- Cycles and parent pruning are reported, never silently hidden.
- Human approval affects only the selected hypothesis.

### Integration tests

```text
NewsDB event
  -> market truth evidence
  -> context packet
  -> structured LLM proposal fixture
  -> validated case graph
  -> Bayesian posterior
  -> counterfactual + VOI
  -> RFA evidence/gate output
```

The integration test must prove that a Bayesian winner still cannot create an executable trade when `research_only=true`, costs fail, data is stale, or human approval is absent.

### Promotion criteria

The phase may enter research mode when:

- all contract and temporal tests pass;
- every posterior has provenance and calibration status;
- evidence-family dependence is handled;
- the evaluator is reproducible without the LLM after the proposal is stored;
- contested and inconclusive cases remain non-tradeable;
- the event-study report compares against price-only and Phase 1 baselines.

It may enter paper-only mode only after calibrated likelihoods or a documented reference-prior protocol are validated out of sample.

It should not enter live trading merely because the LLM's explanation sounds coherent or because one case has a high posterior.
