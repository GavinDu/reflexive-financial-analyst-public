# RFA profitability roadmap

## Executive interpretation

The two research parts are consistent with the existing RFA design, but they change the objective. RFA should not try to predict every price move or trade every news headline. It should operate as a **risk-budgeting, anomaly-detection, and evidence-gated reallocator** that seeks compensation for risk, insurance, patience, and institutional constraints while refusing to pay unnecessary spread, turnover, and forced-flow costs.

The production objective is therefore:

> Maximize long-run, cost-adjusted risk-adjusted return subject to explicit turnover, exposure, drawdown, data-quality, compliance, and human-approval constraints.

This is a more defensible objective than maximizing raw forecast accuracy. Directional forecasts remain research inputs; they do not become executable tilts unless price confirmation, historical analog support, and cost checks agree.

## What already exists in RFA

The current repository already provides useful primitives:

- `data_loader` owns external-data acquisition and normalization.
- `NewsDB` provides a validated, deduplicated news-event contract.
- `reflexive.core` builds deterministic market state and ten-factor features.
- Existing strategies cover short-term shock, weekly trend, monthly macro regime, quarterly accelerator, and yearly risk budget.
- `reflexive.research.backtest` supports transaction-cost-aware vectorized evaluation.
- `rfa/` provides a composable document pipeline with book, policy, regime, scenarios, strategic prior, allocation, constraints, gating, and briefing steps.
- Allocation already uses a CVaR-style LP and refuses to create a proposal when scenarios or an ES budget are missing.
- The Drive news plugin now writes external news into the canonical `NewsDB` boundary.

These are foundations, not evidence of profitability. The current backtest showed that macro strategies can be descriptive and useful while still lagging a simple benchmark, and the available news sample is too short to establish a news edge.

## Target architecture

```text
prices + FRED/CBOE + SEC/FINRA + Drive news + options metrics
                         |
                         v
                 normalized data layer
                         |
                         v
       regime + volatility + anomaly + credibility + analog state
                         |
          +--------------+---------------+
          |                              |
          v                              v
    base risk budget              research tilts
  vol-targeted allocation       news truth / analog / shock
          |                              |
          +--------------+---------------+
                         v
              cost and constraint gate
                         |
                         v
                candidate allocation
                         |
                         v
                 human approval / audit
```

The base allocation should remain viable when news, analogs, options, or macro data are absent. Optional research signals may reduce or block a tilt, but they must not silently destabilize the core risk engine.

## Production versus research-only boundaries

### Production-capable first

1. A small liquid ETF universe.
2. Hard position, turnover, trading-window, and data-staleness limits.
3. Volatility targeting and risk-budget scaling.
4. Regime classification as a sizing/governor input, not a binary prediction.
5. Transaction-cost-aware candidate allocation.
6. Audit trail, kill switches, and explicit `not_ready`/`blocked` statuses.

### Research-only until proven

1. News sentiment as a direct directional alpha signal.
2. Embeddings and analog nearest-neighbor tilts.
3. Financial-statement language divergence.
4. Hidden-factor/event-response outputs.
5. Single-name and thinly traded instruments.
6. Any signal whose performance is shown only in-sample or without realistic costs.

The promotion gate must compare every enhancement with a price-only, risk-budgeted baseline on matched chronological walk-forward periods. `INCONCLUSIVE` is not a pass.

## Phased implementation mapped to RFA

### Phase 0: universe, policy, and audit foundation

Add a versioned policy document for:

- 3–8 liquid ETFs only for the first live-paper universe.
- Maximum single-sleeve weight.
- Maximum weekly turnover, initially 15%.
- Target trading window.
- Cost assumptions: spread, commission, slippage, and a minimum expected benefit of 2x estimated cost.
- Stale-data threshold of 24 hours.
- Maximum allowed realized-vol multiplier.
- Manual approval requirement.
- Compliance exclusion list for instruments covered by non-public surveillance information.

The RFA document should carry policy and evidence status, while the core analyst remains unaware of private employment information. A compliance exclusion should be a hard block with an auditable reason, never a soft penalty.

### Phase 1: risk engine baseline

Implement a production-safe baseline before adding news logic:

- 20-day realized volatility by sleeve.
- Inverse-volatility or equal-risk contribution weights.
- 60-day rolling behavior baselines for volume and daily range.
- Anomaly z-scores, with a starting alert threshold around 2.5 standard deviations.
- Weekly rebalance, plus rebalance on material drift or regime change.
- Regime labels: `risk_on`, `neutral`, `risk_off`, and `liquidity_stress`.
- Volatility targeting that automatically reduces gross risk when realized volatility rises.

This should become the profitability benchmark. Every later feature must beat it after costs, not merely beat cash or an uncosted strategy.

### Phase 2: news credibility and price truth

The Drive news plugin supplies event records, but the next layer should join each event to point-in-time market observations:

- Abnormal return versus sector or beta benchmark at 1-hour and 4-hour horizons where intraday data exists.
- Volume ratio versus the sleeve's rolling baseline.
- Realized-volatility response.
- Implied-volatility change where options data is available.
- A credibility state such as `confirmed`, `weak_confirmation`, `stale_or_not_confirmed`, or `insufficient_data`.

The rule is explicitly asymmetric: a positive headline with no abnormal price/volume confirmation must not trigger a buy. Divergence should reduce or freeze risk, not create an aggressive short without separate evidence.

### Phase 3: analog and decay engine

Represent each event as text embedding plus structured context:

- Event type.
- Regime.
- VIX/volatility state.
- Yield-curve and credit state.
- Sector momentum.
- Affected sleeve.

Search only prior events of compatible type and regime. Require at least seven good analogs before producing a profile. The output is not `buy` or `sell`; it is:

- expected holding horizon,
- median return path at 1/5/20 sessions,
- volatility path,
- drawdown and recovery profile,
- analog confidence,
- `insufficient_analogs` when evidence is weak.

This profile can adjust risk and patience but should not override the base allocator on its own.

### Phase 4: shock and bounce classifier

For a loss larger than roughly two regime-adjusted standard deviations, classify the event before re-risking:

- **Liquidity shock:** price down, volume unusually high, credit stress rising, no confirming fundamental filing. Candidate for staged re-risk over 10–20 sessions.
- **Fundamental shock:** earnings/guidance deterioration and/or insider selling. Cut toward 50% of target and wait for normalization; no averaging down.
- **Volatility shock:** implied volatility spikes while realized volatility begins normalizing. Rebalance toward target; do not create an overweight merely because volatility fell.

For CEF/municipal sleeves, an ETF-to-NAV discount measure can be an additional liquidity-shock feature.

### Phase 5: aggregator and execution gate

The final tilt should be:

```text
base vol-target weight
  + bounded research tilt
  -> cost gate
  -> hard constraints
  -> kill switch
  -> human approval
```

A research tilt should be capped at 5–15% and should require agreement among:

1. anomaly present,
2. news credibility or price confirmation adequate,
3. analog/shock evidence supportive.

The system should queue rather than trade when spread, expected impact, tax/wash-sale, data freshness, trading window, or expected-benefit tests fail.

## Proposed RFA document additions

The existing `rfa/1` document can be extended without breaking its composability:

```json
{
  "schema": "rfa/1",
  "policy": {
    "universe": ["SPY", "TLT", "GLD", "HYG"],
    "max_single_weight": 0.60,
    "weekly_turnover_cap": 0.15,
    "minimum_edge_to_cost": 2.0,
    "stale_data_hours": 24,
    "manual_approval": true
  },
  "regime": {
    "label": "risk_off",
    "confidence": 0.72,
    "data_quality": "complete"
  },
  "risk": {
    "target_vol": 0.10,
    "realized_vol": {"SPY": 0.18, "TLT": 0.12},
    "anomaly": {"SPY": 2.8}
  },
  "evidence": {
    "news_credibility": {"SPY": "weak_confirmation"},
    "analogs": {"SPY": {"status": "insufficient_analogs", "n": 4}},
    "shock": {"SPY": "liquidity_shock"}
  },
  "costs": {
    "estimated_turnover": 0.08,
    "estimated_cost": 0.0012,
    "expected_benefit": 0.0015,
    "status": "blocked"
  }
}
```

Suggested new decision statuses are `candidate`, `not_ready`, `blocked_cost`, `blocked_data`, `blocked_compliance`, `blocked_kill_switch`, `paper_only`, and `approved_pending_execution`.

## Profitability evaluation protocol

For every phase, produce a matched comparison:

- Baseline: buy-and-hold and Phase 1 vol-targeted portfolio.
- Enhancement: baseline plus exactly one new signal family.
- Chronological walk-forward: train three years, test three months, then roll.
- Realistic spread, commission, slippage, and turnover costs.
- Metrics: annualized return, volatility, Sharpe, Sortino, max drawdown, turnover, cost drag, hit rate, exposure, and percentage of candidate trades blocked.
- Robustness: multiple assets, event types, horizons, regimes, and parameter neighborhoods.
- Report fold dispersion and uncertainty, not just pooled performance.

A signal should not promote if it only works in one fold, requires excessive turnover, or is profitable before costs but not after costs. If more than half of proposed trades are blocked by the cost model, the signal is not economically usable at that implementation quality.

## Recommended next implementation slice

The next code slice should be Phase 1 only:

1. Add a `risk` document section and pure functions for realized volatility, inverse-volatility weights, drift, and anomaly scores.
2. Add a cost/turnover gate to the existing `rfa-gate` contract.
3. Add hard policy fields for universe, max sleeve weight, weekly turnover, stale data, and kill switches.
4. Add a paper-trade ledger and daily audit output.
5. Backtest this baseline walk-forward against SPY buy-and-hold and the existing five strategies.
6. Do not yet use news sentiment to create executable tilts; log the future evidence fields as `research_only`.

This ordering gives RFA a measurable profitability baseline and prevents the current Drive news sample from being mistaken for a validated trading edge.
