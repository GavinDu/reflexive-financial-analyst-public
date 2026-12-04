# Phase 2 Bayesian evaluation architecture
## Speaker script — implementation and Unix-style tool workflow

## Opening

This presentation covers Phase 2 of the reflexive financial analyst: the news price-truth layer, the LLM hypothesis proposer, the Bayesian evaluator, and the optional crypto-network research plugin.

This is not a headline-trading system. The design separates three responsibilities:

1. The data layer records what happened and when it became knowable.
2. The LLM proposes competing explanations.
3. The deterministic Bayesian evaluator scores those explanations against evidence.

The system does not allow a fluent explanation to become a trade. Every conclusion remains bounded by point-in-time data, evidence provenance, Bayesian uncertainty, costs, and human review.

## 1. The Phase 2 problem

A news headline is not itself a market signal. A headline may be important, already priced in, misinterpreted, stale, or unrelated to the observed price movement.

Phase 2 therefore asks a narrower and more testable question:

> Given the information available before the reaction, which competing explanation is best supported by the news, market-price, volume, volatility, options, and network evidence?

For every news event and affected product, we create one point-in-time investigation case. For example, a Binance security event may be evaluated separately for BTC, ETH, BNB, a crypto-exchange equity, or a broader risk portfolio.

The system must preserve the distinction between:

- the event timestamp;
- the time the event became available to the analyst;
- the start of the market reaction;
- later information that can update beliefs but must not leak into the original prediction.

## 2. Unix-style composition

The implementation follows the existing RFA Unix pattern: one JSON document enters through standard input, one tool replaces or appends its own section, and the result can be piped into the next tool.

The core Phase 2 flow is:

```bash
network/news context \
  | rfa-crypto-network \
  | rfa-hypotheses --proposal hypotheses.json \
  | rfa-bayes \
  | rfa-constrain \
  | rfa-gate \
  | rfa-brief
```

The important design property is that no command owns the whole workflow. Each tool has one contract and one responsibility. The pipeline can be replayed, tested, audited, and stopped at any stage.

## 3. `rfa-crypto-network`: optional research source

The crypto-network plugin is opt-in. It does not run inside the default daily portfolio pipeline and does not place orders.

It normalizes signals such as:

- exchange net flows;
- withdrawal halts;
- stablecoin issuer freezes;
- exploits and wallet drains;
- long and short liquidations;
- proof-of-reserves updates;
- large wallet transfers;
- bridge or protocol stress.

Every signal carries:

- a signal ID;
- observed timestamp;
- available timestamp;
- network;
- product;
- signal type;
- value and unit;
- risk score;
- source;
- reliability;
- optional hypothesis mappings.

The plugin applies the point-in-time rule:

```text
available_at <= reaction_start
```

Anything learned after the declared reaction start is excluded from the initial prediction context and returned explicitly as an excluded record.

The plugin also calculates rolling anomalies where a historical baseline exists. A one-off verified exploit or withdrawal halt can still be marked critical when no baseline exists, because lack of history must not silently convert a severe event into a normal observation.

Example command:

```bash
scripts/rfa-crypto-network \
  --input examples/crypto_network_binance_case.json \
  --in context.json \
  --asof 2026-10-29T20:20:00Z \
  --reaction-start 2026-10-29T20:20:00Z
```

The output remains research-only and appends a `crypto_network` section plus `family=crypto_network` evidence.

## 4. The LLM hypothesis proposer

The LLM receives an immutable context packet. It does not receive unrestricted database access and it cannot write directly to the evidence store.

The context packet contains:

- canonical news event;
- affected market product and proxy mapping;
- price-truth observations;
- volume, volatility, and options evidence where available;
- crypto-network signals where relevant;
- market regime;
- data-quality flags;
- current portfolio and policy constraints.

The LLM must propose at least three explanations when the case warrants them:

1. A primary mechanism.
2. A null or transient explanation.
3. An alternative explanation.

For the Binance case, the hypotheses might be:

- persistent exchange-confidence shock;
- contained exchange-specific shock mitigated by freezes, SAFU coverage, and recovery;
- broad crypto leverage unwind driven mainly by liquidations and ETF flows.

Each hypothesis must include:

- a label;
- direction;
- target product;
- mechanism chain;
- prior suggestion;
- predictions linked to observation IDs;
- falsifiers;
- rationale;
- source references;
- uncertainties.

The LLM is prohibited from supplying posterior probabilities, approvals, orders, position sizes, or tradeability decisions. The validator strips those fields even if they are present in the response.

Command:

```bash
scripts/rfa-hypotheses \
  --proposal hypotheses.json
```

The output says `validated_untrusted_proposal`. That phrase is deliberate: the proposal is structurally valid, but it has not yet been evaluated.

## 5. The Bayesian evaluator

`rfa-bayes` consumes the validated hypotheses and deterministic evidence.

For each hypothesis and observation, the evaluator uses a likelihood ratio:

```text
LR = P(observation | hypothesis) /
     P(observation | not hypothesis)
```

Posterior odds are updated from prior odds and the evidence likelihoods.

The first implementation is explicitly labeled `heuristic_bayesian`. It uses configured likelihood ratios and reliability shrinkage, and it does not pretend that those values are already fully calibrated.

The evaluator also prevents common evidence-counting errors. Price decline, negative close, abnormal return, and five-day persistence may all describe the same underlying move. The evaluator caps evidence by family so correlated price observations do not become artificial proof through multiplication.

The output contains:

- prior;
- posterior;
- belief shift;
- supporting observations;
- contradicting observations;
- evidence families used;
- winner;
- winner margin;
- calibration status;
- warnings;
- counterfactuals;
- value-of-information ranking;
- tradeability status.

Command:

```bash
scripts/rfa-bayes
```

The evaluator can identify a best-supported hypothesis. It cannot establish causal proof from a single observational event.

## 6. Counterfactuals and value of information

After updating beliefs, the evaluator asks what happens if an evidence family is removed.

Examples include:

- remove price evidence;
- remove volume evidence;
- remove options evidence;
- remove network evidence;
- treat the move as broad-market rather than event-specific.

If the winner disappears when one fragile evidence family is removed, the result is not robust and should remain contested or inconclusive.

The evaluator also ranks the next most valuable evidence to investigate. Possible high-value evidence includes:

- exchange-level versus market-wide price reaction;
- credit and stablecoin confirmation;
- liquidation concentration;
- ETF flows;
- official incident updates;
- proof-of-reserves snapshots;
- recovery or persistence over the next five sessions.

This turns the system into an iterative research loop instead of a one-shot prediction engine.

## 7. Human gate and action policy

The Bayesian result is not an order.

The initial action mapping is:

- low posterior or small winner margin: no tilt;
- moderate posterior: research note or paper-only review;
- high posterior but heuristic calibration: human review and paper-only status;
- calibrated high posterior with sufficient margin: eligible for a bounded paper tilt;
- contested case: request more evidence;
- missing or stale data: block inference.

Even a human-approved hypothesis must pass:

- transaction-cost gate;
- turnover cap;
- stale-data gate;
- compliance exclusions;
- volatility and drawdown kill switches;
- manual execution approval.

The current evaluator always emits `paper_only` and `human_review_required`. This is intentional and remains true until an out-of-sample promotion study validates the signal.

## 8. Profitability roadmap connection

Phase 2 does not replace the Phase 1 risk engine. It supplies bounded evidence to it.

The base portfolio remains the volatility-targeted and risk-budgeted allocation. Phase 2 can later qualify a small research tilt or block additional risk, but it cannot destabilize the core allocation merely because a headline sounds important.

The profitability promotion test is:

1. Compare against buy-and-hold and the Phase 1 risk-budget baseline.
2. Use chronological walk-forward periods.
3. Include spreads, slippage, commission, and turnover.
4. Measure return, volatility, Sharpe, drawdown, cost drag, turnover, and blocked-trade rate.
5. Report fold dispersion and uncertainty.
6. Require incremental value across more than one market regime.

A positive result in one Binance-like event is a useful research observation, not proof of a reusable trading edge.

## 9. Demonstration sequence

The recommended demonstration uses the replay fixture:

```bash
# 1. Create or select an rfa/1 context document.
cat context.json

# 2. Add only crypto signals known before the reaction window.
scripts/rfa-crypto-network \
  --input examples/crypto_network_binance_case.json \
  --in context.json \
  --asof 2026-10-29T20:20:00Z \
  --reaction-start 2026-10-29T20:20:00Z \
  > context-with-network-evidence.json

# 3. Add the LLM's structured competing hypotheses.
scripts/rfa-hypotheses \
  --in context-with-network-evidence.json \
  --proposal hypotheses.json \
  > context-with-hypotheses.json

# 4. Evaluate posterior beliefs and request next evidence.
scripts/rfa-bayes \
  --in context-with-hypotheses.json \
  > bayesian-evaluation.json

# 5. Continue through existing constraints, gate, and brief tools only
#    after the research result is accepted as paper-only evidence.
```

For a shell pipeline, the same sequence can be written as:

```bash
cat context.json \
  | scripts/rfa-crypto-network \
      --input examples/crypto_network_binance_case.json \
      --asof 2026-10-29T20:20:00Z \
      --reaction-start 2026-10-29T20:20:00Z \
  | scripts/rfa-hypotheses --proposal hypotheses.json \
  | scripts/rfa-bayes
```

The exact CLI invocation may use `--in` files when a command needs both a source file and the JSON stream; the governing principle remains one document in and one document out.

## 10. Closing

Phase 2 changes RFA from a collection of signals into an auditable research process.

The LLM contributes breadth: it can propose mechanisms, alternatives, and falsifiers from a rich context.

The Bayesian evaluator contributes discipline: it updates beliefs from explicit evidence, exposes contradictions, controls double counting, identifies fragile assumptions, and tells us what evidence to collect next.

The crypto-network plugin contributes optional early-warning context, but it remains a research source rather than a permanent crypto strategy.

The profitability roadmap determines whether any of these ideas deserve promotion. Until then, the system is allowed to say:

- supported for research;
- contested;
- insufficient evidence;
- inconclusive;
- paper only.

That restraint is part of the architecture, not a failure of the model.
