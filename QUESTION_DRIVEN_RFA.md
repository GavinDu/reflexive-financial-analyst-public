# Question-driven RFA

## Purpose

The question-driven layer reverses the normal RFA direction. Instead of starting from a market event and asking what it means, the user starts with a concern:

```text
user question
    -> intent and entity extraction
    -> competing hypotheses
    -> evidence requests and local source retrieval
    -> deterministic Bayesian verification
    -> concise conclusion and next evidence
```

This is an opt-in research layer. It does not place trades and does not silently convert a question into a portfolio action.

## Unix-style tools

### `rfa-question`

`rfa-question` reads an `rfa/1` document and one user question. It adds:

- `question.kind`;
- `question.entities` and proxy aliases;
- the case ID;
- horizon and assumptions;
- evidence requests;
- competing hypotheses, including a required null/transient hypothesis;
- locally matched Drive NewsDB events when available.

Example:

```bash
printf '%s\n' '{"schema":"rfa/1"}' \
  | scripts/rfa-question \
      --question "Is the AI concern still there?" \
  | scripts/rfa-answer
```

### `rfa-answer`

`rfa-answer` converts locally retrieved news and scenario evidence into the existing RFA evidence contract, calls the deterministic Bayesian evaluator, and adds an `answer` section with:

- headline conclusion;
- Bayesian winner and status;
- posterior and margin;
- confidence label;
- source coverage;
- next evidence to fetch;
- paper-only and human-review caveats.

The answer stage never treats an LLM or a headline as proof.

## Three supported question patterns

### Asset-driver outlook

Example:

```text
Why do gold and SPX go up a lot in the future market?
```

The tool extracts `IAU/GLD` as the gold proxy and `SPX/SPY` as the equity-index pair. It requests rates, inflation expectations, dollar, liquidity, credit, earnings breadth, valuation, and price evidence.

It compares:

1. Macro/liquidity-supported upside.
2. Temporary or already-priced-in strength.
3. Different mechanisms for gold and equities.

### Theme-risk question

Example:

```text
Is the AI concern still there?
```

The entity group is `AI`, `NVDA`, `MSFT`, `GOOGL`, `QQQ`, and `SMH`. It requests valuation, competition, capex, margins, guidance, sector breadth, concentration, flows, and options evidence.

It compares:

1. Persistent AI valuation/concentration risk.
2. Transient concern with continuing fundamental validation.
3. Selective AI risk without a broad market threat.

### Crash scenario question

Example:

```text
If the market crashes, what will happen for the current holdings of BTC, gold, and SPX?
```

The tool loads the current `book` when present, maps gold to `IAU`, maps SPX to the tradable `SPY` proxy, and preserves `BTC-USD` as the Bitcoin proxy. It does not claim that an SPX position exists if it is absent from the book.

It compares:

1. Strong transmission to BTC and SPX with relatively defensive gold behavior.
2. Short-lived liquidation followed by recovery.
3. Asset-specific behavior driven by crypto leverage, equity earnings, or gold real yields.

The default scenario observations are labeled `scenario-assumption:*`. They are not historical facts and must be replaced with calibrated stress data before any paper reallocation study.

## Source boundary

The first implementation retrieves matching news from the local canonical `NewsDB`. It does not scrape the web, invent current prices, or call a market API from inside the RFA core.

Evidence requests explicitly identify missing sources:

- point-in-time prices and returns;
- rates, inflation, dollar, liquidity, and credit;
- fundamentals and earnings breadth;
- market structure, flows, and options;
- current holdings and proxy mapping;
- scenario assumptions.

External providers can be added as separate read-only adapters that populate the same evidence contract. The Bayesian evaluator remains provider-independent.

## Confidence and action boundary

A question answer is considered low confidence when:

- the winner margin is small;
- the status is inconclusive;
- only one evidence family is present;
- scenario assumptions replace observed data;
- price truth or macro evidence is missing.

The current action output remains:

```json
{
  "tradeability": {
    "status": "paper_only",
    "reason_codes": ["heuristic_bayesian", "human_review_required"],
    "max_tilt": 0.05
  }
}
```

## Recommended next phase

For production-quality question answering, add read-only evidence adapters for:

1. Historical and current prices with event-time alignment.
2. FRED and market-implied rates/inflation data.
3. Earnings, valuation, and guidance data.
4. ETF flows, futures positioning, options skew, and breadth.
5. On-chain and exchange-network data for crypto questions.
6. Portfolio price snapshots and exposure decomposition.

Every adapter should provide source timestamp, availability timestamp, provenance, reliability, and a reproducible observation ID. The `rfa-bayes` stage should receive only evidence available at the decision timestamp.
