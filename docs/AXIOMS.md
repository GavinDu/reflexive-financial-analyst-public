# Axioms: the foundation RFA builds on

An **axiom** is a deterministic rule RFA commits to. It is not re-estimated from data each day, and no
statistical estimate can override it. Everything else is built on top.

| Tier | Examples | Can act alone? | Learned from data? |
|---|---|---|---|
| Axioms | CVaR budget, weight caps, paper-only, tax/cost pricing, edge-over-cost | Yes | No |
| Soft rules | signals, regime odds, expected returns, news-impact estimates | No: may tilt or size inside the axioms | Yes |
| Candidates | hypotheses, shadow strategies | No | Yes |

Soft evidence can **trigger a review** of an axiom (that is what a kill condition is), never override one.

## Files

- `data/axioms/axioms.yaml`: the registry. Every axiom declares `evidence_class`, `mechanism`, `source`,
  `priority`, `severity`, `review_by`, and (for strategies) `rule` and `kill_condition`.
- `data/axioms/ledger.yaml`: append-only promotion history plus the minimum days per stage (policy; edit and review).
- `rfa/axioms.py`: validator, checks, and the `rfa-axioms` stage.

Limits (es_budget, weight caps, cash floor, turnover cap) are **not** copied into the registry. A check reads them
from policy, so there is one place to change a number.

The edge-over-cost, costs-priced and tax-law-current checks read `tax_costs`, the section that `rfa-tax` writes. Edge
over cost uses the same measure as the gate: the improvement over today's holdings, waived for a trade that brings
the loss budget or the target mix back in line (`rfa/trade_case.py`).

## Pipeline position

```
... | rfa-allocate | rfa-constrain | rfa-tax --mode evaluate | rfa-axioms | rfa-gate | rfa-brief
```

`rfa-constrain` enforces; `rfa-axioms` independently verifies the final proposal (defence in depth). The gate is
advisory only (`act` is always false). Axioms can only add reasons to it: `axiom_violation:<id>` for a blocking
(or unknown-severity) violation, `axioms_invalid` if the registry fails validation, and `malformed_axioms` for a
malformed section. Warn-level findings are listed in `gate.axiom_warnings`, not in the reason codes. A clean
axioms section never clears another gate reason, and with no `axioms` section the gate behaves as before.
`scripts/rfa-axioms --validate-only` exits 1 on registry errors (usable in CI).

## What may be an axiom, and when

| evidence_class | Meaning | Becomes binding |
|---|---|---|
| theorem, identity, legal, policy | holds by construction, by law, or because you chose it | active on day one (constraints only) |
| empirical_robust | documented across markets/periods | only via ledger: shadow -> probation -> active |
| empirical_fragile | documented but decay-prone | capped at probation, never active |

Every strategy axiom, whatever its class, must climb the ledger. Rules enforced by the validator:

1. Allowed moves: none -> shadow -> probation -> active; any -> retired; probation/active -> shadow (demotion).
2. Promotion needs written `evidence` (a pre-registered test result, not a backtest you tuned) and the minimum days in the prior stage.
3. The registry status must equal where the ledger ends.
4. A strategy axiom needs a `rule` and a `kill_condition`.
5. **Sunset:** a strategy axiom past its `review_by` stops binding (constraint axioms keep binding and warn).
6. Promote slowly, demote fast.

## Seed set

Binding now (11): full investment, long-only, CVaR budget, weight cap, cash floor, turnover cap, paper-only,
edge-over-cost, costs-priced, tax-law-current (warn), no-arbitrage (declared, not yet enforced: it is meant as a filter
in the news truth-discovery stage).
Candidates, **not binding** (2): S-TREND-FILTER (10-month moving-average rule, Faber 2007; Moskowitz-Ooi-Pedersen 2012)
and S-LT-HOLD-TAX (defer discretionary sales until long-term status). Both are shadow with no results yet.

## Not built yet

Signal engines for strategy axioms (a shadow strategy is listed but not simulated), axiom-conflict detection between
strategy rules, and automatic ledger events from the test harness.
