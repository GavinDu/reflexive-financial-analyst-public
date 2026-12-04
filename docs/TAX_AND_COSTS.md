# Taxes and costs in RFA

Every trade has two prices: what the market charges (spread, commission) and what
the tax code charges. RFA now prices both before it allocates and again before
it lets a proposal through the gate.

## Pipeline

```
rfa-book | rfa-policy | rfa-regime | rfa-scenarios | rfa-strategic \
  | rfa-tax --mode prepare      # per-asset buy/sell cost vectors, marginal rates, assumptions
  | rfa-allocate                # CVaR LP with asymmetric costs: selling pays the tax, buying does not
  | rfa-constrain \
  | rfa-tax --mode evaluate     # exact tax on the actual trades (lot selection, wash sales)
  | rfa-gate | rfa-brief
```

Both modes take `--profile portfolio/tax_profile.yaml`, `--lots portfolio/lots.csv`, and optionally
`--law-dir`. Without a `tax` section the allocator and gate behave exactly as before.

## Where things live

| What | File |
|---|---|
| Law parameters by year, with provenance (`fetched` / `statutory_not_fetched` / `assumed`) | `data/tax/law/<year>.yaml` |
| You: residence, wages, filing status, deductions, YTD gains, entities | `portfolio/tax_profile.yaml` |
| Tax lots (quantity, cost per unit, acquisition date) | `portfolio/lots.csv` |
| Engine (federal, NIIT, payroll, SE, QBI, NJ) | `rfa/tax/engine.py` |
| Lots, holding periods, lot selection, wash sales | `rfa/tax/lots.py` |
| Asset tax character and trading costs | `rfa/tax/costs.py` |
| Planned/active entities | `rfa/tax/planning.py` |

A new tax year is a new YAML file; no code changes. If the requested year has no file the
latest earlier one is used and flagged.

## Principles

1. **Incremental, not average.** Tax on a decision is `tax(base + decision) - tax(base)`, so your
   salary stack decides the rate on each new dollar. Marginal rates are reported per income kind.
2. **Character matters.** Short-term gains are ordinary income; long-term gains are 0/15/20%;
   gold trusts like IAU are collectibles (max 28%); Treasury interest is NJ-exempt; crypto is property.
3. **NJ is different.** No long-term preference, no capital-loss carryover, losses net only within a category,
   no standard deduction.
4. **Fail closed.** Unknown cost basis is treated as zero basis (everything is gain); an unknown
   acquisition date is short-term. These are listed under "Inputs to confirm" until you fill them in.
5. **Selling is taxed, buying is not.** The allocator charges the sale tax only on the sold amount
   (`cost_sell` in `cvar_allocate`). It prices a full-position sale, so partial sales are slightly overstated.
6. **Edge must beat cost.** The gate blocks a trade with `edge_below_cost_after_tax` when expected
   benefit < `gate.min_benefit_to_cost` (default 2.0) times total tax plus trading cost, unless the book is
   over its CVaR budget (risk-driven trades are exempt). Wash-sale and unknown-basis conditions appear as `info_*` reasons.

## Planned LLC

`entities:` in the profile. While `status: planned`, the brief shows what profit levels would add in tax
(illustrative levels unless you set `projected_net_profit_levels`). Set `status: active`, a `start` date, and
`annual_net_profit` and the profit joins the base so every marginal rate and trade cost reflects it.
Modelled: single-member LLC / sole proprietorship (Schedule C): self-employment tax with the W-2 Social Security
wage-base interaction, Additional Medicare, §199A QBI (SSTB assumed unless you say otherwise), NJ ordinary tax.
Not modelled: S-corp salary/distribution split, multi-member LLCs, other states, retirement-plan deductions for the business.
NJ BAIT does not apply to single-member LLCs and sole proprietors.

## Known limits

- Estimates for planning, not tax advice or return preparation. No AMT, no state other than NJ,
  no estimated-payment penalties, no phase-outs besides those listed in the law file.
- NJ 2026 rate schedule is assumed equal to 2025; the crypto wash-sale exemption and the $3,000 loss limit are
  flagged unverified in the law file.
- Hold drag (expense ratios, distribution tax) is reported but not yet subtracted from allocator returns.
- Tax-loss harvesting is flagged (wash sale) but not yet proposed automatically.
