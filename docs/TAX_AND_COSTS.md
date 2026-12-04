# Tax and transaction-cost layer

The RFA tax layer is a planning-only, paper-allocation control. It does not provide tax advice and does not submit orders.

## Pipeline placement

```text
rfa-book
  -> rfa-policy
  -> rfa-regime
  -> rfa-scenarios
  -> rfa-strategic
  -> rfa-tax --mode prepare
  -> rfa-allocate
  -> rfa-constrain
  -> rfa-tax --mode evaluate
  -> rfa-gate
  -> rfa-brief
```

`prepare` loads the versioned law file, tax profile, and tax lots. It adds `tax_costs.asset_rates` and blocks taxable sales when basis or acquisition dates are missing. `evaluate` prices the candidate proposal's hypothetical sales and trading costs before the gate.

## Inputs

- `portfolio/tax_profile.yaml`: filing-status, jurisdiction, income, LLC, and other planning assumptions.
- `portfolio/lots.csv`: one row per tax lot with ticker, quantity, cost basis per unit, acquisition date, and account.
- `portfolio/tax_law/YYYY.yaml`: versioned rates and source/verification notes. Adding a new year is a new data file, not a code change.

The repository defaults intentionally contain unconfirmed items. The allocator may buy, but it will not sell a ticker in `sell_blocked_tickers` until required lot inputs are completed.

## Allocator behavior

The CVaR LP has sell variables in addition to weight, turnover, and tail-loss variables:

```text
sell_i >= previous_weight_i - new_weight_i
```

Tax costs are charged against `sell_i`, not against purchases. Existing constraint rows are zero-padded for the new variables. A blocked ticker has `sell_i = 0`.

## Gate behavior

For a candidate proposal, the evaluation records estimated tax, trading cost, all-in cost, and blocked sales. The gate blocks a trade when expected benefit is below `2 * all_in_cost`. A proposal marked as required to repair a risk-budget violation may be exempt from that benefit hurdle, but it remains subject to ES, turnover, hard constraints, and human review.

All outputs remain paper-only. Rates and legal classifications must be independently verified before use for a real tax decision.
