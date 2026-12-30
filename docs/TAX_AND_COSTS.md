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

`prepare` loads the tax rates, the tax profile and the tax lots. It works out what selling each holding costs in tax and blocks sales whose lots are incomplete. `evaluate` prices the proposed sales, lot by lot, before the gate.

There is one tax path: `rfa.tax.prepare` and `rfa.tax.evaluate`, which write `tax_costs`. The gate, the axioms and the brief all read that section.

## Inputs

These files are yours and never belong in this public repository. The tools look in the folder named by `RFA_PORTFOLIO_DIR`, or in `portfolio/` when that is not set. Git ignores `portfolio/`. To start, copy the made-up sample files from `examples/portfolio/` and replace what is in them.

- `holdings.csv`: one row for each holding in each account.
- `portfolio.yaml`: the wider balance sheet and, if you want one, the target mix (below).
- `lots.csv`: one row per tax lot, with the header `ticker,quantity,cost_basis_per_unit,acquired_at,account,tax_character`.
- `tax_profile.yaml`: filing status, state, income and other planning assumptions.
- `tax_law/YYYY.yaml`: rates for the year, with source and verification notes. A new year is a new file, not a code change.

`rfa-tax --mode prepare --rates engine` works the rates out from the tax profile instead of reading `tax_law/`. It runs the full tax engine (`rfa/tax/engine.py`, federal and New Jersey, law in `data/tax/law/`) and takes the rate on the next dollar of each kind of gain. It refuses other states and lists every input it had to assume.

## Tax on a sale

Tax falls on the gain, not on the whole sale.

- A lot held for more than a year gets the long-term rate, or the collectibles rate for gold funds. Other lots get the ordinary rate. A `by_ticker` rate in the law file covers both.
- A sale takes the least-taxed lots first.
- A loss is reported as `loss_not_counted` and never lowers the bill. Whether it can be used depends on the year's other gains and on purchases within 30 days.
- Lots with `tax_character` `tax_advantaged` (an IRA or a 401(k)) are sold without tax. The allocator still sees one position for each ticker; paper orders pick the account (below).
- When a ticker has no complete lots, or its lots don't add up to the shares held, its sales are blocked.
- When the share count, the value or the decision date is unknown, the full rate is charged on the whole sale, as if the shares had cost nothing. `inputs_to_confirm` says so.

`tax_costs.asset_rates` is the tax on one dollar of sale, averaged over selling the whole holding. Because the least-taxed lots go first, that is never too low for a smaller sale. `evaluate` then prices the exact sale from `tax_costs.sale_lots`.

## One position for each ticker

`rfa-book` adds up the accounts that hold a ticker, so every later stage sees one position. `book.account_positions` keeps the row of each account. If a quantity or value is unknown in one account, the total is unknown.

## Which account trades (optional)

- Without `accounts` in the policy, paper orders are made exactly as before.
- The policy's `accounts` names each account in order. Each account needs `tax` (`taxable` or `sheltered`). Optional ticker lists are `no_sell` (cannot sell), `no_buy` (cannot buy) and `allowed` (may buy only these; sales are not limited). `CASH` and repeated tickers are refused.

  ```yaml
  accounts:
    taxable: {tax: taxable}
    ira: {tax: sheltered, allowed: [FUND_A, FUND_B], no_sell: [FUND_C]}
  ```
- `rfa-tax --mode prepare` adds `account` and `sheltered` to each lot in `sale_lots`.
- A sale uses the least-tax lots in the order priced by `evaluate`, but only in accounts allowed to sell. If an account limit makes the tax higher, the sale is not placed (`account_limit_raises_tax`). If those accounts do not hold enough, the reason is `not_enough_in_accounts_allowed_to_sell`.
- A sale or purchase with nothing placed goes into `blocked`, making the paper plan invalid: the book must not end at a mix the risk gate never checked. A leftover split-trade piece below `min_trade_notional` (`piece_below_min_trade`) or one lot is listed only in `account_unplaced` and does not stop the plan.
- Wash sales: if any account bought the ticker within 30 days (a lot acquired in that window), lots sold at a loss go after tax-free lots and the trade is flagged `wash_sale`. This applies only to assets subject to the wash-sale rule, not bitcoin. Only the ticker itself is checked: no similar funds, and no sales or purchases no longer in the lots file.
- Purchases use only cash already in that account, never sale proceeds; cash is never moved between accounts. The cash floor and budget still apply to the whole portfolio. Every open buy is taken off every account's cash because an open order does not name its account. Assets fewer accounts may buy go first, then accounts in policy order.
- Each order is in one account: it has `account`, its id includes it, and the brief names it. `order_plan.account_trades` lists dollars per account; `order_plan.account_unplaced` lists what could not be placed and why.
- The plan stops with a reason if an account is unknown (`unknown_account`), a lot has no account (`lot_without_account`), a lot's `sheltered` disagrees with its account's `tax` (`account_tax_mismatch`), or account rows do not add up to the book, including cash (`account_rows_do_not_add_up`).
- With instrument profiles, paper orders skip assets below the `implementation` level (`instrument_below_implementation`).

## Target mix

Without a target mix the strategic prior is only today's holdings, and nothing pulls the portfolio toward a plan. You set the mix and the band in the policy file; neither has a default:

```yaml
allocation:
  target_weights: {FUND_A: 0.60, FUND_B: 0.30, CASH: 0.10}
  target_band: 0.05
```

- Every held ticker must be listed. A weight of 0 means "sell it".
- A listed ticker that isn't held yet gets an empty position, so it can be bought. The scenarios need a column for it, after the held tickers.
- Inside the bands nothing has to trade. Outside them the allocator takes the cheapest trade back to the edge of the band.
- If the mix can't be reached, the reason is given: `invalid_target_mix`, `target_mix_breaks_hard_limits`, `target_mix_needs_a_blocked_sale` or `target_mix_needs_more_turnover`.

### Pull toward the mix (optional)

On its own the band is all-or-nothing. Any view worth more than the trading cost takes a fund to the edge of its band: a view of 0.25% a year moves it as far as one of 5%. With no view at all, every mix inside the bands scores the same, so the result is whichever corner the solver reaches first. `target_pull` makes the answer graded:

```yaml
allocation:
  target_weights: {FUND_A: 0.60, FUND_B: 0.30, CASH: 0.10}
  target_band: 0.05
  target_pull: 0.02
```

- It is a charge for being away from the target, in expected return a year, like `mu`. Each side of the band is split into five steps. The first step is free (drift there never pays for a trade). Each later step costs more, up to `target_pull` at the edge.
- A view moves a fund out until the next step costs more than the view is worth. So a view of half the pull goes about half way, and a view equal to the pull reaches the edge.
- With no view, the weights end up within one step (a fifth of the band) of the target.
- It needs `target_weights` and `target_band`. Without it, the band works as above. `target_pull` must be a number above 0 and at most 1; anything else is rejected, and it needs `target_weights`.

The daily report reads `target_weights`, `target_band` and `target_pull` from the top level of `portfolio.yaml`. Its expected returns are monthly, so it divides `target_pull` by 12. A month of pull then has to beat a one-time trading cost, so the same setting pulls less hard there than in `rfa-allocate`. As in `rfa-allocate`, `target_pull` must be a number above 0 and at most 1 and needs `target_weights`; anything else stops the daily proposal with an error naming `target_pull`.

## Instrument eligibility (optional)

A document may carry `instruments`: for each ticker, an `InstrumentProfile` (see [DATA_PROVIDERS.md](DATA_PROVIDERS.md)). Without it nothing changes. With it:

- The shared profile check lives in `rfa/eligibility.py` and is used by both `rfa-allocate` and `rfa-constrain`.
- Every asset except `CASH` needs a valid profile for itself, or the proposal stops with `missing_instrument_profile` or `invalid_instrument_profiles`.
- A profile whose `valid_from` is after the document's `asof` is not in force yet: the proposal is `not_ready` with `instrument_profile_not_in_force_yet`. Without an `asof`, this check is skipped. An `asof` without a time zone is read as UTC; an unreadable `asof` gives `invalid_instrument_profiles`.
- A `research` asset can't be sized from its data, so it stays at today's weight: neither bought nor sold. The proposal lists it under `research_only_held`. The Rust core holds it there by narrowing its bounds with the same `narrow_bounds` used for the target mix.
- If the other limits cannot add up to 100% with that weight fixed, the proposal is `infeasible` with `limits_need_a_research_only_asset_to_move`. For example, a floor on another asset may leave too little room, or caps may leave too much.
- `rfa-constrain` blocks any plan that changes a research-only asset's weight, with `research_only_position_modified`.
- An instrument with locked liquidity must be research-only.
- `portfolio` and `implementation` assets are allocated as before. Paper orders trade only `implementation` assets.

## Cash interest

Expected returns (`mu`) are measured over the interest that cash earns. So `CASH` is always 0 there, and a fund's figure is what it adds over cash. In the daily forecast of the portfolio's return, cash earns a stated monthly rate; the ledger keeps that rate, and scoring counts the same one.

## Allocator behavior

The CVaR LP has sell variables in addition to weight, turnover, and tail-loss variables:

```text
sell_i >= previous_weight_i - new_weight_i
```

Tax costs are charged against `sell_i`, not against purchases. Existing constraint rows are zero-padded for the new variables. A blocked ticker has `sell_i = 0`.

## Gate behavior

For a candidate proposal, the evaluation records estimated tax, trading cost, all-in cost and blocked sales. The gate blocks a trade whose benefit is below `2 * all_in_cost`.

The benefit is the improvement over today's holdings: expected return times the change in weights (`gate.expected_improvement`). The level of return the portfolio already has is not a benefit of the trade. The gate works the improvement out from the strategic stage and refuses a stated figure that differs.

Two kinds of trade are needed whatever they earn, so this comparison is waived for them (`gate.cost_hurdle_waived_for`):

- `tail_loss_over_budget`: today's holdings lose more in the bad scenarios than `es_budget`, and the proposal is back inside it.
- `outside_target_mix`: today's holdings are outside the target mix's bands, and the proposal is inside them.

The gate works both out itself. A `risk_budget_repair` flag on the proposal waives nothing. Every other check still holds, including the loss budget, turnover, hard limits and human review.

The final risk check has no tolerance. The allocator therefore solves a hair inside the loss budget and the turnover cap, removes the solver's rounding noise from the weights, and works out every figure from those final weights.

All outputs remain paper-only. Rates and legal classifications must be independently verified before use for a real tax decision.
