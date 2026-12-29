# Multi-portfolio, multi-asset, multi-horizon proposal: review and audit (2026-12-28)

This reviews the proposal "RFA multi-horizon allocation architecture" against the code on main
(ee60fba) and against a simulation on real prices. It follows the proposal's own first step:
audit ARC-01 to ARC-18, mark each implemented, partial or missing with evidence, and open issues
only for what is missing.

## 1. Where the proposal is right

- **Owns / believes / recommends are separate.** The code already works this way: `rfa.book`
  (owns), the research stack and `strategic.mu` (believes), `rfa.allocate` to `rfa.gate` and
  `rfa.orders` (recommends, never trades). Keep it.
- **One shared allocator, not one per horizon or asset class.** `reflexive.research.allocator`
  is the only optimizer and `ARCHITECTURE.md` forbids a second one.
- **Three eligibility levels** (research, portfolio, implementation) and **no silent fallback.**
  The fail-closed rules for books, quotes and tax lots already follow the second; the first is
  missing and is the most useful new idea here.
- **Target weights are not trades.** `rfa.orders` builds paper ladders from a gated target and
  can never submit.
- **Each horizon must prove its value over the simpler one.** This is the rule that matters most,
  and section 3 applies it before anything is built.

## 2. Challenges

1. **Four horizon engines should not be built now.** No strategy has passed on real data (12 of
   12 real-price checks were discarded on 2026-12-24), and the news archive covers about a year,
   too short for the 252-day hold-out. Monthly and weekly tilts would have nothing validated to
   carry. Build the horizon *mechanism* (authority, lineage, conflict rules) on the allocator that
   exists, and let a horizon switch on only when evidence for it passes.
2. **"Govern" is mostly already there; don't write a new engine.** The strategic mix is
   `target_weights`, the delegated range is `target_band`, a view is `mu`, and since #169
   `target_pull` makes a view move a weight in proportion. Horizons become nested authority bands
   (yearly band ⊃ quarterly ⊃ monthly ⊃ weekly) and tilts that each carry their evidence lineage,
   added once per underlying signal. The LP stays one LP.
3. **Not a weighted sum of five λ terms.** λ-weighted risk, tail risk, turnover and tax in one
   objective brings back arbitrary tuning and makes results depend on scale choices nobody can
   defend. Keep risk as hard budgets (the CVaR limit is already one), keep cost and tax as costs,
   and use `target_pull` for distance from the plan.
4. **Units across horizons are a real gap the proposal misses.** Expected returns are yearly in
   `rfa-allocate` and monthly in the daily report, while trading cost and tax are one-time. #171
   showed the same `target_pull` pulls twelve times weaker in the daily report. Every horizon
   decision needs a declared holding period so one-time costs are spread over it before they are
   compared with a return.
5. **Multi-investor is over-scope.** This is one investor's paper tool. Model one investor with
   several accounts and portfolios; leave multi-tenant out.
6. **"All assets" should mean what is held or planned.** The working mix spans four families
   (equity fund, bond fund, gold fund, bitcoin) and that already exposes calendar problems:
   bitcoin trades every day, the funds on exchange days. Private assets and derivatives stay
   research-only until someone holds one.
7. **Consolidation exists; account-level implementation does not.** `rfa.book.combine_accounts`
   adds accounts into one position per ticker and keeps `account_positions`, so the consolidated
   view is there. What is missing is the reverse: deciding which account makes a trade (taxable
   vs retirement), so the LP's averaged sale tax is not applied to an account that pays none.

## 3. Evidence: does reviewing more often pay?

`rebal/rebal_sim.py` (in the simulation workspace, not this repository) runs one fixed mix on the
same daily Yahoo prices (2014-09-17 to 2026-12-24, 3,087 days), the same costs (funds 5 bp,
bitcoin 50 bp one way) and 14 policies: never, calendar weekly / monthly / quarterly / yearly, and
2, 5 or 10-point bands checked weekly, monthly or quarterly.

| Mix | Yearly review | Weekly review | Spread across rebalancing policies | Cost a year |
|---|---:|---:|---:|---:|
| VT 45 / BND 43 / GLD 10 / BTC 2 | 9.2% a year | 7.7% | 7.7 to 9.2% | 1 to 6 bp |
| VT 50 / BND 40 / GLD 10 (no bitcoin) | 6.5% | 6.6% | 6.5 to 6.7% | 0.2 to 2.7 bp |

Volatility, worst fall and the 5% monthly shortfall were nearly the same for every rebalancing
policy. With bitcoin, the gap comes from letting bitcoin run between reviews, not from costs;
without it, frequency makes no difference. So for this book a weekly or monthly horizon can only
earn its place through views that pass the evidence gate, never through rebalancing alone, and
the default should be a yearly review with a band check.

## 4. Audit: ARC-01 to ARC-18

| ID | Status | Evidence on main | What is missing |
|---|---|---|---|
| ARC-01 hierarchy | partial | `HoldingPosition.account_id`; `rfa.book` keeps `account_positions` | portfolio and model-portfolio entities; one investor is enough |
| ARC-02 consolidated exposure | partial | `rfa.book.combine_accounts` | look-through of funds; asset-class / currency exposure |
| ARC-03 instrument model | missing | instrument IDs are bare symbols (`data_loader.providers.schema._instrument`); `VenueCalendar` maps instrument to venue | an instrument profile record: family, currency, calendar, valuation, liquidity |
| ARC-04 eligibility levels | missing | — | research / portfolio / implementation levels, enforced in `rfa.allocate` and `rfa.orders` |
| ARC-05 balanced policy | partial | policy file: `es_budget`, hard limits, `target_*`, `turnover_cap` | income and liquidity needs as explicit constraints |
| ARC-06 strategic allocation | partial | `target_weights`, `target_band`, `target_pull` | a recorded yearly decision that sets them |
| ARC-07 quarterly | missing | — | gated behind section 3's rule |
| ARC-08 monthly | missing | — | gated |
| ARC-09 weekly | missing | — | gated |
| ARC-10 aggregator | partial | `target_pull` turns a view into a proportional move inside one band | nested authority bands; tilt lineage and de-duplication |
| ARC-11 risk engine | partial | CVaR budget in the LP; `final_target_risk` | account- and investor-level risk |
| ARC-12 rebalancing simulator | partial | `reflexive.research.backtest`; `rebal_sim.py` outside the repo | the simulator as a research module with matched periods |
| ARC-13 cost-aware optimization | implemented | trading cost, sale tax and blocked sales in the LP (`reflexive.research.allocator`) | per-horizon cost spreading (challenge 4) |
| ARC-14 implementation planning | partial | `rfa.orders` paper ladders, `rfa.execution_gate` | which account trades |
| ARC-15 evidence lineage | partial | `reflexive.research.replay.record_bundle`, run manifests | lineage on each tilt |
| ARC-16 approval governance | implemented | `reflexive.research.approvals`, `rfa.gate` (`independent_approval_required`) | — |
| ARC-17 outcome attribution | partial | `reflexive.bayes.ledger.score_portfolio_forecasts`, paper ledger | per-decision counterfactual |
| ARC-18 data quality | implemented | quote age limits, TBD-as-unknown books, point-in-time vintages, `PriceBar.first_usable_at` | eligibility tied to data quality (with ARC-04) |

## 5. Revised order of work

1. **Instrument profiles and eligibility levels** (ARC-03, ARC-04, part of ARC-18). A new
   `instrument_profile` data-contract record and enforcement in `rfa.allocate`: an asset that is
   not portfolio-eligible cannot be bought or optimized.
2. **Account-aware implementation** (ARC-01, ARC-14): which account trades, with that account's
   tax and restrictions.
3. **Rebalancing simulator in the research stack** (ARC-12), on the canonical backtest engine.
4. **Holding period per decision** (challenge 4): spread one-time costs over it.
5. **Horizon authority as nested bands with tilt lineage** (ARC-07 to ARC-10), switched on per
   horizon only when that horizon passes the evidence gate against the simpler one.

Investor-level multi-tenancy, private-asset and derivative optimization, and order-book
simulation stay out of scope.
