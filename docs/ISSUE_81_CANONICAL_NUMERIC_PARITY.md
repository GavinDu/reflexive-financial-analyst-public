# Epic #2 atomic #81 — strict canonical backtest numerical source contract

## Reproduced model-divergence risk

The canonical self-financing `backtest_from_returns` checked
`np.isfinite(cost_bps)` without a strict type. Python/NumPy
interpreted boolean `True` as one basis point, and `risk_free=True`
as 100% annual income. The internal model called
`DataFrame.to_numpy(dtype=float)` on target and return evidence,
silently converting string/object or boolean source panels to
numbers. The public `backtest(close,weights)` also allowed coercive
price data before `pct_change`.

Native pinned vectorbt/NautilusTrader adapters already had stricter
typed numerical contracts. A canonical baseline evaluated with a
different hidden input interpretation undermines tri-engine divergence
analysis even when all cash/fee arithmetic seems consistent.

## Scoped change

The canonical lower-level model now validates explicitly typed,
finite Python numeric cost/borrow/risk-free parameters, rejecting
bool, coercive strings, NaN/Infinity and overflow. Modeled commission
cost is bounded 0..1,000 bps, matching both optional native adapters;
existing risk-free [-100%, +1000% annual] and nonnegative borrow
bounds otherwise remain unchanged (they are assumptions, not claims of
normal market levels). All return and target panels must carry genuine
typed numeric Pandas columns, not bool or object strings. The public
next-close interface checks prices and actual asset-weight columns
before conversion and keeps deliberately ignored underscore metadata
fields untouched. The model preserves the existing source clock:
signal derived at close t is first filled at the *next* observed close,
incurs fees then, and earns no return before that fill.

Direct lower-level/public API, fee, cost-clock, source nonmutation and
metadata-parity tests are independently executable with Python 3.12.
NautilusTrader provides an event-driven model check; vectorbt supplies
a separate vectorized candidate comparison, both pinned in CI.

## Principal quant caveats / later work

Numeric type integrity does **not** attest original source prices or
training cutoff, native matching-engine fill/fee timing, partial fill,
liquidity impact or proper ETF/BTC 24/7 calendar annualization.
The canonical `risk_free` and Sharpe annualization use 252 modeled
sessions; extending this to mixed 24/7 BTC versus ETF requires a
separately explicit calendar/funding contract. Untrusted historical
source data, original vendor vintage #25, original broker cash/fee
receipts #26, independent risk/security go/no-go #27 and paired
after-cost OOS economic proof #9 remain unfulfilled. Parent #8/#9/#10
and Epic #2 stay OPEN. No broker/live/paper-risk submission code.
