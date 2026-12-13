# Epic #2 — Vectorbt vs NautilusTrader execution-evidence boundary (research only)

> **Ported to main on 2026-12-13 (epic #72).** Written on the old
> `fix/epic538-vectorbt-source-close-553` branch. The runtime and engine pins
> below (CPython 3.13.5, NautilusTrader 1.231.0) are historical: main now pins
> NautilusTrader 2.0.0rc10 and CPython `>=3.13,<3.14` in `pyproject.toml`, which
> wins wherever this text differs. The research contracts still apply.

## Runtime and exact package versions

**One runtime:** **CPython 3.13.5 ONLY** (`==3.13.5`), replacing the intervening Python 3.12-only policy. The [#199 / draft PR #200] migration is reopened and must pass actual exact-head native CI before merging. **Pinned** `nautilus_trader==1.231.0` and `vectorbt==1.2.1`; do not use NautilusTrader 2.x prerelease or silently substitute a different simulator. Current isolated vectorbt code is [#207 / PR #208] and requires actual full executed native CI before merge.

## Separate roles, never a shared fill-truth claim

| Question | vectorbt 1.2.1 | NautilusTrader v1.231.0 | Independent truth required |
| --- | --- | --- | --- |
| Fast strategy factor/parameter ablations | Efficient vectorized target research and matched cash/fee sensitivity | Usually needlessly expensive for broad search | Predeclared splits, multiple-test correction, source-time reproducibility |
| Event/quote/order lifecycle | Modeled next-source-EOD target percent orders, **not** queue/venue event sequence | Native modeled event-driven submission, order/ACK/partial-fill/final-state signals | Actual quote/LOB clocks and original broker order/fee receipts |
| Native order output | `orders.records`: int64 `id,col,idx,side` and float64 `size,price,fees`; strict direct validation before using `idx` for session attribution (#207) | `ReportProvider.generate_order_fills_report`: one aggregate row per order, final `ts_last`; `generate_fills_report`: distinct individual execution events (#205) | Original broker/venue event IDs, executions, fees, settlement and custody (#26) |
| Session timing | Never credit a target before the next *observed* source bar. Input as-of source first-known still unverified | Each final order must match exact sourced EOD timestamp (#203); each individual event requires its own sourced clock before EOD PnL (#205) | Venue calendar, source revisions, actual decision vs quote vs receipt clocks (#25) |
| Costs and funding | Native vectorbt modeled fees/cash-sharing and turnover only; report comparison gap with canonical | Commission per modeled execution and self-financing owned-shares/cash, conservative same-time batch accounting | Real market depth, spreads, slippage, queue, order priority and settlement |
| Release/tradability | Never | Never | Separate signed human model, risk and security approval (#27) |

## Explicit research contracts

1. Any source price panel must be complete, positive, finite, strictly chronological and bound to each instrument's venue calendar. An ETF's XNYS session clock cannot be forced onto 24/7 spot BTC.
2. A decision after an EOD source first-available receipt **cannot** enter at that already-passed close. Next-source-bar *price-to-price observation* is not a broker fill. Build the label from the *same* first eligible sourced bar and complete subsequent observed sessions for candidate and baseline (#197/#194).
3. Every horizon-aligned event analog must have full observed, finite responses. An all-NaN synthetic matrix is **not** 0% return; a 5d analog does not establish a 21d forecast (#177).
4. Native vectorbt `id,col,idx,side` must be native integer data; numeric text, bool or fractional indices must be rejected. Size/price/fees require native finite floating evidence; no order ID collision or session/asset out of bounds (#207).
5. Nautilus v1 final-order reports aggregate fills and cannot attest intraday cash/position attribution by themselves. Individual fill event timestamps, quantities, fees and weighted prices must reconcile back to the final order and exact known sourced bar times; any unobserved intrabar clock is `INCONCLUSIVE`, not an assumed same-day EOD fill (#203/#205).
6. Any quantitative performance report needs matched net-of-cost out-of-sample baseline, paired folds, serial/event cluster adjustment, multiple-trial correction, source-vintage provenance, and explicit uncertainty. A positive model log score or native simulator NAV is not proven economic edge (#9/#11).
7. APIs and CLI must be **research-only by default**. Numeric risk screens and Pydantic schemas are necessary but not a human authorization or broker permission (#3/#6/#13/#27).

## CI and adversarial gate for every independently closable issue

- Exact `HEAD` commit SHA checked out by a GitHub Actions job with **nonempty runner identity and actual executed steps**, not a zero-step 3-second failure.
- CPython 3.13.5-only installation, full pytest on all tests, focused Ruff, installed `nautilus_trader==1.231.0` and `vectorbt==1.2.1` and actual native comparison tests (not `importorskip` or fabricated order records).
- Picky quant challenger tests timestamp microshifts, missing source versions, duplicate order/execution IDs, forged bool/string/NaN economics, partial fills, cash/funding and cost conservation, calendar DST/weekends/half-days, negative and illiquid scenarios.
- Squash merge one verified atomic PR at a time and independently close only its linked issue. Parent #2, #9/#10/#11 and P0 safety gates stay open. Source #25, broker #26 and human #27 require **external evidence**, not inferred from local fixture receipts.

**Current blocker:** GitHub Actions #196 jobs fail before runner allocation, runner field empty and `steps=[]`. No source-level review or focused local CPython 3.13.5 test can replace executed exact-head CPython 3.13.5 native CI. Until runners recover, keep unverified code in PRs, not in the production-research default branch.
