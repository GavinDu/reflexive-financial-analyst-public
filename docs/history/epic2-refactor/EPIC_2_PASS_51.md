# EPIC #2 P51 — NautilusTrader public event-backtest and timezone ledger reconciliation

Python 3.12 ONLY. Scope Epic #2 issues #8/#9/#10/#12.

## Principal picky quant-architect finding

The pinned Nautilus v1 adapter converted fills to UTC-naive daily session
indices before mark-to-market, but did not normalize the original
timezone-aware daily close frame to the same sessions. The resulting
`close.reindex(eq_idx)` could create NaN marks, silently reduce position
valuation to zero under `DataFrame.sum(skipna=True)`, and return an index
that did not match original close or benchmark indices. This can make
the comparator appear innocuous or wrong even with original CSV inputs.
It also permitted unrealized negative cash in an unverified MARGIN
simulation while claiming long-only, no-borrow modeled screening.
Public `rfa-backtest` exposed VectorBT but had no Nautilus mode,
despite the internal native adapter and Python 3.12 CI.

## P51 implemented and testable

- Preserve source close/index for all arithmetic and report outputs but
  normalize *session keys* to UTC-naive once to reconcile the raw
  Nautilus nanosecond fill events; reject duplicate UTC session dates,
  unknown markets, off-calendar fills, nonfinite marks, negative cash
  and exhausted NAV rather than ignoring NaN position values.
- `rfa-backtest --engine nautilus` replays explicitly supplied EOD
  target weights only, dispatches to the pinned stable v1 native adapter
  and compares matched-session realized modeled return/NAV to canonical
  conservative RFA. Strategy-based in-sample workflow cannot be
  relabeled as event-driven walk-forward. Native statistics exported as
  JSON-compatible values; source data files and engine mode bound to
  the reproducibility manifest.
- `nautilus_comparison` reports measured max/mean session return gap,
  terminal NAV difference and aggregate modeled-order fidelity with
  explicit `parity_certified=false`,
  `fill_quality_attested=false`,
  `broker_execution_allowed=false`,
  `promotion_authorized=false`.
- Add UTC-aware fill/close deterministic small-NAV test,
  overfunded-margin refusal and duplicate-session negative tests to
  default CI. Add native Python vs CLI exact-result, flat-first-gap and
  invalid calendar tests to the pinned third-party integration job.
  Do not accept until exact-SHA CI passes Python 3.12 core and
  real-native optional engine test jobs.

## Unresolved — NOT a full event-sourced venue backtest

A synthetic daily LAST bar's timestamp is not an authenticated auction
close nor a tradable quote; Nautilus aggregated orders are not granular
fills. This retains post-hoc bps fees, no partial/cancel/replace, borrow,
margin/taxes, corporate actions, market depth or signed source time.
The model's daily bar order submit logic can execute later than next
observed close. The cross-engine gap is investigation material, not
proven execution parity. It must be evaluated per real order/receipt
and reconciled to cash, positions, fee invoices and trusted first
available data before it can inform model approval.

**Principal-architect disposition:** #8/#10/#12 PARTIAL;
#9 BLOCKED for genuine net-after-cost 21-session OOS proof.
Epic #2 OPEN, draft PR unmerged, no broker writes.

## Challenger finding from first P51 native integration CI

[Actions 43439226808](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43439226808) ran **899 core tests / 3 skips** plus Ruff/mypy/CLI checks green, and its actual pinned native test job executed **36 passes** but refused **3 old trend-backtest fixtures** for negative modeled cash. This is a **real defect in the prior MARGIN execution model**, not permission to ignore negative cash. The strategy originally sized each asset from `account.balance_total()` without available-cash reservation and ran under `AccountType.MARGIN`; a nominal long-only strategy could borrow funds. The replacement uses an explicit `AccountType.CASH` /`OmsType.NETTING` venue, computes portfolio equity from cash plus prior-available latest marks, and caps every buy by `balance_free` after a modeled fee buffer. If the native cash account does not provide trustworthy balances or rejects orders, the adapter still fails rather than reintroducing margin. The failed intermediate run is NOT accepted as complete; require a full native engine and core exact-head green CI rerun. This cash account still does not prove observed venue settlement or partial fill timing.

**P51 exact-code verification:** [Python 3.12 Actions 43440045706](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43440045706) **SUCCESS**, **899 core tests passed, 3 optional skips**, 9 warnings, Ruff/mypy/CLI audit green; **39 genuine VectorBT 1.2.1/NautilusTrader 1.231.0 integration tests passed**. The original native MARGIN cash-borrow regression CI was red and fixed by an explicit simulated CASH account + free-cash cap; this is confirmed in the native job, not inferred from import success. Human/venue/source/model-risk approval still outstanding.
