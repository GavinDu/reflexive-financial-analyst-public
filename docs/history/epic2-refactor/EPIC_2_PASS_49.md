# EPIC #2 — P49: VectorBT 1.2.1 independent next-close research engine

Date 2026-11-13. **Python 3.12 only**. Scope #8, #9, #10, #12.

The project already had a drift-aware, self-financing canonical vectorized
engine and a separate historical NautilusTrader adapter. These are not
a tick-by-tick matching engine, and no independent VectorBT engine
had been wired to the public research-only RFA backtest.

## Implementation

- Pin optional `vectorbt==1.2.1` (Python 3.12, NumPy>=2.4.6 and
  Pandas>=3.0.3 under its current package metadata), keep canonical engine
  installed by default. Pin NautilusTrader *stable 1.x* `1.231.0`
  separately since the 2.x rc docs require 3.13+ and have different APIs.
  A dedicated Python 3.12 CI job installs and verifies the engine extras.
- Generate target-percent orders at the **next observed close after**
  each EOD target signal, not on the same bar or a prior price interval.
  Missing signals yield no rebalance; explicit zero means an actual
  liquidation request. Long-only, no leverage, no synthetic short-CASH,
  strictly typed finite prices/weights/commission/cash, bounded fees
  and sorted unique time series with aligned observable signal dates.
- Integrate `rfa-backtest --engine vectorbt` ONLY for supplied EOD
  target-weight CSVs; the strategy walk-forward path cannot accidentally
  become in-sample VectorBT and remains on the canonical backtester.
  Existing `--engine canonical` behavior and outputs remain default.
- Return deterministic metrics and measured daily/total NAV **differences**
  from the canonical engine; do not force unsupported Sharpe parity or
  claim independent execution. All reports and source manifest bind the
  engine choice and keep `promotion_authorized=false` and
  `broker_execution_allowed=false`. CLI/API replay test required.

## Skeptical principal quant architect acceptance limits

VectorBT target-percent orders assume observed closing prices and
shared-cash order sequencing, not venue depth, trade latency, taxes, real
broker commissions/borrowing, settlement or first known market data.
Differences from the canonical float drift/fee NAV are measurements
requiring investigation; they are not automatically equivalent. The
external verifier must audit complete executed order times, cost and
missing/rejected fills, and preregistered real data to compare Alpha/OOS
rather than selecting a favorable engine. One library's example
performance cannot upgrade the strategy.

**Disposition:** #8/#10 engineering improvement partial; #9 blocked,
#12 partial. No broker writes, no approved paper risk-on. Full CI to
be evidenced at the final exact commit.

**First optional-library CI reviewer correction:** P49 [run 43423808628](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43423808628) installed **both exact Python 3.12 pinned engine libraries** successfully. Base tests passed 883/2-skipped but newly scoped Ruff detected pre-existing Nautilus unlinted code plus new import and TypeError style violations; corrected. Engine integration passed 21 tests and failed two old Nautilus tests: one asserted unjustified 0.95 correlation (measured ~0.939) and the other expected synthetic research promotion despite failed quantitative gates. Replaced with report/deny checks that refuse unsupported parity and preserve quantitative-gate rejection. The failed intermediate run is not accepted.

**Verified P49/P50 code + docs checkpoint:** [GitHub Actions 43425594094](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43425594094) **SUCCESS**, Python 3.12 base suite **892 passed / 2 optional skips**, Ruff, scoped mypy and CLI wiring green; separate optional engine job confirmed **23 passed**, with real pinned VectorBT 1.2.1 and NautilusTrader 1.231.0 installed. Initial engine CI had unsupported legacy Sharpe/correlation, short promotion and fixture-input assumptions; every failure was fixed, not waived. [Architecture guide](RFA_BACKTEST_ENGINES.md). Final P48 follow-up nonce-guard commit must be checked separately.
