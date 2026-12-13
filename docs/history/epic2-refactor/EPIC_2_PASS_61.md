# EPIC #2 — P61 principal quant architect challenge: Nautilus bar provenance and asset-class isolation

Date: November 13, 2026. Python **3.12.x only**. Issue #10 with #4/#8/#12 dependencies.

## Defects

Native `bars_from_frame` silently replaced absent supplied Open/High/Low/Volume
with close/zero values and truncated floats to integral exchange-style volumes.
An inconsistent adjusted close and unadjusted OHLC could therefore be
presented as one plausible-looking EOD bar. Also, `make_equity` constructed
a USD share-lot Equity for any symbol, including known **BTC-USD, PAXG-USD,
GC=F, EURUSD=X** which have different calendars/ticks/funding/settlement
and must not be backtested as US cash equities.

## Corrective implementation

- Add a pure pre-import daily OHLCV validator, invoked before loading native
  packages in `run_nautilus_backtest` and inside `bars_from_frame`.
- If OHLC is supplied, require **complete** Open, High, Low, Close panels
  per traded ticker, all source EOD sessions, finite positive values, valid
  high/low range, and exact close-consistent mark (within rounding tolerance).
  No fallback for partial malformed inputs. Explicit `ohlc=None` is a
  documented, *synthetic close-only flat bar*, not observed OHLC.
- If volume is supplied, require complete aligned, finite, nonnegative
  numerically representable observations; never substitute zero for a missing
  ticker/date. The v1 daily Bar API takes whole shares: synthetic fractional
  volume is explicitly floored and labeled **modeled quantization**, not
  externally observed discrete volume. If volume=None, native zero is only
  a synthetic placeholder without verified liquidity evidence.
- Known crypto, futures, FX and ambiguous dotted ticker namespaces are
  rejected **before** `Equity` construction. These need typed CryptoSpot /
  futures/FX instruments and per-venue calendars; symbol guessing cannot
  certify unknown asset classes.
- Add adversarial core tests for missing OHLC rows/columns, contradictory
  high/low, inconsistent close adjustments, corrupt volumes, and known
  unsupported instruments. Preserve native engine tests for legitimate
  complete synthetic OHLCV and explicit close-only model behavior.

## Principal quant architect verdict and remaining design

This eliminates silent model-data substitution and some known asset-class
misrepresentation. It does **not** authenticate raw historical exchange
OHLCV, prove a venue actually traded, model BTC 24/7 within a synchronized
ETF portfolio, validate order-book microstructure/partial fills, or
authorize execution. A typed instrument registry should carry venue,
currency, contract size, tick/lot, exchange calendar, margin/funding,
corporate actions and settlement conventions; first-seen source-signed
vintages must be frozen in an as-of manifest. Actual per-execution
broker/venue receipts, calibrated costs, independent OOS inference, protected
approvals and operational signoffs remain required.

**Disposition: #10 PARTIAL, #4/#8/#12 PARTIAL; Epic #2 OPEN,
PR #1 DRAFT/UNMERGED, broker-write and paper risk-on DISABLED.**
