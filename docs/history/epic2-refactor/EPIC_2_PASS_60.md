# EPIC #2 — P60 principal quant architect: matched native multi-engine comparison

Date: 2026-11-13. Python **3.12 only**, fixed to VectorBT 1.2.1 and
NautilusTrader 1.231.0. Issues #8/#9/#10/#12.

## Verified gap

RFA previously exposed `rfa-backtest --engine canonical|vectorbt|nautilus`
one engine per run, with optional engines comparing only against canonical
in different separate invocations. Users could compare non-identical CSV
snapshots or silently miss alignment and cost-accounting disagreement.
A green vectorized result was not directly triangulated with the native
event model, reducing practical value of both native dependencies.

## P60 design and implementation

- New **opt-in research-only** `--engine compare` invokes the canonical
  self-financing engine, pinned VectorBT and pinned NautilusTrader against
  the **same in-memory frozen CSV EOD target and close snapshots**.
  Both optional native dependencies must be installed. Missing libraries
  fail; no simulation result is replaced with a canonical fallback.
- A new standalone `reflexive.research.engine_comparison` contract
  crosschecks each engine's complete session index, positive finite NAV,
  valid returns and per-session return-to-NAV arithmetic before reporting
  divergence.
- Each pair (canonical/VectorBT, canonical/Nautilus,
  VectorBT/Nautilus) reports maximum/mean absolute daily net-return
  differences, count of disagreeing sessions, maximum normalized NAV
  gap and signed final NAV gap on matched sessions. The original
  canonical engine remains the **public benchmark/economic-screen
  reference**; no pseudo-"best of three" selecting by winning return.
- Comparison output explicitly labels postulated trade costs, distinct
  execution fidelity, modeled order counts, no original venue receipts,
  no verified market PIT, no proven OOS alpha, no risk-on paper authority,
  no broker writes and **no certified parity**. Even zero measured
  disagreement is not a safety or source proof.
- CI includes lightweight pure fault injection when neither third-party
  engine is installed and actual installed pinned native CLI/Python
  integration parity checks on Python 3.12.

## Picky challenger: limits and next required evidence

Bar-level and next-close simulations are not microstructure models.
Nautilus returns final order aggregates, not authenticated per-fill
execution/queue/settlement. No original source timestamps, release-vintage
ETF splits/dividends or calendar-by-asset provenance is provided. The
side-by-side report cannot validate unknown costs by comparing similar
model assumptions and must not promote a candidate from synthetic
backtesting or automated best-engine selection.

Required next design: independent PIT vendor snapshots and exchange
calendars with as-of close and corporate-action provenance; signed
individual order/execution/fee/cash/settlement events; conservative
calibrated impact/spread/funding and adverse-event replay; predeclared
21-session chronological OOS folds and candidate-vs-baseline joint
uncertainty adjusted for selection; independent model/security/risk
human review and trusted policy custody.

**Challenger verdict: #8/#10 engineering PARTIAL, #9 economic evidence
BLOCKED, #12 PARTIAL. Epic #2 OPEN; PR #1 DRAFT/UNMERGED;
NO paper risk-on or live broker-write authorization.**
