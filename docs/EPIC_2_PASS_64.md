# EPIC #2 P64 — Nautilus order count/report causality challenger

Python 3.12 only; pinned NautilusTrader 1.231.0 and VectorBT 1.2.1.
Principal-quant adversarial review of issues #7/#10/#12.

## Defect

The Nautilus EOD adapter previously caught exceptions from
`generate_order_fills_report()` and `get_result()` and mapped them to
`None` and `{}`. If a result was unavailable and the report empty,
the runner could return a flat, apparently successful equity curve even
though neither execution accounting nor the engine's submitted order
count was known. If the native summary said 10 submitted orders but the
reported FILLED final-order table had only nine, the independent cash
and inventory reconstruction evaluated only those nine.

Such partial coverage is not evidence that orders were absent: a missing
order may have been rejected, cancelled or lost during report generation.
A downstream backtest comparison might then treat an incomplete order
set as a complete replay, contaminating execution cost and NAV.

## Engineering

- Native `run()`, final-order report generation and result extraction
  now run in a single fail-closed try/finally; `dispose()` runs even
  after error. The runner raises a descriptive RuntimeError on missing
  native report/result rather than synthesizing no-trade evidence.
- A pure `_validate_native_order_coverage` requires a well-typed,
  non-negative integer `total_orders`, a DataFrame or empty native
  report, and **exactly one final-order report row per submitted order**.
  A count mismatch or missing counter fails before any NAV reconstruction.
  Downstream `_equity_from_fills` still independently rejects
  non-FILLED status, duplicate IDs, invalid venue/lot, unfunded transient
  fills and costs.
- Native report outputs explicitly say count coverage was checked,
  but **individual execution sequences remain unattested**.
  Negative tests cover missing report, counter wrong type, extra/missing
  rows, and synthetically incomplete order evidence; pinned native
  integration also verifies actual summary-row consistency.

## Challenger verdict / remaining requirements

The count is reported by the **same simulated engine** as the final
order report, so agreement does not independently attest an exchange,
order ACK, partial execution or broker settlement. A modeled order
report can omit an actual broker event in reality; original signed
venue/broker order and fill IDs, causal ACKs, cancel/replace, timestamp
ordering, fee currencies and reconciled custody are still required.
Do not infer modeled P&L parity, reliable source truth, OOS alpha,
production or paper risk-on approval from this check.

Issues #7/#10/#12: engineered local subset only, **PARTIAL**.
Epic #2 stays **OPEN**, PR #1 stays DRAFT/UNMERGED; no broker writes.
