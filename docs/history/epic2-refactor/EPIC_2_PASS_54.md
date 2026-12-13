# EPIC #2 P54 — principal quant architect: raw CSV source and research authority

Date: 2026-11-13. Python **3.12 only**. Scope #3/#8/#9/#10/#12.

## Confirmed public backtest boundary defects

RFA's `_read_panel` checked `frame.columns.is_unique` only
AFTER `pandas.read_csv`. Pandas silently rewrites duplicate
original asset headers (e.g. `SPY,SPY` becomes `SPY,SPY.1`).
A source file containing a single ticker twice could appear to
contain two independent quoted assets and distort price/weight
exposure. The adapter also copied untrusted top-level and nested
`broker_execution_allowed`, `promotion_authorized` and
`paper_risk_on_allowed` flags into a report envelope, even while
its nested backtest stayed research-only.

## P54 repair and adversarial tests

- Parse the original asset header with Python's CSV parser before
  Pandas can rename duplicate fields. Reject duplicate, blank,
  whitespace-drift or reserved synthetic CASH instruments. Keep
  full original file bytes/digests in the run manifest.
- Require the `rfa/1` research schema, absent or literally false
  upstream execution/promotion/paper-risk-on flags in both document
  and execution gate, valid optional as-of, typed finite and
  nonnegative cost basis points and exact integer training policy.
  The resulting document explicitly sets all three top-level
  executable/promotion flags false.
- Add negative tests for duplicate price/target headers, typo/
  whitespace and reserved CASH labels, forged permission flags
  and malformed cost/config, plus identical CLI and Python refusal.
  A valid original EOD panel still returns descriptive results.

## Principal quant-architect residual design

Raw-header integrity is not independently authenticated source
PIT or proof of correct adjusted prices, corporate actions, symbol
reassignment, exchange calendar or actual execution. CSV rows
themselves may be forged; a source hash only ties locally supplied
bytes to a report. A production-candidate source needs independent
issuer/vendor first-known timestamp, signed original inventory
and instrument ontology, immutable revisions and matching brokerage
execution/fee/lot custody, plus a source-versioned typed model and
independent human validation.

**Picky reviewer verdict:** #3/#8/#10/#12 PARTIAL; #9 BLOCKED.
No live broker writes, no approved risk-increasing paper, Epic #2
OPEN, PR #1 draft and unmerged. Exact-head Python 3.12 CI required.


### Exact-code Python 3.12 CI verification

[P54 GitHub Actions run 43491859157](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43491859157) **SUCCESS** at the exact P54 code checkpoint: **948 core passed, 3 optional skipped**; **39 real installed pinned VectorBT 1.2.1 + NautilusTrader 1.231.0 integration tests passed**. Ruff, designated mypy and 34-CLI/121-internal-module audit green. P54 challenger evidence: Original duplicate CSV headers and forged public backtest permission/config refused by direct Python and CLI. This is local software test evidence only, not signed data/vendor/broker custody or qualified independent human approval. A final documentation-only squash is separately verified at its exact SHA.
