# EPIC #2 — P63: independent native clock and frozen-input challenge

Python 3.12 only; pinned actual VectorBT 1.2.1 and NautilusTrader 1.231.0.
Issues #7 / #8 / #9 / #10 / #12.

## Defect: false matched-session and frozen-input evidence

P60 tri-engine comparisons ran canonical -> VectorBT -> NautilusTrader in
sequence on the same mutable pandas close/target objects, with no input
isolation or mutation check. A model can mutate the common arrays/metadata
and contaminate later engine comparisons while producing plausible stats.
Separately `run_vectorbt_backtest` assigned the *requested* close index to
native `portfolio.value()` and `portfolio.returns()` before checking
whether their original labels were the same. A shifted/permuted native
response with the same number of rows would be silently relabeled to
a mismatched market clock, defeating the P60 index-parity check.

## Corrective implementation

- P63 independently deep-snapshots the frozen original EOD price and weight
  inputs. Each engine receives its own never-shared deep source copy.
  After **each** run, exact pandas index/column/data/dtype equality and the
  provenance attrs (including source byte-digest metadata) must still match.
  The caller-owned originals must also match the frozen snapshot.
  Any mutation fails closed: never return a comparison with contaminated
  engine inputs. Engine returns remain independently checked for session
  alignment and per-session NAV/return reconciliation.
- VectorBT's native NAV and native return indexes are now independently
  checked against the original close index **BEFORE** output conversion.
  No artificial relabeling can hide a shifted/duplicated/misaligned clock.
- New pure adversarial Python 3.12 tests inject altered close, target,
  timestamp index and source-digest attributes from EACH engine using
  stubs (without importing optional engines). Separate installed-native
  VectorBT tests inject reordered same-length result indexes in both
  `value()` and `returns()` on top of a real native portfolio.

## Picky quant challenger remaining gaps

These checks establish *local, process-scoped input equivalence*, not
cryptographic vendor/PIT authenticity or market observability.
An engine can temporarily mutate its own copy and restore it before the
post-run check; this cannot certify correct engine internals. A native
result with legitimately correct labels can still contain modeled
non-executable orders. Formal proof requires frozen original as-of source
artifacts, instrument-specific calendars, original per-execution vendor/
broker sequence receipts and calibrated impact/fees, 21-session preregistered
OOS validation, protected approval/custody and independent risk signoff.

The input SHA labels are from locally supplied bytes only, **not** a
signed source attestation; use no promotion or live broker permissions.
Verdict: engineering slice **PARTIAL** for #7/#8/#9/#10/#12; Epic #2 OPEN,
PR #1 DRAFT/UNMERGED.
