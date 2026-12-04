# EPIC #2 — Principal Quant Architect Challenger Pass 46

Date: November 13, 2026. Python **3.12 only**.
Scope: #5 forecast/outcome provenance, #7 immutable evidence replay,
#12 formal data integrity.

## Confirmed ledger cross-record gap

The forecast/outcome archive validated each row's payload SHA, stored
identity, UTC recorded-at and locally recomputable receipt. However, the
archive-wide scan did not enforce **cross-table outcome-to-original-forecast
identity/definition/chronology** on every row, nor did it confirm an
individually rehashed first recorded time could not be earlier than
the forecast issuance or label's first alleged availability. A privileged
local SQLite editor could replace the outcome event ID/definition or
backdate the row, recompute an otherwise valid local receipt, and leave a
past-as-of snapshot apparently clean when the mismatched record was filtered.

## P46 implemented

- Before any read, append or idempotent retry, replay the ENTIRE forecast
  and outcome journal and check each forecast's local recorded time is
  at or after its asserted issuance timestamp.
- For every archived outcome, match its original forecast's event ID,
  outcome definition and strictly later event-outcome timestamp. Require
  outcome's local recorded clock to be no earlier than its declared label
  availability or the original forecast's local first-recorded time.
- Preserve retrospectively issued forecasts as explicitly descriptive
  (with hindsight flag) rather than inventing ex-ante provenance.
- Adversarial tests forge locally rehashed receipts to backdate forecasts,
  backdate labels, substitute event ID/definition, and make a label appear
  recorded before the original forecast. They verify failure even at an
  early cutoff or on unrelated subsequent append. Valid same-instant
  forecast first issue/receipt remains supported.

## Picky reviewer: external blockers

Local SHA-256 and SQLite triggers do NOT prevent a privileged attacker
from rewriting the full archive, both streams, independent source labels
and local clocks in concert. A valid original forecast identity may be
synthetic, duplicate event family knowledge incomplete, and a forecast
first recorded after outcome remains not ex-ante. Stronger production
design requires original signed issuer/provider receipts, append-only
externally timestamped and WORM anchored event-pair journal, independent
label/original issuance attribution, event-family clustering, explicit
calendar-aware horizon maturity, protected reviewer signer key and final
paper/live permission gates. Nothing here proves calibrated predictive
lift or net-of-cost alpha; never promote paper risk-on on local tests.

**Disposition:** #5/#7/#12 PARTIAL, #9 BLOCKED, Epic #2 OPEN.
PR #1 remains draft and unmerged, Python 3.12 only.
**Verified P46 code CI:** [Actions 43422098649](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43422098649) **SUCCESS** at SHA `6ee2e79`: **844 passed, 1 skipped**, Ruff/mypy and CLI safety wiring green. The combined P46/P47 [run 43422466036](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43422466036) **SUCCESS**, 871 passed, 1 skipped. Native engine integration from later commits is separately checked.
