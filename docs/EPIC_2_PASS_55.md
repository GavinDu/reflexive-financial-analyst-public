# EPIC #2 P55 — principal quant architect: one snapshot, one provenance digest

Date 2026-11-13. **Python 3.12 ONLY**. Issues #7/#8/#9/#12.

## Source race found after P54

P54 correctly rejects original duplicate asset headers before Pandas
renames columns, but its original header was parsed from one opened
file while Pandas read its numeric values from a SECOND open of
the same path. The research manifest later hashes the path yet again.
A file replaced or modified between these reads could cause
asset names, modeled prices and recorded data digest to refer
to **different source versions** within one apparently reproducible
backtest, even while every individual read was well-formed.

## P55 implemented

- `rfa.backtest._read_panel` reads a **single** bounded (128 MiB max)
  local original byte snapshot. Parse header and numeric rows with
  Python CSV and Pandas respectively from in-memory streams of those
  SAME bytes, rather than reopening the path between operations.
- Preserve an SHA-256 of the exact bytes **used for the analysis**;
  after `build_manifest` separately hashes original file paths,
  require each source digest to match the parsed snapshot before
  returning or writing a report. The report marks
  `locally_analyzed_bytes_match_manifest=true` only following
  the comparison; `point_in_time_vendor_data_verified=false`
  remains mandatory.
- Unit tests assert both prices and target snapshots match original
  run manifest, enforce actual Pandas in-memory input, simulate
  mutation of either price or weight file immediately before
  manifest capture, and enforce bounded ingestion. No unguarded
  execution permissions are enabled.

## Critical residual security and quantitative limits

A local SHA-256 digest is not external source custody, point-in-time
first receipt or source-signed original price truth. A privileged
concurrent operator can still mutate and restore files, replace
both local input and manifest or race in-file writes during the
bounded read. This repair protects normal request-level consistency,
not privileged-host TOCTOU or off-host WORM authenticity. Production
must use descriptor-pinned no-follow regular files, immutable
versioned source receipts with independently anchored manifest root,
original issuer/provider timestamps, metadata adjustments and
broker custody. As ever, actual 21-session net-after-cost OOS alpha
and independent qualified human quant/model-risk/security review
are outstanding.

**Picky challenger disposition:** #7/#8/#12 PARTIAL;
#9 BLOCKED; Epic #2 OPEN, PR draft/unmerged. Python 3.12
only, no broker writes or approved risk-increasing paper orders.
Exact-head CI required.


### Exact-code Python 3.12 CI verification

[P55 GitHub Actions run 43492762471](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43492762471) **SUCCESS** at the exact P55 code checkpoint: **953 core passed, 3 optional skipped**; **39 real installed pinned VectorBT 1.2.1 + NautilusTrader 1.231.0 integration tests passed**. Ruff, designated mypy and 34-CLI/121-internal-module audit green. P55 challenger evidence: One bounded original CSV byte snapshot for header/numerics and enforced equality with manifest source hashes. This is local software test evidence only, not signed data/vendor/broker custody or qualified independent human approval. A final documentation-only squash is separately verified at its exact SHA.
