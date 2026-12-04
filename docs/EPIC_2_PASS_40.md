# EPIC #2 — Principal Quant Architect Challenger Pass 40

Date: 2026-11-13. Runtime: **Python 3.12 ONLY**.
Scope: #8 CLI/Python safety parity, #10 paper fill adapter, #12 typed boundary.

## Finding: malformed paper plan or duplicated bar evidence may disappear

`rfa.paper_simulation.apply` previously evaluated
`doc.get("order_plan") or {}` and `plan.get("orders") or []`.
Explicitly malformed falsy values such as `None`, `False`, `0`,
or `{}` were interpreted as absent orders. Multiple orders sharing
one `order_id` reused the same bar and could be reported as multiple
paper fills. Reading a JSON bar map with duplicate keys silently let
the last occurrence replace the first. Bars with unknown order IDs
were ignored; a non-paper order list was also silently discarded.

## Implemented research boundary

- Require an explicit `rfa/1` document; preserve missing optional
  empty order-plan as non-authorizing descriptive output but refuse
  **present** malformed plan and order-list types, including falsy ones.
- Require unique nonblank order IDs, only `paper_only` orders when
  any orders are listed, and reject execution bars whose ID has no
  corresponding planned order. A missing bar for a known order remains
  explicitly `blocked`, never a fabricated fill.
- Reject duplicate keys in the raw nested JSON bar file using a strict
  object-pairs hook. Validate every provided bar entry is a mapping;
  do not let malformed assumed policy containers silently default to
  a low-fee scenario.
- Added tests for duplicate order IDs, duplicate bar/quote keys,
  mismatch/unmatched bars, wrong plan mode, malformed falsy plan or
  assumptions, missing-bar blocked output, nonmutation, and CLI vs
  direct Python failure parity.

## Picky principal quant architect — remaining gaps

This fixes a local research adapter, NOT broker execution. The model
still trusts client-supplied timestamps and bar shape after the block,
and has no externally signed actual quote, trade tape, routed order,
venue halt, lot/tick policy, latency/partial fill/settlement receipt,
or protected atomic cash/CVaR gate. Production planning needs
cryptographically bound order and bar source IDs, first-seen UTC
timestamps, external point-in-time venues/calendars, full typed
order-plan schema version, fee/FX/tax policies, and round-trip
application-level behavioral parity across CLI/SDK, plus runtime
hostile-input and operator incident drills.

**Verdict:** #8/#10/#12 PARTIAL, #9 BLOCKED. Keep Epic #2 OPEN,
draft PR #1 UNMERGED and no live or risk-increasing paper release.

**Combined P38–P40 code CI:** [Actions 43408030383](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43408030383) **SUCCESS** at SHA `aa29e84`: **757 passed, 1 skipped, 9 warnings**; scoped Ruff, mypy, 34 CLI entry points/120 internal modules audit passed. This remains offline negative-test evidence, not real venue fills or human release approval. The documentation-updated final head will receive separate verification.
