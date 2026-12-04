# EPIC #2 — P48 principal-quant challenger: one-use paper permit verification

Date 2026-11-13. **Only Python 3.12 supported**. Scope #3, #6, #8, #10, #12.

## Confirmed public API gap

The CLI required a `--nonce-ledger` but `rfa.paper_release.apply`
accepted `nonce_ledger_path=None` and checked
`if not reasons and nonce_ledger_path` before consuming the reviewer
permit. A direct caller could repeatedly obtain an apparently eligible
signed **paper-only** release without durable one-time nonce consumption,
despite passing other signature and independently modeled-risk checks.
Top-level `rfa/1` schema was not independently validated, and
last-key-wins parsing allowed ambiguous original permit/operator JSON.

## P48 implementation / negative tests

- Require a nonblank local nonce-ledger path for **any** positive
  `paper_release_eligible` verdict, reject directory or symlinked
  nonce ledgers; normal signed sell-only permit can be eligible once
  and subsequent replays must fail. Compute one common evaluation time
  for signature/risk and nonce consumption.
- Require an explicit `rfa/1` envelope. Strictly parse original
  permit, operator policy, manifest and independent risk snapshot with
  duplicate-property and nonstandard NaN/Infinity rejection. Catch
  invalid SQLite state as a paper-verification failure, not success.
- Adversarial tests verify omission of nonce-ledger, replay after
  successful consumption, schema swap, duplicate identical signed
  permit nonce or policy key, NaN and linked/invalid nonce path.
  `broker_execution_allowed` remains false on **all** results.

## Picky review: residual production acceptance

A caller-supplied local SQLite nonce file is not an independently held
one-use permit authority. The protected human operator must own nonce
storage, key custody/revocation, signer independence, WORM-anchored
receipt and audit, emergency stop/recovery, and the broker's actual
positions, cash, filled/working/cancelled orders, quote and settlement
evidence. The local permit still authorizes only a modeled risk-reduction
paper workflow, not risk-increasing paper or any live order. A green
CI does not prove source truth, actual broker reconciliation or alpha.

**Verdict:** #3/#6/#8/#10/#12 PARTIAL; #9 BLOCKED.
Epic #2 OPEN, PR #1 DRAFT/unmerged. No live broker execution.

**Principal quant challenger correction after first full CI:** [Actions 43425909428](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43425909428) found five legitimate approved sell-only staging tests blocked by the newly required standalone nonce ledger. This is not a reason to disable replay protection: `rfa.approved_paper_stage` already consumes approval nonce, reconciled account and SELL order reservations in one **atomic PaperLedger transaction**, and **must not** consume a separate nonce ahead of staging (which could orphan the permit on a later failure). P48 now extracts a PRIVATE read-only `_paper_preflight` that recomputes both risk/order gates and validates signed strict-JSON evidence but provides no positive public authorization. Direct `paper_release.apply` requires and consumes its own durable nonce store for positive eligibility. Approved staging reuses the same preflight evidence values and performs the sole atomic nonce+orders transaction in its paper ledger. Both paths retain `broker_execution_allowed=false`. The failed first P48 CI was not accepted; replacement exact-head verification required.

**P48 challenger CI correction:** [Exact-code Actions 43426584347](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43426584347) passed **896 core tests, 2 skipped**, and its pinned VectorBT/NautilusTrader optional engine job passed. The newly scoped Ruff audit failed only two style rules in `rfa/paper_release.py` (import ordering and `datetime.UTC` alias), which are now corrected in the replacement squash. That failed intermediate SHA is not accepted; a new exact-head successful CI is required.

**P48 corrected exact-code acceptance:** [GitHub Actions 43427036805](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43427036805) **SUCCESS** on Python 3.12 SHA `10e737b`: **896 core passed, 2 skipped, 9 warnings**; **23 optional pinned VectorBT/NautilusTrader integration tests passed**, Ruff, scoped mypy, and 34 CLI entrypoints/121 internal-module safety checks all green. The previous five staging integration failures and two lint-only failures were corrected. This is software-test verification; the separate human/operator/WORM/real-broker approval requirements remain explicitly unsatisfied.
