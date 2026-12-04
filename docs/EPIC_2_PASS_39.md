# EPIC #2 — Principal Quant Architect Challenger Pass 39

Date: 2026-11-13. **Python 3.12 ONLY**. Scope #10
paper execution, #6 commission funding and #12 typed research outputs.

## Confirmed mismatch

The conservative bar-level `simulate_limit_fill` rounded a modeled
execution price conservatively to 8 decimals (BUY up, SELL down), but
computed commission from **unrounded** modeled price. In a high-notional
BUY, this understates the cash cost of the reported execution. In a SELL,
commission may disagree with the reported fill price. Separately, the
engine only floored *available* participation volume to lots but never
checked whether the original order quantity and already-filled quantity
were themselves multiples of venue lot size. A forged fractional fill
could leave an impossible partial inventory state. The engine took only
the scenario's fee rate, even if the signed-off candidate ticket
specified higher modeled `commission_bps`.

## Implemented local simulator correction

- Calculate displayed execution price first, then model the commission on
  the displayed rounded price × actual filled quantity using Decimal
  arithmetic, with explicit conservative 8-decimal fee ceiling.
- Never let the scenario's assumed commission rate undercut a larger
  explicit order commission assumption; expose the **effective**
  `commission_assumption_bps` in simulated fill output. Explicit
  malformed/nonfinite/negative/too-high ticket fee assumptions block.
- Check the original ticket quantity and cumulative previously filled
  quantity are both integer multiples of the declared lot. Use Decimal
  subtractions to avoid binary64 artifacts for `0.3 - 0.2` fractional
  lots and continue refusing participation rounding UP.
- Adversarial tests challenge high notional prices that round BUY upward
  and SELL downward, insufficient/forged ticket commissions, fractional
  unrepresentable past fills, unsupported lots and 0.1-step remainders.
  Status always remains paper-only and broker-execution denied.

## Skeptical quant architect remaining requirements

No actual exchange/NBBO/queue/iceberg L2/L3 time or authenticated venue
lot/tick schedule exists here. A fixed 8-decimal price tick may not match
the instrument; the source quote/volume/volatility and fee schedule remain
caller-controlled, and a full portfolio ledger's binary64 fee formula is
not guaranteed to match the simulator's ceil-to-tick fee model. **Before
a controlled paper release**, share a typed, externally versioned
currency/lot/price tick and fee/tax/FX contract with the atomic ledger
and independent risk gate, use signed first-seen executable quote data
and authenticated fills, simulate latency/partial-fills/halts/settlement,
reconcile per-order cash commitments from original custody, and
independently sign off on discrepancies/kill-switch behavior.

**Verdict:** #10/#6/#12 PARTIAL; #9 BLOCKED. Epic #2 OPEN, PR draft;
no approved risk-increasing paper or live broker execution.

**Final P38–P40 code CI:** [Actions 43408030383](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43408030383) **SUCCESS** on SHA `aa29e84`: **757 passed, 1 skipped, 9 warnings**, Ruff, designated mypy and CLI safety routing green. Intermediate P39 SHAs failed one invalid historical test fixture and then two Ruff style checks, as documented; neither is counted as accepted. A final documentation-only head will be reverified.

**Principal-architect challenger integration failure and correction:** The first P39 CI had 733 passed and one failed historical sizing fixture. That fixture gave an order quantity of `2.05e-9` with a minimum lot of `1e-9`, then expected a partial fill of two lots: the original ticket itself was **not venue-lot-conforming**. The new stricter model correctly refused it. The regression now asserts refusal of that malformed order, and tests a legitimate three-lot ticket under an execution volume cap that permits only two lots. Do not weaken lot alignment to satisfy an economically impossible legacy assumption. This failed intermediate commit is not accepted; exact replacement-head CI must pass.

**Second challenger CI detail:** The corrected lot-validation test run [Actions 43407531396](https://github.com/Synthetic-RFA/reflexive-financial-analyst/actions/runs/43407531396) achieved **735 passed, 1 skipped, 9 warnings**, but failed the separate designated Ruff check on exactly two mechanical issues: the `decimal` import order and verbose `Decimal("10000")` constructor. Both have now been fixed and require exact final-head full CI. Do not cite the earlier failed job as a passing release gate.
