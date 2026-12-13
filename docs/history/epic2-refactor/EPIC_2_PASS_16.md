# EPIC #2 — principal quant architecture challenger pass 16

**Date:** November 12, 2026. **Review:** assistant-run adversarial
code inspection and regression tests, **not** independent human signoff.

## P16-01: invented all-cash portfolio in risky final asset (#6/#8/#9)

Old `rfa.allocate.apply` used `w_prev[-1]=1` when no usable book weights
were supplied. For `assets=["SPY","BTC"]` and no book this silently
invented a 100% BTC prior portfolio. Optimized economic turnover, taxes
and risk-reduction choices were therefore based on nonexistent holdings.

**Repair:** a canonical prior-book contract rejects missing/empty/duplicate,
nonfinite, type-coerced, under- or over-weight and untrusted prior
holdings. The allocation adapter fails closed with explicit reason code,
rather than assuming an arbitrary sleeve represents cash.

## P16-02: unmapped holdings omitted from turnover/risk (#6/#8)

Old allocator and independent gate mapped only book assets appearing
in the proposed scenario universe, then renormalized the subset. If
30% of real assets were TLT but TLT was not in the proposed universe,
the gate could credit 70% of known assets as 100%, suppressing required
turnover and losing the excluded risk. Positive off-universe holdings
now force a reconciled universe before any candidate risk check.
Scenario column order must be identical to proposed asset order,
otherwise the optimizer rejects rather than misinterpreting factor
returns.

## P16-03: cash floor bypass via omitted CASH column (#6)

`rfa.constrain` tested the cash floor only while iterating explicitly
listed assets. A proposal with no CASH row could evade a positive
`cash_floor`. Now missing CASH with a positive floor is infeasible;
likewise positive configured minimum weight for any omitted asset.

## Evidence and release decision

Adversarial scenarios include SPY/BTC with missing book; off-universe TLT,
malformed/duplicate prior holdings, underweighted books, swapped return
columns and absent CASH/other floor assets. These fixtures verify
arithmetic/metadata invariants **only**. External broker statements,
market-data PIT receipts, controlled permissions, observed fills,
independently pre-issued predictions and net-of-cost OOS merit are absent.

**Verdict: KEEP EPIC #2 OPEN; PR #1 remains a draft, no broker writes,
no new paper risk-on orders.** Prior release blockers for #3–#12 remain.
Further improvement: independently reconcile every book to custodian
positions/mark prices, freeze a signed original universe and enforce
exact price/portfolio/scenario hashes throughout decision, paper
replay and authorization. Require third-party qualified quant, security,
data and operations signoffs before any production or real-paper
promotion.


## P16-04 — paper-order reservations ignored in independent plan gate (#10/#6)

The research-only order-plan gate previously checked newly planned
BUY notional against gross available CASH, ignoring BUY orders still
in flight, and tested SELL notional against full position quantity,
ignoring already-reserved SELL quantity. A second order batch could
therefore report `paper_plan_valid=true` while oversubscribing cash
or shares. Nonfinite cash/total values could similarly make comparisons
meaningless.

**Repair:** paper gate independently validates finite book and policy
cash, subtracts all outstanding BUY limit reservations, and reconciles
SELL quantity against open SELL reservations. A new order for a symbol
with an existing open order is blocked until reconciliation. Duplicate
order IDs, coerced/nonfinite order values, invalid pending orders and
untrusted cash totals fail closed. All responses retain
`broker_execution_allowed=false`.

**Caveat:** the self-reported open-order ledger and modeled quotes are
not broker-attested; this is another *offline safety gate*, not live
order authority. A real broker/custodian reconciliation and independent
operator signing boundary are still required before an approved
paper-trading environment.

## P16-05 — legacy CLI integration fixture expected unsafe allocation

The historical `test_end_to_end_json_pipe` used repository sample
holdings with missing mark-to-market cash and out-of-universe assets,
but asserted that an LP candidate was generated from a hypothetical
asset position. The old expected outcome institutionalized the bug.
Its negative fixture has been renamed and now requires a
`not_ready/incomplete_or_unreconciled_prior_book` report. The separate
complete-book+matching-scenario pipeline still tests a legitimate
research-only candidate. No historical portfolio values were invented
to make a test green.
