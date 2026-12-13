# EPIC #2 — Principal quant architect challenger pass 21

Date: November 12, 2026. Scope #10 and #12. Assistant-run independent
adversarial reasoning (not separate human review, production verification,
broker observation or alpha evidence).

## Findings, defects and corrections

1. **P21-01 — fractional cash/share safety bypass.** The experimental
   \`paper_event_ledger\` used absolute \`1e-9\` inventory/cash tolerances.
   A BUY or SELL worth less than that could be admitted with zero backing.
   The separate \`paper_fill_replay\` used the same unsafe tolerance.
   All two primitives now enforce exact nonnegative cash/inventory and
   pending-ticket reservations, including when balances are very small.
2. **P21-02 — fictitious FILLED state.** A positive remaining lot at or
   below \`1e-9\` was marked FILLED. A fill now reaches FILLED only when
   the remaining amount is exactly zero.
3. **P21-03 — overflow and underflow.** Individually finite fill components
   could produce infinite share balances or cash proceeds; \`math.fsum\`
   aggregation of large reservations can raise raw OverflowError.
   Reject nonfinite arithmetic, fail closed on aggregation overflow, and
   reject nonzero quantity times price that underflows to a zero notional
   (which otherwise mints free inventory).
4. **P21-04 — event integrity.** Reject blank/invalid order and fill
   identifiers, malformed initial positions and optional FILL identity
   fields that disagree with the original SUBMIT. Avoid rounding fill
   cash results in this primitive because rounding masks liabilities.
5. **P21-05 — CI scope.** Lint both offline primitives and add new
   adversarial tests for tiny lots, overflow, underflow, fees and forged
   fill symbol. Existing tests preserved.

## Verification and review boundaries

On isolated code with the two existing original module test files and
the new adversarial fixture: **25 tests passed** locally on Python 3.13.
This is NOT a full-repo or exact-head Python 3.11/3.12 CI claim; use the
linked PR checks to evaluate that independently after patch application.
Review adversarial question: does this guarantee a financially correct
order engine? **No**. Floating-point quantities have no venue tick/lot
quantization and conservative exact checks can reject representable
fractional tickets. Submission fee and slippage reserves remain absent.
Neither primitive has settlement, quote freshness, event timestamp,
venue sessions, persistent/recoverable source event log or independently
attested broker fills. It must remain explicitly research-only, not
interposed into the signed risk-reduction paper permit path by accident.

## Design proposal to finish #10

- Evolve an authenticated, separately reviewed versioned order event
  schema with \`Decimal\` minor units and venue lot/tick constraints;
  reserve worst-case execution fee+spread+impact on SUBMIT and release
  reservations atomically on FILL/CANCEL/REJECT.
- Integrate through the existing verified \`rfa.paper_release\` permit and
  atomic \`rfa.approved_paper_stage\` checks (do NOT overwrite the current
  \`paper_plan_valid\` state machine). Bind actual trusted cash/positions,
  full source/feature/risk digest and signed operator approval.
- Test chronological market/crypto calendars, stale quote/halts, partial
  fill/restart and settlement, broker-origin confirmations, independent
  vectorized-vs-event replay and OOS modeled-versus-observed cost residuals.

**Principal quant challenger verdict: #10 PARTIAL/BLOCKED; #12 PARTIAL.
EPIC #2 OPEN, PR #1 DRAFT; no live broker writes or risk-on paper orders.**
