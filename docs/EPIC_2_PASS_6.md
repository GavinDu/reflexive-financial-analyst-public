# EPIC #2 — Challenger pass 6: signed order quantities versus true target

**Verdict: BLOCK production. KEEP EPIC and child issues open.**

## Newly demonstrated P0 defect (#3, #6, #10)

The pre-patch verifier accepted a human-signed sell-only plan reducing a
70% SPY position to a claimed 50% when selling a *single share*. It
checked order existence and direction, not the portfolio resulting from
the order's quantity. Thus proposed risk weights and CVaR could be
optimistic even for a freshly signed one-use permit.

## Fix and tests

The signed independent risk snapshot now requires as-of `prices` for
risky assets and `net_asset_value`. Missing/NaN/inconsistent marks,
book quantities and order fee economics fail closed. The release checker
reconstructs the hypothetical fully filled portfolio at signed limits,
compares its weights with the claimed target, and checks its CVaR and
concentration against the *operator* policy. Additional adversarial
tests obtain valid new human signatures yet fail on tiny SELL quantities
and inconsistent book-versus-quote marks.

This is **not** observed execution: full fills are conditional and
external vendor pricing, custodian holdings, quote timestamps,
settlement calendars, independent protected keys, operations drills
and real OOS cost/alpha evidence are still unavailable. Paper-only
offline tests are no authorization for a live or production paper
broker. All #3–#12 outstanding release gates remain tracked in
[EPIC #2](https://github.com/Synthetic-RFA/reflexive-financial-analyst/issues/2).
