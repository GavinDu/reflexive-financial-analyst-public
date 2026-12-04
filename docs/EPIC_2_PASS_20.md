# Issue #3 — principal quant challenger pass 20 (incremental)

## Engineering changes

- Deny-only broker write boundary: direct calls and forged document approvals cannot obtain live write permission.
- Explicit typed decision states; separate strict artifact-hash and independent-gate inventory.
- New promotion validator refuses to treat self-asserted signatures, quant gates or state flags as authority.
- Adversarial fixtures: direct adapter bypass, forged state, changed code hash, invalid hashes, missing calibration, expired approval and forged signature-verification flags.

## Independent reviewer challenge

**Not accepted / issue remains OPEN.** The promotion validator is deliberately
deny-only: it does not authenticate a protected human signature or implement
state transitions. The existing signed risk-reduction paper permit path is
separate and must not be confused with this proposed general promotion
contract. No real broker write integration was added.

Next work: exhaustive entry-point and dynamic-call-graph inventory; independent
key custody and signer identity; signed version-bound approval verification;
complete original PIT and quantitative exit evidence; full shared adapter
integration and runtime bypass tests; independent operator kill-switch
custody. These cannot be proven by a self-issued JSON field or synthetic CI.

No live broker writes or risk-increasing paper orders. Do not close #3.
