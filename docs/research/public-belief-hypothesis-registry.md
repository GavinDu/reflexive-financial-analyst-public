# Public-belief hypothesis registry (Phase 0)

Code: [`reflexive/research/hypothesis_registry.py`](../../reflexive/research/hypothesis_registry.py),
schema `rfa/public-belief-hypothesis/2`. Issue #107, epic #101, decisions in
[RFA-PUBLIC-BELIEF-DECISIONS-1](public-belief-decision-record-2026-12-13.md).

## What a hypothesis must have

* A stable `hypothesis_id`, a `version` and a `protocol_version`.
* A statement without hedged wording (`likely`, `significantly`, `soon` and
  similar are rejected).
* A `ResolutionRule`: one `source_id` and `observable`, either a `threshold`
  rule (comparator and finite threshold) or an `occurs` rule (true or false),
  the end of the outcome window and a publication deadline.
* `for_period` on that rule: the day or period the figure must be for, such as
  `2027-03-31` or `2027-q1`. Schema version 1 has no such field. pb-2027.1 was
  frozen on version 1 and keeps it, with its digest unchanged.
* At least one `FactorMapping` (factor, direction, mapping version).
* An owner and a registration time before the outcome window ends.

## Resolution

Only the source's first release counts. It must be published after the window
closes, by the deadline and by the evaluation cutoff. Revisions, other sources
and other observables are ignored. So is a release for another period than the
rule names, or one that names none; on version 1 the period isn't asked, so
whoever logs the figure has to check it. No release by the deadline, conflicting
first releases, or a release that doesn't fit the rule makes the hypothesis
`void`; it is never forced to true or false.

## Cohorts

A `HypothesisCohort` rejects duplicate ids, mixed protocol versions and
overlapping hypotheses (same source, observable, window and kind). Freezing
needs a human reviewer who is not an automated actor, is on the
`RFA_APPROVERS` allowlist when one is set, and owns none of the cohort's
hypotheses. A cohort must be frozen after every hypothesis was registered and
before any outcome window ends. The frozen cohort's digest detects later
edits; new hypotheses go into a successor cohort with a new protocol version.

## Proofs

[`lean/`](../../lean/README.md) proves these rules in Lean and reads each frozen
cohort. A new cohort needs two lines there before it is frozen.

## Not done here

* The first cohort, pb-2027.1, is in
  [`research/hypotheses/pb-2027.1`](../../research/hypotheses/pb-2027.1/README.md).
* Phase 1, the news-only belief series, is in
  [public-belief-phase1-series.md](public-belief-phase1-series.md).
* The blinded stance labelling and Cohen's kappa check need human labels.
