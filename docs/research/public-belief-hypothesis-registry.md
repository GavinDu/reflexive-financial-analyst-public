# Public-belief hypothesis registry (Phase 0)

Code: [`reflexive/research/hypothesis_registry.py`](../../reflexive/research/hypothesis_registry.py),
schema `rfa/public-belief-hypothesis/1`. Issue #107, epic #101, decisions in
[RFA-PUBLIC-BELIEF-DECISIONS-1](public-belief-decision-record-2026-12-13.md).

## What a hypothesis must have

* A stable `hypothesis_id`, a `version` and a `protocol_version`.
* A statement without hedged wording (`likely`, `significantly`, `soon` and
  similar are rejected).
* A `ResolutionRule`: one `source_id` and `observable`, either a `threshold`
  rule (comparator and finite threshold) or an `occurs` rule (true or false),
  the end of the outcome window and a publication deadline.
* At least one `FactorMapping` (factor, direction, mapping version).
* An owner and a registration time before the outcome window ends.

## Resolution

Only the source's first release counts. It must be published after the window
closes, by the deadline and by the evaluation cutoff. Revisions, other sources
and other observables are ignored. No release by the deadline, conflicting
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

## Not done here

* No hypotheses are seeded. The 20 to 30 target is the maintainer's to fill
  with resolvable questions.
* Phase 1 (news-only belief series) builds on the content, claim and stance
  records from #110 and follows once those are on main.
* The blinded stance labelling and Cohen's kappa check need human labels.
