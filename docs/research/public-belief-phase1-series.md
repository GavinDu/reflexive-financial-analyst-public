# Public-belief news series (Phase 1)

Code: [`reflexive/research/public_belief.py`](../../reflexive/research/public_belief.py),
tests in `tests/test_public_belief_107.py`. Issue #107, epic #101, decisions in
[RFA-PUBLIC-BELIEF-DECISIONS-1](public-belief-decision-record-2026-12-13.md).

Phase 1 measures; it makes no prediction claim. The series is the observable
that a later, pre-registered phase tests against a frozen cohort.

## From the archive to the research graph

`news_to_content` maps an archived `NewsEvent` to a `ContentItem`
(mapping `rfa-news-content-map/1`):

* `published_at` is kept, but an item is usable only from its availability
  clock. A vendor first-availability time counts only when it is attested;
  otherwise the item is usable from when it was fetched.
* Events sharing a `dedup_key` are revisions of one story.
  `news_revisions_to_content` chains them with `supersedes_revision_id`.
* `origin_id` names the information origin. Syndicated copies and reposts of
  one wire story share it. Without one, each story is its own origin.
* Unlicensed items stay private and are not point-in-time eligible.

## Stance

`RuleStanceMethod` (`rfa-rule-stance/1`) is deterministic. A `TopicRule`
decides relevance by entity or whole-word term and gives the hypothesis'
direction. Reliability below 0.40 is `unclear`; framing below 0.10 is
`neutral`; framing between 0.10 and 0.30 is `unclear`; stronger framing
endorses or rejects. `unclear` never becomes `neutral` and never moves belief.

## The series

`belief_at` and `belief_series` compute, at each decision time:

| Field | Meaning |
|---|---|
| `log_odds`, `probability` | B(H, t): prior plus the capped, decayed contribution of each origin |
| `change` | B(H, t) minus the previous reading (the primary belief-momentum signal) |
| `effective_origins` | Kish effective count over capped origin weights |
| `attention` | items usable in the trailing window |
| `disagreement` | 1 − \|Σ contributions\| / Σ \|contributions\| |
| `novelty` | share of window origins first seen inside the window |
| `missingness`, `unclear` | share and count of window items the method could not call; 1.0 when nothing was usable |
| `inputs_sha256` | digest of the inputs and settings, for replay |

Only the latest revision of each story usable at t counts, so a correction
changes the series from the moment it was usable and not before. Each
origin's contribution is `cap · tanh(raw / cap)`, so a burst or a repost
chain from one origin is bounded. Decision times are instants; a time in any
timezone gives the same reading as the same instant in UTC.

## Agreement harness

`cohen_kappa`, `calibration` and `agreement_report` compare the stance method
with reference labels keyed by `stance_id`. Labels carry a `kind`.
`synthetic_labels` makes seeded, noisy labels marked `synthetic`; a report on
them carries a warning and `claim_eligible: false`. Only human labels over at
least 200 shared items can be claim-eligible.

## Not done here

* Seeding and freezing the 20 to 30 hypothesis cohort, with topic rules, by
  the maintainer and an independent reviewer (#121).
* Blinded human stance labels and the kappa and calibration check on them (#122).
* Phase 2, the confirmatory predictive test, is gated on both.
