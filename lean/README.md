# The hypothesis rules, proved in Lean

These files prove what a hypothesis rule can and can't do, for every row and any number of releases. They say nothing about whether a hypothesis is likely, whether its sentence means what its rule says, or whether a source publishes on time.

| File | What it holds |
|---|---|
| `Hypothesis.lean` | `settle`, the rule that `resolve()` follows. Proved: a settled answer never changes if releases are logged in order; the order inside the log doesn't matter; if a rule names its day, a settled answer is always about that day. Also proved: without a named day, another day's figure can settle any row |
| `ReadCohort.lean` | reads a `frozen_cohort.json` while Lean compiles, so no row is retyped. An unknown field in a rule stops the build |
| `CohortChecks.lean` | what a new cohort must pass: real windows, a day on every row, and every pair of rows that exclude each other named by its reviewer |
| `Cohorts.lean` | each frozen cohort. pb-2027.1 is on schema version 1 and would not pass today; that is written down as a theorem |
| `PassRule.lean` | the decision of `reflexive/exploration/verdict.py` as one formula |
| `Scoring.lean` | general facts about scoring a stated chance. No Python code here uses them yet |
| `Example.lean`, `example/` | a made-up cohort that passes |
| `Audit.lean` | stops the build if a theorem uses `sorry` or an added axiom |
| `Compare.lean` | runs the same rules on cases, for the comparison with Python |

The proofs are about the rules written here, not about the Python code. So `scripts/ci/lean_rules.py compare` runs both on the same cases and fails on any difference. If you change `resolve()` or `_decide`, change the Lean rule too.

## Run it

Lean is needed only to change these files. The rest of the repo doesn't use it. The version and hash are pinned in `.github/workflows/tests.yml`; the download is 594 MB and takes 3.0 GB unpacked. No Lean package is needed, not even Mathlib.

```bash
python scripts/ci/lean_rules.py prove --lean PATH/TO/bin/lean
python scripts/ci/lean_rules.py compare --lean PATH/TO/bin/lean
```

## Add a cohort

Add two lines to `Cohorts.lean`. The brackets take the pairs that Lean lists and the reviewer has explained.

```lean
cohort next from "research/hypotheses/NAME/frozen_cohort.json"
theorem next_is_sound : Sound next [] := by constructor <;> decide +kernel
```

A newer Lean can break a proof that was fine, so move the pinned version on purpose, in its own pull request.
