import CohortChecks
/-!
Every frozen cohort, read from its own file. `scripts/ci/lean_rules.py` fails if a cohort file isn't read here
or isn't proved `Sound`; only pb-2027.1 is excused.

A new cohort needs two lines, with the pairs its reviewer has explained in the brackets:

    cohort next from "research/hypotheses/NAME/frozen_cohort.json"
    theorem next_is_sound : Sound next [] := by constructor <;> decide +kernel
-/
open Hyp

/-! ### pb-2027.1, frozen on schema version 1, before rules had to name a day -/

cohort pb from "research/hypotheses/pb-2027.1/frozen_cohort.json"

theorem pb_windows : pb.length = 24 ∧ ∀ r ∈ pb, r.rule.opens + 1 < r.rule.closes := by decide +kernel
/-- The pairs a reviewer would have been asked about. The June and July one is `Hyp.fed_june_july`. -/
theorem pb_to_explain : toExplain pb = [("fed-hike-2027-01", "fed-cut-2027-07"), ("fed-upper-2027-03", "fed-cut-2027-07"),
    ("fed-upper-2027-06", "fed-cut-2027-07"), ("brent-low-2027-03", "brent-high-2027-06")] := by decide +kernel
/-- The known gap, written down: no row of pb-2027.1 says which day its figure is for ... -/
theorem pb_not_dated : ∀ r ∈ pb, r.period = none := by decide +kernel
/-- ... so pb-2027.1 would not pass today's rule. -/
theorem pb_would_not_pass (e : List (String × String)) : ¬ Sound pb e := fun h => by
  have := h.dated; revert this; decide +kernel
/-- ... and for each of the 24 another day's figure can settle it, whatever the threshold. -/
theorem pb_wrong_day : ∀ r ∈ pb, ∃ log truth,
    Honest truth log ∧ settle r.rule false log r.rule.closes = .yes ∧ meets r.rule.cmp truth r.rule.threshold = false :=
  fun r h => wrong_day_possible r.rule (pb_windows.2 r h)

/-! The June and July pair, explained. -/

/-- Upper end of the Fed range in quarter points. At most 0.50 a meeting: June 4.75 or more and July below 4.25 exclude each other. -/
theorem fed_june_july (jun jul : Int) (step : jun - jul ≤ 2) : ¬ (19 ≤ jun ∧ jul < 17) := by omega

/-- With 0.75 at one meeting both can come true, so the step limit is an assumption and not a law. -/
theorem fed_june_july_needs_the_step : ∃ jun jul : Int, 19 ≤ jun ∧ jul < 17 ∧ jun - jul = 3 := ⟨19, 16, by omega⟩
