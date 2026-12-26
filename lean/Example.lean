import CohortChecks
/-! A made-up cohort of two rows that passes. `scripts/ci/lean_rules.py` also breaks it in four ways, and Lean has to refuse each. -/
open Hyp
cohort next from "lean/example/frozen_cohort.json"

theorem next_is_sound : Sound next [("made-up-rate-march", "made-up-rate-june")] := by constructor <;> decide +kernel

/-- With a day on every row, a settled answer is always about that day, for any log and any number of releases. -/
theorem next_is_never_settled_by_another_day : ∀ r ∈ next, ∀ log asof truth, Honest truth log →
    ∀ a, settle r.rule r.period.isSome log asof = a → (a = .yes ∨ a = .no) → (a = .yes ↔ meets r.rule.cmp truth r.rule.threshold = true) := by
  intro r hr log asof truth h a ha
  rw [next_is_sound.dated r hr] at ha
  exact right_day_if_asked r.rule log asof truth h a ha
