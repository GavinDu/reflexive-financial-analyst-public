import ReadCohort
/-! What every new cohort has to pass before it is frozen. Cohorts.lean applies it. -/
namespace Hyp

/-- No single figure can make both rules come true. -/
def clash (a b : Rule) : Bool :=
  match a.cmp, b.cmp with
  | .gt, .lt | .gt, .le | .ge, .lt => decide (b.threshold ≤ a.threshold)
  | .ge, .le => decide (b.threshold < a.threshold)
  | .lt, .gt | .le, .gt | .lt, .ge => decide (a.threshold ≤ b.threshold)
  | .le, .ge => decide (a.threshold < b.threshold)
  | _, _ => false

/-- `clash` is exactly right: it says yes when, and only when, no figure fits both. -/
theorem clash_is_right (a b : Rule) :
    clash a b = true ↔ ¬ ∃ v, meets a.cmp v a.threshold = true ∧ meets b.cmp v b.threshold = true := by
  have mid : (a.threshold + b.threshold) / 2 * 2 = a.threshold + b.threshold := by grind
  constructor
  · rintro h ⟨v, h1, h2⟩
    unfold clash at h
    cases ha : a.cmp <;> cases hb : b.cmp <;> simp [ha, hb, meets] at h h1 h2 <;> grind
  · intro h
    apply Classical.byContradiction; intro hc
    apply h
    unfold clash at hc
    cases ha : a.cmp <;> cases hb : b.cmp <;> simp [ha, hb, meets] at hc ⊢
    all_goals first
      | exact ⟨a.threshold, by grind, by grind⟩
      | exact ⟨b.threshold, by grind, by grind⟩
      | exact ⟨(a.threshold + b.threshold) / 2, by grind, by grind⟩
      | exact ⟨max a.threshold b.threshold + 1, by grind, by grind⟩
      | exact ⟨min a.threshold b.threshold - 1, by grind, by grind⟩

def pairs : List Row → List (Row × Row)
  | [] => []
  | a :: l => l.map (a, ·) ++ pairs l

/-- Pairs about the same figure, on whatever dates, whose conditions exclude each other. With the same date
that is a contradiction. With two dates it is only possible if the figure may move that far, so someone has to say so. -/
def toExplain (rows : List Row) : List (String × String) :=
  ((pairs rows).filter fun p => p.1.source == p.2.source && p.1.observable == p.2.observable && clash p.1.rule p.2.rule).map
    fun p => (p.1.id, p.2.id)

/-- What a cohort must pass before it is frozen. `explained` is typed in by the reviewer. -/
structure Sound (rows : List Row) (explained : List (String × String)) : Prop where
  window : ∀ r ∈ rows, r.rule.opens + 1 < r.rule.closes
  noSurprise : toExplain rows = explained
  dated : ∀ r ∈ rows, r.period.isSome = true

end Hyp
