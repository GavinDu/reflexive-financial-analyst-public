/-! The pass rule for strategies as one formula. The fake-skill checks can only take an approval away afterwards; they aren't modelled here. -/
namespace Hyp
inductive Decision where | reject | notEnough | watch | approve | evolve
  deriving DecidableEq, Repr

/-- What `_decide` in reflexive/exploration/verdict.py looks at, in its own order. -/
structure Flags where
  hardFault : Bool
  modelMayKnow : Bool
  newsScoredLate : Bool
  madeUpData : Bool
  realLaterData : Bool
  tooFewDays : Bool
  paperNotReproduced : Bool
  hasEdge : Bool
  someConditionHelps : Bool
  complementsProduction : Bool
  weak : Bool

/-- Has to give the same answer as `_decide`. Compare.lean runs both on every combination of the flags. -/
def decision (f : Flags) : Decision :=
  if f.hardFault then .reject else if f.modelMayKnow || f.newsScoredLate || f.madeUpData || f.tooFewDays then .notEnough
  else if f.paperNotReproduced then .reject else if f.hasEdge then (if f.realLaterData then .approve else .watch)
  else if f.someConditionHelps || f.complementsProduction then .evolve else if f.weak then .reject else .watch

/-- Only real evidence from after publication, clean and with an edge, goes to a person for approval. Made-up data never does. -/
theorem only_clean_edges_go_forward (f : Flags)
    (w : ¬ (f.madeUpData = true ∧ f.realLaterData = true)) :
    decision f = .approve ↔ f.realLaterData = true ∧ f.hasEdge = true ∧ f.hardFault = false ∧ f.modelMayKnow = false ∧
      f.newsScoredLate = false ∧ f.tooFewDays = false ∧ f.paperNotReproduced = false := by
  rcases f with ⟨a, b, c, d, e, g, h, i, j, k, l⟩
  cases a <;> cases b <;> cases c <;> cases d <;> cases e <;> cases g <;> cases h <;> cases i <;> simp_all [decision] <;> grind

end Hyp
