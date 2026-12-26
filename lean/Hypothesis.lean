/-!
The rule that settles a hypothesis, written once, and what is proved about it for EVERY row and ANY number of releases.

`settle` is what `reflexive.research.hypothesis_registry.resolve()` has to do. The proofs are about `settle`, not about the
Python code, so `scripts/ci/lean_rules.py` runs both on the same cases (Compare.lean) and fails on any difference.
Change `resolve()` and this file together. Only Lean's own library is used, no Mathlib.
-/
namespace Hyp

inductive Cmp where | gt | ge | lt | le
  deriving DecidableEq, Repr

def meets : Cmp → Rat → Rat → Bool
  | .gt, v, t => decide (t < v)
  | .ge, v, t => decide (t ≤ v)
  | .lt, v, t => decide (v < t)
  | .le, v, t => decide (v ≤ t)

structure Rule where
  cmp : Cmp
  threshold : Rat
  opens : Int        -- window_end, seconds
  closes : Int       -- resolve_by, seconds
  deriving Repr

structure Release where
  at_ : Int
  value : Rat
  named : Bool       -- is the figure for the day or period the statement names?
  deriving Repr, DecidableEq

inductive Answer where | pending | void | yes | no
  deriving DecidableEq, Repr

def counts (r : Rule) (asks : Bool) (asof : Int) (x : Release) : Bool :=
  decide (r.opens < x.at_) && decide (x.at_ ≤ r.closes) && decide (x.at_ ≤ asof) && (!asks || x.named)

/-- No other release that counts came earlier. -/
def isFirst (l : List Release) (x : Release) : Bool := l.all fun y => decide (x.at_ ≤ y.at_)

def verdict (r : Rule) : List Release → Answer
  | [] => .void
  | f :: fs => if fs.all (fun g => decide (g.value = f.value))
               then (if meets r.cmp f.value r.threshold then .yes else .no) else .void

/-- `asks`: does the rule name its day or period (`for_period`)? pb-2027.1, on schema version 1, doesn't. -/
def settle (r : Rule) (asks : Bool) (log : List Release) (asof : Int) : Answer :=
  let l := log.filter (counts r asks asof)
  if l.isEmpty then (if asof < r.closes then .pending else .void) else verdict r (l.filter (isFirst l))

/-! ### An answer never changes later, for any number of releases -/

theorem counts_later (r : Rule) (asks) {asof later : Int} (h : asof ≤ later) {x : Release} (hx : x.at_ ≤ asof) :
    counts r asks later x = counts r asks asof x := by
  have : x.at_ ≤ later := by omega
  simp [counts, hx, this]

theorem isFirst_append {l new : List Release} {x : Release} (hx : ∀ y ∈ new, x.at_ ≤ y.at_) :
    isFirst (l ++ new) x = isFirst l x := by
  unfold isFirst; rw [List.all_append]
  have : (new.all fun y => decide (x.at_ ≤ y.at_)) = true := by simpa using hx
  simp [this]

theorem answer_is_final (r : Rule) (asks : Bool) (log new : List Release) (asof later : Int)
    (h : asof ≤ later) (old : ∀ x ∈ log, x.at_ ≤ asof) (fresh : ∀ x ∈ new, asof < x.at_)
    (given : settle r asks log asof ≠ .pending) :
    settle r asks (log ++ new) later = settle r asks log asof := by
  have e1 : log.filter (counts r asks later) = log.filter (counts r asks asof) :=
    List.filter_congr fun x hx => counts_later r asks h (old x hx)
  unfold settle at given ⊢
  simp only [List.filter_append, e1] at given ⊢
  generalize hl : log.filter (counts r asks asof) = l at given ⊢
  generalize hn : new.filter (counts r asks later) = n
  have fn : ∀ y ∈ n, asof < y.at_ := by
    intro y hy; rw [← hn] at hy; exact fresh y (List.mem_filter.mp hy).1
  have ol : ∀ y ∈ l, y.at_ ≤ asof := by
    intro y hy; rw [← hl] at hy; exact old y (List.mem_filter.mp hy).1
  cases l with
  | nil =>
    have hc : ¬ asof < r.closes := by
      intro hc; simp [hc] at given
    have : n = [] := by
      rw [← hn, List.filter_eq_nil_iff]
      intro x hx hcx
      have := fresh x hx
      simp only [counts, Bool.and_eq_true, decide_eq_true_eq] at hcx
      omega
    subst this
    have : ¬ later < r.closes := by omega
    simp [hc, this]
  | cons a t =>
    have f1 : ((a :: t) ++ n).filter (isFirst ((a :: t) ++ n)) = (a :: t).filter (isFirst (a :: t)) := by
      rw [List.filter_append]
      have z : n.filter (isFirst ((a :: t) ++ n)) = [] := by
        rw [List.filter_eq_nil_iff]
        intro y hy hf
        have := List.all_eq_true.mp hf a (by simp)
        have := fn y hy; have := ol a (by simp)
        simp only [decide_eq_true_eq] at *; omega
      have k : (a :: t).filter (isFirst ((a :: t) ++ n)) = (a :: t).filter (isFirst (a :: t)) :=
        List.filter_congr fun x hx => isFirst_append fun y hy => by have := ol x hx; have := fn y hy; omega
      rw [z, k, List.append_nil]
    simp only [List.cons_append, List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte] at f1 ⊢
    rw [← List.filter_append]
    exact congrArg (verdict r) f1

/-! ### The order of the log does not matter, for any number of releases -/

theorem verdict_perm (r : Rule) {l m : List Release} (p : l.Perm m) : verdict r l = verdict r m := by
  cases l with
  | nil => simp [p.nil_eq]
  | cons a t =>
    cases m with
    | nil => exact absurd p.length_eq (by simp)
    | cons b s =>
      have ha : a ∈ b :: s := p.mem_iff.mp (by simp)
      have hb : b ∈ a :: t := p.mem_iff.mpr (by simp)
      have mem : ∀ x, x ∈ a :: t ↔ x ∈ b :: s := fun x => p.mem_iff
      by_cases h1 : ∀ x ∈ a :: t, x.value = a.value
      · have hab : b.value = a.value := h1 b hb
        have h2 : ∀ x ∈ b :: s, x.value = b.value := fun x hx => by rw [hab]; exact h1 x ((mem x).mpr hx)
        have q1 : (t.all fun g => decide (g.value = a.value)) = true := by
          simpa using fun x hx => h1 x (by simp [hx])
        have q2 : (s.all fun g => decide (g.value = a.value)) = true := by
          simpa using fun x hx => (h2 x (by simp [hx])).trans hab
        simp only [verdict, hab, q1, q2]
      · have h2 : ¬ ∀ x ∈ b :: s, x.value = b.value := by
          intro h; apply h1; intro x hx
          rw [h x ((mem x).mp hx), h a ha]
        have q1 : (t.all fun g => decide (g.value = a.value)) = false := by
          rw [Bool.eq_false_iff]; intro h; apply h1
          intro x hx; rcases List.mem_cons.mp hx with rfl | hx
          · rfl
          · exact by simpa using List.all_eq_true.mp h x hx
        have q2 : (s.all fun g => decide (g.value = b.value)) = false := by
          rw [Bool.eq_false_iff]; intro h; apply h2
          intro x hx; rcases List.mem_cons.mp hx with rfl | hx
          · rfl
          · exact by simpa using List.all_eq_true.mp h x hx
        simp [verdict, q1, q2]

theorem order_does_not_matter (r : Rule) (asks : Bool) {log log' : List Release} (p : log.Perm log') (asof : Int) :
    settle r asks log asof = settle r asks log' asof := by
  have pf := p.filter (counts r asks asof)
  unfold settle
  have e : (log.filter (counts r asks asof)).isEmpty = (log'.filter (counts r asks asof)).isEmpty := by
    rw [Bool.eq_iff_iff, List.isEmpty_iff, List.isEmpty_iff]
    exact ⟨fun h => by rw [h] at pf; exact pf.symm.eq_nil, fun h => by rw [h] at pf; exact pf.eq_nil⟩
  have g : isFirst (log.filter (counts r asks asof)) = isFirst (log'.filter (counts r asks asof)) := by
    funext x; rw [Bool.eq_iff_iff]; unfold isFirst; rw [List.all_eq_true, List.all_eq_true]
    exact ⟨fun h y hy => h y (pf.mem_iff.mpr hy), fun h y hy => h y (pf.mem_iff.mp hy)⟩
  simp only [e, g]
  split
  · rfl
  · exact verdict_perm r (pf.filter _)

/-! ### Is a settled answer about the day the statement names? -/

/-- The figure for the named day is `truth`: every release that is about that day shows it. -/
def Honest (truth : Rat) (log : List Release) : Prop := ∀ x ∈ log, x.named = true → x.value = truth

/-- If a release must say which day it is for, a settled answer is always the right one. -/
theorem right_day_if_asked (r : Rule) (log : List Release) (asof : Int) (truth : Rat) (h : Honest truth log)
    (a : Answer) (ha : settle r true log asof = a) (s : a = .yes ∨ a = .no) :
    (a = .yes) ↔ meets r.cmp truth r.threshold = true := by
  subst ha
  unfold settle at s ⊢
  generalize hl : log.filter (counts r true asof) = l at s ⊢
  simp only [] at s ⊢
  split at s
  · split at s <;> simp at s
  · rename_i ne
    generalize hf : l.filter (isFirst l) = f at s ⊢
    cases f with
    | nil => simp [verdict] at s
    | cons a t =>
      have m1 : a ∈ l := by
        have : a ∈ l.filter (isFirst l) := by rw [hf]; simp
        exact (List.mem_filter.mp this).1
      have m2 : a ∈ log ∧ counts r true asof a = true := by rw [← hl] at m1; exact List.mem_filter.mp m1
      have v : a.value = truth := h a m2.1 (by have := m2.2; simp [counts] at this; exact this.2)
      simp only [verdict, v] at s ⊢
      split at s
      · rename_i q; simp only [q, ↓reduceIte] ; split <;> simp_all
      · simp at s

/-- If a rule names no day, every row with a window of two seconds or more can be settled by another day's figure. -/
theorem wrong_day_possible (r : Rule) (w : r.opens + 1 < r.closes) :
    ∃ log truth, Honest truth log ∧ settle r false log r.closes = .yes ∧ meets r.cmp truth r.threshold = false := by
  have good : ∃ v, meets r.cmp v r.threshold = true := by
    cases h : r.cmp
    · exact ⟨r.threshold + 1, by simp [meets]; grind⟩
    · exact ⟨r.threshold, by simp [meets]⟩
    · exact ⟨r.threshold - 1, by simp [meets]; grind⟩
    · exact ⟨r.threshold, by simp [meets]⟩
  have bad : ∃ v, meets r.cmp v r.threshold = false := by
    cases h : r.cmp
    · exact ⟨r.threshold, by simp [meets]⟩
    · exact ⟨r.threshold - 1, by simp [meets]; grind⟩
    · exact ⟨r.threshold, by simp [meets]⟩
    · exact ⟨r.threshold + 1, by simp [meets]; grind⟩
  obtain ⟨g, hg⟩ := good; obtain ⟨b, hb⟩ := bad
  refine ⟨[⟨r.opens + 1, g, false⟩, ⟨r.opens + 2, b, true⟩], b, ?_, ?_, hb⟩
  · intro x hx; simp at hx; rcases hx with rfl | rfl <;> simp
  · have h1 : r.opens < r.opens + 1 := by omega
    have h2 : r.opens < r.opens + 2 := by omega
    have h3 : r.opens + 1 ≤ r.closes := by omega
    have h4 : r.opens + 2 ≤ r.closes := by omega
    have h5 : ¬ r.opens + 2 ≤ r.opens + 1 := by omega
    have h6 : r.opens + 1 ≤ r.opens + 2 := by omega
    simp [settle, counts, isFirst, verdict, h1, h2, h3, h4, h5, h6, hg]

/-- Logged out of order, a given answer can flip. `answer_is_final` needs releases logged in order. -/
theorem late_logging_can_flip (r : Rule) (w : r.opens + 1 < r.closes) :
    ∃ first late, settle r false [first] r.closes = .yes ∧ settle r false [first, late] r.closes = .no := by
  have good : ∃ v, meets r.cmp v r.threshold = true := by
    cases h : r.cmp
    · exact ⟨r.threshold + 1, by simp [meets]; grind⟩
    · exact ⟨r.threshold, by simp [meets]⟩
    · exact ⟨r.threshold - 1, by simp [meets]; grind⟩
    · exact ⟨r.threshold, by simp [meets]⟩
  have bad : ∃ v, meets r.cmp v r.threshold = false := by
    cases h : r.cmp
    · exact ⟨r.threshold, by simp [meets]⟩
    · exact ⟨r.threshold - 1, by simp [meets]; grind⟩
    · exact ⟨r.threshold, by simp [meets]⟩
    · exact ⟨r.threshold + 1, by simp [meets]; grind⟩
  obtain ⟨g, hg⟩ := good; obtain ⟨b, hb⟩ := bad
  refine ⟨⟨r.opens + 2, g, true⟩, ⟨r.opens + 1, b, true⟩, ?_, ?_⟩
  all_goals
    have h1 : r.opens < r.opens + 1 := by omega
    have h2 : r.opens < r.opens + 2 := by omega
    have h3 : r.opens + 1 ≤ r.closes := by omega
    have h4 : r.opens + 2 ≤ r.closes := by omega
    have h5 : ¬ r.opens + 2 ≤ r.opens + 1 := by omega
    have h6 : r.opens + 1 ≤ r.opens + 2 := by omega
    simp [settle, counts, isFirst, verdict, h1, h2, h3, h4, h5, h6, hg, hb]

end Hyp
