/-!
General facts about scoring a stated chance by its squared error, for any chance. No Python code in this repo scores the
cohort yet, so nothing is compared here. Whoever writes that code should add it to Compare.lean.
-/
namespace Hyp

/-- Leaning away from a benchmark `q` that is right earns nothing on average. -/
theorem lean_earns_nothing (q lean : Rat) : q * (lean * (1 - q)) + (1 - q) * (lean * (0 - q)) = 0 := by grind

/-- The base rate `(hits + 1) / (n + 2)` for yes and for no add up to one. -/
theorem benchmark_sides_add_up (n ok : Rat) (h : 0 ≤ n) : (ok + 1) / (n + 2) + ((n - ok) + 1) / (n + 2) = 1 := by
  have : n + 2 ≠ 0 := by grind
  grind

/-- Whoever believes `p` does best, on average, by saying `p`. -/
theorem honest_odds_are_best (p m : Rat) :
    p * ((p - 1) * (p - 1)) + (1 - p) * (p * p) ≤ p * ((m - 1) * (m - 1)) + (1 - p) * (m * m) := by
  have h : (p * ((m - 1) * (m - 1)) + (1 - p) * (m * m)) - (p * ((p - 1) * (p - 1)) + (1 - p) * (p * p)) = (m - p) * (m - p) := by grind
  have s : 0 ≤ (m - p) * (m - p) := by
    rcases Rat.le_total (a := 0) (b := m - p) with a | a
    · exact Rat.mul_nonneg a a
    · have b : 0 ≤ -(m - p) := by grind
      have := Rat.mul_nonneg b b; grind
  grind

end Hyp
