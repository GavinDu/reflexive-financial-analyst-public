import Hypothesis
import PassRule
/-!
Runs the very `settle` and `decision` that the proofs are about on cases from standard input, one a line:

    settle asks comparator opens closes threshold asof at,value,named at,value,named ...
    decide followed by the eleven flags of PassRule.Flags, 0 or 1

Values are whole thousandths. `scripts/ci/lean_rules.py` compares the answers with the Python code.
-/
open Hyp
def cmp : String → Cmp | ">" => .gt | ">=" => .ge | "<" => .lt | _ => .le
def settled (words : List String) : String :=
  match words with
  | q :: c :: o :: e :: t :: a :: rest =>
    let i := fun s : String => s.toInt!
    let rel := rest.map fun r => match r.splitOn "," with
      | [x, v, n] => (⟨i x, (i v : Rat) / 1000, n == "1"⟩ : Release)
      | _ => (⟨0, 0, false⟩ : Release)
    match settle ⟨cmp c, (i t : Rat) / 1000, i o, i e⟩ (q == "1") rel (i a) with
    | .pending => "pending" | .void => "void" | .yes => "true" | .no => "false"
  | _ => "bad"
def decided (flags : List String) : String :=
  match flags.map (· == "1") with
  | [a, b, c, d, e, f, g, h, i, j, k] =>
    match decision ⟨a, b, c, d, e, f, g, h, i, j, k⟩ with
    | .reject => "reject" | .notEnough => "insufficient_evidence" | .watch => "keep_watching"
    | .approve => "candidate_for_approval" | .evolve => "evolve_and_retest"
  | _ => "bad"
def one (line : String) : String :=
  match (line.splitOn " ").filter (· ≠ "") with
  | "settle" :: rest => settled rest
  | "decide" :: rest => decided rest
  | _ => "bad"
def main : IO Unit := do
  let s ← (← IO.getStdin).readToEnd
  for l in s.splitOn "\n" do if l ≠ "" then IO.println (one l)
