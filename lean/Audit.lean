import Lean
import Cohorts
import Example
import PassRule
import Scoring
/-! Stops the build if any theorem here rests on more than Lean's own three axioms. `sorry` would show up as one more. -/
open Lean Elab Command

run_cmd do
  let env ← getEnv
  let own := [`Hypothesis, `CohortChecks, `Cohorts, `Example, `PassRule, `Scoring]
  let mut checked := 0
  for (name, info) in env.constants.map₁.toList do
    let some i := env.getModuleIdxFor? name | continue
    unless own.contains env.header.moduleNames[i.toNat]! && info matches .thmInfo _ do continue
    for a in ← liftCoreM (collectAxioms name) do
      unless [``propext, ``Classical.choice, ``Quot.sound].contains a do throwError "{name} rests on {a}"
    unless name.isInternalDetail do checked := checked + 1
  logInfo m!"{checked} theorems, no added axioms"
