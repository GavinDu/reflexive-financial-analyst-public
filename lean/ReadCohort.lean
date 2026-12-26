import Lean
import Hypothesis
/-!
Reads a frozen cohort file straight into Lean, so no hypothesis is ever retyped and no copy can go stale.
`cohort rows from "path"` defines `rows : List Row` while Lean compiles, from the same JSON the Python code loads.
The path starts at the top of the repo, where Lean is run.
Decimals become exact fractions. A field this reader doesn't know stops the build instead of being skipped.
-/
open Lean Elab Command

namespace Hyp

structure Row where
  id : String
  source : String
  observable : String
  yesNo : Bool             -- "it rose": answered true or false, read as "answer above 0" with answers 1 and 0
  period : Option String   -- the day or period the figure is for; schema version 1 has no such field
  rule : Rule
  deriving Repr

/-- "2027-01-27T18:00:00Z" as seconds since 1970. Any other shape is refused. -/
def seconds (s : String) : Except String Int := do
  let bad {α} : Except String α := .error s!"not a UTC time to the second: {s}"
  let part (a b : Nat) : Except String Int :=
    match (String.ofList ((s.toList.drop a).take (b - a))).toNat? with | some n => .ok n | none => bad
  unless s.length = 20 ∧ s.toList[10]? = some 'T' ∧ s.toList[19]? = some 'Z' do bad
  let (y, m, d, h, mi, sec) := (← part 0 4, ← part 5 7, ← part 8 10, ← part 11 13, ← part 14 16, ← part 17 19)
  let y' := if m ≤ 2 then y - 1 else y
  let day := 365 * y' + y' / 4 - y' / 100 + y' / 400 + (153 * ((m + 9) % 12) + 2) / 5 + d - 1 - 719468
  return ((day * 24 + h) * 60 + mi) * 60 + sec

def known : List String := ["source_id", "observable", "kind", "comparator", "threshold", "window_end", "resolve_by", "for_period"]

end Hyp
open Hyp

private def rowTerm (h : Json) : CommandElabM (TSyntax `term) := do
  let ok {α} (e : Except String α) : CommandElabM α := match e with | .ok a => pure a | .error m => throwError m
  let id ← ok (h.getObjValAs? String "hypothesis_id")
  let r ← ok (h.getObjVal? "resolution")
  let str (k : String) := ok (r.getObjValAs? String k)
  for (k, _) in (← ok r.getObj?).toList do
    unless known.contains k do throwError "{id}: unknown field {k}"
  let kind ← str "kind"
  let yn := kind == "occurs"
  unless yn || kind == "threshold" do throwError "{id}: unknown kind {kind}"
  let cmp ← if yn then pure ">" else str "comparator"
  let c ← match cmp with
    | ">" => `(Cmp.gt) | ">=" => `(Cmp.ge) | "<" => `(Cmp.lt) | "<=" => `(Cmp.le)
    | x => throwError "{id}: unknown comparator {x}"
  let t : JsonNumber ← if yn then pure 0 else ok (r.getObjValAs? JsonNumber "threshold")
  let num := Syntax.mkNumLit (toString t.mantissa.natAbs)
  let den := Syntax.mkNumLit (toString (10 ^ t.exponent))
  let th ← if t.mantissa < 0 then `((-$num / $den : Rat)) else `(($num / $den : Rat))
  let secs (k : String) : CommandElabM (TSyntax `term) := do
    let n ← ok (seconds (← str k)); return Syntax.mkNumLit (toString n.toNat)
  let p ← match r.getObjVal? "for_period" with
    | .ok (.str s) => `(some $(quote s)) | _ => `(none)
  let y ← if yn then `(true) else `(false)
  `((⟨$(quote id), $(quote (← str "source_id")), $(quote (← str "observable")), $y, $p,
      ⟨$c, $th, $(← secs "window_end"), $(← secs "resolve_by")⟩⟩ : Row))

/-- `cohort NAME from "FILE"`, with the path taken from where Lean is run. -/
elab "cohort " n:ident " from " p:str : command => do
  let j ← match Json.parse (← IO.FS.readFile p.getString) with | .ok j => pure j | .error m => throwError m
  let hs ← match (j.getObjVal? "cohort").bind (·.getObjVal? "hypotheses") |>.bind Json.getArr? with
    | .ok a => pure a | .error m => throwError m
  let ts ← hs.mapM rowTerm
  elabCommand (← `(def $n : List Row := [$ts,*]))
