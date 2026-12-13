# Design review: paper-driven research pipeline (2026-12-13)

Status: work in progress on branch `feat/paper-pipeline-review`. Research only; nothing here changes the live flow.

## What exists on main (e0d3eb5)
- `reflexive/research/registry.py`: sandbox registry, walk-forward promotion protocol, human approval gate.
- `reflexive/research/baselines.py`: B0/B1/B2 ladder scored by CRPS with a paired block bootstrap.
- `trial_registry.py`, `matched_fold_evaluation.py`: trial-family manifests and matched-fold OOS evaluation.
- No code for paper intake, implementability scoring, or the three fates (integrate / keep independent / discard).

## Findings
1. **Approval gate (fixed on this branch).** `finalize_promotion` accepted any APPROVE ever recorded, so a later REJECT did not revoke it. Any reviewer string counted, including the pipeline itself. The approval was not bound to the report or code. `promoted_features()` trusted the `status` field in the candidate JSON, so a hand edit made a feature live.
2. **Registry integrity (fixed).** Candidate ids were a 4-digit hash bucket per kind and day; re-registering the same name and target overwrote the record, even a promoted one, and erased a trial. `trial_count()` counted current files, so deletes lowered the multiple-testing budget.
3. **Latent bug (fixed).** `rfa/research.py` read `candidate.report_sha256`, a field `Candidate` never had.
4. **Multiple testing (partly fixed).** Gates were fixed (OOS Sharpe >= 0.5) however many trials ran. The trial count was reported but not used. Added a deflated-Sharpe gate that rises with the ledger's trial count.
5. **Wrong out-of-sample boundary (designed, screen done).** A paper's results are in-sample up to max(sample end, publication date). Walk-forward over history the authors already saw is replication, not OOS. The screen now requires post-publication history; the fate test must use only that period.
6. **Selection on headline Sharpe.** Ranking papers by reported performance picks the most overfit ones. The screen excludes claimed Sharpe from the score.
7. **B1 ladder not wired in.** The promotion protocol compares against SPY only; the ladder can't score an external candidate. The fate evaluator needs a candidate-vs-B1 paired test.
8. **Costs.** One flat 5 bps. Needs cost stress (2x, 3x) and a break-even cost (helper written).
9. **Sandbox isolation.** Candidate targets were any importable path. Added a sandbox package and a static AST guard (no IO, network, subprocess, broker, platform, registry or approval imports). It is not an OS sandbox.
10. **Provenance.** Reports lacked code, params and data hashes. Reports now carry code and params hashes and the trial count; data panel hash and vintage still wait on the provider schema thread.
11. **Docs.** `risk.walk_forward` says "anchored" but uses a rolling window.

## Limits
Approval enforcement is in-process Python. A process that can write the investigation store can still forge a review row; signing would need a key the pipeline never holds.
