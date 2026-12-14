"""Paper-driven research pipeline. Research only; nothing here is live.

- intake: typed paper records and a deterministic implementability screen
- sandbox: static isolation checks for candidate code
- fates: integrate / keep independent / discard, decided by a fixed rule on
  post-publication evidence with selection-bias controls
- approval: the human approval gate (the only path out of the sandbox)
- pipeline: the daily run; produces recommendations, never live changes
- simulation: provider news plus synthetic prices and holdings, for running
  the pipeline end to end and checking the fate rule against a known answer
- provider_evaluator: point-in-time provider prices and holdings with a
  verified lineage envelope; the only evidence that can be integrated

Design review: docs/research/paper-pipeline-review-2026-12-13.md
Provider evaluation: docs/research/provider-paper-evaluation.md
"""
