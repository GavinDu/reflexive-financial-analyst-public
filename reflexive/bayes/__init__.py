"""Bayesian reasoning core.

The analytical heart of the project:

- mispricing: market-implied prior vs 10-factor posterior (the edge thesis)
- cases: every material edge becomes an investigated case, human-gated
- investigate: causal investigation engine -- pgmpy belief networks,
  counterfactuals (do-calculus), value of information
- calibrate: grid-search evidence sensitivities against labeled cases

Reasoning flow: state (core) -> mispricing (edge?) -> cases (investigate) ->
human approval. Nothing becomes a position without passing through here.
"""
from . import calibrate as calibrate
from . import investigate as investigate
from .cases import (
                         approve_edge_case,
                         approved_edges,
                         open_cases_for_report,
                         open_mispricing_case,
)
from .mispricing import (
                         EVIDENCE_PARAMS,
                         Assumption,
                         Posterior,
                         bayesian_update,
                         evidence_for_assumption,
                         extract_implied_prior,
                         mispricing_report,
                         repricing_probability,
)

__all__ = [
                         "EVIDENCE_PARAMS",
                         "Assumption",
                         "Posterior",
                         "approve_edge_case",
                         "approved_edges",
                         "bayesian_update",
                         "calibrate",
                         "evidence_for_assumption",
                         "extract_implied_prior",
                         "investigate",
                         "mispricing_report",
                         "open_cases_for_report",
                         "open_mispricing_case",
                         "repricing_probability",
]
