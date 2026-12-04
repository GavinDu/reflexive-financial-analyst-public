"""Hidden news factors: factorization of news into latent market drivers.

Lives under reflexive.research because it is RESEARCH, not production:
effectiveness must be proven (see effectiveness.run_effectiveness) before
any of this informs the portfolio.

Research question: can historical cross-asset event responses reveal
hidden market factors invisible directly, transferred to new market states
via synthetic events -- measured by KL divergence between conditional
and unconditional return distributions?
"""
from .universe import LATENT_UNIVERSE, ECONOMIC_FACTORS, FOCUS_ASSETS
from .factors import (extract_latent_factors, estimate_betas, beta_at,
                      factor_neutral_returns, economic_factor_returns)
from .events import (EventRecord, detect_price_shocks, make_events,
                     build_event_matrix, events_from_newsdb)
from .groups import (response_signatures, group_by_signature,
                     group_coherence)
from .conflicts import (EVENT_FACTOR_PRESSURE, current_pressures,
                        detect_conflicts, asset_factor_betas)
from .synthetic import (state_distances, synthetic_event, similar_events,
                        contradictory_events)
from .distributions import (kl_divergence, conditional_distributions,
                            scenario_mixture, event_response_kl)
from .walkforward import walk_forward_event_score, summarize_walk_forward
from .hidden import unexplained_events, propose_candidate_factors
from .mvp import run_mvp, print_mvp
from .effectiveness import run_effectiveness

__all__ = [
    "LATENT_UNIVERSE", "ECONOMIC_FACTORS", "FOCUS_ASSETS",
    "extract_latent_factors", "estimate_betas", "beta_at",
    "factor_neutral_returns", "economic_factor_returns",
    "EventRecord", "detect_price_shocks", "make_events",
    "build_event_matrix", "events_from_newsdb",
    "response_signatures", "group_by_signature", "group_coherence",
    "EVENT_FACTOR_PRESSURE", "current_pressures", "detect_conflicts",
    "asset_factor_betas",
    "state_distances", "synthetic_event", "similar_events",
    "contradictory_events",
    "kl_divergence", "conditional_distributions", "scenario_mixture",
    "event_response_kl",
    "walk_forward_event_score", "summarize_walk_forward",
    "unexplained_events", "propose_candidate_factors",
    "run_mvp", "print_mvp",
    "run_effectiveness",
]
