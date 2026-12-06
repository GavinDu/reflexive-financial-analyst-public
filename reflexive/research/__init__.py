"""Research sandbox.

Nothing here touches live logic without passing promotion gates AND a
human APPROVE review (see registry.finalize_promotion).

- registry: candidate feature registry (research/candidates/)
- risk: risk reports, regime reports, anchored walk-forward, promotion gates
- backtest: vectorized backtester (the original strategies engine)
- nautilus: NautilusTrader event-driven engine (engine choice, not rewrite)
- hidden: hidden news-factor research (latent-factor event model) --
  effectiveness must be PROVEN (hidden.effectiveness) before promotion.
"""

from .registry import Registry

__all__ = ["Registry"]
