"""Reflexive financial analyst: Soros reflexivity as a control system.

Package layout (by feature):
  reflexive.core      market-state framework (10 factors, gain, strategies)
  reflexive.bayes     BAYESIAN REASONING CORE (mispricing, cases, investigate)
  reflexive.research  research sandbox (registry, risk, backtests, hidden factors)
  reflexive.platform  daily event loop (snapshot -> briefing)
  data_loader         external data adapters + validated news-event storage

The flat names below are the stable public API; the hierarchy above is
where the code actually lives.
"""

from data_loader.market import (
    align_macro_to_daily,
    fetch_fred,
    fetch_offhours,
    fetch_prices,
    make_synthetic_paxg,
    weekend_drift,
    weekend_fear_gauge,
)

from .bayes import investigate as investigate
from .bayes.cases import (
    approve_edge_case,
    approved_edges,
    open_cases_for_report,
    open_mispricing_case,
)
from .bayes.mispricing import (
    Assumption,
    Posterior,
    bayesian_update,
    evidence_for_assumption,
    extract_implied_prior,
    mispricing_report,
    repricing_probability,
)
from .core.config import (
    ENERGY_SHOCK_TEMPLATE,
    FRED_SERIES,
    OFFHOURS,
    TREND_HORIZONS,
    UNIVERSE,
)
from .core.events import (
    decompose_gold_move,
    detect_energy_shock,
    liquidation_signature,
    shock_decay_study,
)
from .core.factors import (
    factor_expectations,
    factor_financial_conditions,
    factor_fragility,
    factor_fundamentals,
    factor_liquidity,
    factor_news_sentiment,
    factor_offhours_sentiment,
    factor_positioning_flow,
    factor_trend,
    factor_valuation,
    factor_volatility,
)
from .core.gain import estimate_reflexive_gain
from .core.state import (
    MarketState,
    attach_news_sentiment,
    attach_offhours,
    build_state,
    build_state_from_frames,
    make_synthetic_bars,
)
from .core.strategies import (
    strategy_monthly_macro_regime,
    strategy_quarterly_accelerator,
    strategy_short_term_shock,
    strategy_weekly_trend,
    strategy_yearly_risk_budget,
)
from .research.backtest import backtest, print_stats
from .utils import acceleration, rolling_beta, velocity, yoy, zscore


__all__ = [
    "acceleration",
    "align_macro_to_daily",
    "approve_edge_case",
    "approved_edges",
    "Assumption",
    "attach_news_sentiment",
    "attach_offhours",
    "backtest",
    "bayesian_update",
    "build_state",
    "build_state_from_frames",
    "decompose_gold_move",
    "detect_energy_shock",
    "ENERGY_SHOCK_TEMPLATE",
    "estimate_reflexive_gain",
    "evidence_for_assumption",
    "extract_implied_prior",
    "factor_expectations",
    "factor_financial_conditions",
    "factor_fragility",
    "factor_fundamentals",
    "factor_liquidity",
    "factor_news_sentiment",
    "factor_offhours_sentiment",
    "factor_positioning_flow",
    "factor_trend",
    "factor_valuation",
    "factor_volatility",
    "fetch_fred",
    "fetch_offhours",
    "fetch_prices",
    "FRED_SERIES",
    "investigate",
    "liquidation_signature",
    "make_synthetic_bars",
    "make_synthetic_paxg",
    "MarketState",
    "mispricing_report",
    "OFFHOURS",
    "open_cases_for_report",
    "open_mispricing_case",
    "Posterior",
    "print_stats",
    "repricing_probability",
    "rolling_beta",
    "shock_decay_study",
    "strategy_monthly_macro_regime",
    "strategy_quarterly_accelerator",
    "strategy_short_term_shock",
    "strategy_weekly_trend",
    "strategy_yearly_risk_budget",
    "TREND_HORIZONS",
    "UNIVERSE",
    "velocity",
    "weekend_drift",
    "weekend_fear_gauge",
    "yoy",
    "zscore",
]
