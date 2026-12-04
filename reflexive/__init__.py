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
from .core.config import (
    UNIVERSE as UNIVERSE,
    FRED_SERIES as FRED_SERIES,
    TREND_HORIZONS as TREND_HORIZONS,
    OFFHOURS as OFFHOURS,
    ENERGY_SHOCK_TEMPLATE as ENERGY_SHOCK_TEMPLATE,
)
from data_loader.market import (
    fetch_prices as fetch_prices,
    fetch_fred as fetch_fred,
    align_macro_to_daily as align_macro_to_daily,
    fetch_offhours as fetch_offhours,
    weekend_drift as weekend_drift,
    weekend_fear_gauge as weekend_fear_gauge,
    make_synthetic_paxg as make_synthetic_paxg,
)
from .utils import (
    zscore as zscore,
    velocity as velocity,
    acceleration as acceleration,
    rolling_beta as rolling_beta,
    yoy as yoy,
)
from .core.factors import (
    factor_trend as factor_trend,
    factor_volatility as factor_volatility,
    factor_liquidity as factor_liquidity,
    factor_positioning_flow as factor_positioning_flow,
    factor_fragility as factor_fragility,
    factor_financial_conditions as factor_financial_conditions,
    factor_fundamentals as factor_fundamentals,
    factor_valuation as factor_valuation,
    factor_expectations as factor_expectations,
    factor_offhours_sentiment as factor_offhours_sentiment,
    factor_news_sentiment as factor_news_sentiment,
)
from .core.gain import estimate_reflexive_gain as estimate_reflexive_gain
from .core.events import (
    shock_decay_study as shock_decay_study,
    decompose_gold_move as decompose_gold_move,
    liquidation_signature as liquidation_signature,
    detect_energy_shock as detect_energy_shock,
)
from .core.state import (
    MarketState as MarketState,
    make_synthetic_bars as make_synthetic_bars,
    build_state_from_frames as build_state_from_frames,
    build_state as build_state,
    attach_offhours as attach_offhours,
    attach_news_sentiment as attach_news_sentiment,
)
from .core.strategies import (
    strategy_short_term_shock as strategy_short_term_shock,
    strategy_weekly_trend as strategy_weekly_trend,
    strategy_monthly_macro_regime as strategy_monthly_macro_regime,
    strategy_quarterly_accelerator as strategy_quarterly_accelerator,
    strategy_yearly_risk_budget as strategy_yearly_risk_budget,
)
from .research.backtest import (
    backtest as backtest,
    print_stats as print_stats,
)
from .bayes.mispricing import (
    Assumption as Assumption,
    Posterior as Posterior,
    bayesian_update as bayesian_update,
    evidence_for_assumption as evidence_for_assumption,
    extract_implied_prior as extract_implied_prior,
    mispricing_report as mispricing_report,
    repricing_probability as repricing_probability,
)
from .bayes.cases import (
    approved_edges as approved_edges,
    approve_edge_case as approve_edge_case,
    open_cases_for_report as open_cases_for_report,
    open_mispricing_case as open_mispricing_case,
)
from .bayes import investigate as investigate
