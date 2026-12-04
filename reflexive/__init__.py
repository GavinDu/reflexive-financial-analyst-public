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
    align_macro_to_daily as align_macro_to_daily,
)
from data_loader.market import (
    fetch_fred as fetch_fred,
)
from data_loader.market import (
    fetch_offhours as fetch_offhours,
)
from data_loader.market import (
    fetch_prices as fetch_prices,
)
from data_loader.market import (
    make_synthetic_paxg as make_synthetic_paxg,
)
from data_loader.market import (
    weekend_drift as weekend_drift,
)
from data_loader.market import (
    weekend_fear_gauge as weekend_fear_gauge,
)

from .bayes import investigate as investigate
from .bayes.cases import (
    approve_edge_case as approve_edge_case,
)
from .bayes.cases import (
    approved_edges as approved_edges,
)
from .bayes.cases import (
    open_cases_for_report as open_cases_for_report,
)
from .bayes.cases import (
    open_mispricing_case as open_mispricing_case,
)
from .bayes.mispricing import (
    Assumption as Assumption,
)
from .bayes.mispricing import (
    Posterior as Posterior,
)
from .bayes.mispricing import (
    bayesian_update as bayesian_update,
)
from .bayes.mispricing import (
    evidence_for_assumption as evidence_for_assumption,
)
from .bayes.mispricing import (
    extract_implied_prior as extract_implied_prior,
)
from .bayes.mispricing import (
    mispricing_report as mispricing_report,
)
from .bayes.mispricing import (
    repricing_probability as repricing_probability,
)
from .core.config import (
    ENERGY_SHOCK_TEMPLATE as ENERGY_SHOCK_TEMPLATE,
)
from .core.config import (
    FRED_SERIES as FRED_SERIES,
)
from .core.config import (
    OFFHOURS as OFFHOURS,
)
from .core.config import (
    TREND_HORIZONS as TREND_HORIZONS,
)
from .core.config import (
    UNIVERSE as UNIVERSE,
)
from .core.events import (
    decompose_gold_move as decompose_gold_move,
)
from .core.events import (
    detect_energy_shock as detect_energy_shock,
)
from .core.events import (
    liquidation_signature as liquidation_signature,
)
from .core.events import (
    shock_decay_study as shock_decay_study,
)
from .core.factors import (
    factor_expectations as factor_expectations,
)
from .core.factors import (
    factor_financial_conditions as factor_financial_conditions,
)
from .core.factors import (
    factor_fragility as factor_fragility,
)
from .core.factors import (
    factor_fundamentals as factor_fundamentals,
)
from .core.factors import (
    factor_liquidity as factor_liquidity,
)
from .core.factors import (
    factor_news_sentiment as factor_news_sentiment,
)
from .core.factors import (
    factor_offhours_sentiment as factor_offhours_sentiment,
)
from .core.factors import (
    factor_positioning_flow as factor_positioning_flow,
)
from .core.factors import (
    factor_trend as factor_trend,
)
from .core.factors import (
    factor_valuation as factor_valuation,
)
from .core.factors import (
    factor_volatility as factor_volatility,
)
from .core.gain import estimate_reflexive_gain as estimate_reflexive_gain
from .core.state import (
    MarketState as MarketState,
)
from .core.state import (
    attach_news_sentiment as attach_news_sentiment,
)
from .core.state import (
    attach_offhours as attach_offhours,
)
from .core.state import (
    build_state as build_state,
)
from .core.state import (
    build_state_from_frames as build_state_from_frames,
)
from .core.state import (
    make_synthetic_bars as make_synthetic_bars,
)
from .core.strategies import (
    strategy_monthly_macro_regime as strategy_monthly_macro_regime,
)
from .core.strategies import (
    strategy_quarterly_accelerator as strategy_quarterly_accelerator,
)
from .core.strategies import (
    strategy_short_term_shock as strategy_short_term_shock,
)
from .core.strategies import (
    strategy_weekly_trend as strategy_weekly_trend,
)
from .core.strategies import (
    strategy_yearly_risk_budget as strategy_yearly_risk_budget,
)
from .research.backtest import (
    backtest as backtest,
)
from .research.backtest import (
    print_stats as print_stats,
)
from .utils import (
    acceleration as acceleration,
)
from .utils import (
    rolling_beta as rolling_beta,
)
from .utils import (
    velocity as velocity,
)
from .utils import (
    yoy as yoy,
)
from .utils import (
    zscore as zscore,
)
