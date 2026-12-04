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
from .core.config import (UNIVERSE, FRED_SERIES, TREND_HORIZONS, OFFHOURS,
                          ENERGY_SHOCK_TEMPLATE)
from data_loader.market import (fetch_prices, fetch_fred, align_macro_to_daily,
                        fetch_offhours, weekend_drift, weekend_fear_gauge,
                        make_synthetic_paxg)
from .utils import zscore, velocity, acceleration, rolling_beta, yoy
from .core.factors import (factor_trend, factor_volatility, factor_liquidity,
                           factor_positioning_flow, factor_fragility,
                           factor_financial_conditions, factor_fundamentals,
                           factor_valuation, factor_expectations,
                           factor_offhours_sentiment, factor_news_sentiment)
from .core.gain import estimate_reflexive_gain
from .core.events import (shock_decay_study, decompose_gold_move,
                          liquidation_signature, detect_energy_shock)
from .core.state import (MarketState, make_synthetic_bars,
                         build_state_from_frames, build_state, attach_offhours,
                         attach_news_sentiment)
from .core.strategies import (strategy_short_term_shock, strategy_weekly_trend,
                              strategy_monthly_macro_regime,
                              strategy_quarterly_accelerator,
                              strategy_yearly_risk_budget)
from .research.backtest import backtest, print_stats
from .bayes.mispricing import (Assumption, Posterior, bayesian_update,
                               evidence_for_assumption, extract_implied_prior,
                               mispricing_report, repricing_probability)
from .bayes.cases import (approved_edges, approve_edge_case,
                          open_cases_for_report, open_mispricing_case)
from .bayes import investigate as investigate
