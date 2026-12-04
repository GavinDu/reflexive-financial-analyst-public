"""Instrument universe for the latent-factor event model.

Not an ETF-category list: every name is here because it isolates (or
diversifies across) an economic driver the model needs to see. GLD and VOO
are deliberately NOT assumed to be peers -- the grouping module decides
that from event-response signatures, not labels.
"""
from __future__ import annotations

LATENT_UNIVERSE = {
    # precious metals -- the gold-complex response signature
    "GLD": "gold bullion", "IAU": "gold bullion",
    "GDX": "gold miners", "GDXJ": "junior gold miners",
    "SLV": "silver", "SIL": "silver miners",
    # equities -- the aggregate side (VOO lives here)
    "VOO": "S&P 500", "SPY": "S&P 500", "QQQ": "Nasdaq 100",
    "IWM": "small cap", "XLF": "financials", "XLK": "tech",
    "XLE": "energy", "XLI": "industrials", "XLV": "healthcare",
    "XLY": "cons discretionary", "XLP": "staples",
    # rates -- the discount curve
    "TLT": "long Treasuries", "IEF": "mid Treasuries",
    "SHY": "short Treasuries", "TIP": "TIPS",
    # dollar
    "UUP": "dollar index",
    # commodities
    "USO": "crude oil", "DBC": "broad commodities",
    "DBA": "agriculture", "COPX": "copper miners",
    # credit / risk
    "HYG": "high yield", "LQD": "investment grade",
    # crypto -- 24/7 risk-appetite signature
    "BTC-USD": "bitcoin", "ETH-USD": "ethereum",
    # volatility (index, not tradable directly)
    "^VIX": "implied vol",
}

# Interpretable economic-factor proxies, built FROM the universe itself.
# Used for conflict detection and the event->factor pressure map.
# Each is a daily return series; sign conventions documented per factor.
ECONOMIC_FACTORS = {
    "equities": ("SPY", +1.0),    # broad equity risk
    "rates": ("TLT", -1.0),       # rates UP = TLT down
    "usd": ("UUP", +1.0),         # dollar strength
    "oil": ("USO", +1.0),         # energy / supply
    "gold": ("GLD", +1.0),        # safe-haven / monetary metal
    "credit": ("HYG", +1.0),      # credit risk appetite (HY excess over
                                  # duration approximated by HYG itself;
                                  # refined where TLT leg exists)
    "crypto": ("BTC-USD", +1.0),  # crypto risk appetite (24/7)
}

FOCUS_ASSETS = ("GLD", "VOO")
