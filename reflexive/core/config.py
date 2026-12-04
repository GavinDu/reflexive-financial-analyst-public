"""Configuration: universes, FRED series, shock templates."""
from __future__ import annotations

import numpy as np
import pandas as pd

UNIVERSE = {
    "SPY": "US large-cap equities",
    "TLT": "Long-duration Treasuries",
    "HYG": "High-yield credit",
    "GLD": "Gold",
    "UUP": "US dollar index",
    "USO": "Crude oil",
    "BTC-USD": "Bitcoin (24/7)",
    "ETH-USD": "Ethereum (24/7)",
}

# FRED series used for macro factors. All free; need FRED_API_KEY.
FRED_SERIES = {
    "NFCI": "Chicago Fed National Financial Conditions Index",
    "ANFCI": "NFCI adjusted for macro conditions",
    "STLFSI": "St. Louis Fed Financial Stress Index",
    "BAMLH0A0HYM2": "ICE BofA US High Yield spread",
    "BAMLC0A0CM": "ICE BofA US Corporate (IG) spread",
    "DGS10": "10-year Treasury yield",
    "DGS2": "2-year Treasury yield",
    "T10YIE": "10-year breakeven inflation",
    "INDPRO": "Industrial production index",
    "PAYEMS": "Nonfarm payrolls",
    "CPIAUCSL": "CPI (all urban consumers)",
    "UNRATE": "Unemployment rate",
    "M2SL": "M2 money stock",
    "WALCL": "Fed balance sheet (total assets)",
}

TREND_HORIZONS = (5, 21, 63, 126, 252)  # trading days


# 24/7 / off-hours instruments -- the "暗盘" (off-hours) feed.
# PAXG-USD is PAX Gold: 1 token = 1 fine troy ounce of LBMA vault gold,
# trading 24/7 (including weekends when COMEX/SGE are shut).
OFFHOURS = {
    "PAXG-USD": "PAX Gold token, 24/7 (incl. weekends)",
    "BTC-USD": "Bitcoin spot, 24/7 (incl. weekends)",
    "ETH-USD": "Ethereum spot, 24/7 (incl. weekends)",
    "GC=F": "COMEX gold front-month futures (Sun-Fri)",
    "BZ=F": "Brent crude front-month futures",
    "DX-Y.NYB": "US Dollar Index",
    "^VIX": "CBOE Volatility Index",
}

# Labeled template: Oct 2026 Hormuz / Ukraine energy shock.
# See events/oct2026_hormuz_ukraine.md for the full case study.
ENERGY_SHOCK_TEMPLATE = {
    "name": "oct2026_hormuz_ukraine",
    "brent_spike_thresh": 0.04,   # +4% daily Brent move
    "gold_24h_divergence": True,   # PAXG fell while haven bid was expected
    "channels": ["rates", "haven", "liquidation"],
}
