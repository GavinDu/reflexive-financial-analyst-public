from __future__ import annotations

import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
run = root / "research" / "runs" / "2026-11-05" / "election_spillover"
x = json.loads((run / "exploration.json").read_text())
x["context"]["case_id"] = "ELECTION-AI-DATACENTER-20261105"
x["context"]["event_window"] = {
    "pre_event": "2026-10-28/2026-11-03",
    "event": "2026-11-04",
    "follow_through": "2026-11-05",
}
x["context"]["source_note"] = (
    "External election reporting was verified against Reuters, CNBC, and NBC News; prices are adjusted-close observations from Yahoo Finance via yfinance."
)
x["evidence"] = {
    "observations": [
        {
            "id": "political_result_policy_signal",
            "family": "political_news",
            "observed": True,
            "description": "Reuters and CNBC report that Democrats won both congressional control and the Texas governor race; reporting highlighted campaign positions favoring tougher limits or a moratorium on data-center development and identified Texas, Georgia, Ohio, and Pennsylvania as important buildout markets.",
            "source_refs": [
                "https://www.reuters.com/business/aerospace-defense/ai-data-center-stocks-dip-renewables-surge-after-democrat-sweep-us-midterm-2026-11-04/",
                "https://www.cnbc.com/2026/11/04/ai-stocks-texas-governor-data-centers.html",
            ],
            "hypothesis_results": {
                "H1": "support",
                "H2": "contradict",
                "H3": "support",
                "H4": "support",
            },
            "likelihood_ratio": 2.5,
            "reliability": 0.85,
        },
        {
            "id": "nov4_sector_rotation",
            "family": "sector_returns",
            "observed": True,
            "description": "On Nov. 4, data-center and power exposures sold off while several hyperscalers and broad indices rose: CRWV -9.90%, CIFR -19.95%, IREN -11.24%, VST -13.83%, GEV -9.30%; AMZN +6.12%, MSFT +6.68%, GOOGL +3.18%, SPY +1.65%, QQQ +0.97%, GLD +3.68%, BTC +3.96%.",
            "source_refs": ["yahoo_finance_adjusted_close_2026-11-04"],
            "hypothesis_results": {
                "H1": "contradict",
                "H2": "contradict",
                "H3": "support",
                "H4": "support",
            },
            "likelihood_ratio": 2.0,
            "reliability": 0.8,
        },
        {
            "id": "nov5_broad_ai_selloff",
            "family": "broad_market_returns",
            "observed": True,
            "description": "On Nov. 5, SPY fell 4.41%, QQQ 6.49%, Nasdaq Composite 5.52%, NVDA 9.26%, CRWV 9.83%, APLD 14.69%, CIFR 14.62%, IREN 16.95%, while IAU rose 0.82% and GLD rose 0.81%.",
            "source_refs": [
                "https://www.nbcnews.com/business/markets/tech-stocks-plunge-ai-midterms-rcna607650",
                "yahoo_finance_adjusted_close_2026-11-05",
            ],
            "hypothesis_results": {
                "H1": "support",
                "H2": "contradict",
                "H3": "contradict",
                "H4": "support",
            },
            "likelihood_ratio": 1.8,
            "reliability": 0.7,
        },
        {
            "id": "concurrent_chip_earnings_contamination",
            "family": "earnings_news",
            "observed": True,
            "description": "NBC reports that mixed Qualcomm and Arm results released Wednesday night helped trigger the Thursday chip-led selloff; Reuters also describes pre-existing concern about AI spending, debt, overcapacity, and uncertain returns.",
            "source_refs": [
                "https://www.nbcnews.com/business/markets/tech-stocks-plunge-ai-midterms-rcna607650",
                "https://www.reuters.com/world/us/trumps-midterm-drubbing-demonstrates-power-data-centre-opponents-2026-11-04/",
            ],
            "hypothesis_results": {
                "H1": "unknown",
                "H2": "support",
                "H3": "unknown",
                "H4": "support",
            },
            "likelihood_ratio": 1.7,
            "reliability": 0.8,
        },
        {
            "id": "policy_execution_unknown",
            "family": "policy_implementation",
            "observed": False,
            "description": "Unresolved: project-level permit pauses, utility and water-cost changes, tax incentives, legal constraints, grandfathering, and relocation responses were not yet measured.",
            "source_refs": [],
            "hypothesis_results": {
                "H1": "support",
                "H2": "support",
                "H3": "support",
                "H4": "support",
            },
            "likelihood_ratio": 2.0,
            "reliability": 0.5,
        },
        {
            "id": "positioning_and_flow_data_missing",
            "family": "positioning_flows",
            "observed": False,
            "description": "Unresolved: options skew, dealer gamma, ETF flows, futures open interest, liquidations, and forced-selling timing were not available in this run.",
            "source_refs": [],
            "hypothesis_results": {
                "H1": "support",
                "H2": "support",
                "H3": "support",
                "H4": "support",
            },
            "likelihood_ratio": 2.0,
            "reliability": 0.5,
        },
    ]
}
(run / "bayes_input.json").write_text(json.dumps(x, indent=2) + "\n")
print(run / "bayes_input.json")
