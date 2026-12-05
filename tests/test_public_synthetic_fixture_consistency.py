from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _market_values(rows):
    values = defaultdict(float)
    for row in rows:
        values[row["ticker"]] += float(row["market_value"])
    return dict(values)


def test_synthetic_portfolio_yaml_and_holdings_csv_reconcile():
    portfolio = yaml.safe_load(
        (ROOT / "portfolio/portfolio.yaml").read_text(encoding="utf-8")
    )
    with (ROOT / "portfolio/holdings.csv").open(
        newline="", encoding="utf-8"
    ) as source:
        holdings = list(csv.DictReader(source))

    yaml_rows = [
        {"ticker": row["ticker"], "market_value": row["market_value"]}
        for row in portfolio["securities"]
    ]
    yaml_rows.extend(
        {"ticker": "CASH", "market_value": row["balance"]}
        for row in portfolio["cash"]
    )

    assert _market_values(holdings) == _market_values(yaml_rows)


def test_synthetic_tax_profile_matches_unverified_law_fixture():
    profile = yaml.safe_load(
        (ROOT / "portfolio/tax_profile.yaml").read_text(encoding="utf-8")
    )
    law = yaml.safe_load(
        (ROOT / f"portfolio/tax_law/{profile['tax_year']}.yaml").read_text(
            encoding="utf-8"
        )
    )

    assert law["year"] == profile["tax_year"]
    assert law["jurisdiction"] == profile["state"]
    assert law["verified"] is False


def test_retained_question_runs_match_synthetic_liquid_book():
    with (ROOT / "portfolio/holdings.csv").open(
        newline="", encoding="utf-8"
    ) as source:
        holdings = list(csv.DictReader(source))
    values = _market_values(holdings)
    total = sum(values.values())

    paths = sorted((ROOT / "question_runs").glob("q[12]_*.json"))
    assert len(paths) == 2
    assert not (ROOT / "question_runs/q3_crash_holdings.json").exists()

    for path in paths:
        run = json.loads(path.read_text(encoding="utf-8"))
        book = run["book"]
        positions = {
            row["ticker"]: row["market_value"] for row in book["positions"]
        }

        assert positions == values
        assert math.isclose(book["total_market_value"], total)
        assert all(
            math.isclose(row["weight"], values[row["ticker"]] / total)
            for row in book["positions"]
        )
