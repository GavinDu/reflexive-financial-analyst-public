"""Atomic #109: YAML source duplicate keys cannot silently replace PIT book values."""

from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from rfa.book import apply as book

ROOT = Path(__file__).resolve().parents[1]


def _holdings(tmp_path):
    source = tmp_path / "holdings.csv"
    source.write_text(
        "ticker,quantity,cost_basis,market_value\n"
        "SPY,10,100,\n"
        "GLD,5,200,\n"
        "CASH,,,1000\n",
        encoding="utf-8",
    )
    return source


@pytest.mark.parametrize(
    "source",
    [
        "SPY: 100\nSPY: 1\nGLD: 200\n",
        "SPY: 100\nGLD: 200\nSPY: 1\n",
        "SPY: .inf\nSPY: 10\n",
        "true: 1\n1: 2\nSPY: 100\nGLD: 200\n",
    ],
)
def test_duplicated_price_yaml_source_fails_before_book_valuation(tmp_path, source):
    prices = tmp_path / "prices.yaml"
    prices.write_text(source, encoding="utf-8")
    holdings = _holdings(tmp_path)
    doc = {"schema": "rfa/1", "asof": "2026-11-14T15:00:00Z"}
    with pytest.raises(ValueError, match="duplicate portfolio YAML key"):
        book(doc, holdings_file=str(holdings), prices_file=str(prices))
    run = subprocess.run(
        [
            sys.executable,
            "scripts/rfa-book",
            "--holdings",
            str(holdings),
            "--prices",
            str(prices),
        ],
        input=json.dumps(doc),
        capture_output=True,
        text=True,
        cwd=ROOT,
    
        check=False,)
    assert run.returncode != 0
    assert "duplicate portfolio YAML key" in run.stderr
    assert run.stdout == ""


@pytest.mark.parametrize(
    "source",
    [
        "securities:\n  - ticker: SPY\n    market_value: 5000\n    market_value: 1\n",
        "securities:\n  - ticker: SPY\n    ticker: GLD\n    market_value: 5000\n",
        "cash:\n  - balance: 1000\n    balance: 10\n",
        "securities: []\nsecurities:\n  - ticker: SPY\n    market_value: 5000\n",
    ],
)
def test_nested_portfolio_yaml_duplicate_field_rejected(tmp_path, source):
    portfolio = tmp_path / "portfolio.yaml"
    portfolio.write_text(source, encoding="utf-8")
    doc = {"schema": "rfa/1", "asof": "2026-11-14T15:00:00Z"}
    with pytest.raises(ValueError, match="duplicate portfolio YAML key"):
        book(doc, portfolio_file=str(portfolio))
    run = subprocess.run(
        [sys.executable, "scripts/rfa-book", "--portfolio", str(portfolio)],
        input=json.dumps(doc),
        capture_output=True,
        text=True,
        cwd=ROOT,
    
        check=False,)
    assert run.returncode != 0
    assert run.stdout == ""


def test_normal_unique_price_yaml_and_holdings_still_reconcile(tmp_path):
    holdings = _holdings(tmp_path)
    prices = tmp_path / "prices.yaml"
    prices.write_text("SPY: 100\nGLD: 200\nCASH: 1\n", encoding="utf-8")
    doc = {"schema": "rfa/1", "asof": "2026-11-14T15:00:00Z"}
    before = deepcopy(doc)
    expected = book(doc, holdings_file=str(holdings), prices_file=str(prices))
    assert doc == before
    assert expected["book"]["total_market_value"] == pytest.approx(3000)
    assert [p["ticker"] for p in expected["book"]["positions"]] == [
        "SPY",
        "GLD",
        "CASH",
    ]
    run = subprocess.run(
        [
            sys.executable,
            "scripts/rfa-book",
            "--holdings",
            str(holdings),
            "--prices",
            str(prices),
        ],
        cwd=ROOT,
        input=json.dumps(doc),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(run.stdout) == expected


def test_unique_nested_portfolio_yaml_preserves_aliases_as_data(tmp_path):
    path = tmp_path / "portfolio.yaml"
    path.write_text(
        "securities:\n"
        "  - &position\n"
        "    ticker: SPY\n"
        "    market_value: 5000\n"
        "    quantity: 50\n"
        "cash:\n"
        "  - account: checking\n"
        "    balance: 1000\n",
        encoding="utf-8",
    )
    result = book({"schema": "rfa/1"}, portfolio_file=str(path))["book"]
    assert result["total_market_value"] == pytest.approx(6000)
    assert [x["ticker"] for x in result["positions"]] == ["SPY", "CASH"]


@pytest.mark.parametrize(
    "bad,pattern",
    [
        (b"SPY: \xff\n", "valid UTF-8"),
        (
            (
                "\n".join("  " * depth + "n:" for depth in range(70))
                + "\n"
                + "  " * 70
                + "value: 1\n"
            ).encode("utf-8"),
            "nesting depth",
        ),
    ],
)
def test_yaml_non_utf8_or_excessive_nesting_fails_before_book_emission(
    tmp_path, bad, pattern
):
    source = tmp_path / "prices.yaml"
    source.write_bytes(bad)
    doc = {"schema": "rfa/1"}
    with pytest.raises(ValueError, match=pattern):
        book(doc, prices_file=str(source))
    run = subprocess.run(
        [sys.executable, "scripts/rfa-book", "--prices", str(source)],
        input=json.dumps(doc),
        text=True,
        capture_output=True,
        cwd=ROOT,
    
        check=False,)
    assert run.returncode != 0
    assert run.stdout == ""


def test_yaml_byte_cap_does_not_read_unbounded_sources(tmp_path):
    from rfa.book import MAX_BOOK_YAML_BYTES

    source = tmp_path / "prices.yaml"
    with source.open("wb") as writer:
        writer.truncate(MAX_BOOK_YAML_BYTES + 1)
    with pytest.raises(ValueError, match="bounded byte limit"):
        book({"schema": "rfa/1"}, prices_file=str(source))
