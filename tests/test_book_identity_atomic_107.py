"""Atomic #107: no silent unlabeled holdings from raw portfolio sources."""

from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from rfa.book import _ticker
from rfa.book import apply as book

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "value",
    [
        None,
        0,
        123,
        True,
        False,
        "",
        " ",
        "SPY\nBUY",
        "S\u2028PY",
        "A" * 65,
    ],
)
def test_source_ticker_requires_bounded_printable_string(value):
    with pytest.raises(ValueError, match="book ticker identity"):
        _ticker(value)


def test_valid_ticker_trimming_preserves_real_symbol_notional():
    assert _ticker(" spy ") == "SPY"
    assert _ticker(" btc-usd ") == "BTC-USD"
    assert _ticker("eur=x") == "EUR=X"


@pytest.mark.parametrize(
    "source",
    [
        "ticker,quantity,market_value\n,10,1000\n",
        "ticker,quantity,market_value\n  ,10,1000\n",
        'ticker,quantity,market_value\n"SPY\nBUY",10,1000\n',
        "ticker,quantity,market_value\n" + "A" * 65 + ",10,1000\n",
        "quantity,market_value\n10,1000\n",
        "ticker,ticker,market_value\nSPY,GLD,1000\n",
        "ticker,quantity,\nSPY,10,1000\n",
        "ticker,quantity\nSPY,10,EXTRA\n",
    ],
)
def test_malformed_csv_ids_headers_and_extra_fields_fail_without_drop(tmp_path, source):
    csv_path = tmp_path / "holdings.csv"
    csv_path.write_text(source, encoding="utf-8")
    doc = {"schema": "rfa/1", "asof": "2026-11-14T15:00:00Z"}
    with pytest.raises(ValueError, match="ticker|holdings CSV"):
        book(doc, holdings_file=str(csv_path))
    run = subprocess.run(
        [sys.executable, "scripts/rfa-book", "--holdings", str(csv_path)],
        cwd=ROOT,
        input=json.dumps(doc),
        text=True,
        capture_output=True,
        check=False,
    )
    assert run.returncode != 0
    assert run.stdout == ""


@pytest.mark.parametrize(
    "source",
    [
        "securities:\n  - ticker: true\n    market_value: 1000\n",
        "securities:\n  - ticker: 123\n    market_value: 1000\n",
        "securities:\n  - ticker: ''\n    market_value: 1000\n",
        "securities:\n  - market_value: 1000\n",
        "securities: null\n",
        "securities: {ticker: SPY}\n",
        "securities:\n  - invalid-string-row\n",
        "cash: {balance: 1000}\n",
        "cash:\n  - invalid-string-row\n",
    ],
)
def test_portfolio_fallback_refuses_ambiguous_or_nonmapping_rows(tmp_path, source):
    path = tmp_path / "portfolio.yaml"
    path.write_text(source, encoding="utf-8")
    doc = {"schema": "rfa/1", "asof": "2026-11-14T15:00:00Z"}
    with pytest.raises(
        ValueError, match="ticker identity|portfolio securities|portfolio cash"
    ):
        book(doc, portfolio_file=str(path))
    run = subprocess.run(
        [sys.executable, "scripts/rfa-book", "--portfolio", str(path)],
        cwd=ROOT,
        input=json.dumps(doc),
        text=True,
        capture_output=True,
        check=False,
    )
    assert run.returncode != 0
    assert run.stdout == ""


def test_valid_owner_csv_direct_and_actual_cli_match_without_rewriting_input(tmp_path):
    source = tmp_path / "holdings.csv"
    source.write_text(
        "ticker,quantity,cost_basis,market_value,account\n"
        " spy ,10,400,5000,taxable\n"
        "CASH,,,1000,savings\n",
        encoding="utf-8",
    )
    doc = {"schema": "rfa/1", "asof": "2026-11-14T15:00:00Z"}
    original = deepcopy(doc)
    result = book(doc, holdings_file=str(source))
    assert doc == original
    assert [row["ticker"] for row in result["book"]["positions"]] == ["SPY", "CASH"]
    assert result["book"]["total_market_value"] == pytest.approx(6000)
    assert result["book"]["positions"][0]["weight"] == pytest.approx(5 / 6)
    run = subprocess.run(
        [sys.executable, "scripts/rfa-book", "--holdings", str(source)],
        cwd=ROOT,
        input=json.dumps(doc),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(run.stdout) == result


def test_multi_account_same_symbol_is_one_position_and_keeps_its_account_rows(
    tmp_path,
):
    source = tmp_path / "holdings.csv"
    source.write_text(
        "ticker,quantity,market_value,account\n"
        "SPY,5,500,IRA\n"
        "SPY,5,500,taxable\n"
        "CASH,,1000,savings\n",
        encoding="utf-8",
    )
    result = book({"schema": "rfa/1"}, holdings_file=str(source))["book"]
    assert [(r["ticker"], r["market_value"], r["weight"]) for r in result["positions"]] == [
        ("SPY", 1000.0, 0.5),
        ("CASH", 1000.0, 0.5),
    ]
    assert [(r["ticker"], r["account"]) for r in result["account_positions"]] == [
        ("SPY", "IRA"),
        ("SPY", "taxable"),
        ("CASH", "savings"),
    ]
    assert result["total_market_value"] == pytest.approx(2000)
