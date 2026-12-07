"""Atomic #105: invalid owner CSV/YAML financial measurements are never missing."""

from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from rfa.book import _number
from rfa.book import apply as book

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "bad",
    [
        "mispriced",
        "NaN",
        "inf",
        "-Infinity",
        "1e999",
        True,
        False,
        [],
        {},
        [10],
        float("nan"),
        float("inf"),
        float("-inf"),
        10**400,
    ],
)
def test_invalid_numeric_source_never_becomes_missing_or_infinite(bad):
    with pytest.raises(ValueError, match="book financial"):
        _number(bad)


@pytest.mark.parametrize(
    "unknown",
    [
        None,
        "",
        " ",
        "TBD",
        "tbd",
        " null ",
        "None",
    ],
)
def test_explicit_missing_source_placeholders_remain_unknown(unknown):
    assert _number(unknown) is None


@pytest.mark.parametrize(
    "source,expected",
    [
        (" 100.25 ", 100.25),
        ("-1.5", -1.5),
        (10, 10.0),
        (0.0, 0.0),
    ],
)
def test_typed_numeric_and_csv_strings_remain_supported(source, expected):
    assert _number(source) == pytest.approx(expected)


def _holdings(tmp_path, *, qty="10", cost="400", value="", cash="1000"):
    source = tmp_path / "holdings.csv"
    source.write_text(
        "ticker,quantity,cost_basis,market_value,account,notes\n"
        f"SPY,{qty},{cost},{value},taxable,core\n"
        f"CASH,,, {cash},savings,cash\n",
        encoding="utf-8",
    )
    return source


def _prices(tmp_path, source="SPY: 500\nCASH: 1\n"):
    path = tmp_path / "prices.yaml"
    path.write_text(source, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "bad,field",
    [
        ("nan", "qty"),
        ("Infinity", "qty"),
        ("garbled", "qty"),
        ("1e999", "value"),
        ("-2", "qty"),
        ("-1000", "value"),
        ("true", "qty"),
    ],
)
def test_bad_csv_holdings_reject_before_book_emission(tmp_path, bad, field):
    entries = {"qty": "10", "value": ""}
    entries[field] = bad
    source = _holdings(tmp_path, **entries)
    doc = {"schema": "rfa/1", "asof": "2026-11-14T15:00:00Z"}
    with pytest.raises(ValueError, match="book|negative long-only"):
        book(doc, holdings_file=str(source), prices_file=str(_prices(tmp_path)))
    run = subprocess.run(
        [
            sys.executable,
            "scripts/rfa-book",
            "--holdings",
            str(source),
            "--prices",
            str(tmp_path / "prices.yaml"),
        ],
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
        "SPY: .nan\nCASH: 1\n",
        "SPY: .inf\nCASH: 1\n",
        "SPY: true\nCASH: 1\n",
        "SPY: -100\nCASH: 1\n",
    ],
)
def test_invalid_yaml_quotes_do_not_produce_inferred_quantities(tmp_path, source):
    holdings = _holdings(tmp_path)
    price_file = _prices(tmp_path, source)
    with pytest.raises(ValueError, match="book|negative long-only"):
        book(
            {"schema": "rfa/1"},
            holdings_file=str(holdings),
            prices_file=str(price_file),
        )


def test_overflowed_position_multiplication_and_total_nav_fail_closed(tmp_path):
    holdings = _holdings(tmp_path, qty="1e308")
    prices = _prices(tmp_path, "SPY: 1e308\nCASH: 1\n")
    with pytest.raises(ValueError, match="book derived position value overflow"):
        book({"schema": "rfa/1"}, str(holdings), prices_file=str(prices))
    holdings.write_text(
        "ticker,quantity,cost_basis,market_value\nSPY,,0,1e308\nGLD,,0,1e308\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="book total market value overflow"):
        book({"schema": "rfa/1"}, str(holdings))


def test_valid_book_cli_direct_parity_and_unattested_quantity_remains_unknown(tmp_path):
    holdings = _holdings(tmp_path, qty="TBD", value="5000")
    doc = {"schema": "rfa/1", "asof": "2026-11-14T15:00:00Z"}
    before = deepcopy(doc)
    expected = book(doc, holdings_file=str(holdings))
    assert doc == before
    assert expected["book"]["positions"][0]["quantity"] is None
    assert expected["book"]["total_market_value"] == pytest.approx(6000)
    assert expected["book"]["positions"][0]["weight"] == pytest.approx(5 / 6)
    run = subprocess.run(
        [sys.executable, "scripts/rfa-book", "--holdings", str(holdings)],
        cwd=ROOT,
        input=json.dumps(doc),
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(run.stdout) == expected
    assert expected.get("broker_execution_allowed") is not True
