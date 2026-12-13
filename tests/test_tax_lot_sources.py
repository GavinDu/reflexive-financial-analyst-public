"""Adversarial atomic tax lot source/format contract, no broker or tax claims."""

import os

import pytest

from rfa.tax_lot_sources import (
    MAX_LOT_CSV_BYTES,
    MAX_LOT_ROWS,
    load_lots,
    lot_format_ready,
    parse_lot_csv,
)

HEADER = b"ticker,quantity,cost_basis_per_unit,acquired_at,account,tax_character\n"
VALID = b"IAU,10,100.50,2020-01-01,taxable,long_term\n"


def test_good_lot_with_fractional_crypto_and_zero_cost_basis():
    rows = parse_lot_csv(
        HEADER + VALID + b"BTC-USD,0.001,0,2024-03-12,exchange,crypto\n"
    )
    assert len(rows) == 2
    assert rows[0]["quantity"] == 10 and rows[0]["cost_basis_per_unit"] == 100.5
    assert rows[1]["quantity"] == 0.001 and rows[1]["cost_basis_per_unit"] == 0


def test_missing_placeholders_remain_missing_not_ready():
    rows = parse_lot_csv(HEADER + b"IAU,,,,Vanguard,long_term_or_collectibles\n")
    assert rows[0]["quantity"] is None and rows[0]["cost_basis_per_unit"] is None
    assert rows[0]["acquired_at"] is None


@pytest.mark.parametrize(
    "quantity,basis,date,match",
    [
        ("nan", "10", "2020-01-01", "quantity"),
        ("inf", "10", "2020-01-01", "quantity"),
        ("-2", "10", "2020-01-01", "quantity"),
        ("0", "10", "2020-01-01", "positive"),
        ("1e999999", "10", "2020-01-01", "quantity"),
        ("1.2.3", "10", "2020-01-01", "quantity"),
        ("10", "NaN", "2020-01-01", "cost basis"),
        ("10", "-1", "2020-01-01", "cost basis"),
        ("10", "inf", "2020-01-01", "cost basis"),
        ("10", "10", "tomorrow", "acquired_at"),
        ("10", "10", "2020-02-30", "acquired_at"),
        ("10", "10", "2020/01/01", "acquired_at"),
    ],
)
def test_malformed_numeric_or_date_rejected(quantity, basis, date, match):
    row = f"GLD,{quantity},{basis},{date},broker,long_term\n".encode()
    with pytest.raises(ValueError, match=match):
        parse_lot_csv(HEADER + row)


@pytest.mark.parametrize(
    "bad",
    [
        b"ticker,ticker,cost_basis_per_unit,acquired_at,account,tax_character\n"
        + VALID,
        HEADER + b"IAU,10,100,2020-01-01,broker,long_term,EXTRA\n",
        HEADER + b",10,100,2020-01-01,broker,long_term\n",
        HEADER + b"GLD,10,100,2020-01-01,broker,long_term\x00\n",
        HEADER + b"GLD,10,100,2020-01-01,broker,long_term\xff\n",
    ],
)
def test_source_header_row_or_encoding_forgery_rejected(bad):
    with pytest.raises(ValueError):
        parse_lot_csv(bad)


def test_byte_row_bound_and_nonbytes_fail_closed():
    with pytest.raises(ValueError, match="bounded"):
        parse_lot_csv(HEADER + b"X" * (MAX_LOT_CSV_BYTES + 1))
    with pytest.raises(ValueError, match="bounded"):
        parse_lot_csv("ticker,quantity")
    with pytest.raises(ValueError, match="row limit"):
        parse_lot_csv(HEADER + VALID * (MAX_LOT_ROWS + 1))


def test_missing_path_is_only_empty_if_genuinely_absent(tmp_path):
    assert load_lots(tmp_path / "absent.csv") == []
    source = tmp_path / "valid.csv"
    source.write_bytes(HEADER + VALID)
    assert load_lots(source)[0]["ticker"] == "IAU"
    link = tmp_path / "link.csv"
    link.symlink_to(source)
    with pytest.raises(ValueError, match="linked or unsafe"):
        load_lots(link)
    source.unlink()
    with pytest.raises(ValueError, match="linked or unsafe"):
        load_lots(link)


def test_hardlinked_lot_source_denied(tmp_path):
    a = tmp_path / "a.csv"
    a.write_bytes(HEADER + VALID)
    b = tmp_path / "b.csv"
    os.link(a, b)
    with pytest.raises(ValueError, match="linked or non-regular"):
        load_lots(a)


def test_source_format_ready_requires_explicit_account_and_tax_character():
    good = parse_lot_csv(HEADER + VALID)[0]
    assert lot_format_ready(good) is True
    for raw in (
        b"IAU,10,100,2020-01-01,,long_term\n",
        b"IAU,10,100,2020-01-01,taxable,\n",
        b"IAU,10,100,2020-01-01,tbd,long_term\n",
    ):
        row = parse_lot_csv(HEADER + raw)[0]
        assert lot_format_ready(row) is False
    incomplete = parse_lot_csv(HEADER + b"IAU,,,2020-01-01,taxable,long_term\n")[0]
    assert lot_format_ready(incomplete) is False


def test_forged_in_memory_lot_date_does_not_claim_format_ready():
    row = parse_lot_csv(HEADER + VALID)[0]
    row["acquired_at"] = "2020-02-30"
    assert lot_format_ready(row) is False
