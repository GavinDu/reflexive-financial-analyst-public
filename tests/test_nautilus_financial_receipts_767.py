"""Synthetic financial-receipt cases, not native execution evidence."""

from decimal import Decimal

import numpy as np
import pytest

from reflexive.research.nautilus_financial_receipts import (
    _number,
    require_final_balances,
    require_native_fee,
    require_position_keys,
)


@pytest.mark.parametrize(
    "qty,price,fee,bps",
    [
        ("248", "101.00", Decimal("12.52"), 5.0),
        ("248", "101.00", Decimal("12.53"), 5.0),
        (1, 1, 0, 5.0),
        (1, 100, 0, 0.0),
    ],
)
def test_configured_commission_accepts_cent_rounding(qty, price, fee, bps):
    require_native_fee(qty, price, fee, bps)


@pytest.mark.parametrize(
    "fee,bps",
    [
        (0, 5.0),
        (12.50, 5.0),
        (12.54, 5.0),
        (12.524, 5.0),
        (0.01, 0.0),
        (True, 5.0),
        (float("nan"), 5.0),
        (-1, 5.0),
    ],
)
def test_commission_cannot_be_missing_undercharged_or_overcharged(fee, bps):
    with pytest.raises(ValueError):
        require_native_fee("248", "101.00", fee, bps)


@pytest.mark.parametrize("qty,price", [(0, 101), (1.5, 101), (True, 101), (1, 0)])
def test_invalid_fill_inputs_refused(qty, price):
    with pytest.raises(ValueError):
        require_native_fee(qty, price, 0, 0.0)


def test_cash_witnesses_reconcile():
    require_final_balances("74939.48", "74939.48", 74939.48, 74939.48, 74939.48)


@pytest.mark.parametrize(
    "values",
    [
        (100, 101, 100, 101, 100),
        (100, 100, 100, 101, 100),
        (100, 99, 100, 98, 100),
        (100, 100, 100, 100, 99.98),
        (100, 100, 99.98, 100, 100),
        (100, -1, 100, -1, 100),
        (float("inf"), 100, 100, 100, 100),
        (True, 1, 1, 1, 1),
    ],
)
def test_cash_witnesses_cannot_hide_invalid_balances(values):
    with pytest.raises(ValueError):
        require_final_balances(*values)


def test_complete_zero_and_positive_positions_allowed():
    require_position_keys({"SPY": 0.0, "TLT": np.int64(4)}, ["SPY", "TLT"])


@pytest.mark.parametrize(
    "snapshot",
    [
        {},
        {"SPY": 0},
        {"SPY": 0, "TLT": 1, "GLD": 0},
        {"SPY": 0, "TLT": -1},
        {"SPY": 0, "TLT": 1.5},
        {"SPY": False, "TLT": 0},
        {"SPY": float("nan"), "TLT": 0},
    ],
)
def test_position_witness_must_be_complete_and_valid(snapshot):
    with pytest.raises(ValueError):
        require_position_keys(snapshot, ["SPY", "TLT"])


def test_private_numeric_parser_distinguishes_wrong_type_and_invalid_value():
    with pytest.raises(TypeError, match="not numeric"):
        _number(True)
    with pytest.raises(ValueError, match="not numeric"):
        _number("bad")


def test_public_financial_receipt_preserves_value_error_contract():
    with pytest.raises(ValueError, match="not numeric") as caught:
        require_native_fee(True, 100, 0, 0)
    assert isinstance(caught.value.__cause__, TypeError)
