"""Native modeled order IDs must not borrow or short within one EOD session.

Controlled hand-funded RFA portfolio mocks, not native exchange simulation.
"""

import numpy as np
import pytest

from test_vectorbt_native_cash_share_601 import invoke
from test_vectorbt_native_record_bridge_591 import native


def test_buy_before_same_session_sell_cannot_borrow_intraday(monkeypatch):
    orders = native(2)
    orders["side"] = np.array([0, 1], dtype=np.int64)
    orders["size"] = np.array([20., 20.])
    orders["fees"] = np.array([1.01, 1.01])
    # End-of-session shares and cash are perfectly consistent, but id=0
    # first borrows $1,021.01 before id=1 can sell the 20 shares.
    with pytest.raises(ValueError, match="chronological.*cash|unfunded.*order"):
        invoke(monkeypatch, orders=orders, shares=[0.] * 4,
               nav=[1000., 997.98, 997.98, 997.98])


def test_sell_before_same_session_buy_cannot_short_unowned_inventory(monkeypatch):
    orders = native(2)
    orders["side"] = np.array([1, 0], dtype=np.int64)
    with pytest.raises(ValueError, match="chronological.*inventory|short.*order"):
        invoke(monkeypatch, orders=orders, shares=[0.] * 4,
               nav=[1000., 999.899, 999.899, 999.899])


def test_native_order_identity_cannot_go_backward_in_source_time(monkeypatch):
    orders = native(2)
    orders.loc[0, "idx"] = 2
    orders.loc[0, "price"] = 102.
    orders.loc[0, "fees"] = .051
    orders.loc[1, "idx"] = 1
    # Two funded buys, but native IDs 0/1 run backward from session 2 to 1.
    with pytest.raises(ValueError, match="chronological.*session"):
        invoke(monkeypatch, orders=orders, shares=[0., 1., 2., 2.],
               nav=[1000., 999.9495, 1000.8985, 1002.8985])


def test_valid_buy_then_later_sell_has_no_borrow_or_short(monkeypatch):
    orders = native(2)
    orders.loc[1, "idx"] = 2
    orders.loc[1, "side"] = 1
    orders.loc[1, "price"] = 102.
    orders.loc[1, "fees"] = .051
    assert invoke(monkeypatch, orders=orders, shares=[0., 1., 0., 0.],
                  nav=[1000., 999.9495, 1000.8985, 1000.8985])["stats"]["n_orders"] == 2


def test_funded_buy_then_same_close_sell_is_valid(monkeypatch):
    orders = native(2)
    orders["side"] = np.array([0, 1], dtype=np.int64)
    report = invoke(monkeypatch, orders=orders, shares=[0.] * 4,
                    nav=[1000., 999.899, 999.899, 999.899])
    assert report["stats"]["n_orders"] == 2


def test_existing_inventory_may_sell_then_rebuy_same_session(monkeypatch):
    orders = native(3)
    orders.loc[1, "idx"] = 2
    orders.loc[2, "idx"] = 2
    orders.loc[1, "side"] = 1
    orders.loc[1, "price"] = 102.
    orders.loc[2, "price"] = 102.
    orders.loc[1, "fees"] = .051
    orders.loc[2, "fees"] = .051
    report = invoke(monkeypatch, orders=orders, shares=[0., 1., 1., 1.],
                    nav=[1000., 999.9495, 1000.8475, 1001.8475])
    assert report["stats"]["n_orders"] == 3


def test_empty_modeled_book_still_valid(monkeypatch):
    report = invoke(monkeypatch, orders=native(0), shares=[0.] * 4,
                    nav=[1000.] * 4)
    assert report["stats"]["n_orders"] == 0


def test_row_order_can_differ_if_native_id_order_is_chronological(monkeypatch):
    orders = native(2)
    orders.loc[1, "idx"] = 2
    orders.loc[1, "side"] = 1
    orders.loc[1, "price"] = 102.
    orders.loc[1, "fees"] = .051
    shuffled = orders.iloc[::-1].copy(deep=True)
    report = invoke(monkeypatch, orders=shuffled, shares=[0., 1., 0., 0.],
                    nav=[1000., 999.9495, 1000.8985, 1000.8985])
    assert report["stats"]["n_orders"] == 2
