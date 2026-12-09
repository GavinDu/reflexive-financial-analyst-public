"""Pure shared reference policy tests; no native execution evidence."""
from dataclasses import FrozenInstanceError, replace
from random import Random

import pytest

from reflexive.research.execution_sizing import plan_whole_share_rebalance


def inputs():
    return {"prices_cents": {"SPY": 10000, "GLD": 20000},
                "shares": {"SPY": 5, "GLD": 0},
                "weights_ppm": {"SPY": 0, "GLD": 1_000_000},
                "cash_cents": 50000, "cost_bps": 5, "reserved_cash_cents": 10000}


def test_sell_first_funded_rotation_and_fee_rounding():
    out = plan_whole_share_rebalance(**inputs())
    assert out.opening_nav_cents == 100000
    assert [(o.symbol, o.signed_quantity, o.fee_cents) for o in out.orders] == [
        ("SPY", -5, 25), ("GLD", 4, 40),
    ]
    assert out.closing_cash_cents == 19935
    assert out.total_fee_cents == 65
    assert out.closing_nav_cents == 99935
    assert dict(out.target_shares) == {"GLD": 5, "SPY": 0}
    assert dict(out.closing_shares) == {"GLD": 4, "SPY": 0}
    assert out.unfilled_target_shares == (("GLD", 1),)
    assert out.broker_execution_allowed is out.settlement_attested is out.parity_certified is False


def test_same_input_reordered_has_identical_plan_and_no_mutation():
    original = inputs()
    reversed_input = {k: dict(reversed(list(v.items()))) if isinstance(v, dict) else v
                      for k, v in original.items()}
    before = inputs()
    first = plan_whole_share_rebalance(**original)
    assert plan_whole_share_rebalance(**reversed_input) == first
    assert original == before
    with pytest.raises(FrozenInstanceError):
        first.closing_cash_cents = 0
    with pytest.raises(FrozenInstanceError):
        first.orders[0].signed_quantity = 0
    with pytest.raises(TypeError):
        replace(first, broker_execution_allowed=True)


def test_cent_fee_boundary_does_not_overdraw_by_one_cent():
    args = {"prices_cents": {"A": 100}, "shares": {"A": 0}, "weights_ppm": {"A": 1_000_000}, "cost_bps": 1}
    short = plan_whole_share_rebalance(**args, cash_cents=100)
    assert short.orders == ()
    funded = plan_whole_share_rebalance(**args, cash_cents=101)
    assert funded.orders[0].fee_cents == 1
    assert funded.closing_cash_cents == 0


def test_cash_only_target_liquidates_and_zero_trade_has_no_fee():
    args = inputs()
    args["weights_ppm"] = {"SPY": 0, "GLD": 0}
    out = plan_whole_share_rebalance(**args)
    assert out.closing_cash_cents == 99975
    assert len(out.orders) == 1
    args["shares"] = {"SPY": 0, "GLD": 0}
    assert plan_whole_share_rebalance(**args).total_fee_cents == 0


def test_floor_not_nearest_and_fee_free_partial_allocation():
    out = plan_whole_share_rebalance(prices_cents={"A": 100}, shares={"A": 0},
                                    weights_ppm={"A": 500000}, cash_cents=390, cost_bps=0)
    assert out.target_shares == (("A", 1),)
    assert out.closing_cash_cents == 290


@pytest.mark.parametrize("field,value", [
    ("cash_cents", True), ("cash_cents", 1.0), ("cash_cents", -1),
    ("cash_cents", 2**53), ("reserved_cash_cents", 50001),
    ("reserved_cash_cents", -1), ("cost_bps", False), ("cost_bps", 5.0),
    ("cost_bps", 1001), ("cost_bps", -1), ("prices_cents", {"SPY": 0, "GLD": 1}),
    ("prices_cents", {"SPY": 100., "GLD": 1}), ("shares", {"SPY": -1, "GLD": 0}),
    ("shares", {"SPY": 1, "GLD": True}), ("shares", {"SPY": 5}),
    ("weights_ppm", {"SPY": 1, "GLD": 1_000_000}),
    ("weights_ppm", {"SPY": 0, "GLD": "1000000"}),
    ("weights_ppm", {"SPY": 0, "GLD": -1}),
])
def test_malformed_input_fails_closed(field, value):
    args = inputs()
    args[field] = value
    with pytest.raises(ValueError, match="sizing"):
        plan_whole_share_rebalance(**args)


def test_overflowing_marked_nav_and_empty_nav_are_refused():
    with pytest.raises(ValueError, match="NAV"):
        plan_whole_share_rebalance(prices_cents={"A": 2**53-1}, shares={"A": 2},
                                   weights_ppm={"A": 0}, cash_cents=0, cost_bps=0)
    with pytest.raises(ValueError, match="NAV"):
        plan_whole_share_rebalance(prices_cents={"A": 1}, shares={"A": 0},
                                   weights_ppm={"A": 0}, cash_cents=0, cost_bps=0)


def test_cash_reservation_and_conservation_randomized_independent_replay():
    rng = Random(767)
    for _ in range(500):
        symbols = ("A", "B", "C")
        prices = {s: rng.randint(1, 20000) for s in symbols}
        shares = {s: rng.randint(0, 30) for s in symbols}
        cash = rng.randint(1, 100000)
        reserve = rng.randint(0, cash)
        bps = rng.randint(0, 1000)
        cuts = sorted([0, rng.randrange(1000001), rng.randrange(1000001), rng.randrange(1000001)])
        weights = dict(zip(symbols, [cuts[i+1]-cuts[i] for i in range(3)], strict=True))
        out = plan_whole_share_rebalance(prices_cents=prices, shares=shares, weights_ppm=weights,
                                         cash_cents=cash, cost_bps=bps, reserved_cash_cents=reserve)
        rebuilt = shares.copy()
        balance = cash
        buy_seen = False
        for order in out.orders:
            quantity = order.signed_quantity
            notional = abs(quantity) * prices[order.symbol]
            assert order.fee_cents == -(-(notional * bps) // 10000)
            assert order.price_cents == prices[order.symbol]
            if quantity > 0:
                buy_seen = True
            else:
                assert not buy_seen
            rebuilt[order.symbol] += quantity
            balance -= quantity * order.price_cents + order.fee_cents
            assert rebuilt[order.symbol] >= 0
            assert balance >= reserve
        assert rebuilt == dict(out.closing_shares)
        assert balance == out.closing_cash_cents
        assert balance + sum(rebuilt[s]*prices[s] for s in symbols) == out.opening_nav_cents - out.total_fee_cents
        assert all(rebuilt[s] <= dict(out.target_shares)[s] for s in symbols)
        assert dict(out.unfilled_target_shares) == {s: dict(out.target_shares)[s]-rebuilt[s] for s in symbols if rebuilt[s] != dict(out.target_shares)[s]}


def test_lexical_buy_priority_is_explicit_when_reserve_limits_funding():
    out = plan_whole_share_rebalance(prices_cents={"B": 100, "A": 100}, shares={"B": 0, "A": 0},
                                    weights_ppm={"B": 500000, "A": 500000},
                                    cash_cents=200, reserved_cash_cents=100, cost_bps=0)
    assert [(o.symbol, o.signed_quantity) for o in out.orders] == [("A", 1)]
    assert out.unfilled_target_shares == (("B", 1),)


def test_cash_is_not_a_risky_equity_symbol():
    with pytest.raises(ValueError, match="universe"):
        plan_whole_share_rebalance(prices_cents={"CASH": 100}, shares={"CASH": 1},
                                   weights_ppm={"CASH": 0}, cash_cents=100, cost_bps=0)
