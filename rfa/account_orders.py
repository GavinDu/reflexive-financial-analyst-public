"""Paper orders placed account by account. The Rust core picks the account of each trade.

A sale's tax lots pick its account (the least-tax order that tax.evaluate prices), only in
accounts allowed to sell. A purchase is paid only by cash already in that account.
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import date

from rfa.accounts import Accounts
from rfa.tax.costs import asset_info
from rfa_core import native as _native


def _day(text: str) -> tuple[int, int, int]:
    d = date.fromisoformat(text)
    return (d.year, d.month, d.day)


def place(
    trades_wanted: list[tuple[str, str, float, dict]],
    accounts: Accounts,
    sale_lots: dict,
    budget: float,
    open_buys: float,
    min_trade: float,
    ladder: Callable[[str, str, float, dict, str], list[dict] | str],
) -> tuple[list[dict], list[dict], list[dict], list[dict], float]:
    """Place sells by tax lot and buys using only cash in eligible accounts."""
    index = {account: k for k, account in enumerate(accounts.ids)}
    orders: list[dict] = []
    blocked: list[dict] = []
    account_trades: list[dict] = []
    account_unplaced: list[dict] = []

    def unplaced(asset: str, side: str, dollars: float, reason: str, account: str | None = None) -> None:
        row = {"ticker": asset, "side": side, "dollars": dollars, "reason_code": reason}
        if account is not None:
            row["account"] = account
        account_unplaced.append(row)

    def block(asset: str, side: str, reason: str, account: str | None = None) -> None:
        row = {"symbol": asset, "side": side, "reason_code": reason}
        if account is not None:
            row["account"] = account
        blocked.append(row)

    sells = [trade for trade in trades_wanted if trade[1] == "SELL"]
    buys = [trade for trade in trades_wanted if trade[1] == "BUY"]

    for asset, _side, dollars, quote in sells:
        item = sale_lots.get(asset)
        if not isinstance(item, dict):
            reason = "sale_lots_missing"
            unplaced(asset, "SELL", dollars, reason)
            block(asset, "SELL", reason)
            continue

        try:
            wash_rule = asset_info(asset)["wash_sale"]
            lots = [
                (
                    x["value"],
                    x["basis"],
                    _day(x["acquired_at"]),
                    index[x["account"]],
                    x["sheltered"],
                )
                for x in item["lots"]
            ]
            sold_on = date.fromisoformat(item["sold_on"])
            days = (
                [(sold_on - date.fromisoformat(x["acquired_at"])).days for x in item["lots"]]
                if wash_rule
                else []
            )
            by_account, _tax, _all, wash, why = _native.split_sale(
                lots,
                dollars,
                _day(item["sold_on"]),
                item["short_rate"],
                item["long_rate"],
                accounts.can_sell(asset),
                days,
            )
        except ValueError:
            reason = "sale_lots_do_not_cover_the_sale"
            unplaced(asset, "SELL", dollars, reason)
            block(asset, "SELL", reason)
            continue

        if why is not None:
            unplaced(asset, "SELL", dollars, why)
            block(asset, "SELL", why)
            continue

        placed_any = False
        blocked_before = len(blocked)
        for k, piece in enumerate(by_account):
            if piece <= 1e-9:
                continue
            account = accounts.ids[k]
            if piece < min_trade:
                unplaced(asset, "SELL", piece, "piece_below_min_trade", account)
                continue
            _value, quantity = accounts.held.get((account, asset), (0.0, None))
            if quantity is None:
                block(asset, "SELL", "unknown_sellable_quantity", account)
                continue
            result = ladder(asset, "SELL", min(piece / quote["bid"], quantity), quote, account)
            if isinstance(result, str):
                if result == "order_below_lot_size":
                    unplaced(asset, "SELL", piece, result, account)
                else:
                    block(asset, "SELL", result, account)
                continue
            orders.extend(result)
            account_trades.append(
                {
                    "account": account,
                    "ticker": asset,
                    "side": "SELL",
                    "dollars": piece,
                    "wash_sale": wash,
                }
            )
            placed_any = True

        if not placed_any and len(blocked) == blocked_before:
            block(asset, "SELL", "no_piece_large_enough")

    placed, left = _native.place_buys(
        [dollars for _asset, _side, dollars, _quote in buys],
        accounts.cash,
        [accounts.can_buy(asset) for asset, _side, _dollars, _quote in buys],
        budget,
        open_buys,
        min_trade,
    )
    buy_had_orders = [False] * len(buys)
    buy_had_block = [False] * len(buys)
    for i, k, dollars in placed:
        asset, _side, _wanted, quote = buys[i]
        account = accounts.ids[k]
        result = ladder(asset, "BUY", dollars / quote["ask"], quote, account)
        if isinstance(result, str):
            if result == "order_below_lot_size":
                unplaced(asset, "BUY", dollars, result, account)
            else:
                block(asset, "BUY", result, account)
                buy_had_block[i] = True
            continue
        orders.extend(result)
        budget -= sum(order["max_notional"] for order in result)
        account_trades.append(
            {"account": account, "ticker": asset, "side": "BUY", "dollars": dollars}
        )
        buy_had_orders[i] = True

    for i, (asset, _side, _dollars, _quote) in enumerate(buys):
        if left[i] > 1e-9:
            unplaced(asset, "BUY", left[i], "no_cash_in_allowed_accounts")
        if not buy_had_orders[i] and not buy_had_block[i]:
            block(asset, "BUY", "no_cash_in_allowed_accounts")

    return orders, blocked, account_trades, account_unplaced, max(0.0, budget)
