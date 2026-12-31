"""Account settings for paper orders: which account may sell or buy what.

Python only checks the input here; which account makes each trade is decided in the Rust
core (crates/rfa-core/src/accounts.rs).
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Accounts:
    ids: list[str]
    sheltered: list[bool]
    no_sell: list[frozenset[str]]
    no_buy: list[frozenset[str]]
    allowed: list[frozenset[str] | None]
    cash: list[float]
    held: dict[tuple[str, str], tuple[float, float | None]]

    def can_sell(self, ticker: str) -> list[bool]:
        return [ticker not in no for no in self.no_sell]

    def can_buy(self, ticker: str) -> list[bool]:
        return [
            ticker not in no and (ok is None or ticker in ok)
            for no, ok in zip(self.no_buy, self.allowed, strict=True)
        ]


def _number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def read_accounts(doc: dict) -> Accounts | str | None:
    accounts = (doc.get("policy") or {}).get("accounts")
    if accounts is None:
        return None
    if not isinstance(accounts, dict) or not 1 <= len(accounts) <= 100:
        return "invalid_account_policy"

    for account, settings in accounts.items():
        if (
            not isinstance(account, str)
            or not account
            or len(account) > 64
            or account != account.strip()
            or not isinstance(settings, dict)
            or set(settings) - {"tax", "no_sell", "no_buy", "allowed"}
            or settings.get("tax") not in {"taxable", "sheltered"}
        ):
            return "invalid_account_policy"
        for field in ("no_sell", "no_buy", "allowed"):
            if field not in settings:
                continue
            tickers = settings[field]
            if (
                not isinstance(tickers, list)
                or any(
                    not isinstance(ticker, str)
                    or not ticker.strip()
                    or ticker == "CASH"
                    for ticker in tickers
                )
                or len(set(tickers)) != len(tickers)
            ):
                return "invalid_account_policy"

    book = doc.get("book") or {}
    rows = book.get("account_positions")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        return "account_positions_missing"

    ids = list(accounts)
    for row in rows:
        if row.get("account") not in accounts:
            return "unknown_account"

    positions = book.get("positions") or []
    position_by_ticker = {position["ticker"]: position for position in positions}
    totals: dict[str, list[object]] = {}
    held_totals: dict[tuple[str, str], list[object]] = {}
    for row in rows:
        ticker = row.get("ticker")
        value = row.get("market_value")
        quantity = row.get("quantity")
        if (
            not isinstance(ticker, str)
            or not _number(value)
            or (quantity is not None and not _number(quantity))
        ):
            return "account_rows_do_not_add_up"
        if ticker not in position_by_ticker:
            return "account_rows_do_not_add_up"
        total = totals.setdefault(ticker, [0.0, 0.0, True, False])
        total[0] += value
        if quantity is None:
            total[2] = False
        else:
            total[1] += quantity
        total[3] = True
        key = (row["account"], ticker)
        held = held_totals.setdefault(key, [0.0, 0.0, True])
        held[0] += value
        if quantity is None:
            held[2] = False
        else:
            held[1] += quantity

    for ticker, position in position_by_ticker.items():
        total = totals.get(ticker)
        if total is None:
            if position["market_value"] > 0:
                return "account_rows_do_not_add_up"
            continue
        if abs(total[0] - position["market_value"]) > 0.01:
            return "account_rows_do_not_add_up"
        if (
            position.get("quantity") is not None
            and total[2]
            and abs(total[1] - position["quantity"])
            > 1e-6 * max(1, position["quantity"])
        ):
            return "account_rows_do_not_add_up"

    sale_lots = (doc.get("tax_costs") or {}).get("sale_lots") or {}
    for ticker_lots in sale_lots.values():
        for lot in ticker_lots.get("lots", []):
            account = lot.get("account")
            if not isinstance(account, str):
                return "lot_without_account"
            if account not in accounts:
                return "unknown_account"
            if lot.get("sheltered") is not (accounts[account]["tax"] == "sheltered"):
                return "account_tax_mismatch"

    return Accounts(
        ids=ids,
        sheltered=[accounts[account]["tax"] == "sheltered" for account in ids],
        no_sell=[frozenset(accounts[account].get("no_sell", [])) for account in ids],
        no_buy=[frozenset(accounts[account].get("no_buy", [])) for account in ids],
        allowed=[
            frozenset(accounts[account]["allowed"]) if "allowed" in accounts[account] else None
            for account in ids
        ],
        cash=[sum(row["market_value"] for row in rows if row["account"] == account and row["ticker"] == "CASH") for account in ids],
        held={
            key: (values[0], values[1] if values[2] else None)
            for key, values in held_totals.items()
        },
    )
