"""Opt-in PyO3 strategy/fee bindings for offline reference qualification only.

The caller must construct a fresh offline backtest venue and use the matching
fee model. Actual native callback timing and receipt equivalence remain gates.
"""
from __future__ import annotations

import re
from datetime import UTC
from decimal import Decimal, localcontext
from importlib.metadata import PackageNotFoundError, version

import pandas as pd

from .execution_schedule import CloseMark
from .nautilus_reference_sequence import ReferenceSequence

_MAX_CENTS = 10**12


def _exact_units(value, scale, *, usd=False):
    text = str(value)
    if usd:
        if not text.endswith(' USD'):
            raise ValueError('reference binding expected USD money')
        text = text[:-4]
    if len(text) > 40 or not re.fullmatch(r'[0-9]+(?:\.[0-9]+)?', text):
        raise ValueError('reference binding invalid native numeric value')
    with localcontext() as ctx:
        ctx.prec = 64
        amount = Decimal(text) * scale
    if amount != amount.to_integral_value() or amount > _MAX_CENTS:
        raise ValueError('reference binding unsupported native precision')
    return int(amount)


def _session(ns):
    if type(ns) is not int or ns % 1000:
        raise ValueError('reference binding requires exact microsecond UTC clock')
    return pd.Timestamp(ns, unit='ns', tz='UTC').to_pydatetime().astimezone(UTC)


def _require_version():
    try:
        installed = version('nautilus_trader')
    except PackageNotFoundError as exc:
        raise RuntimeError('install pinned Nautilus research extra') from exc
    if installed != '2.0.0rc9':
        raise RuntimeError('reference binding requires nautilus_trader==2.0.0rc9')


class ReferenceFeeModel:
    """Upward-cent commission hook; partial executions still fail sequencing."""

    def __init__(self, cost_bps: int):
        if type(cost_bps) is not int or not 0 <= cost_bps <= 1000:
            raise ValueError('reference binding invalid fee rate')
        self._cost_bps = cost_bps

    def get_commission(self, order, fill_quantity, fill_px, instrument):
        from nautilus_trader.model import Money

        qty, price = _exact_units(fill_quantity, 1), _exact_units(fill_px, 100)
        if not qty or not price or qty * price > _MAX_CENTS:
            raise ValueError('reference binding invalid fee notional')
        cents = (qty * price * self._cost_bps + 9999) // 10000
        return Money.from_str(f'{cents // 100}.{cents % 100:02d} USD')


def make_reference_strategy(*, bar_types, sessions, symbols, marks, targets_ppm,
                            starting_cash_cents, cost_bps, reserved_cash_cents=0):
    """Construct a strategy and its fee model, without creating/running a venue.

    A full mark barrier precedes submission. Exactly one order may be pending.
    A fill must match the reference and the updated native account must be
    visible before the next order is sent; delayed account updates fail closed.
    The caller must call finish_reference after engine.run, before disposal.
    """
    _require_version()
    sequence = ReferenceSequence(
        sessions=sessions, symbols=symbols, marks=marks, targets_ppm=targets_ppm,
        starting_cash_cents=starting_cash_cents, cost_bps=cost_bps,
        reserved_cash_cents=reserved_cash_cents,
    )
    if any(max(row.nav_cents, row.cash_cents, *(p for _, p in row.marks_cents)) > _MAX_CENTS
           or (row.plan is not None and row.plan.opening_nav_cents > _MAX_CENTS)
           for row in sequence.reference.sessions):
        raise ValueError('reference binding exceeds native monetary precision')
    from nautilus_trader.config import StrategyConfig
    from nautilus_trader.model import OrderSide, Quantity, Venue
    from nautilus_trader.trading import Strategy

    bar_types = tuple(bar_types)
    instruments = {str(bt.instrument_id): bt.instrument_id for bt in bar_types}
    if len(bar_types) != len(symbols) or set(instruments) != {s + '.SIM' for s in symbols}:
        raise ValueError('reference binding requires exact SIM bar universe')

    class ReferenceStrategy(Strategy):
        def __init__(self):
            super().__init__(StrategyConfig())
            self.reference_sequence = sequence

        def _witness(self):
            account = self.portfolio.account(Venue('SIM'))
            if account is None:
                raise ValueError('reference binding missing native account')
            return {
                'cash_cents': _exact_units(account.balance_total(), 100, usd=True),
                'free_cash_cents': _exact_units(account.balance_free(), 100, usd=True),
                'shares': {s: _exact_units(self.portfolio.net_position(instruments[s + '.SIM']), 1) for s in symbols},
            }

        def _submit_next(self):
            intent = sequence.next_intent()
            if intent is None:
                return
            try:
                order = self.order_factory.market(
                    instrument_id=instruments[intent.symbol + '.SIM'],
                    order_side=OrderSide.BUY if intent.signed_quantity > 0 else OrderSide.SELL,
                    quantity=Quantity.from_int(abs(intent.signed_quantity)),
                )
                witness = self._witness()
            except Exception as exc:  # noqa: BLE001 - fail closed at the native adapter boundary
                try:
                    sequence.reject('submission preparation failed')
                except ValueError as error:
                    raise error from exc
            sequence.register_submission(str(order.client_order_id), **witness)
            try:
                self.submit_order(order)
            except Exception as exc:  # noqa: BLE001 - fail closed at the native adapter boundary
                try:
                    sequence.reject('native submission failed')
                except ValueError as error:
                    raise error from exc

        def on_start(self):
            for bt in bar_types:
                self.subscribe_bars(bt)

        def on_bar(self, bar):
            iid = str(bar.bar_type.instrument_id)
            if iid not in instruments:
                sequence.reject('unexpected bar instrument')
            try:
                mark = CloseMark(_session(bar.ts_event), iid[:-4], _exact_units(bar.close, 100))
            except (ValueError, TypeError) as exc:
                try:
                    sequence.reject('invalid bar witness')
                except ValueError as error:
                    raise error from exc
            sequence.observe_mark(mark)
            self._submit_next()

        def on_order_filled(self, event):
            try:
                iid = str(event.instrument_id)
                if iid not in instruments or str(event.currency) != 'USD':
                    raise ValueError('reference binding invalid fill instrument or currency')
                if event.order_side == OrderSide.BUY:
                    sign = 1
                elif event.order_side == OrderSide.SELL:
                    sign = -1
                else:
                    raise ValueError('reference binding invalid fill side')
                fill = {
                    "client_order_id": str(event.client_order_id), "session": _session(event.ts_event),
                    "symbol": iid[:-4], "signed_quantity": sign * _exact_units(event.last_qty, 1),
                    "price_cents": _exact_units(event.last_px, 100),
                    "fee_cents": _exact_units(event.commission, 100, usd=True),
                }
            except (ValueError, TypeError) as exc:
                try:
                    sequence.reject('invalid fill witness')
                except ValueError as error:
                    raise error from exc
            sequence.acknowledge_fill(**fill)
            self._submit_next()

        def on_order_rejected(self, event):
            sequence.reject(str(event.client_order_id))

        on_order_denied = on_order_rejected
        on_order_canceled = on_order_rejected
        on_order_expired = on_order_rejected
        on_order_fill_voided = on_order_rejected

        def finish_reference(self):
            try:
                witness = self._witness()
            except Exception as exc:  # noqa: BLE001 - fail closed at the native adapter boundary
                try:
                    sequence.reject("invalid final account witness")
                except ValueError as error:
                    raise error from exc
            return sequence.finish(**witness)

    return ReferenceStrategy(), ReferenceFeeModel(cost_bps)
