"""Exercise actual Python binding with fake native objects, not engine qualification."""
import sys
from types import ModuleType, SimpleNamespace

import pandas as pd
import pytest
from test_nautilus_reference_sequence_767 import inputs

from reflexive.research import nautilus_reference_strategy as adapter


def setup(monkeypatch):
    args = inputs()
    orders, subscribed = [], []
    held = {'SPY.SIM': 0, 'GLD.SIM': 0}
    cash = [10000]

    def money():
        return f'{cash[0] // 100}.{cash[0] % 100:02d} USD'

    class Strategy:
        def __init__(self, config):
            self.portfolio = SimpleNamespace(
                account=lambda _: SimpleNamespace(balance_total=money, balance_free=money),
                net_position=lambda iid: held[iid],
            )
            self.order_factory = SimpleNamespace(market=lambda **kw: SimpleNamespace(client_order_id=str(len(orders)), **kw))

        def subscribe_bars(self, bar_type):
            subscribed.append(bar_type)

        def submit_order(self, order):
            orders.append(order)

    model = ModuleType('nautilus_trader.model')
    model.OrderSide = SimpleNamespace(BUY='BUY', SELL='SELL')
    model.Quantity = SimpleNamespace(from_int=int)
    model.Venue = str
    model.Money = SimpleNamespace(from_str=str)
    config = ModuleType('nautilus_trader.config')
    config.StrategyConfig = object
    trading = ModuleType('nautilus_trader.trading')
    trading.Strategy = Strategy
    for name, module in [('nautilus_trader.model', model), ('nautilus_trader.config', config), ('nautilus_trader.trading', trading)]:
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(adapter, 'version', lambda _: '2.0.0rc9')
    bar_types = [SimpleNamespace(instrument_id=s + '.SIM') for s in args['symbols']]
    strategy, fee_model = adapter.make_reference_strategy(bar_types=bar_types, **args)
    strategy.on_start()
    assert subscribed == bar_types

    def bar(mark):
        strategy.on_bar(SimpleNamespace(bar_type=SimpleNamespace(instrument_id=mark.symbol + '.SIM'), ts_event=pd.Timestamp(mark.session).value, close=str(mark.price_cents / 100)))

    def ack(session, price, *, update=True, commission=None):
        order = orders[-1]
        fee = fee_model.get_commission(order, order.quantity, str(price / 100), None)
        if commission is not None:
            fee = commission
        cents = adapter._exact_units(fee, 100, usd=True)
        signed = order.quantity if order.order_side == 'BUY' else -order.quantity
        if update:
            held[order.instrument_id] += signed
            cash[0] -= signed * price + cents
        strategy.on_order_filled(SimpleNamespace(client_order_id=order.client_order_id, instrument_id=order.instrument_id, ts_event=pd.Timestamp(session).value, order_side=order.order_side, currency='USD', last_qty=order.quantity, last_px=str(price / 100), commission=fee))

    return args, strategy, fee_model, orders, bar, ack


def test_actual_python_callback_binding_submits_sell_then_buy(monkeypatch):
    args, strategy, _fee_model, orders, bar, ack = setup(monkeypatch)
    for mark in args['marks'][:3]:
        bar(mark)
        assert not orders
    bar(args['marks'][3])
    assert [(o.instrument_id, o.quantity, o.order_side) for o in orders] == [('SPY.SIM', 44, 'BUY')]
    ack(args['sessions'][1], 200)
    for mark in args['marks'][4:6]:
        bar(mark)
    assert len(orders) == 2 and orders[-1].order_side == 'SELL'
    ack(args['sessions'][2], 300)
    assert len(orders) == 3 and orders[-1].instrument_id == 'GLD.SIM' and orders[-1].quantity == 26
    ack(args['sessions'][2], 500)
    for mark in args['marks'][6:]:
        bar(mark)
    out = strategy.finish_reference()
    assert out['matched_orders'] == 3 and not out['native_execution_attested']


def test_stale_native_account_prevents_buy_after_sell(monkeypatch):
    args, _strategy, _fee_model, orders, bar, ack = setup(monkeypatch)
    for mark in args['marks'][:4]:
        bar(mark)
    ack(args['sessions'][1], 200)
    for mark in args['marks'][4:6]:
        bar(mark)
    with pytest.raises(ValueError, match='account witness mismatch'):
        ack(args['sessions'][2], 300, update=False)
    assert len(orders) == 2


def test_wrong_fee_callback_stops_run(monkeypatch):
    args, _strategy, _fee_model, orders, bar, ack = setup(monkeypatch)
    for mark in args['marks'][:4]:
        bar(mark)
    with pytest.raises(ValueError, match='fill terms mismatch'):
        ack(args['sessions'][1], 200, commission='0.04 USD')
    assert len(orders) == 1


@pytest.mark.parametrize('method', ['on_order_rejected', 'on_order_denied', 'on_order_canceled', 'on_order_expired', 'on_order_fill_voided'])
def test_terminal_callbacks_do_not_retry(monkeypatch, method):
    args, strategy, _fee_model, orders, bar, _ack = setup(monkeypatch)
    for mark in args['marks'][:4]:
        bar(mark)
    with pytest.raises(ValueError, match='rejection'):
        getattr(strategy, method)(SimpleNamespace(client_order_id='0'))
    assert len(orders) == 1


@pytest.mark.parametrize('qty,price,bps,expected', [(44, '2.00', 5, '0.05 USD'), (44, '3.00', 5, '0.07 USD'), (26, '5.00', 5, '0.07 USD'), (1, '0.01', 1, '0.01 USD'), (1, '0.01', 0, '0.00 USD')])
def test_commission_callback_exact_cent_ceiling(monkeypatch, qty, price, bps, expected):
    setup(monkeypatch)
    assert adapter.ReferenceFeeModel(bps).get_commission(None, qty, price, None) == expected


@pytest.mark.parametrize('qty,price', [(0, '2.00'), (1, '0.00'), (1, '1.001'), (1, '1.00000000000000000000000000001'), (1.5, '2.00'), (True, '1.00'), (10**12, '100.00')])
def test_fee_rejects_invalid_native_values(monkeypatch, qty, price):
    setup(monkeypatch)
    with pytest.raises(ValueError, match='reference binding'):
        adapter.ReferenceFeeModel(5).get_commission(None, qty, price, None)


def test_wrong_version_refused_before_engine_import(monkeypatch):
    monkeypatch.setattr(adapter, 'version', lambda _: '1.231.0')
    with pytest.raises(RuntimeError, match='2.0.0rc9'):
        adapter.make_reference_strategy(bar_types=[], **inputs())
