"""Red/green atomic security identity: a quote/bar must belong to its order."""
import copy

import pytest

from reflexive.research.paper_fills import FillAssumptions, simulate_limit_fill


def order(symbol='SPY', side='BUY'):
    return {'order_id': 'o1', 'symbol': symbol, 'side': side,
            'quantity': 10.0, 'limit_price': 105.0 if side == 'BUY' else 95.0,
            'lot_size': 1.0, 'submitted_at': '2026-11-06T14:00:00Z'}


def bar(symbol='SPY'):
    return {'symbol': symbol, 'start_at': '2026-11-06T14:01:00Z',
            'end_at': '2026-11-06T14:02:00Z',
            'quote_asof': '2026-11-06T14:00:59Z',
            'bid': 99.9, 'ask': 100.1, 'volume': 10000.0,
            'volatility': 0.0, 'halted': False}


def run(ticket=None, candle=None):
    return simulate_limit_fill(ticket or order(), candle or bar(),
        assumptions=FillAssumptions(), evaluated_at='2026-11-06T14:03:00Z')


@pytest.mark.parametrize('bad', ['QQQ', 'Cash', 'cash', '', None, 1, False, ['SPY'], {'symbol':'SPY'}])
def test_mismatched_or_malformed_bar_symbol_cannot_fill(bad):
    result = run(candle=bar(bad))
    assert result['status'] == 'blocked'
    assert result['filled_quantity'] == 0
    assert result['reason_code'] == 'missing_or_mismatched_bar_symbol'
    assert result['broker_execution_allowed'] is False


def test_missing_bar_symbol_cannot_be_silently_attributed_to_order():
    candle = bar(); candle.pop('symbol')
    result = run(candle=candle)
    assert result['status'] == 'blocked'
    assert result['reason_code'] == 'missing_or_mismatched_bar_symbol'


def test_same_symbol_valid_buy_and_sell_preserve_modeled_economics():
    for side in ('BUY', 'SELL'):
        receipt = run(ticket=order(side=side))
        assert receipt['status'] == 'paper_simulated_full'
        assert receipt['filled_quantity'] == 10.0
        assert receipt['fills_are_synthetic_model_only'] is True
        assert receipt['broker_execution_allowed'] is False


def test_valid_order_cannot_reuse_cross_asset_bar_with_identical_quote_numbers():
    original = bar('SPY'); other = bar('QQQ')
    assert original['bid'] == other['bid']
    assert run(candle=original)['status'] == 'paper_simulated_full'
    assert run(candle=other)['status'] == 'blocked'


def test_scenario_input_immutable():
    ticket = order(); candle = bar(); tc = copy.deepcopy(ticket); bc = copy.deepcopy(candle)
    run(ticket, candle)
    assert ticket == tc and candle == bc


@pytest.mark.parametrize('bad',['CASH','Cash','cash'])
def test_reserved_base_cash_pseudo_symbol_never_fills(bad):
    receipt = run(ticket=order(symbol=bad), candle=bar(bad))
    assert receipt['status'] == 'blocked'
    assert receipt['broker_execution_allowed'] is False
