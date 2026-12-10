"""Reader contract only, using exact original production function and fake reporter.

These tests do NOT install NautilusTrader nor exercise native reporter APIs.
"""
from __future__ import annotations

import pandas as pd
import pytest

from reflexive.research.native_execution_events import read_native_v1_reports


def source():
    orders = pd.DataFrame({'filled_qty': ['2'], 'avg_px': ['100'], 'status': ['FILLED']})
    events = pd.DataFrame({'last_qty': ['1', '1'], 'last_px': ['99', '101'],
                           'trade_id': ['T1', 'T2']})
    return orders, events


class ReportingTrader:
    def __init__(self, orders, events, during_events=None):
        self.orders, self.events, self.during_events = orders, events, during_events
        self.report_calls = []

    def generate_order_fills_report(self):
        self.report_calls.append('orders')
        return self.orders

    def generate_fills_report(self):
        self.report_calls.append('events')
        if self.during_events:
            self.during_events(self)
        return self.events


def test_reader_captures_first_report_before_second_report_mutates_it():
    orders, events = source()

    def mutate(trader):
        trader.orders.loc[0, 'filled_qty'] = '100'

    trader = ReportingTrader(orders, events, mutate)
    o, e = read_native_v1_reports(trader)
    assert trader.report_calls == ['orders', 'events']
    assert orders.loc[0, 'filled_qty'] == '100'
    assert o.loc[0, 'filled_qty'] == '2'
    assert e.loc[0, 'trade_id'] == 'T1'


def test_reader_returns_reports_independent_of_later_mutation():
    orders, events = source()
    o, e = read_native_v1_reports(ReportingTrader(orders, events))
    orders.loc[0, 'filled_qty'] = '999'
    events.loc[0, 'trade_id'] = 'fabricated'
    assert o.loc[0, 'filled_qty'] == '2'
    assert e.loc[0, 'trade_id'] == 'T1'


def test_returned_reports_are_separate_from_reporter_source():
    orders, events = source()
    o, e = read_native_v1_reports(ReportingTrader(orders, events))
    o.loc[0, 'status'] = 'CANCELED'
    e.loc[1, 'trade_id'] = 'other'
    assert orders.loc[0, 'status'] == 'FILLED'
    assert events.loc[1, 'trade_id'] == 'T2'


class FakeFrame(pd.DataFrame):
    @property
    def _constructor(self):
        return FakeFrame

    def copy(self, deep=True):
        raise AssertionError('untrusted native frame .copy must not execute')


@pytest.mark.parametrize('which', ['orders', 'events'])
def test_reader_rejects_dataframe_subclass_before_its_methods(which):
    orders, events = source()
    if which == 'orders':
        orders = FakeFrame(orders)
    else:
        events = FakeFrame(events)
    with pytest.raises(TypeError, match='DataFrames'):
        read_native_v1_reports(ReportingTrader(orders, events))


@pytest.mark.parametrize('which', ['orders', 'events'])
def test_reader_rejects_oversized_report_at_original_20k_cap(which):
    orders, events = source()
    oversized = pd.DataFrame({'v': range(20_001)})
    if which == 'orders':
        orders = oversized
    else:
        events = oversized
    with pytest.raises(ValueError, match='bounds'):
        read_native_v1_reports(ReportingTrader(orders, events))


def test_reject_oversized_order_report_before_calling_second_reporter():
    orders = pd.DataFrame({'v': range(20_001)})
    _, events = source()
    trader = ReportingTrader(orders, events)
    with pytest.raises(ValueError, match='bounds'):
        read_native_v1_reports(trader)
    assert trader.report_calls == ['orders']


def test_original_zero_fills_and_empty_reports_still_work():
    orders, events = read_native_v1_reports(ReportingTrader(pd.DataFrame(), pd.DataFrame()))
    assert orders.empty and events.empty


def test_missing_reporter_is_refused_without_fake_fallback():
    with pytest.raises(RuntimeError, match='unavailable'):
        read_native_v1_reports(object())


def test_non_dataframe_source_is_rejected():
    _, events = source()
    with pytest.raises(TypeError, match='DataFrames'):
        read_native_v1_reports(ReportingTrader([1,2,3], events))


def test_mutated_source_is_not_rolled_back():
    orders, events = source()
    trader = ReportingTrader(orders, events)
    out = read_native_v1_reports(trader)
    assert trader.orders is orders and trader.events is events
    assert out[0].equals(orders) and out[1].equals(events)


def test_native_reader_never_claims_true_broker_receipts():
    orders, events = source()
    o, e = read_native_v1_reports(ReportingTrader(orders, events))
    assert not hasattr(o, 'broker_execution_allowed')
    assert not hasattr(e, 'first_known_vendor_attested')


@pytest.mark.parametrize('which', ['orders', 'events'])
def test_reject_oversized_column_inventory_before_private_copy(which):
    orders, events = source()
    wide = pd.DataFrame({f'column_{i}': [i] for i in range(129)})
    if which == 'orders':
        orders = wide
    else:
        events = wide
    with pytest.raises(ValueError, match='bounds'):
        read_native_v1_reports(ReportingTrader(orders, events))


def test_reader_never_promotes_final_aggregate_to_missing_execution_report():
    orders, events = source()
    trader = ReportingTrader(orders, events)
    trader.generate_fills_report = None
    with pytest.raises(RuntimeError, match='unavailable'):
        read_native_v1_reports(trader)
    assert trader.report_calls == []


def test_second_report_mutating_first_report_schema_cannot_change_snapshot():
    orders, events = source()
    def mutate(trader):
        trader.orders.drop(columns=['status'], inplace=True)
        trader.orders['source'] = 'retroactive'
    trader = ReportingTrader(orders, events, mutate)
    bound_orders, bound_events = read_native_v1_reports(trader)
    assert tuple(bound_orders.columns) == ('filled_qty', 'avg_px', 'status')
    assert tuple(orders.columns) == ('filled_qty', 'avg_px', 'source')
    assert bound_events.loc[0, 'trade_id'] == 'T1'
