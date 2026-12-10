"""#557 adversarial tests for the exact original v1 individual-fill reconciler.

The original reconciliation implementation and decimal/time/commission helpers
are source-byte-identical to the connected GitHub feature #205 code, but this
local test package intentionally excludes native NautilusTrader installation.
"""
from __future__ import annotations

import pandas as pd
import pytest

from reflexive.research.native_execution_events import (
    reconcile_native_execution_events as reconcile,
)


def fixtures():
    first = pd.Timestamp('2026-11-09T21:00:00Z')
    second = pd.Timestamp('2026-11-10T21:00:00Z')
    orders = pd.DataFrame([{'status': 'FILLED', 'filled_qty': '3', 'avg_px': '102',
                            'ts_last': second, 'instrument_id': 'GLD.SIM', 'side': 'BUY'}],
                          index=pd.Index(['client-1'], name='client_order_id'))
    events = pd.DataFrame([
        {'last_qty': '1', 'last_px': '100', 'ts_event': first,
         'ts_init': first + pd.Timedelta(seconds=1), 'commission': '0.05 USD',
         'currency': 'USD', 'trade_id': 't-1', 'event_id': 'evt-1',
         'instrument_id': 'GLD.SIM', 'order_side': 'BUY'},
        {'last_qty': '2', 'last_px': '103', 'ts_event': second,
         'ts_init': second + pd.Timedelta(seconds=1), 'commission': '0.10 USD',
         'currency': 'USD', 'trade_id': 't-2', 'event_id': 'evt-2',
         'instrument_id': 'GLD.SIM', 'order_side': 'BUY'},
    ],index=pd.Index(['client-1', 'client-1'], name='client_order_id'))
    return orders, events


def test_two_native_simulated_partial_fills_reconcile_with_no_broker_claim():
    o, e = fixtures()
    result = reconcile(o, e)
    assert result['status'] == 'MODEL_ONLY_EXECUTIONS_RECONCILED'
    assert result['n_orders'] == 1 and result['n_executions'] == 2
    assert result['n_multi_execution_orders'] == 1
    assert result['modeled_usd_commissions_in_individual_receipts'] == '0.15'
    assert result['broker_execution_allowed'] is False


class ForgedEvents(pd.DataFrame):
    def iterrows(self):
        valid = fixtures()[1]
        return valid.iterrows()


class ForgedOrders(pd.DataFrame):
    def iterrows(self):
        valid = fixtures()[0]
        return valid.iterrows()


class ThrowingReport(pd.DataFrame):
    def iterrows(self):
        raise AssertionError('untrusted pandas report source iterrows may not execute')


@pytest.mark.parametrize('where', ['events', 'orders'])
def test_malicious_pandas_subclass_cannot_forge_native_receipts(where):
    orders, events = fixtures()
    if where == 'events':
        events['last_qty'] = ['999', '999']
        events = ForgedEvents(events)
    else:
        orders['filled_qty'] = ['999']
        orders = ForgedOrders(orders)
    with pytest.raises(TypeError, match='DataFrames'):
        reconcile(orders, events)


@pytest.mark.parametrize('where', ['events', 'orders'])
def test_subclass_throwing_iterrows_does_not_escape_report_validation(where):
    orders, events = fixtures()
    if where == 'events':
        events = ThrowingReport(events)
    else:
        orders = ThrowingReport(orders)
    with pytest.raises(TypeError, match='DataFrames'):
        reconcile(orders, events)


def with_source_mutation(monkeypatch, field, mutate):
    orders, events = fixtures()
    outside = orders if field == 'orders' else events
    original = pd.DataFrame.iterrows
    applied = []

    def real_iterrows_with_external_mutation(frame):
        # Production code's original Pandas iterrows is actually used.
        if not applied:
            applied.append(True)
            mutate(outside)
        yield from original(frame)

    with monkeypatch.context() as ctx:
        ctx.setattr(pd.DataFrame, 'iterrows', real_iterrows_with_external_mutation)
        result = reconcile(orders, events)
    assert applied == [True]
    return result, outside


def test_late_external_final_report_status_mutation_does_not_rewrite_reconciled_record(monkeypatch):
    result, original = with_source_mutation(
        monkeypatch, 'orders', lambda x: x.__setitem__('status', ['CANCELED']))
    assert original.iloc[0]['status'] == 'CANCELED'
    assert result['n_orders'] == 1
    assert result['n_executions'] == 2


def test_late_external_final_report_append_cannot_fabricate_order_count(monkeypatch):
    def append(frame):
        frame.loc['client-2'] = frame.iloc[0].copy()
    result, caller = with_source_mutation(monkeypatch, 'orders', append)
    assert len(caller) == 2
    assert result['n_orders'] == 1


def test_late_external_execution_commission_mutation_cannot_reprice_fees(monkeypatch):
    # Mutate only outside execution data after its original source admission.
    orders, events = fixtures()
    original = pd.DataFrame.iterrows
    applied = []

    def trigger(frame):
        if not applied and frame is not orders:
            applied.append(True)
            events.iloc[0, events.columns.get_loc('commission')] = '99.00 USD'
        yield from original(frame)

    with monkeypatch.context() as ctx:
        ctx.setattr(pd.DataFrame, 'iterrows', trigger)
        result = reconcile(orders, events)
    assert applied == [True]
    assert events.iloc[0]['commission'] == '99.00 USD'
    assert result['modeled_usd_commissions_in_individual_receipts'] == '0.15'


def test_late_external_event_append_cannot_fabricate_execution_count(monkeypatch):
    orders, events = fixtures()
    original = pd.DataFrame.iterrows
    fired = []

    def trigger(frame):
        if not fired and frame is not orders:
            fired.append(True)
            extra = events.iloc[0].copy()
            extra['trade_id'] = 't-extra'
            extra['event_id'] = 'evt-extra'
            events.loc['client-2'] = extra
        yield from original(frame)

    with monkeypatch.context() as ctx:
        ctx.setattr(pd.DataFrame, 'iterrows', trigger)
        result = reconcile(orders, events)
    assert fired == [True]
    assert len(events) == 3
    assert result['n_executions'] == 2


@pytest.mark.parametrize('which', ['orders', 'events'])
def test_reconcile_bound_by_original_20k_row_limit(which):
    orders, events = fixtures()
    huge = pd.DataFrame({'x': range(20001)})
    if which == 'orders':
        orders = huge
    else:
        events = huge
    with pytest.raises(ValueError, match='bounds'):
        reconcile(orders, events)


@pytest.mark.parametrize('which', ['orders', 'events'])
def test_reconcile_rejects_wide_source_report_before_copy(which):
    orders, events = fixtures()
    huge = pd.DataFrame({f'key_{i}': [i] for i in range(129)})
    if which == 'orders':
        orders = huge
    else:
        events = huge
    with pytest.raises(ValueError, match='bounds'):
        reconcile(orders, events)


def test_empty_native_reports_remain_non_authoritative():
    result = reconcile(pd.DataFrame(), pd.DataFrame())
    assert result['status'] == 'MODEL_ONLY_ZERO_EVENTS'
    assert result['n_orders'] == 0 and result['n_executions'] == 0
    assert result['broker_execution_allowed'] is False


def test_duplicate_native_trade_ids_still_rejected():
    orders, events = fixtures()
    events.loc[:, 'trade_id'] = ['t-1', 't-1']
    with pytest.raises(ValueError, match='duplicate native execution'):
        reconcile(orders, events)


def test_native_partial_fill_average_price_falsification_still_rejected():
    orders, events = fixtures()
    orders.loc['client-1', 'avg_px'] = '99'
    with pytest.raises(ValueError, match='average price differs'):
        reconcile(orders, events)


def test_cell_budget_denied_before_copy_even_when_rows_and_columns_fit(monkeypatch):
    import numpy as np
    orders = pd.DataFrame(np.zeros((20_000, 101), dtype=float))
    assert len(orders) == 20_000 and len(orders.columns) == 101
    assert orders.size == 2_020_000
    _, events = fixtures()
    original_copy = pd.DataFrame.copy
    copies = []
    def observe_copy(frame, *args, **kwargs):
        if frame is orders:
            copies.append(True)
        return original_copy(frame, *args, **kwargs)
    with monkeypatch.context() as ctx:
        ctx.setattr(pd.DataFrame, 'copy', observe_copy)
        with pytest.raises(ValueError, match='bounds'):
            reconcile(orders, events)
    assert copies == []


def test_source_execution_rows_out_of_order_reconcile_by_explicit_clocks():
    orders, events = fixtures()
    result = reconcile(orders, events.iloc[::-1].copy())
    assert result['n_executions'] == 2
    assert result['n_multi_execution_orders'] == 1
    assert result['modeled_usd_commissions_in_individual_receipts'] == '0.15'
    assert result['individual_execution_row_order_attested'] is False


def test_native_decimal_precision_is_not_stolen_from_caller():
    from decimal import getcontext, localcontext
    orders, events = fixtures()
    with localcontext() as ctx:
        ctx.prec = 4
        result = reconcile(orders, events)
        assert getcontext().prec == 4
    assert result['modeled_usd_commissions_in_individual_receipts'] == '0.15'


class ExplodingLength(pd.DataFrame):
    def __len__(self):
        raise AssertionError('untrusted report subclass len must not run')


def test_subclass_len_guard_applies_before_row_budget_or_copy():
    orders, events = fixtures()
    with pytest.raises(TypeError, match='DataFrames'):
        reconcile(ExplodingLength(orders), events)
