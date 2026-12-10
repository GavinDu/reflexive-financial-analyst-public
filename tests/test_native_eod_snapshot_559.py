"""Adversarial isolation regressions for the original native EOD cash ledger.

The target function is source-exact as compared to the committed original
(6666 chars, FNV1a32=25fac7fe) on stacked PR #558. Its dependencies are
retrieved original algorithms, locally transcribed for this test slice.
"""
from __future__ import annotations

import pandas as pd
import pytest

from reflexive.research import native_execution_events as m


def reports():
    t = pd.Timestamp('2026-01-02T21:00:00Z')
    idx = pd.Index(['C1'], name='client_order_id')
    final = pd.DataFrame([{
        'status': 'FILLED', 'filled_qty': 1, 'avg_px': 10,
        'ts_last': t, 'instrument_id': 'SPY.SIM', 'side': 'BUY',
    }], index=idx)
    executions = pd.DataFrame([{
        'last_qty': 1, 'last_px': 10, 'ts_event': t, 'ts_init': t,
        'trade_id': 'T1', 'event_id': 'E1', 'instrument_id': 'SPY.SIM',
        'order_side': 'BUY', 'currency': 'USD', 'commission': '1 USD',
    }], index=idx)
    prices = pd.DataFrame({'SPY': [10.0]}, index=pd.DatetimeIndex([t]))
    return final, executions, prices


def nav(result):
    assert result['status'] == 'MODEL_ONLY_EOD_CASH_LEDGER'
    assert result['broker_execution_allowed'] is False
    assert result['market_data_first_available_attested'] is False
    assert result['economic_performance_certified'] is False
    return float(result['research_eod_nav'].iloc[-1])


def test_baseline_has_source_fee_and_numerically_conserved_eod_value():
    a, b, c = reports()
    x = m.model_native_eod_cash_ledger(a, b, c, starting_cash=1000)
    assert nav(x) == 999.0
    assert float(x['research_eod_cash'].iloc[-1]) == 989.0
    assert x['research_usd_commissions_debited'] == '1'
    assert x['n_individual_executions'] == 1


def test_after_reconciliation_caller_event_commission_cannot_change_debited_fees(monkeypatch):
    a, b, c = reports()
    original = m.reconcile_native_execution_events
    def swap_fee(orders, events):
        result = original(orders, events)
        b.loc['C1', 'commission'] = '50 USD'
        return result
    monkeypatch.setattr(m, 'reconcile_native_execution_events', swap_fee)
    x = m.model_native_eod_cash_ledger(a, b, c, starting_cash=1000)
    assert nav(x) == 999.0
    assert x['research_usd_commissions_debited'] == '1'
    assert b.loc['C1', 'commission'] == '50 USD'


def test_after_reconciliation_caller_event_price_cannot_change_debited_notional(monkeypatch):
    a, b, c = reports()
    original = m.reconcile_native_execution_events
    def swap_price(orders, events):
        result = original(orders, events)
        b.loc['C1', 'last_px'] = 100
        return result
    monkeypatch.setattr(m, 'reconcile_native_execution_events', swap_price)
    assert nav(m.model_native_eod_cash_ledger(a, b, c, starting_cash=1000)) == 999.0
    assert b.loc['C1', 'last_px'] == 100


def test_after_clock_audit_caller_close_mutation_cannot_forge_nav(monkeypatch):
    a, b, c = reports()
    original = m.audit_native_execution_panel_clocks
    def swap_close(events, close):
        result = original(events, close)
        c.loc[c.index[0], 'SPY'] = 1000.0
        return result
    monkeypatch.setattr(m, 'audit_native_execution_panel_clocks', swap_close)
    assert nav(m.model_native_eod_cash_ledger(a, b, c, starting_cash=1000)) == 999.0
    assert c.iloc[0, 0] == 1000.0


def test_after_clock_audit_caller_event_quantity_cannot_forge_holdings(monkeypatch):
    a, b, c = reports()
    original = m.audit_native_execution_panel_clocks
    def swap_quantity(events, close):
        result = original(events, close)
        b.loc['C1', 'last_qty'] = 2
        return result
    monkeypatch.setattr(m, 'audit_native_execution_panel_clocks', swap_quantity)
    x = m.model_native_eod_cash_ledger(a, b, c, starting_cash=1000)
    assert nav(x) == 999.0
    assert float(x['research_eod_holdings'].iloc[0]['SPY']) == 1.0


class ForgedFrame(pd.DataFrame):
    @property
    def _constructor(self):
        return ForgedFrame
    def copy(self, deep: bool = True):
        raise AssertionError('hostile DataFrame copy must not execute')


@pytest.mark.parametrize('position', [0, 1, 2])
def test_reject_forged_dataframe_class_before_any_overridden_copy(position):
    args = list(reports())
    args[position] = ForgedFrame(args[position])
    with pytest.raises(TypeError, match='plain DataFrame'):
        m.model_native_eod_cash_ledger(*args, starting_cash=1000)


def test_reject_oversized_close_columns_before_copy():
    a, b, base = reports()
    c = pd.DataFrame({'SPY': [10.0], **{f'DUMMY{k}': [1.0] for k in range(128)}}, index=base.index)
    with pytest.raises(ValueError, match='reviewed bounds'):
        m.model_native_eod_cash_ledger(a, b, c, starting_cash=1000)


def test_reject_oversized_close_source_rows_before_copy():
    a, b, _ = reports()
    idx = pd.date_range('1950-01-01', periods=20_001, tz='UTC')
    c = pd.DataFrame({'SPY': 10.0}, index=idx)
    with pytest.raises(ValueError, match='reviewed bounds'):
        m.model_native_eod_cash_ledger(a, b, c, starting_cash=1000)


def test_two_same_clock_buy_fills_are_prefunded_without_order_claim():
    final, event, close = reports()
    final2, event2, _ = reports()
    final2.index = pd.Index(['C2'], name='client_order_id')
    event2.index = pd.Index(['C2'], name='client_order_id')
    event2.loc['C2', 'event_id'] = 'E2'
    event2.loc['C2', 'trade_id'] = 'T2'
    final = pd.concat([final, final2])
    event = pd.concat([event, event2])
    x = m.model_native_eod_cash_ledger(final, event, close, starting_cash=1000)
    assert nav(x) == 998.0
    assert x['research_usd_commissions_debited'] == '2'
    assert x['n_order_independent_simultaneous_eod_batches'] == 1
    assert x['simultaneous_eod_batch_execution_sequence_attested'] is False
    assert float(x['research_eod_cash'].iloc[-1]) == 978.0


def test_unfunded_modeled_buy_does_not_yield_ledger():
    a, b, c = reports()
    x = m.model_native_eod_cash_ledger(a, b, c, starting_cash=9)
    assert x['status'] == 'INCONCLUSIVE_LEVERAGE_OR_SHORT_POSITION'
    assert x['research_eod_nav'] is None
    assert x['broker_execution_allowed'] is False


def test_unobserved_intraday_execution_does_not_produce_fake_nav():
    a, b, c = reports()
    t = a.loc['C1', 'ts_last'] + pd.Timedelta(minutes=1)
    a.loc['C1', 'ts_last'] = t
    b.loc['C1', 'ts_event'] = t
    b.loc['C1', 'ts_init'] = t
    x = m.model_native_eod_cash_ledger(a, b, c, starting_cash=1000)
    assert x['status'] == 'INCONCLUSIVE_UNMAPPED_EXECUTION_CLOCK'
    assert x['research_eod_nav'] is None
    assert x['broker_execution_allowed'] is False


def test_empty_native_reports_preserve_research_only_zero_activity():
    a, b, c = reports()
    a = a.iloc[:0]
    b = b.iloc[:0]
    x = m.model_native_eod_cash_ledger(a, b, c, starting_cash=1000)
    assert nav(x) == 1000.0
    assert x['n_individual_executions'] == 0
    assert x['research_usd_commissions_debited'] == '0'
