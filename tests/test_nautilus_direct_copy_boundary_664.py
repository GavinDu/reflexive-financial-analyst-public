"""Original source-exact Nautilus v1 direct API copy-custody regression (#664).

The real source file is byte-identical to the GitHub parent of PR #663.
This is deterministic modeled receipt validation, not installed engine E2E.
"""
from __future__ import annotations

import pandas as pd
import pytest

from reflexive.research.native_execution_events import (
    audit_native_execution_eod_clocks as audit_eod,
)
from reflexive.research.native_execution_events import (
    audit_native_execution_panel_clocks as audit_panel,
)
from reflexive.research.native_execution_events import (
    model_native_eod_cash_ledger as model_cash,
)
from reflexive.research.native_execution_events import (
    reconcile_native_execution_events as reconcile,
)

DATES = pd.date_range('2026-11-17T21:00:00Z', periods=3, freq='D')
SITES = (
    'reconcile.final', 'reconcile.events',
    'eod.events', 'eod.index',
    'panel.events', 'panel.source',
    'ledger.final', 'ledger.events', 'ledger.source',
)


def receipts():
    final = pd.DataFrame([{
        'instrument_id': 'SPY.SIM', 'side': 'BUY', 'status': 'FILLED',
        'filled_qty': '1', 'avg_px': '101', 'ts_last': DATES[1],
    }], index=pd.Index(['ORDER0'], name='client_order_id'))
    events = pd.DataFrame([{
        'last_qty': '1', 'last_px': '101', 'ts_event': DATES[1],
        'ts_init': DATES[1], 'trade_id': 'TRADE0', 'event_id': 'EVENT0',
        'instrument_id': 'SPY.SIM', 'order_side': 'BUY',
        'currency': 'USD', 'commission': '0.05 USD',
    }], index=pd.Index(['ORDER0'], name='client_order_id'))
    closes = pd.DataFrame({'SPY': [100., 101., 102.]}, index=pd.DatetimeIndex.copy(DATES, deep=True))
    return final, events, closes


def run_site(site, final, events, close, *, index=None):
    section = site.split('.')[0]
    if section == 'reconcile':
        return reconcile(final, events)
    if section == 'eod':
        return audit_eod(events, close.index if index is None else index,
                         instrument_id='SPY.SIM')
    if section == 'panel':
        return audit_panel(events, close)
    if section == 'ledger':
        return model_cash(final, events, close, starting_cash=1000.)
    raise AssertionError(section)


def copy_override_target(site, final, events, close):
    field = site.split('.')[1]
    if field == 'final':
        return final
    if field == 'events':
        return events
    if field == 'source':
        return close
    if field == 'index':
        return close.index
    raise AssertionError(field)


@pytest.mark.parametrize('site', SITES)
def test_plain_instance_copy_can_never_throw(site):
    final, events, close = receipts()
    target = copy_override_target(site, final, events, close)
    assert type(target) in (pd.DataFrame, pd.DatetimeIndex)
    def explosive_copy(*args, **kwargs):
        raise AssertionError('untrusted instance copy override executed')
    target.copy = explosive_copy
    result = run_site(site, final, events, close)
    assert result['broker_execution_allowed'] is False if site.split('.')[0] != 'panel' else result['SPY']['broker_execution_allowed'] is False


@pytest.mark.parametrize('site', SITES)
def test_plain_instance_copy_cannot_launder_bad_original_source(site):
    final, events, close = receipts()
    _original = copy_override_target(site, final, events, close)
    if site == 'eod.index':
        invalid_index = pd.DatetimeIndex([DATES[0], DATES[1] + pd.Timedelta(minutes=1), DATES[2]])
        invalid_index.copy = lambda deep=True, name=None: pd.DatetimeIndex.copy(DATES, deep=deep, name=name)
        result = run_site(site, final, events, close, index=invalid_index)
        assert result['status'] == 'INCONCLUSIVE_UNMAPPED_EXECUTION_CLOCK'
        assert result['unmapped_or_intraday_clocks'] == 1
        return
    if site.endswith('.source'):
        invalid = pd.DataFrame.copy(close, deep=True)
        invalid.iloc[1, 0] = float('nan')
        invalid.copy = lambda deep=True: pd.DataFrame.copy(close, deep=deep)
        with pytest.raises(ValueError, match='source prices incomplete'):
            run_site(site, final, events, invalid)
        return
    if site.endswith('.final'):
        invalid = pd.DataFrame.copy(final, deep=True)
        invalid.loc['ORDER0', 'filled_qty'] = '0'
        invalid.copy = lambda deep=True: pd.DataFrame.copy(final, deep=deep)
        with pytest.raises(ValueError, match='invalid modeled final quantity decimal|invalid modeled final quantity|final order quantity'):
            run_site(site, invalid, events, close)
        return
    if site.endswith('.events'):
        invalid = pd.DataFrame.copy(events, deep=True)
        if site.split('.')[0] in ('panel', 'eod'):
            invalid.loc['ORDER0', 'ts_init'] = DATES[1] - pd.Timedelta(seconds=1)
            error = 'processing before event'
        else:
            invalid.loc['ORDER0', 'last_px'] = '0'
            error = 'invalid modeled execution price'
        invalid.copy = lambda deep=True: pd.DataFrame.copy(events, deep=deep)
        with pytest.raises(ValueError, match=error):
            run_site(site, final, invalid, close)
        return
    raise AssertionError(site)


def test_unmodified_valid_execution_reconciles_and_has_no_trade_authority():
    final, events, close = receipts()
    assert reconcile(final, events)['status'] == 'MODEL_ONLY_EXECUTIONS_RECONCILED'
    clock = audit_eod(events, close.index, instrument_id='SPY.SIM')
    assert clock['status'] == 'MODEL_ONLY_SOURCE_CLOCK_MATCH'
    assert audit_panel(events, close)['SPY']['status'] == 'MODEL_ONLY_SOURCE_CLOCK_MATCH'
    ledger = model_cash(final, events, close, starting_cash=1000.)
    assert ledger['status'] == 'MODEL_ONLY_EOD_CASH_LEDGER'
    assert ledger['research_usd_commissions_debited'] == '0.05'
    assert ledger['broker_execution_allowed'] is False
    assert ledger['research_eod_cash'].iloc[1] == 898.95
    assert ledger['research_eod_nav'].iloc[-1] == 1000.95


def test_genuine_zero_row_reports_reconcile_without_trade_authority():
    final, events, close = receipts()
    final, events = final.iloc[0:0], events.iloc[0:0]
    result = reconcile(final, events)
    assert result['status'] == 'MODEL_ONLY_ZERO_EVENTS'
    ledger = model_cash(final, events, close, starting_cash=1000.)
    assert ledger['status'] == 'MODEL_ONLY_EOD_CASH_LEDGER'
    assert ledger['n_individual_executions'] == 0
    assert ledger['research_eod_cash'].eq(1000.).all()
    assert ledger['broker_execution_allowed'] is False


def test_two_partial_fills_reconcile_and_funded_ledger_is_model_only():
    final, events, close = receipts()
    final.at['ORDER0', 'filled_qty'] = '2'
    events2 = pd.concat([events, events], axis=0)
    events2.iloc[1, events2.columns.get_loc('trade_id')] = 'TRADE1'
    events2.iloc[1, events2.columns.get_loc('event_id')] = 'EVENT1'
    result = reconcile(final, events2)
    assert result['n_multi_execution_orders'] == 1
    assert result['n_executions'] == 2
    ledger = model_cash(final, events2, close, starting_cash=1000.)
    assert ledger['status'] == 'MODEL_ONLY_EOD_CASH_LEDGER'
    assert ledger['n_order_independent_simultaneous_eod_batches'] == 1
    assert ledger['research_usd_commissions_debited'] == '0.10'
    assert ledger['broker_execution_allowed'] is False


def test_duplicate_native_event_id_does_not_become_funded():
    final, events, close = receipts()
    final.at['ORDER0', 'filled_qty'] = '2'
    duplicated = pd.concat([events, events], axis=0)
    with pytest.raises(ValueError, match='duplicate native execution'):
        reconcile(final, duplicated)
    with pytest.raises(ValueError, match='duplicate native execution'):
        model_cash(final, duplicated, close, starting_cash=1000.)


def test_intraday_eod_clock_is_not_a_source_bar_execution():
    _, events, close = receipts()
    events.loc['ORDER0', 'ts_event'] = DATES[1] + pd.Timedelta(minutes=1)
    events.loc['ORDER0', 'ts_init'] = DATES[1] + pd.Timedelta(minutes=1)
    result = audit_eod(events, close.index, instrument_id='SPY.SIM')
    assert result['status'] == 'INCONCLUSIVE_UNMAPPED_EXECUTION_CLOCK'
    assert result['broker_execution_allowed'] is False
