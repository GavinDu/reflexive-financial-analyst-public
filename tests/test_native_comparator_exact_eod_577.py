"""Direct tri-engine coarse Nautilus ledger must not invent source-bar clocks.

Pure source-exact Pandas tests. This does not attest first-available quotes,
native matching-engine execution, broker cash or fee settlement.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.engine_comparison import _modeled_native_ledger


def sample(*, event=None, status='FILLED'):
    idx = pd.date_range('2026-03-02T21:00:00Z', periods=3, freq='B')
    close = pd.DataFrame({'SPY': [100.0, 101.0, 102.0]}, index=idx)
    target = idx[1] if event is None else event
    fills = pd.DataFrame([{
        'ts_last': target, 'instrument_id': 'SPY.SIM',
        'side': 'BUY', 'filled_qty': 1, 'avg_px': 101.0,
        'status': status,
    }], index=pd.Index(['C1'], name='client_order_id'))
    report = {
        'fills': fills, 'n_trades': 1,
        'equity': pd.Series([1000.0, 1000.0, 1000.0], index=idx),
    }
    return close, report


def run(close, report):
    return _modeled_native_ledger(close, report, cost_bps=5.0)


def test_exact_eod_native_timestamp_valid():
    close, report = sample()
    result = run(close, report)
    weights = result['modeled_held_weights']
    assert weights.iloc[0,0] == 0
    assert weights.iloc[1,0] == pytest.approx(.101)
    assert weights.iloc[2,0] == pytest.approx(.102)
    assert result['modeled_fee_fraction'].iloc[1] == pytest.approx(101*.0005/1000)


@pytest.mark.parametrize('clock', ['09:30:00', '20:59:59', '23:59:00'])
def test_same_utc_day_not_a_source_event(clock):
    source, base = sample()
    stamp = pd.Timestamp(f'2026-03-03T{clock}Z')
    base['fills'].loc['C1','ts_last'] = stamp
    with pytest.raises(ValueError, match='exact observed source bar'):
        run(source, base)


def test_timezone_equivalent_ny_close_is_accepted():
    source, report = sample(event=pd.Timestamp('2026-03-03 16:00',tz='America/New_York'))
    result=run(source,report)
    assert result['modeled_turnover_fraction'].iloc[1] > 0


def test_int64_ns_receipt_exact_source_is_accepted():
    source, report=sample(event=np.int64(pd.Timestamp('2026-03-03T21:00:00Z').value))
    assert run(source,report)['modeled_turnover_fraction'].iloc[1] > 0


def test_valid_delayed_order_may_match_later_exact_source_bar():
    source, report=sample(event=pd.Timestamp('2026-03-04T21:00:00Z'))
    x=run(source,report)
    assert x['modeled_held_weights'].iloc[1,0] == 0
    assert x['modeled_held_weights'].iloc[2,0] > 0


@pytest.mark.parametrize('invalid', ['2026-03-03T21:00:00Z', pd.Timestamp('2026-03-03 21:00'), 1.0, True])
def test_forbid_ambiguous_or_coerced_final_fill_clock(invalid):
    source, report=sample()
    report['fills']['ts_last'] = report['fills']['ts_last'].astype(object)
    report['fills'].at['C1','ts_last'] = invalid
    with pytest.raises((TypeError,ValueError),match='exact|aware|timestamp'):
        run(source,report)


def test_missing_final_order_status_is_not_filled_evidence():
    source, report=sample()
    report['fills']=report['fills'].drop(columns=['status'])
    with pytest.raises(ValueError,match='status|incomplete'):
        run(source,report)


def test_cancelled_final_order_not_an_execution():
    source, report=sample(status='CANCELED')
    with pytest.raises(ValueError,match='FILLED|status'):
        run(source,report)


def test_duplicate_final_order_id_must_not_double_count_inventory():
    source, report=sample()
    report['fills']=pd.concat([report['fills'],report['fills']])
    report['n_trades']=2
    with pytest.raises(ValueError,match='duplicate|identity'):
        run(source,report)


def test_unobserved_next_day_event_rejected():
    source, report=sample(event=pd.Timestamp('2026-03-05T21:00:00Z'))
    with pytest.raises(ValueError,match='exact observed source bar'):
        run(source,report)


def test_duplicate_source_utc_sessions_rejected_before_order_mapping():
    source, report=sample()
    source.index=pd.DatetimeIndex(['2026-03-02T20:00:00Z','2026-03-02T21:00:00Z','2026-03-03T21:00:00Z'])
    report['equity'].index=source.index
    with pytest.raises(ValueError,match='one.*UTC.*session'):
        run(source,report)


def test_naive_source_utc_day_cannot_be_inferred():
    source, report=sample()
    source.index=source.index.tz_localize(None)
    report['equity'].index=source.index
    with pytest.raises(ValueError,match='timezone-aware'):
        run(source,report)


def test_equity_index_must_match_observed_source_rows():
    source, report=sample()
    report['equity'].index=source.index[::-1]
    with pytest.raises(ValueError,match='equity|align'):
        run(source,report)


def test_empty_final_receipts_remain_model_only_flat():
    source, report=sample()
    report['fills']=report['fills'].iloc[0:0]
    report['n_trades']=0
    x=run(source,report)
    assert (x['modeled_held_weights'] == 0).all().all()
    assert (x['modeled_fee_fraction'] == 0).all()


def test_original_price_label_must_be_finite():
    source, report=sample()
    source.iloc[0,0]=float('nan')
    with pytest.raises(ValueError,match='source.*price'):
        run(source,report)


def test_forged_instrument_string_not_coerced_to_known_venue():
    source, report=sample()
    class FakeInstrument:
        def __str__(self):
            return 'SPY.SIM'
    report['fills']['instrument_id'] = pd.Series([FakeInstrument()], index=report['fills'].index)
    with pytest.raises(ValueError,match='venue identifier'):
        run(source,report)


def test_forged_side_string_not_accepted():
    source, report=sample()
    class FakeBuy:
        def __str__(self):
            return 'BUY'
    report['fills']['side'] = pd.Series([FakeBuy()], index=report['fills'].index)
    with pytest.raises(ValueError,match='side/quantity/price'):
        run(source,report)


def test_bool_native_trade_count_is_not_evidence():
    source, report=sample()
    report['n_trades']=True
    with pytest.raises(ValueError,match='count does not reconcile'):
        run(source,report)


def test_negative_modeled_commission_rate_fail_closed():
    source, report=sample()
    with pytest.raises(ValueError,match='cost rate'):
        _modeled_native_ledger(source,report,cost_bps=-5.)


def test_positive_infinite_modeled_commission_rate_fail_closed():
    source, report=sample()
    with pytest.raises(ValueError,match='cost rate'):
        _modeled_native_ledger(source,report,cost_bps=float('inf'))


def test_oversized_source_panel_precedes_side_effect_copy():
    source, report=sample()
    source = pd.DataFrame({'SPY': [100.0]*20_001},
                          index=pd.date_range('1950-01-02T21:00:00Z',periods=20_001,freq='B'))
    with pytest.raises(ValueError,match='ordered source'):
        run(source,report)


def test_weekend_equity_source_must_have_real_venue_calendar():
    source, report = sample()
    source.index = pd.DatetimeIndex(['2026-03-07T21:00:00Z',
                                     '2026-03-08T21:00:00Z',
                                     '2026-03-09T20:00:00Z'])
    report['equity'].index = source.index
    with pytest.raises(ValueError, match='weekend.*venue calendar'):
        run(source, report)
