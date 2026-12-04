"""#369: never attach native-model fees to an unscheduled EOD source mark.

Tests use a SIMULATED native report to drive the real RFA adapter; native
vectorbt 1.2.1 and actual broker executions are not installed/attested.
"""
import numpy as np
import pandas as pd
import pytest
from test_vectorbt_adapter_boundary_port_367 import (
    native_report,
    panel,
    run_adapter_with_simulated_native,
)

from reflexive.research import vectorbt_engine as engine
from reflexive.research import vectorbt_order_records as record_validation


def test_real_rfa_adapter_rejects_native_fee_on_source_row_without_a_target(monkeypatch):
    # RFA source targets at original bar0 are scheduled at bar1 ONLY.
    # A forged native report can have valid int64 idx3, and current #367
    # only bounds the index; it cannot attribute a fee to an unissued order.
    report = native_report()
    report.at[0, 'idx'] = 3
    with pytest.raises(ValueError, match='unscheduled|source intent'):
        run_adapter_with_simulated_native(monkeypatch, report)


def scheduled_source():
    prices, weights = panel()
    return prices.index, engine._scheduled_orders(prices, weights)


def validate(report, schedule=None, index=None):
    observed, created = scheduled_source()
    return record_validation.validated_vectorbt_order_schedule(
        report, created if schedule is None else schedule,
        source_index=observed if index is None else index,
        source_assets=panel()[0].columns,
    )


def test_pure_exact_source_intent_mask_accepts_actual_next_bar_buy_only():
    records = native_report()
    original = records.copy(deep=True)
    idx,size,price,fee = validate(records)
    assert idx.tolist() == [1, 1]
    assert price.tolist() == [101.,201.]
    # The shared fixture charges 5 bps of each executed notional.
    assert fee.tolist() == [0.101, 0.1005]
    assert size.tolist() == [2.,1.]
    pd.testing.assert_frame_equal(records,original)


@pytest.mark.parametrize('session', [0, 2, 3])
def test_pure_in_bounds_but_unscheduled_native_idx_rejected(session):
    records = native_report()
    records.at[0,'idx'] = session
    with pytest.raises(ValueError,match='unscheduled source intent'):
        validate(records)


def test_source_session_must_match_actual_source_index_not_date_only():
    _ix, schedule = scheduled_source()
    altered = schedule.copy()
    altered.index = altered.index + pd.Timedelta(hours=1)
    with pytest.raises(ValueError,match='aligned float64 target mask'):
        validate(native_report(),altered)
    with pytest.raises(ValueError,match='aligned float64 target mask'):
        validate(native_report(),schedule.iloc[::-1])


def test_one_utc_source_day_cannot_contain_two_simulated_eod_marks():
    ix, schedule = scheduled_source()
    altered = list(ix)
    altered[1] = altered[0] + pd.Timedelta(hours=2)
    same_utc_day = pd.DatetimeIndex(altered)
    adjusted = schedule.copy()
    adjusted.index = same_utc_day
    with pytest.raises(ValueError,match='one source EOD bar'):
        validate(native_report(),adjusted,index=same_utc_day)


def test_wrong_asset_order_source_universe_cannot_reassign_order_col():
    _, scheduled = scheduled_source()
    swapped = scheduled[['GLD','SPY']].copy()
    assert swapped.columns.tolist() == ['GLD','SPY']
    # Native col=0 means SPY in the ORIGINAL source universe, not GLD.
    with pytest.raises(ValueError,match='source universe'):
        validate(native_report(),swapped)


@pytest.mark.parametrize('field,bad_value', [
    ('SPY', True), ('SPY','0.2'), ('GLD',False), ('GLD',float('inf')),
    ('GLD',-0.1), ('SPY',1.1),
])
def test_unsourced_or_illegal_target_mask_denied_before_native_cost(field,bad_value):
    _, scheduled = scheduled_source()
    changed = scheduled.copy()
    if isinstance(bad_value, (str,bool)):
        changed[field] = changed[field].astype(object)
    changed.at[changed.index[1],field]=bad_value
    with pytest.raises(ValueError,match='aligned float64 target mask|invalid long-only target'):
        validate(native_report(),changed)


def test_forged_order_on_asset_with_no_scheduled_target_denied():
    _, scheduled = scheduled_source()
    report = native_report()
    changed = scheduled.copy()
    changed.loc[changed.index[1],'GLD']=np.nan
    with pytest.raises(ValueError,match='unscheduled source intent'):
        validate(report,changed)


def test_native_buy_at_exact_zero_long_only_target_is_not_a_valid_intent():
    _, scheduled = scheduled_source()
    changed=scheduled.copy()
    changed.loc[changed.index[1],'GLD']=0.0
    with pytest.raises(ValueError,match='zero target source intent'):
        validate(native_report(),changed)


def test_native_sell_to_zero_target_is_permitted_but_not_broker_attested():
    _, scheduled = scheduled_source()
    changed=scheduled.copy()
    changed.loc[changed.index[1],'GLD']=0.0
    report=native_report()
    report.at[1,'side']=1
    idx,*_rest=validate(report,changed)
    assert idx.tolist()==[1,1]


def test_empty_schema_compliant_native_report_still_validates_source_clock():
    records=native_report().iloc[:0]
    idx,*_rest=validate(records)
    assert len(idx)==0
    _ix,schedule=scheduled_source()
    bad=schedule.copy()
    bad.iloc[0,0]=np.inf
    with pytest.raises(ValueError,match='invalid long-only target'):
        validate(records,bad)


def test_wrong_native_schema_denied_before_any_source_schedule_interpretation():
    report=native_report().copy()
    report['idx']=report['idx'].astype(float)
    with pytest.raises(ValueError,match='idx must be int64'):
        validate(report)


def test_real_rfa_adapter_blocks_native_order_on_decision_same_bar(monkeypatch):
    report=native_report()
    report.at[0,'idx']=0
    with pytest.raises(ValueError,match='unscheduled source intent'):
        run_adapter_with_simulated_native(monkeypatch,report)


def test_no_research_model_only_result_claims_custody_from_a_valid_target(monkeypatch):
    result=run_adapter_with_simulated_native(monkeypatch,native_report())
    assert result['engine']=='vectorbt_1.2.1_offline'
    assert result['model_only'] is True
    for key in ('broker_execution_allowed','source_truth_attested','promotion_authorized',
                'modeled_session_ledger_attested','economic_edge_proven'):
        assert result[key] is False
