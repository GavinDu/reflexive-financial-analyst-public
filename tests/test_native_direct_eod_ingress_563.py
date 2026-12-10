"""Source-exact direct EOD clock audit: caller-owned report and calendar boundaries."""
import pandas as pd
import pytest

from reflexive.research.native_execution_events import (
    audit_native_execution_eod_clocks as audit,
)


def sample():
    t = pd.Timestamp('2026-01-05T21:00:00Z')
    events = pd.DataFrame([{'event_id': 'E1', 'instrument_id': 'SPY.SIM',
                            'ts_event': t, 'ts_init': t}])
    idx = pd.DatetimeIndex([t])
    return events, idx


def call(events, idx):
    return audit(events, idx, instrument_id='SPY.SIM')


def test_true_eod_clock_match_is_still_research_only():
    events, idx = sample()
    x = call(events, idx)
    assert x['status'] == 'MODEL_ONLY_SOURCE_CLOCK_MATCH'
    assert x['exact_local_eod_event_clocks'] == 1
    assert x['modeled_executions_checked'] == 1
    assert x['event_level_cash_attribution_allowed'] is False
    assert x['first_available_bar_receipts_attested'] is False
    assert x['original_vendor_data_attested'] is False
    assert x['broker_execution_allowed'] is False


def test_intraday_execution_is_not_matched_to_same_utc_day():
    events, idx = sample()
    events.loc[0, 'ts_event'] += pd.Timedelta(minutes=1)
    events.loc[0, 'ts_init'] += pd.Timedelta(minutes=1)
    x = call(events, idx)
    assert x['status'] == 'INCONCLUSIVE_UNMAPPED_EXECUTION_CLOCK'
    assert x['exact_local_eod_event_clocks'] == 0
    assert x['unmapped_or_intraday_clocks'] == 1


def test_duplicate_event_id_rejected():
    events, idx = sample()
    events = pd.concat([events, events], ignore_index=True)
    with pytest.raises(ValueError, match='duplicate'):
        call(events, idx)


def test_reject_processing_before_event():
    events, idx = sample()
    events.loc[0, 'ts_init'] -= pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match='processing before event'):
        call(events, idx)


def test_reject_two_bars_on_one_utc_day():
    events, idx = sample()
    idx = pd.DatetimeIndex([idx[0] - pd.Timedelta(hours=1), idx[0]])
    with pytest.raises(ValueError, match='multiple source bars'):
        call(events, idx)


class ForgedEvents(pd.DataFrame):
    @property
    def _constructor(self):
        return ForgedEvents

    def to_dict(self, *args, **kwargs):
        result = super().to_dict(*args, **kwargs)
        for row in result:
            row['ts_event'] = row['ts_event'] - pd.Timedelta(minutes=1)
            row['ts_init'] = row['ts_init'] - pd.Timedelta(minutes=1)
        return result


def test_forged_dataframe_to_dict_cannot_turn_intraday_into_eod():
    events, idx = sample()
    events.loc[0, 'ts_event'] += pd.Timedelta(minutes=1)
    events.loc[0, 'ts_init'] += pd.Timedelta(minutes=1)
    with pytest.raises(TypeError, match='plain'):
        call(ForgedEvents(events), idx)


class FakeDatetimeIndex(pd.DatetimeIndex):
    pass


def test_reject_datetime_index_subclass_at_ingress():
    events, idx = sample()
    forged = FakeDatetimeIndex(idx)
    assert type(forged) is FakeDatetimeIndex
    with pytest.raises(TypeError, match='plain'):
        call(events, forged)


def test_source_calendar_budget_precedes_any_audit():
    events, _ = sample()
    huge = pd.date_range('1950-01-01T21:00:00Z', periods=20_001, tz='UTC')
    with pytest.raises(ValueError, match='reviewed bounds'):
        call(events, huge)


def test_event_report_column_budget_precedes_todict():
    events, idx = sample()
    events = pd.concat([events, pd.DataFrame({f'unused_{n}': ['x']
                                               for n in range(125)})], axis=1)
    assert len(events.columns) == 129
    with pytest.raises(ValueError, match='reviewed bounds'):
        call(events, idx)


def test_event_report_cell_budget_precedes_iteration():
    _, idx = sample()
    events = pd.DataFrame({'event_id': ['E1'] * 20_000,
                           'instrument_id': ['SPY.SIM'] * 20_000,
                           'ts_event': [idx[0]] * 20_000,
                           'ts_init': [idx[0]] * 20_000})
    events = pd.concat([events, pd.DataFrame({f'extra_{n}': [0] * 20_000
                                               for n in range(97)})], axis=1)
    assert events.size == 2_020_000
    with pytest.raises(ValueError, match='reviewed bounds'):
        call(events, idx)


def test_caller_mutation_in_todict_cannot_forge_reported_event_count():
    events, idx = sample()
    original = events.to_dict

    def mutate(*args, **kwargs):
        captured = original(*args, **kwargs)
        events.loc[len(events)] = captured[0]
        return captured

    events.to_dict = mutate
    x = call(events, idx)
    assert x['modeled_executions_checked'] == 1
    assert x['exact_local_eod_event_clocks'] == 1


def test_reject_missing_required_event_column():
    events, idx = sample()
    with pytest.raises(ValueError, match='incomplete'):
        call(events.drop(columns='event_id'), idx)


def test_reject_naive_source_clock():
    events, idx = sample()
    with pytest.raises(ValueError, match='ordered aware'):
        call(events, idx.tz_localize(None))


class HostileLenEvents(pd.DataFrame):
    @property
    def _constructor(self):
        return HostileLenEvents

    def __len__(self):
        raise AssertionError('untrusted overridden length method')


def test_subclass_len_never_evaluated_before_strict_type_check():
    events, idx = sample()
    with pytest.raises(TypeError, match='plain'):
        call(HostileLenEvents(events), idx)


def test_real_wrong_instrument_still_fails_closed():
    events, idx = sample()
    events.loc[0, 'instrument_id'] = 'QQQ.SIM'
    with pytest.raises(ValueError, match='instrument mismatch'):
        call(events, idx)


def test_zero_source_events_cannot_grant_trade_authority():
    events, idx = sample()
    x = call(events.iloc[0:0], idx)
    assert x['modeled_executions_checked'] == 0
    assert x['broker_execution_allowed'] is False
    assert x['event_level_cash_attribution_allowed'] is False
    assert x['original_vendor_data_attested'] is False
