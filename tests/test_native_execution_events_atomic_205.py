"""Offline adversaries for modeled Nautilus v1 per-execution reconciliation."""
from __future__ import annotations

from copy import deepcopy

import pandas as pd
import pytest

from reflexive.research.native_execution_events import (
    reconcile_native_execution_events as reconcile,
)


def fixture():
    first = pd.Timestamp("2026-11-09T21:00:00Z")
    second = pd.Timestamp("2026-11-10T21:00:00Z")
    final = pd.DataFrame([
        {"status": "FILLED", "filled_qty": "3", "avg_px": "102",
         "ts_last": second, "instrument_id": "GLD.SIM", "side": "BUY"},
    ], index=pd.Index(["client-1"], name="client_order_id"))
    events = pd.DataFrame([
        {"last_qty": "1", "last_px": "100", "ts_event": first,
         "ts_init": first + pd.Timedelta(seconds=1),
         "commission": "0.05 USD", "currency": "USD",
         "trade_id": "t-1", "event_id": "evt-1",
         "instrument_id": "GLD.SIM", "order_side": "BUY"},
        {"last_qty": "2", "last_px": "103", "ts_event": second,
         "ts_init": second + pd.Timedelta(seconds=1),
         "commission": "0.10 USD", "currency": "USD",
         "trade_id": "t-2", "event_id": "evt-2",
         "instrument_id": "GLD.SIM", "order_side": "BUY"},
    ], index=pd.Index(["client-1", "client-1"], name="client_order_id"))
    return final, events


def test_two_executions_reconcile_but_never_claim_executable_ledger():
    final, events = fixture()
    copy_final, copy_events = deepcopy(final), deepcopy(events)
    out = reconcile(final, events)
    assert out["n_orders"] == 1
    assert out["n_executions"] == 2
    assert out["n_multi_execution_orders"] == 1
    assert out["modeled_usd_commissions_in_individual_receipts"] == "0.15"
    assert out["modeled_commission_cash_ledger_reconciled"] is False
    assert out["per_execution_source_bar_reconciled"] is False
    assert out["original_broker_receipts_attested"] is False
    assert out["broker_execution_allowed"] is False
    pd.testing.assert_frame_equal(final, copy_final)
    pd.testing.assert_frame_equal(events, copy_events)


def test_report_rows_sorted_by_client_id_are_not_execution_order_attestation():
    final, events = fixture()
    # Pinned NautilusTrader v1 reporter sorts by client_order_id, so
    # equal-key partial executions may be emitted in an arbitrary row order.
    reverse = events.iloc[::-1].copy()
    out = reconcile(final, reverse)
    assert out["n_multi_execution_orders"] == 1
    assert out["individual_execution_row_order_attested"] is False
    assert out["modeled_usd_commissions_in_individual_receipts"] == "0.15"


def test_empty_native_account_no_executions():
    out = reconcile(pd.DataFrame(), pd.DataFrame())
    assert out["n_orders"] == 0
    assert out["n_executions"] == 0
    assert out["broker_execution_allowed"] is False


def test_single_order_single_execution():
    final, events = fixture()
    events = events.iloc[[0]].copy()
    final.loc["client-1", "filled_qty"] = "1"
    final.loc["client-1", "avg_px"] = "100"
    final.loc["client-1", "ts_last"] = events.iloc[0]["ts_event"]
    out = reconcile(final, events)
    assert out["n_multi_execution_orders"] == 0


@pytest.mark.parametrize("field,value,pattern", [
    ("last_qty", "4", "quantity differs"),
    ("last_qty", "-1", "invalid modeled execution quantity"),
    ("last_qty", "0.5", "nonintegral quantity"),
    ("last_qty", True, "invalid modeled execution quantity"),
    ("last_px", "nan", "invalid modeled execution price"),
    ("last_px", 0, "invalid modeled execution price"),
    ("ts_event", pd.Timestamp("2026-11-10T21:00:00"), "aware clock"),
    ("ts_event", "2026-11-09T21:00:00Z", "aware clock"),
    ("ts_event", pd.Timestamp("2026-11-11T21:00:00Z"), "clock differs"),
    ("trade_id", "t-2", "duplicate native execution"),
    ("event_id", "evt-2", "duplicate native execution"),
])
def test_invalid_individual_fill_is_rejected(field, value, pattern):
    final, events = fixture()
    events[field] = events[field].astype(object)
    events.iloc[0, events.columns.get_loc(field)] = value
    # Exercise the actual out-of-order sequence, not the independent
    # event-before-its-own-processing-clock rejection gate.
    if (field == "ts_event" and isinstance(value, pd.Timestamp)
            and value.tzinfo is not None
            and value > events.iloc[1]["ts_event"]):
        events.iloc[0, events.columns.get_loc("ts_init")] = (
            value + pd.Timedelta(seconds=1))
    with pytest.raises(ValueError, match=pattern):
        reconcile(final, events)


@pytest.mark.parametrize("field,value,pattern", [
    ("filled_qty", "4", "quantity differs"),
    ("avg_px", "105", "average price differs"),
    ("ts_last", pd.Timestamp("2026-11-11T21:00:00Z"), "clock differs"),
    ("status", "PARTIALLY_FILLED", "not fully filled"),
    ("filled_qty", True, "invalid modeled final quantity"),
])
def test_invalid_final_summary_is_rejected(field, value, pattern):
    final, events = fixture()
    final[field] = final[field].astype(object)
    final.iloc[0, final.columns.get_loc(field)] = value
    with pytest.raises(ValueError, match=pattern):
        reconcile(final, events)


def test_later_row_cannot_be_old_missing_source_fill():
    final, events = fixture()
    events = events.iloc[[1]]
    with pytest.raises(ValueError, match="quantity differs"):
        reconcile(final, events)


def test_extra_or_unknown_order_fails_closed():
    final, events = fixture()
    events = events.copy()
    events.index = pd.Index(["another", "client-1"], name="client_order_id")
    with pytest.raises(ValueError, match="unknown final order"):
        reconcile(final, events)


def test_multiple_orders_require_independent_trade_ids_not_only_new_event_ids():
    final, events = fixture()
    extra_final = final.copy()
    extra_final.index = pd.Index(["client-2"], name="client_order_id")
    extra_events = events.copy()
    extra_events.index = pd.Index(["client-2", "client-2"], name="client_order_id")
    extra_events.loc[:, "event_id"] = ["evt-3", "evt-4"]
    combined_final = pd.concat([final, extra_final])
    combined_events = pd.concat([events, extra_events])
    with pytest.raises(ValueError, match="duplicate native execution"):
        reconcile(combined_final, combined_events)
    extra_events.loc[:, "trade_id"] = ["t-3", "t-4"]
    combined_events = pd.concat([events, extra_events])
    assert reconcile(combined_final, combined_events)["n_multi_execution_orders"] == 2


def test_duplicate_order_index_is_rejected():
    final, events = fixture()
    dup = pd.concat([final, final])
    with pytest.raises(ValueError, match="incomplete"):
        reconcile(dup, events)


@pytest.mark.parametrize("field,value", [
    ("instrument_id", "SPY.SIM"),
    ("order_side", "SELL"),
    ("order_side", True),
])
def test_execution_identity_cannot_contradict_final_order(field, value):
    final, events = fixture()
    events = events.copy()
    events[field] = events[field].astype(object)
    events.iloc[0, events.columns.get_loc(field)] = value
    with pytest.raises(ValueError, match="instrument or side contradicts"):
        reconcile(final, events)


def test_same_native_trader_must_provide_both_distinct_report_views():
    from reflexive.research.native_execution_events import read_native_v1_reports

    final, events = fixture()

    class NativeTrader:
        def __init__(self):
            self.calls = []

        def generate_order_fills_report(self):
            self.calls.append("final")
            return final.copy()

        def generate_fills_report(self):
            self.calls.append("individual")
            return events.copy()

    trader = NativeTrader()
    observed_final, observed_events = read_native_v1_reports(trader)
    assert trader.calls == ["final", "individual"]
    assert reconcile(observed_final, observed_events)["n_executions"] == 2


def test_missing_native_execution_report_never_falls_back_to_aggregate():
    from reflexive.research.native_execution_events import read_native_v1_reports

    class LegacyTrader:
        def generate_order_fills_report(self):
            return fixture()[0]

    with pytest.raises(RuntimeError, match="individual execution reporter unavailable"):
        read_native_v1_reports(LegacyTrader())


def test_native_reports_wrong_type_fail_closed():
    from reflexive.research.native_execution_events import read_native_v1_reports

    class WrongReportTrader:
        def generate_order_fills_report(self):
            return fixture()[0]

        def generate_fills_report(self):
            return []

    with pytest.raises(TypeError, match="must be DataFrames"):
        read_native_v1_reports(WrongReportTrader())


@pytest.mark.parametrize("field,value,pattern", [
    ("currency", "EUR", "requires modeled USD"),
    ("currency", True, "requires modeled USD"),
    ("commission", "-1.00 USD", "invalid modeled USD execution commission"),
    ("commission", "NaN USD", "invalid modeled USD execution commission"),
    ("commission", "0.05 EUR", "invalid modeled USD execution commission"),
    ("commission", True, "invalid modeled USD execution commission"),
    ("commission", "9" * 90 + " USD", "invalid modeled USD execution commission"),
    ("ts_init", pd.Timestamp("2026-11-09T20:59:59Z"), "processed before event"),
    ("ts_init", pd.Timestamp("2026-11-09T21:00:01"), "aware clock"),
])
def test_model_commission_currency_and_first_processing_timing_fail_closed(
        field, value, pattern):
    final, events = fixture()
    changed = events.copy()
    changed[field] = changed[field].astype(object)
    changed.iloc[0, changed.columns.get_loc(field)] = value
    with pytest.raises(ValueError, match=pattern):
        reconcile(final, changed)


@pytest.mark.parametrize("field", ["last_qty", "last_px"])
def test_unbounded_native_decimal_text_is_rejected_before_conversion(field):
    final, events = fixture()
    events[field] = events[field].astype(object)
    events.iloc[0, events.columns.get_loc(field)] = "9" * 50_000
    canonical_field = {"last_qty": "quantity", "last_px": "price"}[field]
    with pytest.raises(ValueError, match=f"invalid modeled execution {canonical_field} decimal"):
        reconcile(final, events)


def test_original_native_commission_read_not_a_reconciled_cash_ledger():
    final, events = fixture()
    events["commission"] = ["0 USD", "0 USD"]
    out = reconcile(final, events)
    assert out["modeled_usd_commissions_in_individual_receipts"] == "0"
    assert out["modeled_commission_cash_ledger_reconciled"] is False
    assert out["original_broker_receipts_attested"] is False


def test_native_execution_clocks_match_exact_observed_halfday_and_monday():
    from reflexive.research.native_execution_events import (
        audit_native_execution_eod_clocks,
    )

    _final, events = fixture()
    early = pd.Timestamp('2026-11-27T18:00:00Z')
    monday = pd.Timestamp('2026-11-30T21:00:00Z')
    bars = pd.DatetimeIndex([early, monday])
    events['ts_event'] = [early, monday]
    events['ts_init'] = [early + pd.Timedelta(seconds=1),
                         monday + pd.Timedelta(seconds=1)]
    report = audit_native_execution_eod_clocks(events, bars,
                                               instrument_id='GLD.SIM')
    assert report['status'] == 'MODEL_ONLY_SOURCE_CLOCK_MATCH'
    assert report['exact_local_eod_event_clocks'] == 2
    assert report['event_level_cash_attribution_allowed'] is False
    assert report['first_available_bar_receipts_attested'] is False
    assert report['broker_execution_allowed'] is False


@pytest.mark.parametrize('deviation', [
    pd.Timedelta(nanoseconds=-1), pd.Timedelta(nanoseconds=1),
    pd.Timedelta(hours=-8), pd.Timedelta(hours=1),
])
def test_same_utc_day_not_an_exact_bar_is_inconclusive(deviation):
    from reflexive.research.native_execution_events import (
        audit_native_execution_eod_clocks,
    )

    _, events = fixture()
    bars = pd.DatetimeIndex([
        pd.Timestamp('2026-11-27T18:00:00Z'),
        pd.Timestamp('2026-11-30T21:00:00Z'),
    ])
    shifted = bars[0] + deviation
    events['ts_event'] = [shifted, bars[1]]
    events['ts_init'] = [shifted + pd.Timedelta(seconds=1),
                         bars[1] + pd.Timedelta(seconds=1)]
    out = audit_native_execution_eod_clocks(events, bars,
                                            instrument_id='GLD.SIM')
    assert out['status'] == 'INCONCLUSIVE_UNMAPPED_EXECUTION_CLOCK'
    assert out['unmapped_or_intraday_clocks'] == 1
    assert out['event_level_cash_attribution_allowed'] is False


def test_missing_maturity_source_session_is_inconclusive():
    from reflexive.research.native_execution_events import (
        audit_native_execution_eod_clocks,
    )

    _, events = fixture()
    # Neither event matches the single available bar; never forward-fill.
    bars = pd.DatetimeIndex([pd.Timestamp('2026-11-30T21:00:00Z')])
    out = audit_native_execution_eod_clocks(events, bars,
                                            instrument_id='GLD.SIM')
    assert out['unmapped_or_intraday_clocks'] == 2
    assert out['first_available_bar_receipts_attested'] is False


def test_two_intraday_marks_cannot_masquerade_as_two_eod_sessions():
    from reflexive.research.native_execution_events import (
        audit_native_execution_eod_clocks,
    )

    _, events = fixture()
    bars = pd.DatetimeIndex([pd.Timestamp('2026-11-09T19:00:00Z'),
                             pd.Timestamp('2026-11-09T21:00:00Z')])
    with pytest.raises(ValueError, match='multiple source bars'):
        audit_native_execution_eod_clocks(events, bars,
                                          instrument_id='GLD.SIM')


def test_forged_venue_event_id_and_naive_source_are_rejected():
    from reflexive.research.native_execution_events import (
        audit_native_execution_eod_clocks,
    )

    _, events = fixture()
    bars = pd.DatetimeIndex([pd.Timestamp('2026-11-09T21:00:00Z'),
                             pd.Timestamp('2026-11-10T21:00:00Z')])
    with pytest.raises(ValueError, match='aware observed EOD'):
        audit_native_execution_eod_clocks(events, bars.tz_localize(None),
                                          instrument_id='GLD.SIM')
    forged = events.copy()
    forged.loc[:, 'event_id'] = ['event-1', 'event-1']
    with pytest.raises(ValueError, match='duplicate native EOD execution'):
        audit_native_execution_eod_clocks(forged, bars,
                                          instrument_id='GLD.SIM')


def test_asset_level_clock_audit_refuses_unknown_symbols_and_preserves_inconclusive():
    from reflexive.research.native_execution_events import (
        audit_native_execution_panel_clocks,
    )

    _, events = fixture()
    source = pd.DataFrame({'GLD': [100.0, 101.0]}, index=pd.DatetimeIndex([
        pd.Timestamp('2026-11-09T21:00:00Z'),
        pd.Timestamp('2026-11-10T21:00:00Z'),
    ]))
    out = audit_native_execution_panel_clocks(events, source)
    assert set(out) == {'GLD'}
    assert out['GLD']['status'] == 'MODEL_ONLY_SOURCE_CLOCK_MATCH'
    assert out['GLD']['event_level_cash_attribution_allowed'] is False
    unknown = events.copy()
    unknown.loc[:, 'instrument_id'] = 'BTC.SIM'
    with pytest.raises(ValueError, match='unknown source instrument'):
        audit_native_execution_panel_clocks(unknown, source)
    late = events.copy()
    late.iloc[0, late.columns.get_loc('ts_event')] = pd.Timestamp(
        '2026-11-09T21:00:01Z')
    late.iloc[0, late.columns.get_loc('ts_init')] = pd.Timestamp(
        '2026-11-09T21:00:02Z')
    out = audit_native_execution_panel_clocks(late, source)
    assert out['GLD']['status'] == 'INCONCLUSIVE_UNMAPPED_EXECUTION_CLOCK'


def test_multisymbol_native_clock_audit_keeps_each_venue_contract_separate():
    from reflexive.research.native_execution_events import (
        audit_native_execution_panel_clocks,
    )

    _, events = fixture()
    indexes = pd.DatetimeIndex([
        pd.Timestamp('2026-11-09T21:00:00Z'),
        pd.Timestamp('2026-11-10T21:00:00Z'),
    ])
    source = pd.DataFrame({'GLD': [100., 101.], 'VOO': [600., 601.]},
                          index=indexes)
    second = events.iloc[[1]].copy()
    second.loc[:, 'instrument_id'] = 'VOO.SIM'
    events = events.iloc[[0]].copy()
    both = pd.concat([events, second])
    out = audit_native_execution_panel_clocks(both, source)
    assert set(out) == {'GLD', 'VOO'}
    assert out['GLD']['exact_local_eod_event_clocks'] == 1
    assert out['VOO']['exact_local_eod_event_clocks'] == 1


def test_no_individual_events_do_not_create_phantom_clock_evidence():
    from reflexive.research.native_execution_events import (
        audit_native_execution_panel_clocks,
    )

    source = pd.DataFrame({'GLD': [100.]}, index=pd.DatetimeIndex([
        pd.Timestamp('2026-11-09T21:00:00Z'),
    ]))
    assert audit_native_execution_panel_clocks(pd.DataFrame(), source) == {}


@pytest.mark.parametrize('bad_value', [float('nan'), float('inf'), 0., -3.])
def test_exact_clock_with_corrupt_source_price_fails_closed(bad_value):
    from reflexive.research.native_execution_events import (
        audit_native_execution_panel_clocks,
    )

    _, events = fixture()
    source = pd.DataFrame({'GLD': [100., 101.]}, index=pd.DatetimeIndex([
        pd.Timestamp('2026-11-09T21:00:00Z'),
        pd.Timestamp('2026-11-10T21:00:00Z'),
    ]))
    source.loc[source.index[0], 'GLD'] = bad_value
    with pytest.raises(ValueError, match='source prices incomplete'):
        audit_native_execution_panel_clocks(events, source)


@pytest.mark.parametrize('bad_value', ['100.0', True])
def test_source_price_dtype_cannot_be_coerced_into_valid_receipt(bad_value):
    from reflexive.research.native_execution_events import (
        audit_native_execution_panel_clocks,
    )

    _, events = fixture()
    index = pd.DatetimeIndex([
        pd.Timestamp('2026-11-09T21:00:00Z'),
        pd.Timestamp('2026-11-10T21:00:00Z'),
    ])
    source = pd.DataFrame({'GLD': [bad_value, bad_value]}, index=index)
    with pytest.raises(ValueError, match='source prices must be numeric'):
        audit_native_execution_panel_clocks(events, source)


def test_corrupt_other_asset_cannot_be_hidden_by_no_trades_in_that_asset():
    from reflexive.research.native_execution_events import (
        audit_native_execution_panel_clocks,
    )

    _, events = fixture()
    source = pd.DataFrame({'GLD': [100., 101.], 'VOO': [600., float('nan')]},
                          index=pd.DatetimeIndex([
                              pd.Timestamp('2026-11-09T21:00:00Z'),
                              pd.Timestamp('2026-11-10T21:00:00Z'),
                          ]))
    with pytest.raises(ValueError, match='source prices incomplete'):
        audit_native_execution_panel_clocks(events, source)


def test_pure_event_ledger_books_partial_fill_cash_and_fees_on_each_session():
    from reflexive.research.native_execution_events import model_native_eod_cash_ledger

    orders, events = fixture()
    source = pd.DataFrame({'GLD': [100., 105.]}, index=pd.DatetimeIndex([
        pd.Timestamp('2026-11-09T21:00:00Z'),
        pd.Timestamp('2026-11-10T21:00:00Z'),
    ]))
    result = model_native_eod_cash_ledger(orders, events, source,
                                         starting_cash=1000.0)
    assert result['status'] == 'MODEL_ONLY_EOD_CASH_LEDGER'
    assert list(result['research_eod_cash']) == pytest.approx([899.95, 693.85])
    assert list(result['research_eod_nav']) == pytest.approx([999.95, 1008.85])
    assert list(result['research_eod_holdings']['GLD']) == [1.0, 3.0]
    assert result['research_usd_commissions_debited'] == '0.15'
    assert result['native_simulator_fee_ledger_reconciled'] is False
    assert result['economic_performance_certified'] is False
    assert result['broker_execution_allowed'] is False


def test_intraday_partial_fill_never_gets_attributed_to_same_day_close():
    from reflexive.research.native_execution_events import model_native_eod_cash_ledger

    orders, events = fixture()
    source = pd.DataFrame({'GLD': [100., 105.]}, index=pd.DatetimeIndex([
        pd.Timestamp('2026-11-09T21:00:00Z'),
        pd.Timestamp('2026-11-10T21:00:00Z'),
    ]))
    events = events.copy()
    events.iloc[0, events.columns.get_loc('ts_event')] = pd.Timestamp(
        '2026-11-09T20:59:59Z')
    result = model_native_eod_cash_ledger(orders, events, source,
                                         starting_cash=1000.0)
    assert result['status'] == 'INCONCLUSIVE_UNMAPPED_EXECUTION_CLOCK'
    assert result['research_eod_nav'] is None


def test_same_timestamp_multiple_execution_order_unknown_without_sequence():
    from reflexive.research.native_execution_events import model_native_eod_cash_ledger

    orders, events = fixture()
    source = pd.DataFrame({'GLD': [100., 105.]}, index=pd.DatetimeIndex([
        pd.Timestamp('2026-11-09T21:00:00Z'),
        pd.Timestamp('2026-11-10T21:00:00Z'),
    ]))
    events = events.copy()
    events.iloc[0, events.columns.get_loc('ts_event')] = source.index[1]
    events.iloc[0, events.columns.get_loc('ts_init')] = (
        source.index[1] + pd.Timedelta(seconds=1))
    # Both buys fit comfortably in the initial funded USD cash balance.
    # They are safe to batch as accounting, without inventing a sequence.
    result = model_native_eod_cash_ledger(orders, events, source,
                                         starting_cash=1000.0)
    assert result['status'] == 'MODEL_ONLY_EOD_CASH_LEDGER'
    assert result['n_order_independent_simultaneous_eod_batches'] == 1
    assert result['simultaneous_eod_batch_execution_sequence_attested'] is False
    assert result['research_eod_cash'].iloc[-1] == pytest.approx(693.85)
    assert result['research_eod_holdings']['GLD'].iloc[-1] == 3


def test_model_event_ledger_rejects_unsupported_leverage_not_booked_as_alpha():
    from reflexive.research.native_execution_events import model_native_eod_cash_ledger

    orders, events = fixture()
    source = pd.DataFrame({'GLD': [100., 105.]}, index=pd.DatetimeIndex([
        pd.Timestamp('2026-11-09T21:00:00Z'),
        pd.Timestamp('2026-11-10T21:00:00Z'),
    ]))
    result = model_native_eod_cash_ledger(orders, events, source,
                                         starting_cash=200.0)
    assert result['status'] == 'INCONCLUSIVE_LEVERAGE_OR_SHORT_POSITION'
    assert result['research_eod_nav'] is None


def test_no_order_event_cash_ledger_is_flat_and_not_trade_authority():
    from reflexive.research.native_execution_events import model_native_eod_cash_ledger

    source = pd.DataFrame({'GLD': [100., 105.]}, index=pd.DatetimeIndex([
        pd.Timestamp('2026-11-09T21:00:00Z'),
        pd.Timestamp('2026-11-10T21:00:00Z'),
    ]))
    result = model_native_eod_cash_ledger(pd.DataFrame(), pd.DataFrame(),
                                         source, starting_cash=1000.0)
    assert result['status'] == 'MODEL_ONLY_EOD_CASH_LEDGER'
    assert list(result['research_eod_nav']) == pytest.approx([1000., 1000.])
    assert result['broker_execution_allowed'] is False


@pytest.mark.parametrize('source_index_mode', ['naive', 'reversed'])
def test_cash_ledger_zero_trade_still_requires_causal_source_clock(source_index_mode):
    from reflexive.research.native_execution_events import model_native_eod_cash_ledger

    index = pd.DatetimeIndex([
        pd.Timestamp('2026-11-09T21:00:00Z'),
        pd.Timestamp('2026-11-10T21:00:00Z'),
    ])
    if source_index_mode == 'naive':
        index = index.tz_localize(None)
    else:
        index = index[::-1]
    source = pd.DataFrame({'GLD': [100., 105.]}, index=index)
    with pytest.raises(ValueError, match='ordered aware EOD source clock'):
        model_native_eod_cash_ledger(pd.DataFrame(), pd.DataFrame(),
                                     source, starting_cash=1000.)


def test_multiasset_finite_prices_cannot_overflow_successful_research_nav():
    from reflexive.research.native_execution_events import model_native_eod_cash_ledger

    bars = pd.bdate_range('2026-11-09', periods=3, tz='UTC') + pd.Timedelta(hours=21)
    close = pd.DataFrame({
        'GLD': [100.0, 100.0, 9e307],
        'VOO': [100.0, 100.0, 9e307],
    }, index=bars)
    finals = pd.DataFrame([
        {'status': 'FILLED', 'filled_qty': '1', 'avg_px': '100',
         'ts_last': bars[0], 'instrument_id': 'GLD.SIM', 'side': 'BUY'},
        {'status': 'FILLED', 'filled_qty': '1', 'avg_px': '100',
         'ts_last': bars[1], 'instrument_id': 'VOO.SIM', 'side': 'BUY'},
    ], index=pd.Index(['client-a', 'client-b'], name='client_order_id'))
    executions = pd.DataFrame([
        {'last_qty': '1', 'last_px': '100', 'ts_event': bars[0],
         'ts_init': bars[0] + pd.Timedelta(seconds=1), 'trade_id': 'trade-a',
         'event_id': 'evt-a', 'instrument_id': 'GLD.SIM',
         'order_side': 'BUY', 'currency': 'USD', 'commission': '0.1 USD'},
        {'last_qty': '1', 'last_px': '100', 'ts_event': bars[1],
         'ts_init': bars[1] + pd.Timedelta(seconds=1), 'trade_id': 'trade-b',
         'event_id': 'evt-b', 'instrument_id': 'VOO.SIM',
         'order_side': 'BUY', 'currency': 'USD', 'commission': '0.1 USD'},
    ], index=pd.Index(['client-a', 'client-b'], name='client_order_id'))
    result = model_native_eod_cash_ledger(
        finals, executions, close, starting_cash=1_000.0)
    assert result['status'] == 'INCONCLUSIVE_NONREPRESENTABLE_MODELED_NAV'
    assert result['research_eod_nav'] is None
    assert result['research_eod_cash'] is None
    assert result['research_eod_holdings'] is None
    assert result['broker_execution_allowed'] is False
    assert result['economic_performance_certified'] is False


def _two_asset_same_close_batch():
    """Two distinct native final orders, each with a same-close execution."""
    dates = pd.bdate_range('2026-11-09', periods=2, tz='UTC') + pd.Timedelta(hours=21)
    source = pd.DataFrame({'GLD': [100., 101.], 'VOO': [200., 202.]}, index=dates)
    finals = pd.DataFrame([
        {'status': 'FILLED', 'filled_qty': '1', 'avg_px': '100',
         'ts_last': dates[1], 'instrument_id': 'GLD.SIM', 'side': 'BUY'},
        {'status': 'FILLED', 'filled_qty': '1', 'avg_px': '200',
         'ts_last': dates[1], 'instrument_id': 'VOO.SIM', 'side': 'BUY'},
    ], index=pd.Index(['order-a', 'order-b'], name='client_order_id'))
    events = pd.DataFrame([
        {'last_qty': '1', 'last_px': '100', 'ts_event': dates[1],
         'ts_init': dates[1] + pd.Timedelta(seconds=1),
         'trade_id': 'trade-a', 'event_id': 'event-a',
         'instrument_id': 'GLD.SIM', 'order_side': 'BUY',
         'currency': 'USD', 'commission': '0.25 USD'},
        {'last_qty': '1', 'last_px': '200', 'ts_event': dates[1],
         'ts_init': dates[1] + pd.Timedelta(seconds=1),
         'trade_id': 'trade-b', 'event_id': 'event-b',
         'instrument_id': 'VOO.SIM', 'order_side': 'BUY',
         'currency': 'USD', 'commission': '0.35 USD'},
    ], index=pd.Index(['order-a', 'order-b'], name='client_order_id'))
    return finals, events, source


def test_same_bar_multiasset_funded_buys_replay_identically_under_row_permutations():
    from reflexive.research.native_execution_events import model_native_eod_cash_ledger

    finals, events, source = _two_asset_same_close_batch()
    a = model_native_eod_cash_ledger(finals, events, source, starting_cash=1000.)
    b = model_native_eod_cash_ledger(finals, events.iloc[::-1].copy(), source,
                                     starting_cash=1000.)
    assert a['status'] == b['status'] == 'MODEL_ONLY_EOD_CASH_LEDGER'
    assert a['n_order_independent_simultaneous_eod_batches'] == 1
    assert b['n_order_independent_simultaneous_eod_batches'] == 1
    pd.testing.assert_series_equal(a['research_eod_nav'], b['research_eod_nav'])
    pd.testing.assert_series_equal(a['research_eod_cash'], b['research_eod_cash'])
    pd.testing.assert_frame_equal(a['research_eod_holdings'], b['research_eod_holdings'])
    assert a['research_eod_cash'].iloc[-1] == pytest.approx(699.40)
    assert a['research_eod_nav'].iloc[-1] == pytest.approx(1002.40)
    assert a['simultaneous_eod_batch_execution_sequence_attested'] is False
    assert a['broker_execution_allowed'] is False


def test_same_bar_unfunded_buys_remain_inconclusive_without_borrowing():
    from reflexive.research.native_execution_events import model_native_eod_cash_ledger

    finals, events, source = _two_asset_same_close_batch()
    # Cash is insufficient to pay for both buys and fees without credit.
    # No same-close execution ordering may be inferred from report row order.
    out = model_native_eod_cash_ledger(finals, events, source,
                                       starting_cash=300.30)
    assert out['status'] == 'INCONCLUSIVE_SIMULTANEOUS_EXECUTION_ORDER'
    assert out['research_eod_nav'] is None
    assert out['economic_performance_certified'] is False


def _same_close_sale_proceeds_batch():

    dates = pd.bdate_range('2026-11-09', periods=2, tz='UTC') + pd.Timedelta(hours=21)
    source = pd.DataFrame({'GLD': [100., 100.], 'VOO': [200., 200.]}, index=dates)
    rows = [
        ('order-buy-gld', 'GLD.SIM', 'BUY', '5', '100', dates[0], '0.05 USD'),
        ('order-sell-gld', 'GLD.SIM', 'SELL', '5', '100', dates[1], '0.05 USD'),
        ('order-buy-voo', 'VOO.SIM', 'BUY', '4', '200', dates[1], '0.05 USD'),
    ]
    final = pd.DataFrame([{
        'status': 'FILLED', 'filled_qty': qty, 'avg_px': px, 'ts_last': when,
        'instrument_id': instrument, 'side': side,
    } for _, instrument, side, qty, px, when, _ in rows],
        index=pd.Index([row[0] for row in rows], name='client_order_id'))
    events = pd.DataFrame([{
        'last_qty': qty, 'last_px': px, 'ts_event': when,
        'ts_init': when + pd.Timedelta(seconds=1),
        'trade_id': f'trade-{i}', 'event_id': f'event-{i}',
        'instrument_id': instrument, 'order_side': side, 'currency': 'USD',
        'commission': fee,
    } for i, (_, instrument, side, qty, px, when, fee) in enumerate(rows)],
        index=pd.Index([row[0] for row in rows], name='client_order_id'))
    return final, events, source


def test_sales_proceeds_dependent_simultaneous_rebalance_is_inconclusive():
    from reflexive.research.native_execution_events import model_native_eod_cash_ledger

    final, events, source = _same_close_sale_proceeds_batch()
    out = model_native_eod_cash_ledger(final, events, source, starting_cash=1100.)
    assert out['status'] == 'INCONCLUSIVE_SIMULTANEOUS_EXECUTION_ORDER'
    assert out['research_eod_nav'] is None
    assert out['broker_execution_allowed'] is False


def test_prefunded_simultaneous_sale_and_purchase_are_permutation_invariant():
    from reflexive.research.native_execution_events import model_native_eod_cash_ledger

    final, events, source = _same_close_sale_proceeds_batch()
    a = model_native_eod_cash_ledger(final, events, source, starting_cash=2000.)
    b = model_native_eod_cash_ledger(final, events.iloc[::-1], source,
                                     starting_cash=2000.)
    assert a['status'] == b['status'] == 'MODEL_ONLY_EOD_CASH_LEDGER'
    assert a['n_order_independent_simultaneous_eod_batches'] == 1
    pd.testing.assert_series_equal(a['research_eod_nav'], b['research_eod_nav'])
    pd.testing.assert_series_equal(a['research_eod_cash'], b['research_eod_cash'])
    pd.testing.assert_frame_equal(a['research_eod_holdings'], b['research_eod_holdings'])
    assert a['research_eod_cash'].iloc[-1] == pytest.approx(1199.85)
    assert a['research_eod_holdings'].loc[source.index[-1], 'GLD'] == 0.
    assert a['research_eod_holdings'].loc[source.index[-1], 'VOO'] == 4.
    assert a['simultaneous_eod_batch_execution_sequence_attested'] is False


def test_three_same_close_fills_are_order_independent_only_when_prefunded():
    from itertools import permutations

    from reflexive.research.native_execution_events import model_native_eod_cash_ledger

    final, events, source = _same_close_sale_proceeds_batch()
    extra_final = pd.DataFrame([{
        'status': 'FILLED', 'filled_qty': '1', 'avg_px': '100',
        'ts_last': source.index[1], 'instrument_id': 'GLD.SIM', 'side': 'BUY',
    }], index=pd.Index(['order-buy-gld-again'], name='client_order_id'))
    extra_event = pd.DataFrame([{
        'last_qty': '1', 'last_px': '100', 'ts_event': source.index[1],
        'ts_init': source.index[1] + pd.Timedelta(seconds=1),
        'trade_id': 'trade-last', 'event_id': 'event-last',
        'instrument_id': 'GLD.SIM', 'order_side': 'BUY',
        'currency': 'USD', 'commission': '0.05 USD',
    }], index=pd.Index(['order-buy-gld-again'], name='client_order_id'))
    final = pd.concat([final, extra_final])
    events = pd.concat([events, extra_event])
    expected = None
    for permutation in permutations((1, 2, 3)):
        # Day-zero buy stays first; the 3 next-day receipts may appear in
        # any client-ID order. Native reporter order is not venue sequence.
        ordered = events.iloc[[0, *permutation]]
        actual = model_native_eod_cash_ledger(final, ordered, source,
                                             starting_cash=2000.)
        assert actual['status'] == 'MODEL_ONLY_EOD_CASH_LEDGER'
        assert actual['n_order_independent_simultaneous_eod_batches'] == 1
        if expected is None:
            expected = actual
        else:
            pd.testing.assert_series_equal(actual['research_eod_cash'],
                                           expected['research_eod_cash'])
            pd.testing.assert_series_equal(actual['research_eod_nav'],
                                           expected['research_eod_nav'])
            pd.testing.assert_frame_equal(actual['research_eod_holdings'],
                                          expected['research_eod_holdings'])
        assert actual['research_eod_cash'].iloc[-1] == pytest.approx(1099.8)
        assert actual['simultaneous_eod_batch_execution_sequence_attested'] is False


def test_native_model_decimal_replay_ignores_caller_global_precision():
    from decimal import localcontext

    from reflexive.research.native_execution_events import (
        model_native_eod_cash_ledger,
        reconcile_native_execution_events,
    )

    final, events = fixture()
    final.loc['client-1', 'avg_px'] = '10.12345678901234566666666666667'
    events.iloc[0, events.columns.get_loc('last_px')] = '10.123456789012345'
    events.iloc[1, events.columns.get_loc('last_px')] = '10.123456789012346'
    source = pd.DataFrame({'GLD': [10.0, 10.0]}, index=pd.DatetimeIndex([
        pd.Timestamp('2026-11-09T21:00:00Z'),
        pd.Timestamp('2026-11-10T21:00:00Z'),
    ]))
    # The native aggregate price remains consistent at high precision, but
    # could appear discrepant if the caller globally reduced Decimal context.
    with localcontext() as ctx:
        ctx.prec = 5
        report = reconcile_native_execution_events(final, events)
        assert ctx.prec == 5
        assert report['n_executions'] == 2
        model = model_native_eod_cash_ledger(final, events, source,
                                              starting_cash=1000.)
        assert ctx.prec == 5
        assert model['status'] == 'MODEL_ONLY_EOD_CASH_LEDGER'
        assert model['research_usd_commissions_debited'] == '0.15'



@pytest.mark.parametrize("field,payload,error_field", [
    ("last_px", "1e1000000", "execution price"),
    ("last_px", "1e-1000000", "execution price"),
    ("last_px", "1e33", "execution price"),
    ("last_px", "1e-33", "execution price"),
    ("last_qty", "1e1000000", "execution quantity"),
    ("last_qty", "1e-1000000", "execution quantity"),
])
def test_scientific_exponent_bombs_fail_before_native_decimal_arithmetic(
        field, payload, error_field):
    final, events = fixture()
    events[field] = events[field].astype(object)
    events.iloc[0, events.columns.get_loc(field)] = payload
    with pytest.raises(ValueError, match=f"invalid modeled {error_field} decimal"):
        reconcile(final, events)


@pytest.mark.parametrize("payload", ["1e1000000", "1e-1000000"])
def test_final_average_price_exponent_bomb_fails_before_weighted_check(payload):
    final, events = fixture()
    final.loc["client-1", "avg_px"] = payload
    with pytest.raises(ValueError, match="invalid modeled final average price decimal"):
        reconcile(final, events)


@pytest.mark.parametrize("field,payload,error_field", [
    ("trade_id", "t-1 ", "execution trade"),
    ("trade_id", " t-1", "execution trade"),
    ("event_id", "evt-1\u200b", "execution event"),
    ("event_id", "evt-1\x00", "execution event"),
    ("event_id", "evt-1\n", "execution event"),
])
def test_padded_or_hidden_native_execution_id_cannot_bypass_receipt_uniqueness(
        field, payload, error_field):
    final, events = fixture()
    events[field] = events[field].astype(object)
    events.iloc[0, events.columns.get_loc(field)] = payload
    with pytest.raises(ValueError, match=f"invalid modeled {error_field} identity"):
        reconcile(final, events)


def test_padded_client_order_id_is_not_a_canonical_native_report_identity():
    final, events = fixture()
    final.index = pd.Index(["client-1 "], name="client_order_id")
    events.index = pd.Index(["client-1 ", "client-1 "],
                            name="client_order_id")
    with pytest.raises(ValueError, match="invalid modeled client order identity"):
        reconcile(final, events)
