"""#343 exact modeled source-session decision->order->fill chronology."""
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from reflexive.research.paper_order_ledger import (
    CancelIntent, ModeledFill, OrderIntent, ReplaceIntent,
)
from reflexive.research.paper_session_replay import (
    SignalOrderIntent, SourceSessionPaperReplay,
)

D = Decimal
BARS = (
    datetime(2026, 11, 13, 16, tzinfo=timezone.utc),
    datetime(2026, 11, 16, 16, tzinfo=timezone.utc),
    datetime(2026, 11, 17, 16, tzinfo=timezone.utc),
    datetime(2026, 11, 18, 16, tzinfo=timezone.utc),
    datetime(2026, 11, 19, 16, tzinfo=timezone.utc),
)


def book(cash='1000', positions=None, *, bars=BARS):
    return SourceSessionPaperReplay(D(cash), positions, source_sessions=bars)


def order(oid='order-1', aid='order-action', when=BARS[1], side='BUY',
          qty='2', px='100', fee='4', asset='SPY'):
    return OrderIntent(aid, oid, asset, side, D(qty), D(px), D(fee), when)


def signal(sig='sig-1', when=BARS[0], **opts):
    return SignalOrderIntent(sig, when, order(**opts))


def fill(fid='fill-1', oid='order-1', when=BARS[1], qty='1', px='99', fee='1'):
    return ModeledFill(fid, oid, D(qty), D(px), D(fee), when)


def replace_order(aid='replace-1', oid='order-1', successor='order-2',
                  at=BARS[2], qty='1', px='100', fee='1'):
    return ReplaceIntent(aid, oid, successor, D(qty), D(px), D(fee), at)


def cancel(aid='cancel-1', oid='order-1', at=BARS[2]):
    return CancelIntent(aid, oid, at)


def test_next_source_session_is_required_after_friday_signal():
    b = book()
    s = b.submit(signal())
    assert (BARS[1] - BARS[0]).days == 3  # weekend is not another session
    assert s.order_lineage == (('order-1', 'sig-1', BARS[0], BARS[1]),)
    assert s.account.open_orders == (('order-1', 'ACCEPTED', D('2')),)
    assert s.account.available_cash == D('796')
    assert s.model_only and not s.original_source_first_known_attested
    assert not s.broker_execution_allowed and not s.promotion_authorized


def test_no_same_source_session_order_at_decision_close():
    b = book()
    prior = b.snapshot()
    with pytest.raises(ValueError, match='next observed'):
        b.submit(SignalOrderIntent('sig-1', BARS[0], order(when=BARS[0])))
    assert b.snapshot() == prior


def test_no_late_order_submission_masquerading_as_next_session():
    b = book()
    with pytest.raises(ValueError, match='next observed'):
        b.submit(SignalOrderIntent('sig-1', BARS[0], order(when=BARS[2])))
    assert b.snapshot().account.lifecycle_event_count == 0


def test_exact_next_session_and_fill_without_future_read():
    b = book()
    b.submit(signal())
    receipt = b.fill(fill())
    assert receipt.account.modeled_cash == D('900')
    assert receipt.account.positions == (('SPY', D('1')),)
    assert receipt.account.filled_event_count == 1
    assert receipt.order_lineage[0][-1] == BARS[1]


def test_fill_at_previous_source_bar_rejected_and_state_unchanged():
    b = book()
    b.submit(signal())
    prior = b.snapshot()
    with pytest.raises(ValueError, match='precedes|out-of-order'):
        b.fill(fill(when=BARS[0]))
    assert b.snapshot() == prior


def test_fill_off_source_intra_bar_cannot_be_shifted_by_utc_date():
    b = book()
    b.submit(signal())
    prior = b.snapshot()
    for wrong in (BARS[1] + timedelta(minutes=1), BARS[1] - timedelta(hours=6)):
        with pytest.raises(ValueError, match='exact observed source session'):
            b.fill(fill(when=wrong))
    assert b.snapshot() == prior


def test_delayed_source_session_fill_is_allowed_without_instant_allocation():
    b = book()
    b.submit(signal())
    initial = b.snapshot()
    assert initial.account.filled_event_count == 0
    got = b.fill(fill(when=BARS[3]))
    assert got.account.filled_event_count == 1
    assert got.account.last_modeled_event_at == BARS[3]


def test_two_independent_buys_cannot_double_spend_cash():
    b = book(cash='250')
    b.submit(signal(qty='2', fee='1'))
    old = b.snapshot()
    with pytest.raises(ValueError, match='cash'):
        b.submit(SignalOrderIntent('sig-2', BARS[0], order(
            oid='order-2', aid='action-2', when=BARS[1], qty='1', px='100', fee='1')))
    assert b.snapshot() == old


def test_two_sells_cannot_reserve_same_inventory_at_source_close():
    b = book(cash='100', positions={'SPY': D('5')})
    b.submit(signal(side='SELL', qty='4', fee='0'))
    old = b.snapshot()
    with pytest.raises(ValueError, match='inventory'):
        b.submit(SignalOrderIntent('sig-2', BARS[0], order(
            oid='order-2', aid='action-2', when=BARS[1], side='SELL', qty='2', fee='0')))
    assert b.snapshot() == old


def test_duplicate_signal_and_order_are_idempotent():
    b = book()
    req = signal()
    b.submit(req)
    after = b.fill(fill())
    assert b.submit(req) == after
    assert b.snapshot().account.lifecycle_event_count == 2


def test_conflicting_signal_retry_rejected_without_modification():
    b = book()
    b.submit(signal())
    initial = b.snapshot()
    with pytest.raises(ValueError, match='conflicting signal'):
        b.submit(SignalOrderIntent('sig-1', BARS[0], order(qty='3')))
    assert b.snapshot() == initial


def test_new_signal_cannot_reuse_earlier_order_identity():
    b = book()
    b.submit(signal())
    old = b.snapshot()
    with pytest.raises(ValueError, match='already used'):
        b.submit(SignalOrderIntent('sig-2', BARS[0], order(aid='other')))
    assert b.snapshot() == old


def test_new_order_action_id_conflict_across_two_signals_refused():
    b = book()
    b.submit(signal())
    prior = b.snapshot()
    with pytest.raises(ValueError, match='duplicate'):
        b.submit(SignalOrderIntent('sig-2', BARS[0], order(oid='other')))
    assert b.snapshot() == prior


def test_cancel_releases_reservations_but_never_invents_execution():
    b = book()
    b.submit(signal())
    old = b.snapshot()
    assert old.account.available_cash == D('796')
    done = b.cancel(cancel())
    assert done.account.available_cash == D('1000')
    assert done.account.positions == (('SPY', D('0')),)
    assert done.account.filled_event_count == 0


def test_replay_cancel_idempotent_and_clock_bounded():
    b = book()
    b.submit(signal())
    c = cancel()
    done = b.cancel(c)
    assert b.cancel(c) == done
    with pytest.raises(ValueError, match='conflicting'):
        b.cancel(cancel(at=BARS[3]))


def test_cancel_intraday_clock_is_not_forged_source_bar():
    b = book()
    b.submit(signal())
    before = b.snapshot()
    with pytest.raises(ValueError, match='exact observed'):
        b.cancel(cancel(at=BARS[2] + timedelta(seconds=1)))
    assert b.snapshot() == before


def test_partial_fill_then_replacement_retains_original_signal_lineage():
    b = book()
    b.submit(signal())
    b.fill(fill())
    replacement = replace_order()
    after = b.replace(replacement)
    assert after.account.positions == (('SPY', D('1')),)
    assert after.account.modeled_cash == D('900')
    assert ('order-2', 'sig-1', BARS[0], BARS[1]) in after.order_lineage
    assert len(after.order_lineage) == 2
    b.fill(fill('fill-2', 'order-2', when=BARS[3], px='99'))
    assert b.snapshot().account.positions == (('SPY', D('2')),)
    with pytest.raises(ValueError, match='terminal'):
        b.fill(fill('late-old', 'order-1', when=BARS[4]))


def test_duplicate_replacement_does_not_insert_second_lineage():
    b = book()
    b.submit(signal())
    rep = replace_order()
    b.replace(rep)
    after = b.snapshot()
    assert b.replace(rep) == after
    assert len(after.order_lineage) == 2


def test_underfunded_replacement_keeps_existing_order_and_signal():
    b = book(cash='250')
    b.submit(signal(qty='2', fee='0'))
    before = b.snapshot()
    with pytest.raises(ValueError, match='cash'):
        b.replace(replace_order(qty='3', px='90', fee='0'))
    assert b.snapshot() == before


def test_replacement_clock_must_be_exact_source_row():
    b = book()
    b.submit(signal())
    previous = b.snapshot()
    with pytest.raises(ValueError, match='exact observed'):
        b.replace(replace_order(at=BARS[2] + timedelta(seconds=1)))
    assert b.snapshot() == previous


def test_replacement_new_id_cannot_reuse_historical_order_lineage():
    b = book()
    b.submit(signal())
    b.replace(replace_order())
    old = b.snapshot()
    with pytest.raises(ValueError, match='existing order'):
        b.replace(replace_order('second-replace', 'order-2', 'order-1', at=BARS[3]))
    assert b.snapshot() == old


def test_negative_control_replacement_from_unknown_order_id():
    b = book()
    b.submit(signal())
    old = b.snapshot()
    with pytest.raises(ValueError, match='lineage'):
        b.replace(replace_order(oid='ghost'))
    assert b.snapshot() == old


def test_timezone_equivalent_instant_is_accepted_without_midnight_creation():
    est = timezone(timedelta(hours=-5))
    b = book()
    req = SignalOrderIntent('sig-1', BARS[0].astimezone(est),
                             order(when=BARS[1].astimezone(est)))
    b.submit(req)
    assert b.fill(fill(when=BARS[1].astimezone(est))).account.filled_event_count == 1


def test_exact_missing_future_source_row_denied():
    b = book()
    with pytest.raises(ValueError, match='successor'):
        b.submit(signal(when=BARS[-1], oid='last', aid='last'))


def test_untrusted_decision_not_on_source_index_refused():
    b = book()
    with pytest.raises(ValueError, match='exact observed'):
        b.submit(signal(when=BARS[0] + timedelta(seconds=1)))


def test_source_sessions_not_actually_venue_or_first_known_attested():
    b = book()
    v = b.snapshot()
    assert not v.broker_execution_allowed
    assert not v.original_source_first_known_attested
    assert not v.promotion_authorized
    assert not hasattr(b, 'submit_to_broker')
    assert not hasattr(b, 'send_live_order')
    with pytest.raises(ValueError, match='forged'):
        replace(v, broker_execution_allowed=True)
    with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
        v.promotion_authorized = True


@pytest.mark.parametrize('bad', [
    (), (BARS[0],), [BARS[0], BARS[1]],
    (BARS[0], BARS[0]), (BARS[1], BARS[0]),
    (BARS[0], BARS[0] + timedelta(hours=2)),
    (BARS[0].replace(tzinfo=None), BARS[1]),
    (BARS[0], '2026-11-16'),
])
def test_invalid_eod_source_index_denied(bad):
    with pytest.raises(ValueError, match='source|aware'):
        book(bars=bad)


def test_no_implicit_source_lookahead_in_selection():
    b = book()
    b.submit(signal())
    first = b.snapshot()
    assert first.account.filled_event_count == 0
    assert first.account.open_orders == (('order-1', 'ACCEPTED', D('2')),)
    assert first.account.last_modeled_event_at == BARS[1]
    assert len(b.snapshot().order_lineage) == 1


def test_source_event_not_mutated_by_subsequent_ledger_actions():
    b = book()
    req = signal()
    before = b.submit(req)
    b.fill(fill())
    b.cancel(cancel())
    assert req.order.qty == D('2')
    assert before.account.open_orders == (('order-1', 'ACCEPTED', D('2')),)
    assert before.account.available_cash == D('796')


def test_input_strict_signal_clock_and_type_rejected():
    with pytest.raises(ValueError, match='aware'):
        signal(when=BARS[0].replace(tzinfo=None))
    with pytest.raises(ValueError, match='typed'):
        SignalOrderIntent('sig', BARS[0], 'not an order')
    b = book()
    with pytest.raises(ValueError, match='typed'):
        b.submit('not a signal')
    with pytest.raises(ValueError, match='typed'):
        b.fill(None)


def test_global_action_chronology_retained_across_source_sessions():
    b = book()
    b.submit(signal())
    b.fill(fill(when=BARS[3]))
    before = b.snapshot()
    with pytest.raises(ValueError, match='out-of-order'):
        b.cancel(cancel(at=BARS[2]))
    assert b.snapshot() == before
