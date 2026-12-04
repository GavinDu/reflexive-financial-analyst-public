"""#345 same modeled EOD decisions, per-execution cash, and due-source reserve.

Pure model-only, no real native broker, venue calendar or clearing receipt.
"""
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timezone, timedelta
from decimal import Decimal, localcontext

import pytest

from reflexive.research.paper_order_ledger import (
    OrderIntent, ModeledFill, CancelIntent, ReplaceIntent,
)
from reflexive.research.paper_cash_settlement import SettlementIntent
from reflexive.research.paper_session_replay import (
    SourceSessionPaperReplay, SignalOrderIntent, SessionReplaySnapshot,
)

D = Decimal
BARS = (
    datetime(2026, 11, 13, 16, tzinfo=timezone.utc),
    datetime(2026, 11, 16, 16, tzinfo=timezone.utc),
    datetime(2026, 11, 17, 16, tzinfo=timezone.utc),
    datetime(2026, 11, 18, 16, tzinfo=timezone.utc),
    datetime(2026, 11, 19, 16, tzinfo=timezone.utc),
)


def book(cash='0', qty='2', lag=1):
    return SourceSessionPaperReplay(D(cash), {'SPY': D(qty)},
                                    source_sessions=BARS,
                                    settlement_lag_source_sessions=lag)


def req(sig='sig-1', oid='sell-1', aid='order-1', *, decision=BARS[0],
        action=BARS[1], side='SELL', qty='1', px='100', fee='0', asset='SPY'):
    return SignalOrderIntent(sig, decision,
                             OrderIntent(aid, oid, asset, side,
                                         D(qty), D(px), D(fee), action))


def sellfill(aid='fill-1', oid='sell-1', *, at=BARS[1], qty='1',
             px='100', fee='0'):
    return ModeledFill(aid, oid, D(qty), D(px), D(fee), at)


def settle(aid='settle-1', at=BARS[2]):
    return SettlementIntent(aid, at)


def test_joint_replay_rejects_same_source_decision_order():
    b = book()
    before = b.snapshot()
    assert before.settlement_model_active is True
    with pytest.raises(ValueError, match='next observed'):
        b.submit(req(action=BARS[0]))
    assert b.snapshot() == before


def test_first_next_session_sell_creates_unsettled_cash_not_buying_power():
    b = book()
    b.submit(req())
    out = b.fill(sellfill())
    assert out.account.modeled_cash == D('100')
    assert out.account.available_cash == D('0')
    assert out.account.positions == (('SPY', D('1')),)
    assert out.account.filled_event_count == 1
    assert out.pending_settlements == (('fill-1', BARS[2], D('100')),)
    assert out.unsettled_positive_sell_cash == D('100')
    assert out.order_lineage == (('sell-1', 'sig-1', BARS[0], BARS[1]),)
    assert not out.original_source_first_known_attested
    assert not out.broker_execution_allowed and not out.promotion_authorized


def test_unsettled_sell_cannot_fund_new_next_session_buy():
    b = book()
    b.submit(req())
    b.fill(sellfill())
    prior = b.snapshot()
    with pytest.raises(ValueError, match='cash'):
        b.submit(req('sig-buy', 'buy-1', 'order-buy', decision=BARS[1],
                     action=BARS[2], side='BUY', qty='1', px='50', asset='QQQ'))
    assert b.snapshot() == prior


def test_explicit_due_source_settlement_allows_following_session_buy():
    b = book()
    b.submit(req())
    b.fill(sellfill())
    assert b.settle(settle()).account.available_cash == D('100')
    got = b.submit(req('sig-buy', 'buy-1', 'order-buy', decision=BARS[2],
                       action=BARS[3], side='BUY', qty='1', px='50', asset='QQQ'))
    assert got.account.available_cash == D('50')
    assert got.pending_settlements == ()
    filled = b.fill(ModeledFill('buy-fill', 'buy-1', D('1'), D('50'), D('0'), BARS[3]))
    assert filled.account.modeled_cash == D('50')
    assert ('QQQ', D('1')) in filled.account.positions


def test_early_due_source_receipt_denied_without_cash_or_event_mutation():
    b = book()
    b.submit(req())
    b.fill(sellfill())
    before = b.snapshot()
    with pytest.raises(ValueError, match='no matured'):
        b.settle(settle(at=BARS[1]))
    assert b.snapshot() == before


def test_missing_or_intraday_settlement_bar_not_normalized_to_source():
    b = book()
    b.submit(req())
    b.fill(sellfill())
    before = b.snapshot()
    with pytest.raises(ValueError, match='exact observed'):
        b.settle(settle(at=BARS[2] + timedelta(seconds=1)))
    assert b.snapshot() == before


def test_cancel_after_partial_sell_does_not_release_unsettled_cash():
    b = book(cash='1')
    b.submit(req(qty='2', fee='1'))
    b.fill(sellfill(qty='1', fee='1'))
    cancelled = b.cancel(CancelIntent('cancel-1', 'sell-1', BARS[2]))
    assert cancelled.account.available_cash == D('1')
    assert cancelled.pending_settlements == (('fill-1', BARS[2], D('99')),)
    assert b.settle(settle()).account.available_cash == D('100')


def test_atomic_replace_after_partial_sell_preserves_pending_and_inventory():
    b = book(qty='4', cash='2')
    b.submit(req(qty='3'))
    b.fill(sellfill(qty='1'))
    old = b.snapshot()
    new = b.replace(ReplaceIntent('replace-1', 'sell-1', 'sell-2',
                                  D('2'), D('99'), D('0'), BARS[2]))
    assert new.pending_settlements == old.pending_settlements
    assert new.account.available_cash == D('2')
    assert new.account.positions == (('SPY', D('3')),)
    assert new.order_lineage[-1] == ('sell-2', 'sig-1', BARS[0], BARS[1])
    with pytest.raises(ValueError, match='cash'):
        b.submit(req('new-sig', 'buy-1', 'buy-action', decision=BARS[2],
                     action=BARS[3], side='BUY', px='3', asset='QQQ'))
    assert b.settle(settle()).account.available_cash == D('102')


def test_sale_in_two_sessions_has_distinct_due_session_rows():
    b = book(qty='3', lag=1)
    b.submit(req(qty='2'))
    b.fill(sellfill(aid='fill-a', qty='1', at=BARS[1]))
    b.fill(sellfill(aid='fill-b', qty='1', at=BARS[2]))
    view = b.snapshot()
    assert view.unsettled_positive_sell_cash == D('200')
    assert view.pending_settlements == (('fill-a', BARS[2], D('100')),
                                        ('fill-b', BARS[3], D('100')))
    partially = b.settle(settle(at=BARS[2]))
    assert partially.unsettled_positive_sell_cash == D('100')
    assert partially.account.available_cash == D('100')
    assert partially.pending_settlements == (('fill-b', BARS[3], D('100')),)
    last = b.settle(settle('settle-2', BARS[3]))
    assert last.account.available_cash == D('200')
    assert last.pending_settlements == ()


def test_weekend_source_rows_not_calendar_days_for_both_decision_and_cash():
    b = book(lag=1)
    b.submit(req(decision=BARS[0], action=BARS[1]))
    b.fill(sellfill(at=BARS[1]))
    pending = b.snapshot().pending_settlements
    assert pending[0][1] == BARS[2]
    assert (BARS[1] - BARS[0]).days == 3
    assert pending[0][1].date().isoformat() == '2026-11-17'


def test_settlement_lag_two_source_rows_not_automatic_elapsed_days():
    b = book(lag=2)
    b.submit(req())
    b.fill(sellfill())
    assert b.snapshot().pending_settlements[0][1] == BARS[3]
    with pytest.raises(ValueError, match='no matured'):
        b.settle(settle(at=BARS[2]))
    assert b.settle(settle(at=BARS[3])).account.available_cash == D('100')


def test_no_future_source_due_row_means_no_modeled_sale_credit():
    b = book(qty='1')
    b.submit(req(sig='late', oid='late-order', aid='late-action',
                 decision=BARS[3], action=BARS[4]))
    before = b.snapshot()
    with pytest.raises(ValueError, match='future settlement'):
        b.fill(sellfill('late-fill', 'late-order', at=BARS[4]))
    assert b.snapshot() == before


def test_a_fill_one_second_after_source_eod_fails_closed():
    b = book()
    b.submit(req())
    before = b.snapshot()
    with pytest.raises(ValueError, match='exact observed'):
        b.fill(sellfill(at=BARS[1] + timedelta(seconds=1)))
    assert b.snapshot() == before


def test_repeated_fill_and_settlement_action_is_idempotent():
    b = book()
    b.submit(req())
    e = sellfill()
    first = b.fill(e)
    assert b.fill(e) == first
    s = settle()
    settled = b.settle(s)
    assert b.settle(s) == settled
    assert b.fill(e) == b.snapshot()
    assert b.snapshot().pending_settlements == ()
    assert b.snapshot().account.filled_event_count == 1


def test_conflicting_fill_action_is_not_accepted_as_duplicate():
    b = book()
    b.submit(req())
    b.fill(sellfill())
    old = b.snapshot()
    with pytest.raises(ValueError, match='conflicting'):
        b.fill(sellfill(px='101'))
    assert b.snapshot() == old


def test_no_unattested_source_or_broker_flags_even_after_settlement():
    b = book()
    b.submit(req())
    b.fill(sellfill())
    after = b.settle(settle())
    assert isinstance(after, SessionReplaySnapshot)
    assert after.settlement_model_active is True
    assert after.model_only
    assert not after.broker_execution_allowed
    assert not after.original_source_first_known_attested
    assert not after.promotion_authorized
    with pytest.raises(ValueError, match='forged'):
        replace(after, broker_execution_allowed=True)
    with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
        after.promotion_authorized = True


def test_settlement_metadata_cannot_be_dishonestly_replaced():
    b = book()
    b.submit(req())
    b.fill(sellfill())
    old = b.snapshot()
    with pytest.raises(ValueError, match='inconsistent'):
        replace(old, unsettled_positive_sell_cash=D('200'))
    with pytest.raises(ValueError, match='invalid'):
        replace(old, pending_settlements=(('fill-1', BARS[2], D('-1')),))
    with pytest.raises(ValueError, match='invalid'):
        replace(old, settlement_model_active=False)


def test_settlement_schedule_is_bounded_and_typed_by_existing_gate():
    with pytest.raises(ValueError, match='lag'):
        book(lag=0)
    with pytest.raises(ValueError, match='lag'):
        book(lag=True)
    with pytest.raises(ValueError, match='lag'):
        book(lag=6)


def test_default_legacy_replay_no_settlement_mode_and_no_implicit_settlement():
    b = SourceSessionPaperReplay(D('100'), {'SPY': D('1')},
                                 source_sessions=BARS)
    assert b.snapshot().settlement_model_active is False
    assert b.snapshot().pending_settlements == ()
    b.submit(req())
    b.fill(sellfill())
    assert b.snapshot().account.available_cash == D('200')
    with pytest.raises(ValueError, match='not enabled'):
        b.settle(settle())


def test_future_sourced_signal_cannot_execute_earlier_even_with_model_settlement():
    b = book()
    with pytest.raises(ValueError, match='next observed'):
        b.submit(req(decision=BARS[2], action=BARS[2]))
    assert b.snapshot().account.lifecycle_event_count == 0


def test_low_decimal_precision_still_withholds_tiny_sale_credit():
    with localcontext() as ctx:
        ctx.prec = 3
        b = book(cash='1',qty='1')
        b.submit(req(qty='0.000000000000000001',px='1'))
        b.fill(sellfill(qty='0.000000000000000001',px='1'))
        assert b.snapshot().unsettled_positive_sell_cash == D('0.000000000000000001')
        assert b.snapshot().account.available_cash == D('1')
        assert ctx.prec == 3
