"""#337: conservative model-only cash settlement by actual source-row CLOCKS.

This tests arithmetic/lifecycle invariants, not native Nautilus, vectorbt,
market receipt provenance, real T+1, broker custody or execution approval.
"""
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal, localcontext

import pytest

from reflexive.research.paper_order_ledger import (
    CancelIntent, ModeledFill, OrderIntent, PaperOrderReservationLedger,
    ReplaceIntent,
)
from reflexive.research.paper_cash_settlement import (
    SettlementAwarePaperLedger, SettlementIntent, SettlementModelView,
)

D = Decimal
BARS = (
    datetime(2026, 11, 13, 16, tzinfo=timezone.utc),  # Friday
    datetime(2026, 11, 16, 16, tzinfo=timezone.utc),  # Monday
    datetime(2026, 11, 17, 16, tzinfo=timezone.utc),  # Tuesday
    datetime(2026, 11, 18, 16, tzinfo=timezone.utc),
    datetime(2026, 11, 19, 16, tzinfo=timezone.utc),
)


def ledger(cash='10', position='5', *, sessions=BARS, lag=1):
    return SettlementAwarePaperLedger(D(cash), {'SPY': D(position)},
                                      source_sessions=sessions,
                                      settlement_lag_source_sessions=lag)


def sell(action='sell-order', oid='sell-1', *, qty='1', px='100', fee='1', day=0):
    return OrderIntent(action, oid, 'SPY', 'SELL', D(qty), D(px), D(fee),
                       BARS[day] - timedelta(minutes=1))


def buy(action='buy-order', oid='buy-1', *, qty='1', px='5', fee='0', at=BARS[0]):
    return OrderIntent(action, oid, 'QQQ', 'BUY', D(qty), D(px), D(fee), at)


def executed(action='sell-fill', oid='sell-1', *, qty='1', px='100', fee='1', day=0, at=None):
    return ModeledFill(action, oid, D(qty), D(px), D(fee),
                       BARS[day] if at is None else at)


def settle(action='settle-1', day=1):
    return SettlementIntent(action, BARS[day])


def test_opt_in_does_not_change_existing_immediate_model_behavior():
    base = PaperOrderReservationLedger(D('10'), {'SPY': D('1')})
    base.submit(sell())
    got = base.fill(executed())
    assert got.available_cash == D('109')
    b = ledger(position='1')
    b.submit(sell())
    result = b.fill(executed())
    assert result.modeled_cash == D('109')
    assert result.available_cash == D('10')
    assert result.positions == (('SPY', D('0')),)
    v = b.settlement_view()
    assert v.unsettled_positive_sell_cash == D('99')
    assert v.pending == (('sell-fill', BARS[1], D('99')),)
    assert v.account.available_cash == D('10')
    assert v.model_only and not v.source_first_known_attested
    assert not v.broker_execution_allowed and not v.promotion_authorized


def test_weekend_gap_uses_next_source_row_not_calendar_day():
    b = ledger(position='1')
    b.submit(sell())
    b.fill(executed())
    assert (BARS[1] - BARS[0]).days == 3
    assert b.settlement_view().pending[0][1] == BARS[1]
    assert b.settle(settle()).available_cash == D('109')
    assert b.settlement_view().pending == ()


def test_cannot_instantly_reuse_unsourced_sale_credit_for_buy_or_replace():
    b = ledger(cash='1', position='1')
    b.submit(sell(fee='0'))
    b.fill(executed(fee='0'))
    assert b.snapshot().modeled_cash == D('101')
    assert b.snapshot().available_cash == D('1')
    previous = b.settlement_view()
    with pytest.raises(ValueError, match='cash'):
        b.submit(buy(px='2'))
    assert b.settlement_view() == previous
    b.settle(settle())
    assert b.submit(buy(px='2', at=BARS[1])).available_cash == D('99')


def test_cannot_replace_outstanding_buy_using_early_sale_receivable():
    b = ledger(cash='20', position='1')
    b.submit(buy(px='10', at=BARS[0] - timedelta(minutes=2)))
    b.submit(sell(fee='0'))
    b.fill(executed(fee='0'))
    assert b.snapshot().available_cash == D('10')
    previous = b.settlement_view()
    with pytest.raises(ValueError, match='cash'):
        b.replace(ReplaceIntent('replace-buy', 'buy-1', 'buy-2',
                                D('1'), D('21'), D('0'), BARS[0]))
    assert b.settlement_view() == previous
    b.settle(settle())
    ok = b.replace(ReplaceIntent('replace-buy', 'buy-1', 'buy-2',
                                 D('1'), D('21'), D('0'), BARS[1]))
    assert ok.available_cash == D('99')
    assert ok.open_orders == (('buy-2', 'ACCEPTED', D('1')),)


def test_partial_sale_receipts_separately_accrue_no_double_credit():
    b = ledger(cash='10', position='3')
    b.submit(sell(qty='2', fee='3'))
    a = b.fill(executed(qty='1', px='101', fee='1'))
    assert a.modeled_cash == D('110')
    assert a.available_cash == D('8')
    second = b.fill(executed('sell-fill-2', qty='1', px='102', fee='2', day=0))
    assert second.modeled_cash == D('210')
    assert second.available_cash == D('10')
    pending = b.settlement_view().pending
    assert pending == (('sell-fill', BARS[1], D('100')),
                       ('sell-fill-2', BARS[1], D('100')))
    assert b.settle(settle()).available_cash == D('210')
    assert b.snapshot().filled_event_count == 2


def test_cancel_after_partial_sell_does_not_release_unsettled_credit():
    b = ledger(cash='10', position='3')
    b.submit(sell(qty='2', fee='2'))
    b.fill(executed(qty='1', fee='1'))
    cancelled = b.cancel(CancelIntent('cancel-open', 'sell-1', BARS[0]))
    assert cancelled.available_cash == D('10')
    assert cancelled.open_orders == ()
    assert b.settlement_view().unsettled_positive_sell_cash == D('99')
    assert b.settle(settle()).available_cash == D('109')


def test_second_lag_source_row_is_not_elapsed_two_calendar_days():
    b = ledger(position='1', lag=2)
    b.submit(sell())
    b.fill(executed())
    assert b.settlement_view().pending[0][1] == BARS[2]
    before = b.settlement_view()
    with pytest.raises(ValueError, match='no matured'):
        b.settle(settle(day=1))
    assert b.settlement_view() == before
    assert b.settle(settle(day=2)).available_cash == D('109')


def test_explicit_settlement_receipt_is_required_no_automatic_credit_on_future_row():
    b = ledger(position='1')
    b.submit(sell())
    b.fill(executed())
    # A future modeled session already exists in the schedule; that alone
    # cannot release any buying power.
    assert b.snapshot().available_cash == D('10')
    before = b.settlement_view()
    with pytest.raises(ValueError, match='source session'):
        b.settle(SettlementIntent('future-nonsource', BARS[1] + timedelta(minutes=5)))
    assert b.settlement_view() == before


def test_source_clock_equality_is_instant_not_timezone_string():
    b = ledger(position='1')
    b.submit(sell())
    offset = timezone(timedelta(hours=-5))
    b.fill(executed(at=BARS[0].astimezone(offset)))
    assert b.settlement_view().pending[0][1] == BARS[1]
    b.settle(SettlementIntent('settle-1', BARS[1].astimezone(offset)))
    assert b.snapshot().available_cash == D('109')


def test_sell_not_at_exact_eod_source_bar_refused_before_fill_mutation():
    b = ledger(position='1')
    b.submit(sell())
    prior = b.settlement_view()
    with pytest.raises(ValueError, match='exact EOD'):
        b.fill(executed(at=BARS[0] - timedelta(seconds=1)))
    assert b.settlement_view() == prior


def test_last_session_sale_without_known_future_due_row_refused():
    b = ledger(position='1')
    b.submit(sell(day=4))
    prior = b.settlement_view()
    with pytest.raises(ValueError, match='future settlement'):
        b.fill(executed(day=4))
    assert b.settlement_view() == prior


def test_zero_or_negative_sell_net_cash_is_not_positive_pending_credit():
    b = ledger(cash='5', position='1')
    b.submit(sell(px='1', fee='3'))
    b.fill(executed(px='1', fee='3'))
    assert b.snapshot().modeled_cash == D('3')
    assert b.snapshot().available_cash == D('3')
    assert b.settlement_view().unsettled_positive_sell_cash == D('0')
    assert b.settlement_view().pending == ()
    with pytest.raises(ValueError, match='no matured'):
        b.settle(settle())


def test_exact_duplicate_sell_fill_retry_does_not_rebook_settlement():
    b = ledger(position='1')
    b.submit(sell())
    f = executed()
    first = b.fill(f)
    assert b.fill(f) == first
    assert len(b.settlement_view().pending) == 1
    b.settle(settle())
    assert b.fill(f) == b.snapshot()
    assert b.settlement_view().pending == ()
    with pytest.raises(ValueError, match='conflicting duplicate'):
        b.fill(executed(px='101'))


def test_exact_duplicate_settlement_retry_does_not_release_twice():
    b = ledger(position='1')
    b.submit(sell())
    b.fill(executed())
    r = settle()
    first = b.settle(r)
    assert b.settle(r) == first
    with pytest.raises(ValueError, match='conflicting duplicate'):
        b.settle(SettlementIntent('settle-1', BARS[2]))


def test_multiple_sale_due_dates_settle_only_due_not_future():
    b = ledger(cash='10', position='3')
    b.submit(sell(qty='1',fee='0'))
    b.fill(executed(fee='0'))
    b.submit(sell('sell-second','sell-2',qty='1',fee='0',day=1))
    b.fill(executed('second-fill','sell-2',qty='1',fee='0',day=1))
    assert b.snapshot().modeled_cash == D('210')
    assert b.snapshot().available_cash == D('10')
    assert b.settle(settle()).available_cash == D('110')
    assert b.settlement_view().pending == (('second-fill', BARS[2], D('100')),)
    assert b.settle(settle('settle-2',day=2)).available_cash == D('210')


def test_no_source_session_settlement_without_pending_is_error():
    b = ledger()
    before = b.settlement_view()
    with pytest.raises(ValueError, match='no matured'):
        b.settle(settle())
    assert b.settlement_view() == before


@pytest.mark.parametrize('sessions', [
    (), (BARS[0],), [BARS[0], BARS[1]],
    (BARS[0], BARS[0]), (BARS[1], BARS[0]),
    (BARS[0], BARS[0] + timedelta(hours=1)),
    (BARS[0].replace(tzinfo=None), BARS[1]),
    (BARS[0], '2026-11-16'),
])
def test_bad_session_schedule_fail_closed(sessions):
    with pytest.raises(ValueError, match='source|aware|unique|increasing'):
        ledger(sessions=sessions)


@pytest.mark.parametrize('lag', [0, -1, 6, 1.0, True, None, '1'])
def test_bad_settlement_session_lag_denied(lag):
    with pytest.raises(ValueError, match='lag'):
        ledger(lag=lag)


def test_forged_settlement_view_authorization_cannot_use_dataclass_replace():
    v = ledger().settlement_view()
    assert isinstance(v, SettlementModelView)
    for forged in ({'broker_execution_allowed': True},
                   {'source_first_known_attested': True},
                   {'promotion_authorized': True}, {'model_only': False}):
        with pytest.raises(ValueError, match='forged'):
            replace(v, **forged)
    with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
        v.broker_execution_allowed = True


def test_pending_receipt_snapshot_is_value_copy_of_history():
    b = ledger(position='1')
    before = b.settlement_view()
    b.submit(sell())
    b.fill(executed())
    during = b.settlement_view()
    b.settle(settle())
    assert before.pending == ()
    assert during.pending == (('sell-fill', BARS[1], D('99')),)
    assert b.settlement_view().pending == ()
    assert isinstance(during.pending, tuple)


def test_decimal_context_low_precision_does_not_create_early_funds():
    with localcontext() as ctx:
        ctx.prec = 3
        b = ledger(cash='2',position='1')
        b.submit(sell(px='1',fee='0'))
        b.fill(executed(px='1',fee='0'))
        assert b.settlement_view().unsettled_positive_sell_cash == D('1')
        assert b.snapshot().available_cash == D('2')
        with pytest.raises(ValueError, match='cash'):
            b.submit(buy(px='3'))
        assert ctx.prec == 3


def test_backward_settlement_clock_is_not_silently_reordered():
    b = ledger(position='2')
    b.submit(sell())
    b.fill(executed())
    b.settle(settle(day=2))
    b.submit(OrderIntent('another-order', 'order-2', 'SPY', 'SELL',
                         D('1'), D('100'), D('0'), BARS[2]))
    with pytest.raises(ValueError, match='out-of-order'):
        b.fill(executed('second-fill','order-2',fee='0',day=0))


def test_no_external_broker_submission_methods_exposed():
    b = ledger()
    assert not hasattr(b,'submit_to_broker')
    assert not hasattr(b,'send_live_order')
    assert not hasattr(b,'settle_at_broker')
    assert b.settlement_view().source_first_known_attested is False


def test_partial_sell_replace_retains_unsettled_proceeds_without_release():
    b = ledger(cash='10', position='3')
    b.submit(sell(qty='2', fee='2'))
    b.fill(executed(qty='1', fee='1'))
    after = b.replace(ReplaceIntent('replace-rest', 'sell-1', 'sell-2',
                                    D('1'), D('95'), D('0'), BARS[0]))
    assert after.available_cash == D('10')
    assert after.open_orders == (('sell-2', 'ACCEPTED', D('1')),)
    assert b.settlement_view().pending == (('sell-fill', BARS[1], D('99')),)
    with pytest.raises(ValueError, match='cash'):
        b.submit(buy(px='11'))
    assert b.settle(settle()).available_cash == D('109')


def test_low_decimal_precision_cannot_erase_tiny_unsettled_credit():
    with localcontext() as ctx:
        ctx.prec = 3
        b = ledger(cash='1', position='1')
        b.submit(sell(px='1', fee='0'))
        b.fill(executed(qty='0.000000000000000001', px='1', fee='0'))
        assert b.settlement_view().unsettled_positive_sell_cash == D('0.000000000000000001')
        assert b.snapshot().available_cash == D('1')
        with pytest.raises(ValueError, match='cash'):
            b.submit(buy(px='1.000000000000000001'))
        assert ctx.prec == 3


def test_settlement_idempotence_cannot_rerelease_after_new_sale():
    b = ledger(position='2')
    b.submit(sell(fee='0'))
    b.fill(executed(fee='0'))
    original = settle()
    b.settle(original)
    b.submit(OrderIntent('another-order', 'second', 'SPY', 'SELL',
                         D('1'), D('100'), D('0'), BARS[1]))
    b.fill(executed('another-fill', 'second', fee='0', day=2))
    previous = b.settlement_view()
    assert b.settle(original) == previous.account
    assert b.settlement_view() == previous
    assert b.settle(settle('second-settle', day=3)).available_cash == D('210')
