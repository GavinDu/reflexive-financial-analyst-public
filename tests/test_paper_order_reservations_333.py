"""Independent model-only paper intent reservations; no engine or broker needed."""
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timezone, timedelta
from decimal import Decimal, localcontext

import pytest

from reflexive.research.paper_order_ledger import (
    CancelIntent, ModeledFill, OrderIntent,
    PaperOrderReservationLedger,
)

D=Decimal
T=datetime(2026,11,17,15,30,tzinfo=timezone.utc)


def order(aid='submit-1', oid='order-1', side='BUY', qty='2', px='100', fee='4', when=T, asset='SPY'):
    return OrderIntent(aid,oid,asset,side,D(qty),D(px),D(fee),when)


def fill(aid='fill-1', oid='order-1', qty='1', px='99', fee='1', when=T+timedelta(seconds=1)):
    return ModeledFill(aid,oid,D(qty),D(px),D(fee),when)


def cancel(aid='cancel-1',oid='order-1',when=T+timedelta(seconds=2)):
    return CancelIntent(aid,oid,when)


def test_new_limit_buy_reserves_worst_case_principal_plus_fees():
    book=PaperOrderReservationLedger(D('1000'),{'SPY':D('10')})
    before=book.snapshot()
    r=book.submit(order())
    assert r.modeled_cash==D('1000')
    assert r.available_cash==D('796')
    assert r.positions==(('SPY',D('10')),) and r.available_positions==(('SPY',D('10')),)
    assert r.open_orders==(('order-1','ACCEPTED',D('2')),)
    assert before.available_cash==D('1000')
    assert r.model_only is True
    assert r.source_first_known_attested is False
    assert r.broker_execution_allowed is False
    assert r.promotion_authorized is False


def test_partial_then_full_executions_are_distinct_events_not_instant_final_order():
    book=PaperOrderReservationLedger(D('1000'))
    book.submit(order())
    partial=book.fill(fill())
    assert partial.modeled_cash == D('900')
    assert partial.available_cash == D('797')
    assert partial.positions == (('SPY',D('1')),)
    assert partial.open_orders==(('order-1','PARTIAL',D('1')),)
    assert partial.filled_event_count == 1
    final=book.fill(fill('fill-2',qty='1',px='97',fee='2',when=T+timedelta(seconds=2)))
    assert final.modeled_cash == D('801')
    assert final.available_cash == D('801')
    assert final.positions==(('SPY',D('2')),)
    assert final.open_orders == ()
    assert final.filled_event_count == 2
    assert partial.last_modeled_event_at != final.last_modeled_event_at
    assert partial.modeled_cash != final.modeled_cash


def test_cancel_releases_unfilled_limit_and_fee_reservations():
    book=PaperOrderReservationLedger(D('1000'))
    book.submit(order())
    book.fill(fill())
    done=book.cancel(cancel())
    assert done.available_cash==D('900')
    assert done.modeled_cash==D('900')
    assert done.positions == (('SPY',D('1')),)
    assert done.open_orders == ()
    with pytest.raises(ValueError,match='terminal'):
        book.fill(fill('fill-after-cancel',when=T+timedelta(seconds=3)))


def test_two_simultaneous_buys_cannot_double_spend_reserved_cash():
    b=PaperOrderReservationLedger(D('300'))
    b.submit(order(qty='2',px='100',fee='5'))
    with pytest.raises(ValueError,match='cash'):
        b.submit(order('submit-2','order-2',qty='1',px='100',fee='1'))
    assert b.snapshot().lifecycle_event_count==1
    assert b.snapshot().available_cash==D('95')


def test_two_sell_intents_cannot_double_sell_inventory():
    b=PaperOrderReservationLedger(D('100'),{'SPY':D('10')})
    b.submit(order(side='SELL',qty='7',px='80',fee='2'))
    assert b.snapshot().available_positions==(('SPY',D('3')),)
    with pytest.raises(ValueError,match='inventory'):
        b.submit(order('submit-2','order-2',side='SELL',qty='4',px='80',fee='2'))
    assert b.snapshot().available_positions==(('SPY',D('3')),)


def test_sell_fill_debits_inventory_and_credits_modeled_cash_but_reserves_remaining_shares():
    b=PaperOrderReservationLedger(D('100'),{'SPY':D('10')})
    b.submit(order(side='SELL',qty='5',px='80',fee='4'))
    partial=b.fill(fill(qty='2',px='81',fee='1'))
    assert partial.positions==(('SPY',D('8')),)
    assert partial.available_positions==(('SPY',D('5')),)
    assert partial.modeled_cash==D('261')
    assert partial.available_cash==D('258')
    done=b.cancel(cancel())
    assert done.positions==(('SPY',D('8')),)
    assert done.available_positions==(('SPY',D('8')),)
    assert done.available_cash==D('261')


def test_submission_must_prefund_sell_fee_even_if_future_sale_proceeds_would_cover_it():
    b=PaperOrderReservationLedger(D('0'),{'SPY':D('1')})
    with pytest.raises(ValueError,match='cash'):
        b.submit(order(side='SELL',qty='1',px='20',fee='1'))


def test_repeat_same_action_or_fill_is_idempotent_not_double_credit():
    b=PaperOrderReservationLedger(D('1000'))
    req=order()
    first=b.submit(req)
    assert b.submit(req)==first
    e=fill()
    once=b.fill(e)
    assert b.fill(e)==once
    assert b.snapshot().lifecycle_event_count==2
    assert b.snapshot().filled_event_count==1
    c=cancel()
    after=b.cancel(c)
    assert b.cancel(c)==after
    assert after.lifecycle_event_count==3


def test_same_action_id_with_new_economics_fails_even_if_decimal_numeric_equal():
    b=PaperOrderReservationLedger(D('1000'))
    b.submit(order(qty='2.0'))
    with pytest.raises(ValueError,match='duplicate|conflict'):
        b.submit(order(qty='2.00'))
    b.fill(fill())
    with pytest.raises(ValueError,match='duplicate|conflict'):
        b.fill(fill(px='98'))
    with pytest.raises(ValueError,match='duplicate|conflict'):
        b.cancel(cancel(aid='fill-1'))


def test_reuse_terminal_order_id_with_new_action_denied():
    b=PaperOrderReservationLedger(D('1000'))
    b.submit(order())
    b.cancel(cancel())
    with pytest.raises(ValueError,match='order identity'):
        b.submit(order('submit-other','order-1',when=T+timedelta(seconds=3)))


def test_fill_over_remaining_or_fee_budget_fails_without_any_effect():
    b=PaperOrderReservationLedger(D('1000'))
    b.submit(order())
    before=b.snapshot()
    for e in (fill(qty='3'),fill(fee='5')):
        with pytest.raises(ValueError,match='overfilled|unfunded'):
            b.fill(e)
    assert b.snapshot()==before


def test_buy_or_sell_limit_violation_rejected_without_state_mutation():
    b=PaperOrderReservationLedger(D('1000'),{'SPY':D('10')})
    b.submit(order())
    before=b.snapshot()
    with pytest.raises(ValueError,match='price limit'):
        b.fill(fill(px='101'))
    assert b.snapshot()==before
    b.cancel(cancel())
    b.submit(order('s2','o2',side='SELL',qty='2',px='100',fee='2',when=T+timedelta(seconds=3)))
    before=b.snapshot()
    with pytest.raises(ValueError,match='price limit'):
        b.fill(fill('f2','o2',px='99',when=T+timedelta(seconds=4)))
    assert b.snapshot()==before


def test_after_filled_cannot_overfill_or_cancel_as_a_new_action():
    b=PaperOrderReservationLedger(D('1000'))
    b.submit(order(qty='1',fee='1'))
    b.fill(fill(qty='1',fee='1'))
    with pytest.raises(ValueError,match='terminal'):
        b.fill(fill('fill-extra',when=T+timedelta(seconds=2)))
    with pytest.raises(ValueError,match='terminal'):
        b.cancel(cancel())


def test_event_times_are_strictly_aware_and_nondecreasing():
    with pytest.raises(ValueError,match='aware'):
        order(when=T.replace(tzinfo=None))
    with pytest.raises(ValueError,match='aware'):
        fill(when=T.replace(tzinfo=None))
    b=PaperOrderReservationLedger(D('1000'))
    b.submit(order(when=T))
    with pytest.raises(ValueError,match='out-of-order'):
        b.fill(fill(when=T-timedelta(microseconds=1)))
    with pytest.raises(ValueError,match='out-of-order'):
        b.submit(order('s2','o2',when=T-timedelta(seconds=1)))


def test_same_event_in_another_aware_utc_offset_is_handled_by_instant():
    offset=timezone(timedelta(hours=-5))
    start=T.astimezone(offset)
    b=PaperOrderReservationLedger(D('1000'))
    b.submit(order(when=start))
    e=fill(when=(T+timedelta(seconds=2)).astimezone(offset))
    r=b.fill(e)
    assert r.last_modeled_event_at == T+timedelta(seconds=2)
    assert r.last_modeled_event_at.tzinfo==timezone.utc


def test_available_shares_after_partial_sell_are_not_rehypothecated():
    b=PaperOrderReservationLedger(D('100'),{'SPY':D('5')})
    b.submit(order(side='SELL',qty='4',fee='1'))
    b.fill(fill(qty='2',px='110',fee='1'))
    assert b.snapshot().available_positions==(('SPY',D('1')),)
    with pytest.raises(ValueError,match='inventory'):
        b.submit(order('s2','o2',side='SELL',qty='2',fee='0',when=T+timedelta(seconds=2)))


def test_no_cash_shortcut_from_future_unfilled_sell_to_second_buy():
    b=PaperOrderReservationLedger(D('0'),{'SPY':D('10')})
    b.submit(order(side='SELL',qty='10',fee='0'))
    with pytest.raises(ValueError,match='cash'):
        b.submit(order('buy','new','BUY',qty='1',fee='0',when=T))


def test_model_ledger_never_exposes_broker_mutation_capabilities():
    b=PaperOrderReservationLedger(D('1000'))
    assert not hasattr(b,'submit_to_broker')
    assert not hasattr(b,'cancel_at_venue')
    assert not hasattr(b,'send_live_order')
    snap=b.snapshot()
    assert not snap.broker_execution_allowed and not snap.promotion_authorized
    with pytest.raises((FrozenInstanceError,AttributeError,TypeError)):
        snap.broker_execution_allowed = True


def test_snapshot_is_immutable_value_not_a_live_dict_or_alias():
    source={'SPY':D('10')}
    b=PaperOrderReservationLedger(D('1000'),source)
    before=b.snapshot()
    source['SPY']=D('999')
    b.submit(order())
    assert before.positions==(('SPY',D('10')),)
    assert b.snapshot().positions==(('SPY',D('10')),)
    assert isinstance(before.positions,tuple)
    assert isinstance(before.open_orders,tuple)


@pytest.mark.parametrize('bad', [1,1.2,'1',True,None,D('-1'),D('NaN'),D('Infinity'),D('1e31')])
def test_bad_initial_cash_never_coerced(bad):
    with pytest.raises(ValueError,match='Decimal'):
        PaperOrderReservationLedger(bad)


@pytest.mark.parametrize('bad', [True,1,1.0,'2',None,D('-1'),D('NaN'),D('Infinity'),D('0'),D('1e31')])
def test_bad_order_quantity_denied(bad):
    with pytest.raises(ValueError,match='Decimal'):
        OrderIntent('s','o','SPY','BUY',bad,D('100'),D('1'),T)


@pytest.mark.parametrize('bad', [True,1,1.0,'1',None,D('-1'),D('NaN'),D('Infinity'),D('1e31')])
def test_bad_fill_fee_rejected(bad):
    with pytest.raises(ValueError,match='Decimal'):
        ModeledFill('f','o',D('1'),D('99'),bad,T)


def test_none_or_negative_positions_not_implicitly_borrowed():
    with pytest.raises(ValueError,match='inventory'):
        PaperOrderReservationLedger(D('100'),{'SPY':D('-1')})
    b=PaperOrderReservationLedger(D('100'))
    with pytest.raises(ValueError,match='inventory'):
        b.submit(order(side='SELL',qty='1',fee='0'))


def test_bad_identity_side_and_bool_action_objects_denied():
    for bad in ('','with space','id\nline',True):
        with pytest.raises(ValueError,match='identity'):
            order(aid=bad)
    with pytest.raises(ValueError,match='side'):
        order(side='SHORT')
    b=PaperOrderReservationLedger(D('100'))
    with pytest.raises(ValueError,match='untyped'):
        b.submit(True)
    with pytest.raises(ValueError,match='untyped'):
        b.fill(None)


def test_fee_cap_is_order_total_not_reset_after_partial_fill():
    b=PaperOrderReservationLedger(D('1000'))
    b.submit(order(fee='1'))
    b.fill(fill(fee='1'))
    previous=b.snapshot()
    with pytest.raises(ValueError,match='unfunded'):
        b.fill(fill('fill-2',fee='0.01',when=T+timedelta(seconds=2)))
    assert b.snapshot()==previous


def test_decimal_precision_is_local_not_caller_global_and_does_not_allow_oversell():
    with localcontext() as ctx:
        ctx.prec=3
        old=ctx.prec
        b=PaperOrderReservationLedger(D('1000.123456789'), {'SPY':D('10.123456789')})
        b.submit(order(qty='6.123456789',px='100',fee='1'))
        assert b.snapshot().available_cash==D('386.777777889')
        b.submit(order('s2','o2',side='SELL',qty='9.123456789',px='100',fee='0',when=T))
        with pytest.raises(ValueError,match='inventory'):
            b.submit(order('s3','o3',side='SELL',qty='2',px='100',fee='0',when=T))
        assert ctx.prec==old


def test_budget_released_on_cancel_allows_a_new_intent():
    b=PaperOrderReservationLedger(D('300'))
    b.submit(order(qty='2',px='100',fee='1'))
    b.cancel(cancel())
    r=b.submit(order('s2','o2',qty='2',px='100',fee='1',when=T+timedelta(seconds=3)))
    assert r.open_orders==(('o2','ACCEPTED',D('2')),)
    assert r.available_cash==D('99')


def test_nonzero_outstanding_orders_do_not_get_phantom_execution_on_time_passing():
    b=PaperOrderReservationLedger(D('1000'))
    b.submit(order())
    before=b.snapshot()
    assert before.positions==(('SPY',D('0')),)
    assert before.filled_event_count==0
    assert before.open_orders==(('order-1','ACCEPTED',D('2')),)


def test_forged_authorization_flags_cannot_be_attached_by_dataclass_replace():
    s=PaperOrderReservationLedger(D('100')).snapshot()
    for flags in ({'broker_execution_allowed':True},
                  {'source_first_known_attested':True},
                  {'promotion_authorized':True},
                  {'model_only':False}):
        with pytest.raises(ValueError,match='forged'):
            replace(s,**flags)


def test_decimal_caller_low_precision_cannot_erase_tiny_reserved_inventory():
    with localcontext() as ctx:
        ctx.prec = 3
        b = PaperOrderReservationLedger(D('20'), {'SPY':D('1.000000000000000001')})
        b.submit(order('s1','o1','SELL',qty='1',px='1',fee='0'))
        assert b.snapshot().available_positions==(('SPY', D('0.000000000000000001')),)
        with pytest.raises(ValueError,match='inventory'):
            b.submit(order('s2','o2','SELL',qty='0.000000000000000002',px='1',fee='0'))


def test_conservative_open_order_budget_fails_before_unbounded_memory_growth():
    b=PaperOrderReservationLedger(D('1e20'))
    for i in range(1024):
        b.submit(order(f'event-{i}',f'order-{i}',qty='1',px='1',fee='0'))
    prior=b.snapshot()
    with pytest.raises(ValueError,match='open-order budget'):
        b.submit(order('too-many','overflow',qty='1',px='1',fee='0'))
    assert b.snapshot()==prior
