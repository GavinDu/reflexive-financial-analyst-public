"""Independent model-only cancel/replace atomicity after partial fills."""
from datetime import datetime, timezone, timedelta
from dataclasses import FrozenInstanceError
from decimal import Decimal, localcontext

import pytest

from reflexive.research.paper_order_ledger import (
    PaperOrderReservationLedger, OrderIntent, ModeledFill,
    CancelIntent, ReplaceIntent,
)

D=Decimal
T=datetime(2026,11,17,15,30,tzinfo=timezone.utc)


def buy(qty='2',price='100',fee='4',*,aid='submit',oid='old',when=T):
    return OrderIntent(aid,oid,'SPY','BUY',D(qty),D(price),D(fee),when)


def sell(qty='5',price='80',fee='2',*,aid='submit',oid='old',when=T):
    return OrderIntent(aid,oid,'SPY','SELL',D(qty),D(price),D(fee),when)


def change(qty='3',price='90',fee='5',*,aid='replace',old='old',new='new',when=T+timedelta(seconds=2)):
    return ReplaceIntent(aid,old,new,D(qty),D(price),D(fee),when)


def receipt(aid='fill-old',oid='old',qty='1',price='99',fee='1',when=T+timedelta(seconds=1)):
    return ModeledFill(aid,oid,D(qty),D(price),D(fee),when)


def test_buy_replace_releases_old_and_reserves_only_successor():
    b=PaperOrderReservationLedger(D('1000'))
    b.submit(buy())
    before=b.snapshot()
    assert before.available_cash==D('796')
    after=b.replace(change())
    assert after.available_cash==D('725')
    assert after.modeled_cash==D('1000')
    assert after.open_orders == (('new','ACCEPTED',D('3')),)
    assert after.positions == (('SPY',D('0')),)
    assert after.lifecycle_event_count==2
    assert not after.broker_execution_allowed and not after.promotion_authorized
    with pytest.raises(ValueError, match='terminal'):
        b.fill(receipt(oid='old',when=T+timedelta(seconds=3)))


def test_partial_fill_before_replacement_preserves_actual_model_cash_and_shares():
    b=PaperOrderReservationLedger(D('1000'))
    b.submit(buy())
    old=b.fill(receipt())
    assert old.modeled_cash==D('900') and old.positions==(('SPY',D('1')),)
    changed=b.replace(change(qty='2',price='80',fee='2'))
    assert changed.modeled_cash == D('900')
    assert changed.available_cash == D('738')
    assert changed.positions == (('SPY',D('1')),)
    assert changed.open_orders == (('new','ACCEPTED',D('2')),)
    now=b.fill(receipt('fill-new','new',qty='1',price='78',fee='1',when=T+timedelta(seconds=3)))
    assert now.modeled_cash==D('821')
    assert now.positions == (('SPY',D('2')),)
    assert now.open_orders == (('new','PARTIAL',D('1')),)
    assert now.filled_event_count==2
    assert old.positions == (('SPY',D('1')),)


def test_sell_replace_preserves_prior_sold_shares_and_reserves_new_remainder():
    b=PaperOrderReservationLedger(D('100'),{'SPY':D('10')})
    b.submit(sell())
    b.fill(receipt(qty='2',price='81',fee='1'))
    change_snap=b.replace(change(qty='4',price='82',fee='1'))
    assert change_snap.modeled_cash==D('261')
    assert change_snap.positions==(('SPY',D('8')),)
    assert change_snap.available_positions==(('SPY',D('4')),)
    b.fill(receipt('fill-new','new',qty='4',price='82',fee='1',when=T+timedelta(seconds=3)))
    assert b.snapshot().positions==(('SPY',D('4')),)
    assert b.snapshot().modeled_cash==D('588')


def test_underfunded_buy_replacement_atomic_rolls_back_old_open_order():
    b=PaperOrderReservationLedger(D('250'))
    b.submit(buy(fee='0'))
    before=b.snapshot()
    with pytest.raises(ValueError,match='replacement.*cash'):
        b.replace(change(qty='3',price='90',fee='0'))
    assert b.snapshot()==before
    accepted=b.fill(receipt(when=T+timedelta(seconds=3),fee='0'))
    assert accepted.positions==(('SPY',D('1')),)
    assert accepted.open_orders==(('old','PARTIAL',D('1')),)


def test_underfunded_sell_replacement_never_oversells_hypothetical_inventory():
    b=PaperOrderReservationLedger(D('100'), {'SPY':D('5')})
    b.submit(sell(qty='4',fee='0'))
    before=b.snapshot()
    with pytest.raises(ValueError,match='inventory'):
        b.replace(change(qty='6',price='80',fee='0'))
    assert b.snapshot()==before


def test_two_active_buy_orders_must_cover_other_order_after_replacement():
    b=PaperOrderReservationLedger(D('400'))
    b.submit(buy(fee='0'))
    b.submit(buy(qty='1',price='150',fee='0',aid='second',oid='other',when=T))
    before=b.snapshot()
    with pytest.raises(ValueError,match='cash'):
        b.replace(change(qty='3',price='90',fee='0'))
    assert b.snapshot()==before
    ok=b.replace(change(qty='2',price='100',fee='0'))
    assert ok.available_cash==D('50')
    assert ok.open_orders == (('new','ACCEPTED',D('2')),('other','ACCEPTED',D('1')))


def test_fee_budget_replacement_requires_funding_even_when_notional_unchanged():
    b=PaperOrderReservationLedger(D('210'))
    b.submit(buy(fee='0'))
    before=b.snapshot()
    with pytest.raises(ValueError,match='cash'):
        b.replace(change(qty='2',price='100',fee='11'))
    assert b.snapshot()==before


def test_reduce_quantity_frees_reservation_without_filling_any_shares():
    b=PaperOrderReservationLedger(D('1000'))
    b.submit(buy())
    r=b.replace(change(qty='1',price='100',fee='0'))
    assert r.available_cash==D('900')
    assert r.modeled_cash==D('1000')
    assert r.positions==(('SPY',D('0')),)


def test_idempotent_exact_replace_replay_after_other_actions_does_not_rewrite_state():
    b=PaperOrderReservationLedger(D('1000'))
    b.submit(buy())
    event=change()
    b.replace(event)
    b.fill(receipt('fill-new','new',qty='1',price='89',fee='1',when=T+timedelta(seconds=3)))
    after=b.snapshot()
    assert b.replace(event)==after
    assert b.snapshot().lifecycle_event_count==3
    assert b.snapshot().filled_event_count==1


def test_conflicting_same_replace_action_id_rejected_before_new_order_collision():
    b=PaperOrderReservationLedger(D('1000'))
    b.submit(buy())
    b.replace(change())
    before=b.snapshot()
    with pytest.raises(ValueError,match='duplicate|conflicting'):
        b.replace(change(qty='2'))
    assert b.snapshot()==before


def test_unknown_terminal_old_or_reused_new_order_id_refused():
    b=PaperOrderReservationLedger(D('1000'))
    b.submit(buy())
    with pytest.raises(ValueError,match='unknown|terminal'):
        b.replace(change(old='not-an-order'))
    b.replace(change())
    with pytest.raises(ValueError,match='unknown|terminal'):
        b.replace(change(aid='replace-again',old='old',new='another'))
    with pytest.raises(ValueError,match='already used'):
        b.replace(change(aid='replace-new',old='new',new='old'))


def test_old_in_flight_fill_post_replace_is_rejected_not_credited_to_new_id():
    b=PaperOrderReservationLedger(D('1000'))
    b.submit(buy())
    b.replace(change())
    old=b.snapshot()
    with pytest.raises(ValueError,match='terminal'):
        b.fill(receipt(when=T+timedelta(seconds=10)))
    assert b.snapshot()==old


def test_new_replacement_is_cancelable_with_untouched_old_fill_history():
    b=PaperOrderReservationLedger(D('1000'))
    b.submit(buy())
    b.fill(receipt())
    b.replace(change(qty='1',price='80',fee='0'))
    r=b.cancel(CancelIntent('cancel-new','new',T+timedelta(seconds=3)))
    assert r.open_orders==()
    assert r.modeled_cash==D('900')
    assert r.available_cash==D('900')
    assert r.positions==(('SPY',D('1')),)


def test_replacement_never_changes_original_side_or_asset():
    b=PaperOrderReservationLedger(D('1000'),{'SPY':D('10')})
    b.submit(sell())
    b.replace(change(qty='4',price='80',fee='0'))
    after=b.fill(receipt('fill-sell','new',qty='1',price='82',fee='0',when=T+timedelta(seconds=3)))
    assert after.positions==(('SPY',D('9')),)
    assert after.modeled_cash==D('1082')


def test_naive_or_backdated_replacement_clock_denied():
    with pytest.raises(ValueError,match='aware'):
        change(when=T.replace(tzinfo=None))
    b=PaperOrderReservationLedger(D('1000'))
    b.submit(buy())
    before=b.snapshot()
    with pytest.raises(ValueError,match='out-of-order'):
        b.replace(change(when=T-timedelta(seconds=1)))
    assert b.snapshot()==before


@pytest.mark.parametrize('bad', [True, 1, 1.2, '2', None, D('NaN'),D('Infinity'),D('-1'),D('0'),D('1e31')])
def test_bad_replacement_remaining_quantity_never_coerced(bad):
    with pytest.raises(ValueError,match='Decimal'):
        ReplaceIntent('replace','old','new',bad,D('100'),D('0'),T)


@pytest.mark.parametrize('bad', [True, 1, 1.2, '2', None, D('NaN'),D('Infinity'),D('-1'),D('0'),D('1e31')])
def test_bad_new_limit_price_never_coerced(bad):
    with pytest.raises(ValueError,match='Decimal'):
        ReplaceIntent('replace','old','new',D('1'),bad,D('0'),T)


@pytest.mark.parametrize('bad', [True,1,1.1,'1',None,D('NaN'),D('Infinity'),D('-1'),D('1e31')])
def test_bad_new_fee_budget_never_coerced(bad):
    with pytest.raises(ValueError,match='Decimal'):
        ReplaceIntent('replace','old','new',D('1'),D('100'),bad,T)


def test_reusing_same_old_order_id_for_new_instrument_is_refused_at_constructor():
    with pytest.raises(ValueError,match='distinct'):
        change(new='old')


def test_replacement_uses_local_precision_without_mutating_caller_context():
    with localcontext() as ctx:
        ctx.prec=3
        b=PaperOrderReservationLedger(D('1000.000000000000002'))
        b.submit(buy(qty='2',price='100.000000000000001',fee='0'))
        r=b.replace(change(qty='2',price='100.000000000000001',fee='0'))
        assert r.available_cash == D('800')
        assert ctx.prec==3


def test_old_and_new_snapshots_never_alias_live_mutable_data():
    b=PaperOrderReservationLedger(D('1000'))
    before=b.submit(buy())
    after=b.replace(change())
    assert before.open_orders==(('old','ACCEPTED',D('2')),)
    assert after.open_orders==(('new','ACCEPTED',D('3')),)
    assert after.model_only and not after.broker_execution_allowed
    with pytest.raises((FrozenInstanceError,AttributeError,TypeError)):
        after.promotion_authorized=True
