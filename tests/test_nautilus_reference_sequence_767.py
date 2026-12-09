"""Synthetic callback sequencing, not a native Nautilus run."""
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from reflexive.research.execution_schedule import CloseMark
from reflexive.research.nautilus_reference_sequence import ReferenceSequence


def inputs():
    sessions = tuple(datetime(2026, 11, d, 21, tzinfo=UTC) for d in (6, 9, 10, 12))
    return {
        'sessions': sessions, 'symbols': ('SPY', 'GLD'),
        'marks': tuple(CloseMark(t, s, p) for t, prices in zip(sessions, [(100, 200), (200, 400), (300, 500), (400, 600)], strict=True)
                       for s, p in zip(('SPY', 'GLD'), prices, strict=True)),
        'targets_ppm': {sessions[0]: {'SPY': 1_000_000, 'GLD': 0}, sessions[1]: {'SPY': 0, 'GLD': 1_000_000}},
        'starting_cash_cents': 10000, 'reserved_cash_cents': 1000, 'cost_bps': 5,
    }


def witness(cash=10000, spy=0, gld=0):
    return {'cash_cents': cash, 'free_cash_cents': cash, 'shares': {'SPY': spy, 'GLD': gld}}


def ready():
    args = inputs()
    seq = ReferenceSequence(**args)
    for mark in args['marks'][:4]:
        seq.observe_mark(mark)
    return args, seq


def fill(seq, ident, session, symbol, qty, price, fee):
    seq.acknowledge_fill(ident, session=session, symbol=symbol, signed_quantity=qty, price_cents=price, fee_cents=fee)


def test_complete_mark_barrier_and_acknowledged_sell_before_buy():
    args = inputs()
    seq = ReferenceSequence(**args)
    for mark in args['marks'][:3]:
        seq.observe_mark(mark)
        assert seq.next_intent() is None
    seq.observe_mark(args['marks'][3])
    intent = seq.next_intent()
    assert intent.symbol == 'SPY' and intent.signed_quantity == 44
    assert seq.register_submission('one', **witness()) == intent
    assert seq.next_intent() is None
    fill(seq, 'one', args['sessions'][1], 'SPY', 44, 200, 5)
    seq.observe_mark(args['marks'][5])
    assert seq.next_intent() is None
    seq.observe_mark(args['marks'][4])
    assert seq.register_submission('two', **witness(1195, 44)).signed_quantity == -44
    assert seq.next_intent() is None
    fill(seq, 'two', args['sessions'][2], 'SPY', -44, 300, 7)
    assert seq.register_submission('three', **witness(14388)).signed_quantity == 26
    fill(seq, 'three', args['sessions'][2], 'GLD', 26, 500, 7)
    for mark in args['marks'][6:]:
        seq.observe_mark(mark)
    out = seq.finish(**witness(1381, gld=26))
    assert out['matched_sessions'] == 4 and out['matched_orders'] == 3
    assert out['modeled_callback_sequence_matched'] is True
    assert all(out[k] is False for k in ('native_execution_attested', 'settlement_attested', 'source_truth_attested', 'parity_certified', 'broker_execution_allowed', 'promotion_authorized'))
    with pytest.raises(ValueError, match='terminal'):
        seq.finish(**witness(1381, gld=26))


@pytest.mark.parametrize('case', ['early', 'duplicate', 'wrong_price', 'wrong_symbol', 'wrong_clock', 'boolean', 'future'])
def test_bad_marks_are_terminal(case):
    args = inputs()
    seq = ReferenceSequence(**args)
    mark = args['marks'][0]
    if case == 'early':
        mark = args['marks'][2]
    elif case == 'duplicate':
        seq.observe_mark(mark)
    elif case == 'wrong_price':
        mark = replace(mark, price_cents=101)
    elif case == 'wrong_symbol':
        mark = replace(mark, symbol='QQQ')
    elif case == 'wrong_clock':
        mark = replace(mark, session=mark.session + timedelta(seconds=1))
    elif case == 'boolean':
        mark = replace(mark, price_cents=True)
    else:
        for m in args['marks'][:4]:
            seq.observe_mark(m)
        mark = args['marks'][4]
    with pytest.raises(ValueError, match='source mark'):
        seq.observe_mark(mark)
    with pytest.raises(ValueError, match='terminal'):
        seq.next_intent()


@pytest.mark.parametrize('case', ['cash', 'free', 'shares', 'missing', 'bool'])
def test_actual_account_required_before_submission(case):
    _args, seq = ready()
    w = witness()
    if case == 'cash':
        w['cash_cents'] += 1
    elif case == 'free':
        w['free_cash_cents'] -= 1
    elif case == 'shares':
        w['shares']['GLD'] = 1
    elif case == 'missing':
        w['shares'].pop('GLD')
    else:
        w['shares']['GLD'] = False
    with pytest.raises(ValueError, match='account witness'):
        seq.register_submission('one', **w)
    with pytest.raises(ValueError, match='terminal'):
        seq.register_submission('one', **witness())


@pytest.mark.parametrize('field,value', [('client_order_id', 'other'), ('symbol', 'GLD'), ('signed_quantity', 43), ('signed_quantity', -44), ('signed_quantity', 44.), ('price_cents', 201), ('fee_cents', 4), ('session', datetime(2026, 11, 9, 20, tzinfo=UTC))])
def test_bad_fill_cannot_unlock_next_order(field, value):
    args, seq = ready()
    seq.register_submission('one', **witness())
    event = {'client_order_id': 'one', 'session': args['sessions'][1], 'symbol': 'SPY', 'signed_quantity': 44, 'price_cents': 200, 'fee_cents': 5}
    event[field] = value
    with pytest.raises(ValueError, match='fill'):
        seq.acknowledge_fill(**event)
    with pytest.raises(ValueError, match='terminal'):
        seq.next_intent()


@pytest.mark.parametrize('case', ['second_submission', 'reject', 'next_bar', 'unfinished', 'duplicate_fill', 'reused_id', 'stale_cash'])
def test_pending_or_stale_native_state_is_fail_closed(case):
    args, seq = ready()
    seq.register_submission('one', **witness())
    if case in ('duplicate_fill', 'reused_id', 'stale_cash'):
        fill(seq, 'one', args['sessions'][1], 'SPY', 44, 200, 5)
        if case != 'duplicate_fill':
            for mark in args['marks'][4:6]:
                seq.observe_mark(mark)
    with pytest.raises(ValueError, match='reference sequence'):
        if case == 'second_submission':
            seq.register_submission('two', **witness())
        elif case == 'reject':
            seq.reject('one')
        elif case == 'next_bar':
            seq.observe_mark(args['marks'][4])
        elif case == 'unfinished':
            seq.finish(**witness())
        elif case == 'duplicate_fill':
            fill(seq, 'one', args['sessions'][1], 'SPY', 44, 200, 5)
        elif case == 'reused_id':
            seq.register_submission('one', **witness(1195, 44))
        else:
            seq.register_submission('two', **witness())
    with pytest.raises(ValueError, match='terminal'):
        seq.next_intent()


def test_no_order_sessions_complete_only_with_all_marks_and_final_witness():
    args = inputs()
    args['targets_ppm'] = {}
    seq = ReferenceSequence(**args)
    for mark in args['marks']:
        seq.observe_mark(mark)
        assert seq.next_intent() is None
    assert seq.finish(**witness())['matched_orders'] == 0


def test_no_order_final_account_mismatch_is_terminal():
    args = inputs()
    args['targets_ppm'] = {}
    seq = ReferenceSequence(**args)
    for mark in args['marks']:
        seq.observe_mark(mark)
    with pytest.raises(ValueError, match='account witness'):
        seq.finish(**witness(10001))
    with pytest.raises(ValueError, match='terminal'):
        seq.finish(**witness())
