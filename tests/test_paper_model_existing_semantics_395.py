"""Compatibility checks against prior paper fill fixture behaviors, local only."""
from decimal import ROUND_CEILING, Decimal, localcontext

import pytest

from reflexive.research.paper_fills import FillAssumptions, simulate_limit_fill


def ticket(**updates):
    return {'order_id': 'o1','symbol': 'SPY','side': 'BUY','quantity': 300.0,'limit_price': 101.0,
                'lot_size': 1,'submitted_at': '2026-11-06T14:00:00Z'} | updates

def candle(**updates):
    return {'symbol': 'SPY', 'start_at': '2026-11-06T14:01:00Z','end_at': '2026-11-06T14:02:00Z',
                'quote_asof': '2026-11-06T14:00:59Z','bid': 99.9,'ask': 100.1,'volume': 10000.0,
                'volatility': .01,'halted': False} | updates

def model(t=None,b=None,assumptions=None,already_filled=0):
    return simulate_limit_fill(t if t is not None else ticket(),
                               b if b is not None else candle(),
                               assumptions=assumptions or FillAssumptions(),
                               evaluated_at='2026-11-06T14:03:00Z',
                               already_filled=already_filled)


def test_prior_partial_full_and_fee_floor():
    first=model(); assert first['status']=='paper_simulated_partial'
    assert first['filled_quantity']==200
    assert first['remaining_quantity']==100
    assert first['fill_price']>100.1
    final=model(ticket(commission_bps=25),already_filled=200)
    assert final['status']=='paper_simulated_full'
    assert final['filled_quantity']==100
    assert final['remaining_quantity']==0
    assert final['commission_assumption_bps']==25


@pytest.mark.parametrize('changes,reason',[
    ({'ask':102.},'limit_not_marketable_after_modeled_impact'),
    ({'halted':True},'market_halted'),
    ({'halted':'false'},'missing_or_invalid_market_halt_status'),
    ({'quote_asof':'2026-11-05T12:00:00Z'},'stale_or_future_quote'),
    ({'quote_asof':'2026-11-06T14:01:02Z'},'stale_or_future_quote'),
    ({'end_at':'2026-11-06T18:00:00Z'},'future_bar_or_order_time_mismatch'),
    ({'volume':0},'missing_or_invalid_paper_fill_inputs'),
    ({'bid':'99.9'},'missing_or_invalid_paper_fill_inputs'),
    ({'volatility':float('nan')},'missing_or_invalid_paper_fill_inputs'),
])
def test_existing_bar_policy(changes,reason):
    out=model(b=candle(**changes)); assert out['status']=='blocked';assert out['reason_code']==reason


@pytest.mark.parametrize('changes,reason',[
    ({'submitted_at':'2026-11-06T14:02:01Z'},'future_bar_or_order_time_mismatch'),
    ({'quantity':True},'missing_or_invalid_paper_fill_inputs'),
    ({'limit_price':'101'},'missing_or_invalid_paper_fill_inputs'),
    ({'lot_size':False},'missing_or_invalid_paper_fill_inputs'),
    ({'lot_size':0},'missing_or_invalid_paper_fill_inputs'),
    ({'quantity':300.5},'unaligned_order_or_past_fill_lots'),
])
def test_existing_order_policy(changes,reason):
    out=model(t=ticket(**changes)); assert out['status']=='blocked';assert out['reason_code']==reason


def test_cashflow_fee_rounding_is_from_displayed_price():
    t=ticket(quantity=10_000_000,limit_price=101)
    b=candle(ask=100.000000001,volume=1_000_000_000,volatility=0)
    out=model(t=t,b=b,assumptions=FillAssumptions(commission_bps=1000))
    assert out['status']=='paper_simulated_full';assert out['fill_price']==100.00000001
    with localcontext() as ctx:
        ctx.prec=350
        expected=float((Decimal(str(out['filled_quantity']))*Decimal(str(out['fill_price']))
                        *Decimal(1000)/Decimal(10000)).quantize(Decimal('.00000001'),rounding=ROUND_CEILING))
    assert out['commission']==expected


def test_valid_stress_sell_with_matched_symbol():
    out=model(t=ticket(side='SELL',limit_price=99.0))
    assert out['status']=='paper_simulated_partial'
    assert out['fill_price'] < 99.9
    assert out['broker_execution_allowed'] is False


def test_subunit_lots_and_fractional_fills():
    out=model(t=ticket(quantity=.3,lot_size=.1),b=candle(volume=1000),already_filled=.2)
    assert out['status']=='paper_simulated_full'
    assert out['filled_quantity']==pytest.approx(.1)
    assert out['remaining_quantity']==0
