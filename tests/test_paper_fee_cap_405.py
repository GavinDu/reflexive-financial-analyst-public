"""Eight-decimal fee rounding is explicit; zero policy cannot leak tolerance."""
from __future__ import annotations

import pytest

from reflexive.research.paper_event_ledger import (
    PaperLedgerPolicy,
    PaperOrder,
    PaperTransition,
    order_plan_sha256,
    replay_paper_events,
)


def sell(*, qty=5e-9, price=1.0, fee=5e-9, max_bps=0.0):
    o=PaperOrder(order_id='fee-sell', symbol='GLD',side='SELL',quantity=qty,limit_price=price)
    policy=PaperLedgerPolicy(decision_asof='2026-11-18T14:00:00Z',
        replay_asof='2026-11-18T14:05:00Z',order_plan_sha256=order_plan_sha256([o]),
        minimum_cash_usd=0.0,max_modeled_fee_bps=max_bps,max_quote_age_seconds=10)
    times=['2026-11-18T14:00:01Z','2026-11-18T14:00:02Z','2026-11-18T14:00:03Z']
    events=[]
    for i,(kind,t) in enumerate(zip(['SUBMIT','ACK','FILL'],times,strict=True),1):
        events.append(PaperTransition(event_id=f'fee-e{i}',order_id=o.order_id,
            sequence=i,kind=kind,occurred_at=t,known_at=t,
            fill_quantity=qty if i==3 else 0.0,
            fill_price=price if i==3 else 0.0,
            fee_usd=fee if i==3 else 0.0,
            quote_at=times[1] if i==3 else None))
    return replay_paper_events(orders=[o],transitions=events,
        initial_cash_usd=100.0,initial_shares={'GLD':qty},policy=policy)


@pytest.mark.parametrize('fee',[1e-9,5e-9,1e-8])
def test_zero_fee_policy_never_accepts_spurious_micro_fee(fee):
    with pytest.raises(ValueError,match='fee exceeds'):
        sell(fee=fee,max_bps=0.0)


def test_fee_excess_below_legacy_one_cent_billionth_is_denied():
    # 100 x 1% = exactly 1 USD, no upward fee tick is needed.
    with pytest.raises(ValueError,match='fee exceeds'):
        sell(qty=1.,price=100.,fee=1.000000005,max_bps=100.0)


def test_fee_exact_rounded_eight_decimal_ceiling_can_be_modeled():
    # 1.000000001 USD notional at 1bp -> 0.0001000000001 fee,
    # conservative 8-decimal ceil is 0.00010001.
    out=sell(qty=1.,price=1.000000001,fee=0.00010001,max_bps=1.)
    assert out['modeled_total_fees_usd']==pytest.approx(0.00010001)
    assert out['cash_total_usd']==pytest.approx(100.+1.000000001-0.00010001)
    assert out['broker_execution_allowed'] is False


def test_fee_one_tick_above_ceiling_is_denied():
    with pytest.raises(ValueError,match='fee exceeds'):
        sell(qty=1.,price=1.000000001,fee=.00010002,max_bps=1.)


def test_zero_fee_zero_fee_valid():
    out=sell(qty=5e-9,price=1.0,fee=0.,max_bps=0.)
    assert out['cash_total_usd']>100.
    assert out['modeled_total_fees_usd']==0.
    assert out['owned_shares']['GLD']==0.0
