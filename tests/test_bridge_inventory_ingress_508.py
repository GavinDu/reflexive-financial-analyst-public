"""Real four-module modeled replay integration (no replaced engine functions).

Mutation interception wraps the *actual* source planner. All original
paper-window, fill and cash/share ledger functions still execute unmocked.
"""
from copy import deepcopy
from datetime import UTC, datetime, timedelta

import pytest

import reflexive.research.paper_multi_bar_event_bridge as bridge
from reflexive.research.paper_bar_source_windows import ModeledBarReceipt
from reflexive.research.paper_event_ledger import (
    PaperLedgerPolicy,
    PaperOrder,
    order_plan_sha256,
)
from reflexive.research.paper_fills import FillAssumptions


def ticket(side='BUY'):
    return PaperOrder(order_id=f'quant:508:{side}', symbol='SPY', side=side,
                      quantity=300.0, limit_price=101.0 if side == 'BUY' else 98.0)


def bars():
    records=[]
    for i in range(2):
        s=datetime(2026,11,19,12+i*2,tzinfo=UTC)
        records.append(ModeledBarReceipt(
            symbol='SPY', source_id=f'spy:508:{i}',
            start_at=s.isoformat(), end_at=(s+timedelta(seconds=45)).isoformat(),
            first_available_at=(s+timedelta(seconds=46)).isoformat(),
            quote_at=(s-timedelta(seconds=20)).isoformat(),
            quote_first_available_at=(s-timedelta(seconds=10)).isoformat(),
            halted=False,bid=99.9,ask=100.1,volume=10000.0,volatility=0.01))
    return records


def replay(initial_shares, side='BUY'):
    order=ticket(side)
    policy=PaperLedgerPolicy(decision_asof='2026-11-19T10:00:00Z',
                             replay_asof='2026-11-19T19:00:00Z',
                             order_plan_sha256=order_plan_sha256([order]),
                             minimum_cash_usd=100.0,
                             max_modeled_fee_bps=100.0,
                             max_quote_age_seconds=120,
                             sell_proceeds_reuse_delay_seconds=3600)
    out=bridge.replay_multi_modeled_bar_fills(
        order=order,bars=bars(),submitted_at='2026-11-19T11:00:00Z',
        assumptions=FillAssumptions(),policy=policy,
        initial_cash_usd=50000.0,initial_shares=initial_shares)
    assert out['broker_execution_allowed'] is False
    assert out['paper_orders_executed'] is False
    assert out['tradable_execution_timing_verified'] is False
    assert out['bar_end_fills_are_retrospective_counterfactuals'] is True
    return out


def late_change(monkeypatch, starting, to, side='BUY'):
    caller=deepcopy(starting)
    original=bridge.plan_causal_bar_windows
    seen=[]
    def wrap_real_source_planner(*args,**kwargs):
        report=original(*args,**kwargs)
        seen.append(report['report_sha256'])
        caller.clear();caller.update(to)
        return report
    with monkeypatch.context() as m:
        m.setattr(bridge,'plan_causal_bar_windows',wrap_real_source_planner)
        result=replay(caller,side=side)
    assert len(seen)==1  # real planner was invoked
    assert caller==to    # the intended mutation occurred
    return result


def test_research_only_buy_two_bars_and_consistent_cash_shares():
    r=replay({'SPY':0.0})
    ledger=r['funded_paper_replay']
    assert ledger['orders']['quant:508:BUY']['status']=='FILLED'
    assert [f['quantity'] for f in ledger['fills']]==[200.0,100.0]
    assert ledger['owned_shares']['SPY']==300.0
    assert ledger['cash_total_usd']==pytest.approx(
        50000-sum(f['price']*f['quantity']+f['modeled_fee_usd'] for f in ledger['fills']))


@pytest.mark.parametrize('later', [
    {'SPY':200.0}, {'SPY':1.0}, {'QQQ':300.0}, {'SPY':500.0},
])
def test_late_caller_mutation_must_not_rewrite_starting_inventory(monkeypatch,later):
    pristine=replay({'SPY':0.0})
    changed=late_change(monkeypatch,{'SPY':0.0},later)
    assert changed==pristine  # all model accounting & audit hashes must agree


def test_zero_owned_sell_cannot_be_funded_by_late_forged_inventory(monkeypatch):
    with pytest.raises(ValueError,match='insufficient free owned shares'):
        replay({'SPY':0.0},side='SELL')
    with pytest.raises(ValueError,match='insufficient free owned shares'):
        late_change(monkeypatch,{'SPY':0.0},{'SPY':300.0},side='SELL')


def test_valid_owned_sell_cannot_be_invalidated_by_late_inventory_removal(monkeypatch):
    pristine=replay({'SPY':300.0},side='SELL')
    changed=late_change(monkeypatch,{'SPY':300.0},{'SPY':0.0},side='SELL')
    assert changed==pristine
    assert changed['funded_paper_replay']['owned_shares']['SPY']==0.0


def test_early_inventory_change_remains_visible_and_changes_source_digest():
    prior=replay({'SPY':0.0})
    amended=replay({'SPY':200.0})
    assert prior['funded_paper_replay']['owned_shares']['SPY']==300.0
    assert amended['funded_paper_replay']['owned_shares']['SPY']==500.0
    assert prior['funded_paper_replay']['source_sha256']!=amended['funded_paper_replay']['source_sha256']


def test_valid_source_objects_are_not_mutated():
    starting={'SPY':0.0}
    orig=deepcopy(starting)
    replay(starting)
    assert starting==orig


@pytest.mark.parametrize('bad', [None, [], 0])
def test_bad_inventory_shape_fails_before_modeling(bad):
    with pytest.raises((ValueError, TypeError)):
        replay(bad)
