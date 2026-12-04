"""Strictly focused original-bridge source handoff tests.

The actual GitHub bridge module is tested; planner, fill and funded-ledger
interfaces are explicit instrumented doubles, NOT real engine E2E evidence.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import ModuleType

import pytest


@dataclass(frozen=True)
class ModeledBarReceipt:
    symbol: str = 'SPY'
    source_id: str = 'source:0'
    start_at: str = '2026-11-19T12:00:00+00:00'
    end_at: str = '2026-11-19T12:00:30+00:00'
    first_available_at: str = '2026-11-19T12:00:31+00:00'
    quote_at: str = '2026-11-19T11:59:30+00:00'
    bid: float = 100.0
    ask: float = 100.02
    volume: float = 10000.0
    volatility: float = 0.01
    halted: bool = False


@dataclass(frozen=True)
class FillAssumptions:
    max_quote_age_seconds: int = 120
    commission_bps: float = 2.0
    impact_coefficient: float = 0.05
    max_participation: float = 0.2

    def __post_init__(self):
        if not 1 <= self.max_quote_age_seconds <= 86400:
            raise ValueError('invalid age policy')
        if not 0 <= self.commission_bps <= 1000:
            raise ValueError('invalid commission policy')
        if not 0 <= self.impact_coefficient <= 10:
            raise ValueError('invalid impact policy')
        if not 0 < self.max_participation < 1:
            raise ValueError('invalid participation policy')


@dataclass(frozen=True)
class PaperOrder:
    order_id: str = 'paper:1'
    symbol: str = 'SPY'
    side: str = 'BUY'
    quantity: float = 1.0
    limit_price: float = 200.0

    def __post_init__(self):
        if not self.order_id or not self.symbol or self.quantity <= 0 or self.limit_price <= 0:
            raise ValueError('invalid modeled order identity/quantity')

    def model_dump(self, mode='python'):
        return asdict(self)

    @classmethod
    def model_validate(cls, source):
        return cls(**source)


@dataclass(frozen=True)
class PaperLedgerPolicy:
    order_plan_sha256: str = 'sha:order'
    max_quote_age_seconds: int = 120
    max_modeled_fee_bps: float = 1000.0
    decision_asof: str = '2026-11-19T11:00:00+00:00'
    replay_asof: str = '2026-11-19T14:00:00+00:00'
    minimum_cash_usd: float = 100.0
    sell_proceeds_reuse_delay_seconds: int = 3600

    def __post_init__(self):
        if self.minimum_cash_usd < 0 or self.max_modeled_fee_bps < 0:
            raise ValueError('invalid modeled ledger policy bounds')

    def model_dump(self, mode='python'):
        return asdict(self)

    @classmethod
    def model_validate(cls, source):
        return cls(**source)


class PaperTransition:
    def __init__(self, **kwargs):
        self.data = kwargs

    def model_dump(self, mode='json'):
        return dict(self.data)


@pytest.fixture
def bridge(monkeypatch):
    planner = ModuleType('reflexive.research.paper_bar_source_windows')
    planner.ModeledBarReceipt = ModeledBarReceipt
    def actual_plan(bars, **opts):
        return {'bar_windows': [{'status': 'candidate_research_only'} for _ in bars],
                'report_sha256': 'sha:plan', 'source_quote_age_seconds': opts['max_quote_age_seconds']}
    planner.plan_causal_bar_windows = actual_plan

    fills = ModuleType('reflexive.research.paper_fills')
    fills.FillAssumptions = FillAssumptions
    def modeled_fill(order, bar, *, assumptions, evaluated_at, already_filled):
        left = order['quantity']-already_filled
        qty = min(1.0,left)
        return {'status': 'paper_simulated_full' if qty >= left else 'paper_simulated_partial',
                'filled_quantity': qty, 'fill_price': 100+assumptions.impact_coefficient,
                'commission': assumptions.commission_bps * .01,
                'broker_execution_allowed': False, 'original_broker_fill_attested': False}
    fills.simulate_limit_fill = modeled_fill

    ledger = ModuleType('reflexive.research.paper_event_ledger')
    ledger.PaperOrder = PaperOrder
    ledger.PaperLedgerPolicy = PaperLedgerPolicy
    ledger.PaperTransition = PaperTransition
    ledger.order_plan_sha256 = lambda orders: 'sha:order'
    def replay_paper_events(*, orders, transitions, initial_cash_usd, initial_shares, policy):
        applied = [{'quantity': t.data['fill_quantity'], 'price': t.data['fill_price'],
                    'modeled_fee_usd': t.data['fee_usd']}
                   for t in transitions if t.data['kind'] in ('FILL','PARTIAL_FILL')]
        return {'fills': applied, 'broker_execution_allowed': False,
                'subfills_attested_by_broker': False,
                'policy_minimum_cash_usd_model': policy.minimum_cash_usd,
                'policy_settlement_delay_seconds_model': policy.sell_proceeds_reuse_delay_seconds,
                'order_symbol_model': orders[0].symbol,
                'order_quantity_model': orders[0].quantity,
                'order_limit_price_model': orders[0].limit_price,
                'policy_max_modeled_fee_bps_model': policy.max_modeled_fee_bps,
                'policy_replay_asof_model': policy.replay_asof,
                'cash_total_usd': initial_cash_usd - sum(
                    f['quantity']*f['price'] + f['modeled_fee_usd'] for f in applied)}
    ledger.replay_paper_events = replay_paper_events
    for module in (planner, fills, ledger):
        monkeypatch.setitem(sys.modules,module.__name__,module)

    filename = (Path(__file__).resolve().parents[1] / 'reflexive' / 'research'
                / 'paper_multi_bar_event_bridge.py')
    spec = spec_from_file_location('bridge_policy_under_test', filename)
    imported = module_from_spec(spec)
    spec.loader.exec_module(imported)
    return imported


def call(bridge, assumptions=None, n_bars=1):
    bars = [ModeledBarReceipt(source_id=f'source:{i}') for i in range(n_bars)]
    return bridge.replay_multi_modeled_bar_fills(
        order=PaperOrder(quantity=float(n_bars)), bars=bars,
        submitted_at='2026-11-19T11:59:00+00:00',
        assumptions=assumptions or FillAssumptions(), policy=PaperLedgerPolicy(),
        initial_cash_usd=5000.0, initial_shares={'SPY':0.0},
    )


def test_valid_unchanged_policy_only_reports_research(bridge):
    report = call(bridge)
    assert report['funded_paper_replay']['fills'][0]['quantity'] == 1.0
    assert report['broker_execution_allowed'] is False
    assert report['bar_end_fills_are_retrospective_counterfactuals'] is True
    assert report['tradable_execution_timing_verified'] is False


@pytest.mark.parametrize('field,forged', [
    ('commission_bps', 30.0), ('impact_coefficient', 0.5),
    ('max_participation', 0.1), ('max_quote_age_seconds', 60),
])
def test_after_planner_policy_mutation_cannot_change_economics_or_audit(bridge, field, forged):
    baseline = call(bridge)
    a = FillAssumptions()
    original = bridge.plan_causal_bar_windows
    def mutate_after_planning(bars, **opts):
        report = original(bars, **opts)
        object.__setattr__(a, field, forged)
        return report
    bridge.plan_causal_bar_windows = mutate_after_planning
    actual = call(bridge, a)
    assert actual == baseline
    assert getattr(a,field) == forged
    assert actual['assumptions'] == asdict(FillAssumptions())


@pytest.mark.parametrize('field,forged', [
    ('commission_bps', 30.0), ('impact_coefficient', 0.5),
    ('max_participation', 0.1), ('max_quote_age_seconds', 60),
])
def test_after_first_fill_policy_mutation_does_not_mix_bar_economics(bridge, field, forged):
    baseline = call(bridge, n_bars=2)
    a = FillAssumptions()
    original = bridge.simulate_limit_fill
    n = [0]
    def mutate_after_first_fill(*args, **kwargs):
        result = original(*args, **kwargs)
        n[0]+=1
        if n[0] == 1:
            object.__setattr__(a,field,forged)
        return result
    bridge.simulate_limit_fill = mutate_after_first_fill
    actual = call(bridge,a,n_bars=2)
    assert n[0] == 2
    assert actual == baseline


def test_original_invalid_policy_is_rejected_at_bridge_ingress(bridge):
    a=FillAssumptions()
    object.__setattr__(a,'commission_bps',-100.0)
    with pytest.raises(ValueError,match='invalid commission policy'):
        call(bridge,a)


def test_valid_policy_change_before_ingress_is_reflected_in_report_and_model(bridge):
    normal = call(bridge)
    different = call(bridge,FillAssumptions(commission_bps=20.0))
    assert different['report_sha256'] != normal['report_sha256']
    assert different['source_bar_model_results'][0]['commission'] > normal['source_bar_model_results'][0]['commission']
    assert different['assumptions']['commission_bps'] == 20.0


@pytest.mark.parametrize('field,forged', [
    ('order_id', 'paper:tampered'), ('symbol', 'QQQ'),
    ('limit_price', 150.0), ('quantity', 2.0),
])
def test_mutated_order_after_planning_cannot_change_fills_or_audit(bridge, field, forged):
    pristine = call(bridge)
    original = bridge.plan_causal_bar_windows
    ticket = PaperOrder()
    def after_plan(bars, **kwargs):
        result = original(bars, **kwargs)
        object.__setattr__(ticket, field, forged)
        return result
    bridge.plan_causal_bar_windows = after_plan
    bars = [ModeledBarReceipt()]
    modified = bridge.replay_multi_modeled_bar_fills(
        order=ticket, bars=bars, submitted_at='2026-11-19T11:59:00+00:00',
        assumptions=FillAssumptions(), policy=PaperLedgerPolicy(),
        initial_cash_usd=5000.0, initial_shares={'SPY': 0.0},
    )
    assert modified == pristine
    assert getattr(ticket,field) == forged


@pytest.mark.parametrize('field,forged', [
    ('minimum_cash_usd', 0.0), ('sell_proceeds_reuse_delay_seconds', 0),
    ('max_modeled_fee_bps', 25.0), ('replay_asof', '2026-11-19T16:00:00+00:00'),
])
def test_mutated_ledger_policy_after_planning_cannot_rewrite_funded_replay(bridge, field, forged):
    pristine = call(bridge)
    original = bridge.plan_causal_bar_windows
    p = PaperLedgerPolicy()
    def after_plan(bars, **kwargs):
        result = original(bars, **kwargs)
        object.__setattr__(p, field, forged)
        return result
    bridge.plan_causal_bar_windows = after_plan
    modified = bridge.replay_multi_modeled_bar_fills(
        order=PaperOrder(), bars=[ModeledBarReceipt()],
        submitted_at='2026-11-19T11:59:00+00:00',
        assumptions=FillAssumptions(), policy=p,
        initial_cash_usd=5000.0, initial_shares={'SPY': 0.0},
    )
    assert modified == pristine
    assert getattr(p,field) == forged


def test_invalid_order_after_construction_is_refused_at_bridge_ingress(bridge):
    ticket=PaperOrder()
    object.__setattr__(ticket,'quantity', -1.0)
    with pytest.raises(ValueError,match='invalid modeled order identity/quantity'):
        bridge.replay_multi_modeled_bar_fills(
            order=ticket, bars=[ModeledBarReceipt()], submitted_at='2026-11-19T11:59:00+00:00',
            assumptions=FillAssumptions(), policy=PaperLedgerPolicy(),
            initial_cash_usd=5000.0, initial_shares={'SPY':0.0},
        )


def test_invalid_policy_after_construction_is_refused_at_bridge_ingress(bridge):
    p=PaperLedgerPolicy()
    object.__setattr__(p,'minimum_cash_usd', -100.0)
    with pytest.raises(ValueError,match='invalid modeled ledger policy bounds'):
        bridge.replay_multi_modeled_bar_fills(
            order=PaperOrder(), bars=[ModeledBarReceipt()], submitted_at='2026-11-19T11:59:00+00:00',
            assumptions=FillAssumptions(), policy=p,
            initial_cash_usd=5000.0, initial_shares={'SPY':0.0},
        )


def test_legitimate_pre_ingress_funded_policy_change_is_preserved(bridge):
    pristine=call(bridge)
    p=PaperLedgerPolicy(minimum_cash_usd=0.0)
    modified=bridge.replay_multi_modeled_bar_fills(
        order=PaperOrder(), bars=[ModeledBarReceipt()],
        submitted_at='2026-11-19T11:59:00+00:00',
        assumptions=FillAssumptions(), policy=p,
        initial_cash_usd=5000.0, initial_shares={'SPY':0.0},
    )
    assert modified['funded_paper_replay']['policy_minimum_cash_usd_model']==0.0
    assert pristine['funded_paper_replay']['policy_minimum_cash_usd_model']==100.0
