"""#486: modeled bar bridge must not reread caller-owned bars after source seal.

This is a SOURCE-HANDOFF unit test. Ledger and paper-fill engines are
instrumented doubles, not assertions of original broker or funded execution.
"""
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType

import pytest

from reflexive.research.paper_bar_source_windows import (
    ModeledBarReceipt,
    plan_causal_bar_windows,
)

T0 = datetime(2026, 11, 19, 12, tzinfo=UTC)


def at(seconds):
    return (T0 + timedelta(seconds=seconds)).isoformat()


def source(**override):
    fields = {
        'symbol': 'SPY', 'source_id': 'source:1', 'start_at': at(0), 'end_at': at(30),
        'first_available_at': at(31), 'quote_at': at(-20),
        'quote_first_available_at': at(-10), 'halted': False,
        'bid': 100.0, 'ask': 100.02, 'volume': 10000.0, 'volatility': 0.01,
    }
    return ModeledBarReceipt(**(fields | override))


@pytest.fixture
def harness(monkeypatch):
    """Load the EXACT original bridge with instrumented ledger/fill interfaces."""
    ledger = ModuleType('reflexive.research.paper_event_ledger')
    fills = ModuleType('reflexive.research.paper_fills')
    calls = []

    class PaperOrder:
        def __init__(self):
            self.order_id = 'paper:1'
            self.symbol = 'SPY'
            self.side = 'BUY'
            self.quantity = 1.0
            self.limit_price = 102.0

        def model_dump(self):
            return vars(self).copy()

        @classmethod
        def model_validate(cls, values):
            order = cls()
            for name, value in values.items():
                setattr(order, name, value)
            return order

    class PaperLedgerPolicy:
        def __init__(self):
            self.order_plan_sha256 = 'sha:order'
            self.max_quote_age_seconds = 120
            self.max_modeled_fee_bps = 100
            self.decision_asof = at(-200)
            self.replay_asof = at(500)

        def model_dump(self):
            return vars(self).copy()

        @classmethod
        def model_validate(cls, values):
            policy = cls()
            for name, value in values.items():
                setattr(policy, name, value)
            return policy

    @dataclass(frozen=True)
    class FillAssumptions:
        max_quote_age_seconds: int = 120
        commission_bps: float = 1.0

    class PaperTransition:
        def __init__(self, **kwargs):
            self.values = kwargs
        def model_dump(self, mode='json'):
            return dict(self.values)

    def order_plan_sha256(orders):
        assert len(orders) == 1 and type(orders[0]) is PaperOrder
        return 'sha:order'

    def replay_paper_events(*, orders, transitions, initial_cash_usd,
                            initial_shares, policy):
        if len(orders) != 1 or type(policy) is not PaperLedgerPolicy:
            raise AssertionError('unexpected paper-ledger call')
        records = []
        for t in transitions:
            if t.values['kind'] in ('FILL', 'PARTIAL_FILL'):
                records.append({
                    'quantity': t.values['fill_quantity'],
                    'price': t.values['fill_price'],
                    'modeled_fee_usd': t.values['fee_usd'],
                })
        return {'fills': records, 'broker_execution_allowed': False,
                'subfills_attested_by_broker': False}

    def simulate_limit_fill(order, bar, *, assumptions, evaluated_at,
                            already_filled=0.0):
        calls.append((dict(bar), evaluated_at))
        if bar['halted']:
            return {'status': 'blocked', 'reason_code': 'halted'}
        return {'status': 'paper_simulated_full',
                'reason_code': 'modeled_fill_not_observed',
                'filled_quantity': order['quantity'],
                'remaining_quantity': 0.0,
                'fill_price': bar['bid'], 'commission': 0.0,
                'broker_execution_allowed': False}

    for k, value in {'PaperOrder': PaperOrder, 'PaperLedgerPolicy': PaperLedgerPolicy,
                         'PaperTransition': PaperTransition,
                         'order_plan_sha256': order_plan_sha256,
                         'replay_paper_events': replay_paper_events}.items():
        setattr(ledger, k, value)
    fills.FillAssumptions = FillAssumptions
    fills.simulate_limit_fill = simulate_limit_fill
    monkeypatch.setitem(sys.modules, ledger.__name__, ledger)
    monkeypatch.setitem(sys.modules, fills.__name__, fills)
    path = (Path(__file__).resolve().parents[1] / 'reflexive' / 'research'
            / 'paper_multi_bar_event_bridge.py')
    spec = spec_from_file_location('rfa_handoff_bridge_under_test', path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, calls, PaperOrder, PaperLedgerPolicy, FillAssumptions


def replay(harness, original, *, interfere=None, cancellation_at=None):
    bridge, calls, Order, Policy, Assumptions = harness
    calls.clear()
    if interfere is None:
        bridge.plan_causal_bar_windows = plan_causal_bar_windows
    else:
        def after_source_plan(rows, **options):
            report = plan_causal_bar_windows(rows, **options)
            interfere()
            return report
        bridge.plan_causal_bar_windows = after_source_plan
    report = bridge.replay_multi_modeled_bar_fills(
        order=Order(), bars=[original], submitted_at=at(-60),
        assumptions=Assumptions(), policy=Policy(),
        initial_cash_usd=5000.0, initial_shares={'SPY': 0.0},
        cancellation_at=cancellation_at,
    )
    return report, list(calls)


def test_valid_source_only_report_still_counterfactual(harness):
    report, calls = replay(harness, source())
    assert report['bar_end_fills_are_retrospective_counterfactuals'] is True
    assert report['broker_execution_allowed'] is False
    assert report['paper_orders_executed'] is False
    assert report['tradable_execution_timing_verified'] is False
    assert report['source_bar_model_results'][0]['filled_quantity'] == 1.0
    assert calls[0][0]['bid'] == 100.0


@pytest.mark.parametrize('field, forged', [
    ('bid', 98.0),
    ('ask', 108.0),
    ('volume', -1.0),
    ('volatility', 99.0),
    ('start_at', at(40)),
    ('end_at', at(120)),
    ('first_available_at', at(15)),
    ('quote_at', at(25)),
    ('source_id', 'tampered:source'),
    ('halted', True),
    ('symbol', 'QQQ'),
])
def test_caller_bar_mutation_after_plan_does_not_rewrite_fill_evidence(harness, field, forged):
    expected, original_calls = replay(harness, source())
    caller = source()
    def tamper():
        object.__setattr__(caller, field, forged)
    actual, mutated_calls = replay(harness, caller, interfere=tamper)
    assert actual == expected
    assert mutated_calls == original_calls
    assert actual['source_window_report']['bar_windows'][0]['bid'] == 100.0
    assert actual['original_broker_ack_or_fill_attested'] is False


def test_invalid_bar_at_entry_already_fails_on_source_preflight(harness):
    caller = source()
    object.__setattr__(caller, 'first_available_at', at(15))
    with pytest.raises(ValueError):
        replay(harness, caller)


def test_canceled_window_report_and_result_ids_stay_consistent(harness):
    expected, _ = replay(harness, source(), cancellation_at=at(20))
    caller = source()
    mutated, _ = replay(
        harness, caller, cancellation_at=at(20),
        interfere=lambda: object.__setattr__(caller, 'source_id', 'wrong:source'))
    assert mutated == expected
    assert mutated['source_bar_model_results'][0]['source_id'] == 'source:1'
    assert mutated['funded_paper_replay']['fills'] == []


def test_model_output_digest_changes_only_for_valid_source_change(harness):
    a, _ = replay(harness, source())
    b, _ = replay(harness, source(bid=99.0))
    assert a['report_sha256'] != b['report_sha256']
    assert a['source_window_sha256'] != b['source_window_sha256']
    assert a['broker_execution_allowed'] is False
    assert b['broker_execution_allowed'] is False
