"""Reject forged quote dictionary subclasses before numerical safety screening."""
import pytest

from reflexive.research.final_target_risk import FinalTargetRiskPolicy, assess_final_target

GOOD_CLOCK = '2026-11-20T11:00:00Z'
OLD_CLOCK = '2026-11-19T11:00:00Z'


class MissingOuterItems(dict):
    def items(self):
        return ()


class ForgedOuterItems(dict):
    def items(self):
        return [('SPY', {'price': 100.0, 'observed_at': GOOD_CLOCK})]


class RaiseOnItems(dict):
    def items(self):
        raise AssertionError('subclass methods must not execute')


class ForgedNestedQuote(dict):
    def __getitem__(self, key):
        if key == 'price':
            return 100.0
        if key == 'observed_at':
            return GOOD_CLOCK
        return super().__getitem__(key)


class RaisesOnSourceRead(dict):
    def __iter__(self):
        raise AssertionError('subclass methods must not execute')


def screen(quotes, *, cash_return=0.0, reported=None):
    policy = FinalTargetRiskPolicy(min_cash_weight=0.0,
                                   max_single_risky_weight=1.0,
                                   max_gross_leverage=1.0,
                                   max_scenario_cvar_loss=0.0,
                                   tail_confidence=0.95,
                                   max_quote_age_seconds=60,
                                   min_scenarios=20)
    inputs = {
        'assets': ['SPY', 'CASH'],
        'weights': [0.2, 0.8],
        'scenarios': [[0.0, cash_return] for _ in range(40)],
        'quotes': quotes,
        'decision_asof': '2026-11-20T11:00:30Z',
        'policy': policy,
        'reported_cvar_loss': reported,
    }
    # Capture raw backing dictionaries without invoking forged overrides;
    # deepcopy() itself honors malicious subclass methods and is unsuitable.
    raw = {k: dict.copy(v) if isinstance(v, dict) else v
           for k, v in dict.copy(quotes).items()}
    result = assess_final_target(**inputs)
    now = {k: dict.copy(v) if isinstance(v, dict) else v
           for k, v in dict.copy(quotes).items()}
    assert now == raw
    assert result['broker_execution_allowed'] is False
    assert result['new_risk_authorized'] is False
    assert result['scenario_source_truth_attested'] is False
    assert result['quote_source_truth_attested'] is False
    return result


def assert_rejected(report, reason):
    assert report['numeric_screen_passed'] is False
    assert reason in report['reason_codes']
    assert report['broker_execution_allowed'] is False


@pytest.mark.parametrize('subclass', [MissingOuterItems, ForgedOuterItems, RaiseOnItems])
def test_outer_dict_subclass_cannot_hide_missing_price_or_stale_quote(subclass):
    bad_source = subclass({'SPY': {'price': -10.0, 'observed_at': OLD_CLOCK}})
    report = screen(bad_source)
    assert_rejected(report, 'invalid_final_target_inputs')
    assert report['metrics'] == {}


@pytest.mark.parametrize('real_price,real_clock', [
    (-1.0, GOOD_CLOCK),
    (float('nan'), GOOD_CLOCK),
    (100.0, OLD_CLOCK),
    (0.0, OLD_CLOCK),
])
def test_nested_subclass_forged_lookup_cannot_make_bad_quote_acceptable(real_price, real_clock):
    result = screen({'SPY': ForgedNestedQuote({'price': real_price,
                                              'observed_at': real_clock})})
    assert_rejected(result, 'invalid_or_missing_quote')


def test_nested_quote_malicious_iteration_must_not_raise_outside_public_api():
    result = screen({'SPY': RaisesOnSourceRead({'price': 100.0, 'observed_at': GOOD_CLOCK})})
    assert_rejected(result, 'invalid_or_missing_quote')


def test_legitimate_quote_and_machine_report_still_screen_without_authorizing():
    r = screen({'SPY': {'price': 100.0, 'observed_at': GOOD_CLOCK}}, reported=0.0)
    assert r['numeric_screen_passed'] is True
    assert r['metrics']['empirical_cvar_loss'] == 0.0
    assert r['reason_codes'] == ['numeric_screen_only_independent_approval_required']


@pytest.mark.parametrize('bad_quote', [
    {'price': -1.0, 'observed_at': GOOD_CLOCK},
    {'price': 100.0, 'observed_at': OLD_CLOCK},
    {'price': '100', 'observed_at': GOOD_CLOCK},
    {'price': True, 'observed_at': GOOD_CLOCK},
    {'price': 100.0, 'observed_at': '2026-11-21T11:00:00Z'},
])
def test_plain_invalid_quotes_remain_blocked(bad_quote):
    r = screen({'SPY': bad_quote})
    assert_rejected(r, 'invalid_or_missing_quote' if bad_quote['price'] != 100.0 or bad_quote['observed_at'] in (GOOD_CLOCK, ) else 'stale_or_future_quote')


def test_source_false_cash_return_guard_stays_research_only():
    r = screen({'SPY': {'price': 100.0, 'observed_at': GOOD_CLOCK}}, cash_return=1e-6)
    assert_rejected(r, 'invalid_final_target_inputs')
