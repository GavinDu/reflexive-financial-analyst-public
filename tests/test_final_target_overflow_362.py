"""#362 — no finite-input arithmetic overflow may escape final risk screen.

Exercises the actual wired assess_final_target numeric entry point, not a
separate unchecked helper; no broker/source permission or fabricated PIT.
"""
import math
from copy import deepcopy
from decimal import Decimal, localcontext

import pytest

from reflexive.research.final_target_risk import (
    FinalTargetRiskPolicy,
    assess_final_target,
)
from rfa_core import native as _native

UTC = '2026-11-12T12:00:00Z'


def policy(*, confidence=0.95, cvar_limit=1.):
    return FinalTargetRiskPolicy(
        min_cash_weight=0.0, max_single_risky_weight=1.0,
        max_gross_leverage=2.0, max_scenario_cvar_loss=cvar_limit,
        tail_confidence=confidence, max_quote_age_seconds=60,
        min_scenarios=20,
    )


def args(*, weights=None, scenarios=None, pol=None):
    return {
        'assets': ['SPY', 'QQQ', 'CASH'],
        'weights': [.9, -.4, .5] if weights is None else weights,
        'scenarios': [[0.0, 1e308, 0.0] for _ in range(100)] if scenarios is None else scenarios,
        'quotes': {a: {'price': 100.0, 'observed_at': UTC} for a in ('SPY', 'QQQ')},
        'decision_asof': '2026-11-12T12:00:30Z',
        'policy': policy() if pol is None else pol,
    }


def assert_research_only(result):
    assert result['schema'] == 'rfa/final-target-risk-screen/1'
    assert result['numeric_screen_passed'] is False
    assert result['new_risk_authorized'] is False
    assert result['broker_execution_allowed'] is False
    assert result['scenario_source_truth_attested'] is False
    assert result['quote_source_truth_attested'] is False
    assert result['reason_codes'] != ['numeric_screen_only_independent_approval_required']


def test_original_uncaught_finite_offsetting_gross_exposure_now_denied():
    source = args(weights=[1e308, -1e308, 1.0],
                  scenarios=[[0.0, 0.0, 0.0] for _ in range(40)])
    original = deepcopy(source)
    result = assess_final_target(**source)
    assert_research_only(result)
    assert result['reason_codes'] == ['invalid_final_target_inputs']
    assert result['metrics'] == {}
    assert source == original


def test_original_tail_sum_overflow_still_yields_finite_cvar_and_blocks_short():
    source = args()
    outcome = assess_final_target(**source)
    assert_research_only(outcome)
    assert 'short_positions_not_supported' in outcome['reason_codes']
    assert 'empirical_cvar_budget_breached' in outcome['reason_codes']
    assert math.isfinite(outcome['metrics']['empirical_cvar_loss'])
    assert outcome['metrics']['empirical_cvar_loss'] == pytest.approx(4e307, rel=1e-14)
    assert outcome['metrics']['n_scenarios'] == 100
    assert outcome['metrics']['gross_leverage'] == pytest.approx(1.8)


@pytest.mark.parametrize('n', [40, 100, 1000, 10000])
def test_extreme_finite_per_execution_loss_at_larger_sample_counts(n):
    event_return = [0.0, 1e308, 0.0]
    outcome = assess_final_target(**args(scenarios=[event_return] * n))
    assert_research_only(outcome)
    assert outcome['metrics']['n_scenarios'] == n
    assert outcome['metrics']['empirical_cvar_loss'] == pytest.approx(4e307, rel=1e-13)


def test_derived_weight_times_source_return_overflow_denied_before_cvar():
    src = args(weights=[1.9, -1.4, 0.5],
               scenarios=[[1e308, 0.0, 0.0] for _ in range(40)])
    outcome = assess_final_target(**src)
    assert_research_only(outcome)
    assert outcome['reason_codes'] == ['invalid_final_target_inputs']
    assert outcome['metrics'] == {}


def test_invalid_derived_loss_cannot_be_passed_as_finite_zero_tail():
    src = args(weights=[-1e308, 1e308, 1.0],
               scenarios=[[1e308, 1e308, 0.0] for _ in range(100)])
    result = assess_final_target(**src)
    assert_research_only(result)
    assert 'invalid_final_target_inputs' in result['reason_codes']
    assert 'empirical_cvar_loss' not in result['metrics']


def test_reported_fictitious_zero_cvar_does_not_override_recomputed_giant_tail():
    outcome = assess_final_target(**args(), reported_cvar_loss=0.0)
    assert_research_only(outcome)
    assert 'reported_cvar_mismatch' in outcome['reason_codes']
    assert outcome['metrics']['empirical_cvar_loss'] == pytest.approx(4e307)


def test_mass_normalization_avoids_overflow_at_fractional_boundary():
    losses = [1.6e308, 1.5e308] + [0.0] * 38
    value = _native.tail_loss(losses, 0.9625)  # mass=1.5 observations
    with localcontext() as ctx:
        ctx.prec = 70
        expected = (Decimal('1.6e308') + Decimal('0.5') * Decimal('1.5e308')) / Decimal('1.5')
    assert value == pytest.approx(float(expected), rel=1e-14)
    assert math.isfinite(value)


@pytest.mark.parametrize('alpha', [0.8, 0.9, 0.95, 0.9625, 0.999])
def test_stable_tail_average_never_grows_above_max_finite_loss(alpha):
    losses = [1.3e308, 1e308] + [-1e308] * 38
    answer = _native.tail_loss(losses, alpha)
    assert math.isfinite(answer)
    assert 0 <= answer <= max(losses)
    # independently bound conservative price-risk arithmetic to source magnitudes
    assert answer >= 0


def test_all_profitable_scenarios_continue_to_floor_cvar_at_zero():
    assert _native.tail_loss([-1e308] * 100, 0.95) == 0.0


def test_original_fractional_cvar_ordinary_regression_is_preserved():
    losses = [.5, .2] + [0.0] * 38
    assert _native.tail_loss(losses, 0.9625) == pytest.approx(.4)
    assert _native.tail_loss([.06] * 40, .95) == pytest.approx(.06)


def test_legitimate_cash_funded_source_remains_only_numeric_screen():
    src = args(weights=[.6, 0.0, .4],
               scenarios=[[-.1, 0., 0.] if i < 2 else [.01, 0., 0.] for i in range(40)],
               pol=policy(cvar_limit=.1))
    result = assess_final_target(**src)
    assert result['numeric_screen_passed'] is True
    assert result['metrics']['empirical_cvar_loss'] == pytest.approx(.06)
    assert result['new_risk_authorized'] is False
    assert result['broker_execution_allowed'] is False


def test_valid_small_illiquid_short_still_blocks_for_short_not_exception():
    src = args(weights=[.7, -.1, .4],
               scenarios=[[0., .001, 0.] for _ in range(40)])
    result = assess_final_target(**src)
    assert_research_only(result)
    assert 'short_positions_not_supported' in result['reason_codes']
    assert result['metrics']['empirical_cvar_loss'] == pytest.approx(.0001)


def test_negative_cash_and_stale_mark_still_block_after_arithmetic_refactor():
    src = args(weights=[1.2, 0.0, -0.2], scenarios=[[0., 0., 0.]] * 40)
    src['quotes']['SPY']['observed_at'] = '2026-11-11T12:00:00Z'
    result = assess_final_target(**src)
    assert_research_only(result)
    assert 'cash_floor_breached' in result['reason_codes']
    assert 'stale_or_future_quote' in result['reason_codes']


def test_source_price_and_broker_auth_flags_cannot_be_claimed_by_a_good_numeric_result():
    src = args(weights=[.7, 0.0, .3], scenarios=[[0., 0., 0.]] * 20)
    result = assess_final_target(**src)
    assert result['numeric_screen_passed']
    assert result['new_risk_authorized'] is False
    assert result['broker_execution_allowed'] is False
    assert result['scenario_source_truth_attested'] is False
    assert result['quote_source_truth_attested'] is False
