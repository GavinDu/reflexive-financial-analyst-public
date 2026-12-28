"""#362 skeptical follow-up: preserve tiny but real tail losses while fixing overflow.

The original overflow correction used loss / tail_mass before summation; that
underflowed valid IEEE-754 minimum subnormal inputs to a fictitious zero risk.
"""
import math

import pytest

from reflexive.research.final_target_risk import (
    FinalTargetRiskPolicy,
    assess_final_target,
)
from rfa_core import native as _native

MIN = float.fromhex('0x0.0000000000001p-1022')
TWO = float.fromhex('0x0.0000000000002p-1022')


@pytest.mark.parametrize('n', [20, 40, 100, 1000, 10000])
def test_minimum_positive_ieee_subnormal_uniform_cvar_is_not_forged_zero(n):
    result = _native.tail_loss([MIN]*n, .95)
    assert result == MIN
    assert result > 0


def test_double_minimum_uniform_loss_is_also_retained():
    assert _native.tail_loss([TWO]*40, .95) == TWO
    assert _native.tail_loss([TWO]*1000, .95) == TWO


def test_public_actual_final_target_screen_reports_tiny_nonzero_tail():
    p = FinalTargetRiskPolicy(
        min_cash_weight=0.0, max_single_risky_weight=1.0,
        max_gross_leverage=1.0, max_scenario_cvar_loss=0.1,
        tail_confidence=.95, max_quote_age_seconds=60, min_scenarios=20)
    r = assess_final_target(
        assets=['SPY','CASH'], weights=[1.0, 0.0],
        scenarios=[[-MIN, 0.0] for _ in range(40)],
        quotes={'SPY': {'price':100.0, 'observed_at':'2026-11-12T12:00:00Z'}},
        decision_asof='2026-11-12T12:00:30Z', policy=p)
    assert r['numeric_screen_passed'] is True
    assert r['metrics']['empirical_cvar_loss'] == MIN
    assert r['new_risk_authorized'] is False
    assert r['broker_execution_allowed'] is False
    assert r['scenario_source_truth_attested'] is False
    assert r['quote_source_truth_attested'] is False


@pytest.mark.parametrize('alpha', [.80, .9, .95, .9625, .999])
def test_tiny_uniform_tail_is_invariant_across_representable_tail_mass(alpha):
    assert _native.tail_loss([MIN]*40, alpha) == MIN


def test_original_huge_tail_average_remains_finite_and_not_undercounted():
    got = _native.tail_loss([4e307]*100, .95)
    assert math.isfinite(got)
    assert got == pytest.approx(4e307, rel=1e-14)
    fractional = _native.tail_loss([1.6e308, 1.5e308]+[0.0]*38, .9625)
    assert math.isfinite(fractional)
    assert fractional == pytest.approx((1.6e308/1.5) + (1.5e308/3),rel=1e-14)


def test_stable_scaling_preserves_zero_floor_on_all_negative_subnormal_losses():
    assert _native.tail_loss([-MIN]*40, .95) == 0.0
    assert _native.tail_loss([0.0]*40, .95) == 0.0


def test_mixed_tiny_tail_result_remains_finite_and_bounded():
    for losses in ([TWO, MIN]+[0.0]*38,
                   [MIN]*20+[-MIN]*20,
                   [TWO]*5+[MIN]*15+[0.0]*20):
        got = _native.tail_loss(losses, .95)
        assert math.isfinite(got)
        assert 0 <= got <= TWO


def test_non_authorizing_policy_invalid_gross_still_blocks_after_scaling_change():
    p = FinalTargetRiskPolicy(
        min_cash_weight=0.0,max_single_risky_weight=1.0,
        max_gross_leverage=2.0,max_scenario_cvar_loss=1.0,
        tail_confidence=.95,max_quote_age_seconds=60,min_scenarios=20)
    out = assess_final_target(
        assets=['SPY','QQQ','CASH'], weights=[1e308,-1e308,1.0],
        scenarios=[[0.0,0.0,0.0] for _ in range(40)],
        quotes={a:{'price':100.0,'observed_at':'2026-11-12T12:00:00Z'}
                for a in ('SPY','QQQ')},
        decision_asof='2026-11-12T12:00:30Z',policy=p)
    assert out['reason_codes']==['invalid_final_target_inputs']
    assert out['numeric_screen_passed'] is False
    assert out['broker_execution_allowed'] is False
