"""ESS is bounded by source-observed weighted labels, not event identities."""
import pytest

from reflexive.research.hidden.oos_sample_support import require_density_sample_support


def check(ess=94., conditional=94, baseline=316, available=316):
    return require_density_sample_support(
        ess=ess, fold={"eligible_events": 90, "conditional_samples": conditional,
                       "baseline_samples": baseline}, available_h5_rows=available,
    )


def test_rolling_support_can_exceed_original_event_count():
    assert check() is None


@pytest.mark.parametrize("ess", [94.1, 0., .9, -1., float("nan"), float("inf"), True, "94"])
def test_invalid_effective_support_rejected(ess):
    with pytest.raises(ValueError, match="density sample support"):
        check(ess=ess)


@pytest.mark.parametrize("conditional,baseline,available", [
    (None, 316, 316), (94, None, 316), (True, 316, 316),
    (94., 316, 316), (94, 316., 316), (29, 316, 316),
    (94, 93, 316), (94, 99, 316), (94, 317, 316),
    (94, 316, 315), (94, 316, True),
])
def test_unwitnessed_or_impossible_counts_rejected(conditional, baseline, available):
    with pytest.raises(ValueError, match="density sample support"):
        check(conditional=conditional, baseline=baseline, available=available)


def test_exact_bound_and_minimum_fit_support_accepted():
    assert check(ess=30., conditional=30, baseline=100, available=100) is None
