"""Principal-architect adversarial review: no nonfinite causal claims."""
import pytest
from pydantic import ValidationError

from reflexive.research.causal_claims import CausalEdgeHypothesis


@pytest.mark.parametrize("strength", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_causal_strength_rejected(strength):
    with pytest.raises(ValidationError):
        CausalEdgeHypothesis(
            cause="funding", effect="equity",
            mechanism="transmission", source_family="macro", source_id="x",
            observed_at="2026-11-04T12:00:00Z",
            first_available_at="2026-11-04T12:00:00Z",
            strength_estimate=strength, confidence=0.8,
            falsification_test="placebo", alternative_explanation="common factor",
            version=1)
