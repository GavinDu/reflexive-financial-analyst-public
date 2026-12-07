import json
from types import SimpleNamespace

from rfa.explore import apply
from rfa.question import apply as apply_question


class FakeCompletions:
    def create(self, **kwargs):
        assert kwargs["model"] == "gpt-6.1-sol"
        assert kwargs["response_format"]["type"] == "json_schema"
        payload = {
            "proposal": {
                "hypotheses": [
                    {
                        "id": "H1",
                        "label": "Structural mechanism persists",
                        "claim_type": "mechanism",
                        "direction": "bullish",
                        "target_product": "GLD",
                        "prior": 0.4,
                        "mechanism": ["central-bank demand"],
                        "predictions": [
                            {
                                "observation_id": "long_run",
                                "expected": "real floor rises",
                                "direction": "positive_for_hypothesis",
                            }
                        ],
                        "falsifiers": ["real floor falls across regimes"],
                        "rationale": "Structural demand can reprice the floor.",
                        "source_refs": [],
                    },
                    {
                        "id": "H2",
                        "label": "The move is transient",
                        "claim_type": "null_or_transient",
                        "direction": "neutral",
                        "target_product": "GLD",
                        "prior": 0.3,
                        "mechanism": ["positioning"],
                        "predictions": [
                            {
                                "observation_id": "long_run",
                                "expected": "real gains mean revert",
                                "direction": "negative_for_hypothesis",
                            }
                        ],
                        "falsifiers": ["cycle lows ratchet higher"],
                        "rationale": "The apparent permanence may be nominal anchoring.",
                        "source_refs": [],
                    },
                    {
                        "id": "H3",
                        "label": "A hidden macro factor dominates",
                        "claim_type": "alternative",
                        "direction": "mixed",
                        "target_product": "GLD",
                        "prior": 0.3,
                        "mechanism": ["reserve diversification"],
                        "predictions": [
                            {
                                "observation_id": "long_run",
                                "expected": "residual persists after rates",
                                "direction": "positive_for_hypothesis",
                            }
                        ],
                        "falsifiers": ["residual disappears after controls"],
                        "rationale": "The textbook drivers may be incomplete.",
                        "source_refs": [],
                    },
                ],
                "uncertainties": ["Data frequency and revisions need verification."],
            },
            "exploration": {
                "framing": "Separate nominal inflation from real repricing and test regime changes.",
                "decomposition": [
                    {
                        "id": "nominal-real",
                        "label": "Nominal versus real",
                        "test": "Deflate gold by CPI and compare cycle lows.",
                    }
                ],
                "horizon_windows": ["10 years", "20 years", "30 years"],
                "hidden_factors": [
                    "central-bank accumulation",
                    "fiscal credibility",
                    "supply elasticity",
                ],
                "evidence_requests": [
                    {
                        "id": "long_run",
                        "family": "macro",
                        "query": "CPI, real yields, dollar, and gold over 30 years",
                        "priority": "required",
                    }
                ],
                "follow_up_questions": [
                    "Does the real-yield relationship change after 2022?"
                ],
                "uncertainty_notes": ["Correlation is not causal proof."],
            },
        }
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))
            ]
        )


class FakeClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=FakeCompletions())


def test_explore_validates_untrusted_llm_plan():
    doc = apply_question(
        {"schema": "rfa/1"}, "Why has gold permanently repriced?", retrieve=False
    )
    out = apply(doc, client=FakeClient())
    assert out["exploration"]["schema"] == "rfa/exploration/1"
    assert out["exploration"]["horizon_windows"] == ["10 years", "20 years", "30 years"]
    assert out["hypotheses"]["validation"]["llm_can_not_set_posterior"] is True
    assert "bayes" not in out


def test_explore_requires_question_case():
    try:
        apply({"schema": "rfa/1"}, client=FakeClient())
    except ValueError as exc:
        assert "context.case_id" in str(exc)
    else:
        raise AssertionError("expected missing case_id failure")
