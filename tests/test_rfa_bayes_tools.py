import json
import subprocess
import sys
from pathlib import Path

import pytest

from rfa.bayes import apply as apply_bayes
from rfa.hypotheses import validate_proposal

ROOT = Path(__file__).resolve().parents[1]


def proposal():
    return {
        "schema": "rfa/hypothesis-proposal/1",
        "case_id": "NEWS-001",
        "proposer": {"name": "test-llm", "model": "fixture"},
        "hypotheses": [
            {
                "id": "H1",
                "label": "Persistent repricing",
                "claim_type": "mechanism",
                "direction": "bearish",
                "target_product": "SPY",
                "prior": 0.5,
                "mechanism": ["shock", "repricing"],
                "predictions": [
                    {
                        "observation_id": "O1",
                        "expected": "negative adjusted return",
                        "direction": "positive_for_hypothesis",
                    }
                ],
                "falsifiers": ["return reverses"],
                "rationale": "test",
                "source_refs": ["news:N1"],
                "posterior": 0.99,
                "approved": True,
                "tradeable": True,
            },
            {
                "id": "H2",
                "label": "Temporary liquidity",
                "claim_type": "null_or_transient",
                "direction": "neutral",
                "target_product": "SPY",
                "prior": 0.5,
                "mechanism": ["liquidity"],
                "predictions": [
                    {
                        "observation_id": "O1",
                        "expected": "negative adjusted return reverses",
                        "direction": "negative_for_hypothesis",
                    }
                ],
                "falsifiers": ["return persists"],
                "rationale": "null",
                "source_refs": ["news:N1"],
            },
        ],
        "uncertainties": ["fixture"],
    }


def document():
    return {
        "schema": "rfa/1",
        "context": {"case_id": "NEWS-001", "asof": "2026-11-01T12:00:00Z"},
        "evidence": {
            "observations": [
                {
                    "id": "O1",
                    "family": "price",
                    "observed": True,
                    "likelihood_ratio": 4.0,
                    "reliability": 1.0,
                    "hypothesis_results": {"H1": "support", "H2": "contradict"},
                },
                {
                    "id": "O2",
                    "family": "price",
                    "observed": True,
                    "likelihood_ratio": 3.0,
                    "reliability": 1.0,
                    "hypothesis_results": {"H1": "support", "H2": "contradict"},
                },
                {
                    "id": "O3",
                    "family": "volume",
                    "observed": True,
                    "likelihood_ratio": 2.0,
                    "reliability": 1.0,
                    "hypothesis_results": {"H1": "support", "H2": "unknown"},
                },
                {
                    "id": "O4",
                    "family": "options",
                    "observed": False,
                    "likelihood_ratio": 2.0,
                    "reliability": 1.0,
                    "hypothesis_results": {"H1": "support", "H2": "contradict"},
                },
            ]
        },
    }


def test_llm_output_is_validated_and_dangerous_fields_are_discarded():
    out = validate_proposal(proposal(), case_id="NEWS-001")
    assert out["validation"]["llm_can_not_set_posterior"] is True
    assert "posterior" not in out["hypotheses"][0]
    assert "approved" not in out["hypotheses"][0]
    assert "tradeable" not in out["hypotheses"][0]


def test_bayes_caps_correlated_price_evidence_and_never_tradeables():
    doc = document()
    doc["hypotheses"] = validate_proposal(proposal(), case_id="NEWS-001")
    out = apply_bayes(doc)
    result = out["bayes"]
    assert result["winner"] == "H1"
    assert (
        result["hypotheses"]["H1"]["posterior"]
        > result["hypotheses"]["H2"]["posterior"]
    )
    assert result["hypotheses"]["H1"]["evidence_families_used"] == ["price", "volume"]
    assert [x["observation_id"] for x in result["value_of_information"]] == ["O4"]
    assert result["tradeability"]["status"] == "paper_only"
    assert "human_review_required" in result["tradeability"]["reason_codes"]
    assert result["counterfactuals"]
    assert result["value_of_information"]


def test_missing_null_hypothesis_is_rejected():
    raw = proposal()
    raw["hypotheses"] = [
        raw["hypotheses"][0],
        {**raw["hypotheses"][1], "claim_type": "alternative"},
    ]
    with pytest.raises(ValueError, match="null_or_transient"):
        validate_proposal(raw, case_id="NEWS-001")


def test_unix_style_hypotheses_then_bayes_pipeline(tmp_path):
    proposal_path = tmp_path / "proposal.json"
    # The installed CLI is now strict: it must reject inline forged approval
    # rather than quietly passing a third-party authority claim along.
    clean = proposal()
    for hypothesis in clean["hypotheses"]:
        for field in ("posterior", "approved", "tradeable"):
            hypothesis.pop(field, None)
    proposal_path.write_text(json.dumps(clean))
    proc = subprocess.run(
        [sys.executable, "scripts/rfa-hypotheses", "--proposal", str(proposal_path)],
        cwd=ROOT,
        input=json.dumps(document()),
        text=True,
        capture_output=True,
        check=True,
    )
    evaluated = subprocess.run(
        [sys.executable, "scripts/rfa-bayes"],
        cwd=ROOT,
        input=proc.stdout,
        text=True,
        capture_output=True,
        check=True,
    )
    result = json.loads(evaluated.stdout)
    assert result["bayes"]["winner"] == "H1"
    assert result["schema"] == "rfa/1"
