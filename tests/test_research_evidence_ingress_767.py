"""Research feature regressions for typed evidence, VOI and sidecar ingress."""
from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from rfa.answer import apply as answer
from rfa.bayes import apply as bayes

ROOT = Path(__file__).resolve().parents[1]


def _doc():
    return {"schema": "rfa/1",
            "hypotheses": {"hypotheses": [
                {"id": "H1", "prior": 0.8}, {"id": "H2", "prior": 0.2}]},
            "evidence": {"observations": []}}


def _observation(ident="candidate", *, observed=False, result="contradict"):
    return {"id": ident, "family": "synthetic", "observed": observed,
            "likelihood_ratio": 4.0, "reliability": 1.0,
            "hypothesis_results": {"H1": result}}


@pytest.mark.parametrize("evaluate", [bayes, answer])
@pytest.mark.parametrize("value", [None, False, 0, "", [], ["invalid"]])
def test_invalid_evidence_envelope_is_not_silently_discarded(evaluate, value):
    doc = _doc()
    doc["evidence"] = value
    original = deepcopy(doc)
    with pytest.raises(ValueError, match="evidence must be an object"):
        evaluate(doc)
    assert doc == original


@pytest.mark.parametrize("evaluate", [bayes, answer])
@pytest.mark.parametrize("value", [None, {}, "", 0])
def test_invalid_observation_inventory_cannot_be_coerced(evaluate, value):
    doc = _doc()
    doc["evidence"]["observations"] = value
    with pytest.raises(ValueError, match="evidence.observations must be a list"):
        evaluate(doc)


@pytest.mark.parametrize("value", [None, False, 0, "", []])
def test_invalid_question_envelope_is_not_silently_discarded(value):
    doc = _doc()
    doc["question"] = value
    with pytest.raises(ValueError, match="invalid untrusted news question shape"):
        answer(doc)


@pytest.mark.parametrize("result", [[], {}, 1, None])
def test_non_text_hypothesis_result_is_rejected_as_value_error(result):
    doc = _doc()
    doc["evidence"]["observations"] = [_observation(result=result)]
    with pytest.raises(ValueError, match="invalid hypothesis result"):
        bayes(doc)


def test_large_integer_likelihood_fails_closed_as_value_error():
    doc = _doc()
    item = _observation()
    item["likelihood_ratio"] = 10**400
    doc["evidence"]["observations"] = [item]
    with pytest.raises(ValueError, match="likelihood_ratio outside conservative finite bounds"):
        bayes(doc)


@pytest.mark.parametrize("direction,expected", [("support", 0.1412), ("contradict", 0.3)])
def test_value_of_information_respects_declared_direction_without_updating_posterior(
        direction, expected):
    doc = _doc()
    doc["evidence"]["observations"] = [_observation(result=direction)]
    before = deepcopy(doc)
    result = bayes(doc)["bayes"]
    assert result["hypotheses"]["H1"]["posterior"] == 0.8
    assert result["value_of_information"][0]["max_belief_shift"] == pytest.approx(expected)
    assert result["tradeability"]["status"] == "paper_only"
    assert doc == before


def _crash_doc():
    doc = _doc()
    doc["hypotheses"]["hypotheses"] = [
        {"id": "H1", "prior": 0.5}, {"id": "H2", "prior": 0.3},
        {"id": "H3", "prior": 0.2}]
    doc["question"] = {"kind": "market_crash_scenario"}
    return doc


def test_generated_scenario_id_cannot_be_promoted_to_observed_by_caller():
    doc = _crash_doc()
    doc["evidence"]["observations"] = [
        _observation("scenario:liquidity-shock", observed=True)]
    before = deepcopy(doc)
    with pytest.raises(ValueError, match="conflicting generated evidence observation"):
        answer(doc)
    assert doc == before


def test_answer_replay_is_idempotent_for_identical_hypothetical_evidence():
    first = answer(_crash_doc())
    second = answer(first)
    assert second["evidence"] == first["evidence"]
    assert second["bayes"] == first["bayes"]
    assert all(row["observed"] is False for row in second["evidence"]["observations"])


@pytest.mark.parametrize("command,option", [
    ("rfa-regime", "--file"), ("rfa-scenarios", "--returns")])
@pytest.mark.parametrize("content", ["null", "false", "0", "[]", '""'])
def test_cli_rejects_explicit_nonmapping_sidecar(tmp_path, command, option, content):
    source = tmp_path / "sidecar.yaml"
    source.write_text(content, encoding="utf-8")
    doc = {"schema": "rfa/1", "book": {"positions": [{"ticker": "SPY"}]}}
    run = subprocess.run(
        [sys.executable, "-W", "error", str(ROOT / "scripts" / command), option, str(source)],
        input=json.dumps(doc), text=True, capture_output=True, cwd=ROOT, check=False,
    )
    assert run.returncode != 0
    assert "must contain a mapping" in run.stderr
    assert run.stdout == ""


@pytest.mark.parametrize("field", ["returns", "assets"])
def test_scenario_sidecar_null_does_not_fall_back_to_book(tmp_path, field):
    source = tmp_path / "sidecar.yaml"
    source.write_text(f"{field}: null\n", encoding="utf-8")
    doc = {"schema": "rfa/1", "book": {"positions": [{"ticker": "SPY"}]}}
    run = subprocess.run(
        [sys.executable, "-W", "error", str(ROOT / "scripts" / "rfa-scenarios"),
         "--returns", str(source)], input=json.dumps(doc), text=True,
        capture_output=True, cwd=ROOT, check=False,
    )
    assert run.returncode != 0
    assert "must not be null" in run.stderr
    assert run.stdout == ""
