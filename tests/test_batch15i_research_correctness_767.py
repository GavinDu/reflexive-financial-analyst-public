"""Batch 15I correctness regressions: evidence conflicts and typed liabilities."""
from __future__ import annotations

from copy import deepcopy
from itertools import permutations

import pytest
import yaml

from rfa.answer import apply as answer
from rfa.bayes import apply as bayes
from rfa.book import apply as book


def _doc(ids=("H1", "H2")):
    return {"hypotheses": {"hypotheses": [
        {"id": ident, "prior": 1 / len(ids)} for ident in ids]},
        "evidence": {"observations": []}}


def _obs(ident, result, *, lr=4.0, family="price"):
    return {"id": ident, "family": family, "observed": True,
            "likelihood_ratio": lr, "reliability": 1.0,
            "hypothesis_results": {"H1": result}}


@pytest.mark.parametrize("rows,expected", [
    ([_obs("z", "support"), _obs("a", "contradict")], 0.5),
    ([_obs("z", "support", lr=0.25), _obs("a", "support")], 0.5),
    ([_obs("z", "support", lr=8), _obs("a", "contradict")], 8 / 9),
    ([_obs("z", "support"), _obs("a", "support")], 0.8),
])
def test_family_cap_is_order_invariant(rows, expected):
    results = []
    for ordering in permutations(rows):
        doc = _doc()
        doc["evidence"]["observations"] = list(ordering)
        before = deepcopy(doc)
        results.append(bayes(doc)["bayes"])
        assert doc == before
    assert results[0] == results[1]
    result = results[0]["hypotheses"]["H1"]
    assert result["posterior"] == pytest.approx(expected, abs=0.0001)
    if expected == 0.5:
        assert result["status"] == "contested"
        assert result["contested_evidence_families"] == [
            {"family": "price", "observation_ids": ["a", "z"]}]
        assert result["evidence_families_used"] == []
    elif expected == 0.8:
        assert result["supporting_observations"] == ["a"]


def test_contested_family_does_not_cancel_independent_evidence():
    doc = _doc()
    doc["evidence"]["observations"] = [
        _obs("a", "support"), _obs("b", "contradict"),
        _obs("c", "support", family="macro")]
    result = bayes(doc)["bayes"]["hypotheses"]["H1"]
    assert result["posterior"] == 0.8
    assert result["status"] == "contested"
    assert result["evidence_families_used"] == ["macro"]


def _custom_doc(kind):
    doc = _doc(("CUSTOM-A", "CUSTOM-B"))
    doc["question"] = {"kind": kind, "retrieved_news": {"events": [{
        "id": "news:custom", "source": "fixture", "headline": "synthetic",
        "sentiment": -0.5, "severity": 1.0, "reliability": 1.0}]}}
    return doc


@pytest.mark.parametrize("kind", ["theme_risk", "asset_driver_outlook",
                                  "market_crash_scenario", "general_market_question"])
def test_custom_ids_receive_only_unknown_without_explicit_predictions(kind):
    doc = _custom_doc(kind)
    before = deepcopy(doc)
    result = answer(doc)
    assert doc == before
    assert result["evidence"]["observations"]
    for row in result["evidence"]["observations"]:
        assert row["observed"] is False
        assert row["hypothesis_results"] == {"CUSTOM-A": "unknown", "CUSTOM-B": "unknown"}
    assert all(row["posterior"] == 0.5 for row in result["bayes"]["hypotheses"].values())
    assert answer(result) == result


def test_custom_prediction_direction_is_bound_to_exact_observation_id():
    doc = _custom_doc("theme_risk")
    first, second = doc["hypotheses"]["hypotheses"]
    first["predictions"] = [{"observation_id": "news:custom",
                             "direction": "negative_for_hypothesis"}]
    second["predictions"] = [{"observation_id": "news:other",
                              "direction": "positive_for_hypothesis"}]
    result = answer(doc)
    row = result["evidence"]["observations"][0]
    assert row["hypothesis_results"] == {"CUSTOM-A": "contradict", "CUSTOM-B": "unknown"}
    assert row["observed"] is False
    assert result["bayes"]["hypotheses"]["CUSTOM-A"]["posterior"] == 0.5


def test_explicit_null_news_is_not_omitted_news():
    doc = _doc()
    doc["question"] = {"retrieved_news": None}
    with pytest.raises(ValueError, match="invalid untrusted news envelope"):
        answer(doc)
    doc["question"] = {}
    assert answer(doc)["evidence"]["observations"] == []


@pytest.mark.parametrize("value", [None, False, 0, "", {}, [None], ["debt"]])
def test_liabilities_require_typed_inventory(tmp_path, value):
    path = tmp_path / "portfolio.yaml"
    path.write_text(yaml.safe_dump({"liabilities": value}), encoding="utf-8")
    doc = {"schema": "rfa/1"}
    with pytest.raises(ValueError, match="invalid portfolio liabilities rows"):
        book(doc, portfolio_file=str(path))
    assert doc == {"schema": "rfa/1"}


@pytest.mark.parametrize("liabilities", [[], [{"name": "synthetic debt", "balance": 100}]])
def test_valid_liability_inventory_is_preserved(tmp_path, liabilities):
    path = tmp_path / "portfolio.yaml"
    path.write_text(yaml.safe_dump({"liabilities": liabilities}), encoding="utf-8")
    assert book({}, portfolio_file=str(path))["book"]["liabilities"] == liabilities
