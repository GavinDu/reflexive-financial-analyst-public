"""The Bayes update in the Rust core gives the floats the Python version gave."""

from __future__ import annotations

import random

import pytest
import python_reference as reference

from rfa.bayes import _score, apply

FAMILIES = ("price", "news", "news:wire", "earnings", "flows", "macro copy", "Übersicht")
# Ratios that tie, that invert each other, and that sit at the allowed ends.
RATIOS = (1e-4, 0.25, 0.5, 1.0, 2, 2.0, 3.0, 4.0, 4.0 + 1e-13, 1e4)


def case(rng: random.Random):
    n = rng.randint(2, 6)
    names = rng.sample(["A", "B", "C", "b", "Z9", "é"], n)
    parts = [rng.choice([1.0, rng.random() + 1e-3]) for _ in names]
    hypotheses = [{"id": h, "prior": p / sum(parts)} for h, p in zip(names, parts, strict=True)]
    evidence = []
    for i in rng.sample(range(100), rng.randint(0, 14)):
        item = {
            "id": f"obs-{i}", "family": rng.choice(FAMILIES), "observed": rng.random() < 0.85,
            "likelihood_ratio": rng.choice([*RATIOS, rng.uniform(0.01, 50)]),
            "reliability": rng.choice([0, 0.5, 0.5, 1.0, rng.random()]),
            "hypothesis_results": {
                h: rng.choice(["support", "contradict", "unknown"])
                for h in rng.sample(names, rng.randint(0, n))}}
        if rng.random() < 0.3:
            item["source_family"] = rng.choice(
                ["news_unverified_single_family", "Wire SYNDICATION", "exchange"])
        evidence.append(item)
    return hypotheses, evidence


def test_the_update_on_made_up_cases():
    rng = random.Random(0)
    disputed = shared = 0
    for _ in range(3000):
        hypotheses, evidence = case(rng)
        skipped = rng.choice([None, "price", "news_unverified_single_family"])
        posterior, details, contested = _score(hypotheses, evidence, skipped)
        expected = reference.bayes_score(hypotheses, evidence, skipped)
        assert posterior == expected[0]
        assert contested == expected[2]
        for rows in expected[1].values():
            for row in rows:
                del row["source_priority"]
        assert details == expected[1]
        disputed += any(contested.values())
        used = [x["id"] for rows in details.values() for x in rows]
        shared += len(used) > len(set(used))
    assert disputed > 50
    assert shared > 100


def test_a_ratio_out_of_range_never_reaches_the_update():
    doc = {
        "hypotheses": {"hypotheses": [{"id": "A", "prior": 0.5}, {"id": "B", "prior": 0.5}]},
        "evidence": {"observations": [{
            "id": "o", "observed": True, "likelihood_ratio": 0.0, "reliability": 1.0,
            "hypothesis_results": {"A": "support"}}]}}
    with pytest.raises(ValueError, match="conservative finite bounds"):
        apply(doc)
