"""One observation is one piece of evidence, however many hypotheses it names."""

from __future__ import annotations

from itertools import permutations

import pytest

from rfa.bayes import _score, apply


def _hyps(**priors):
    return [{"id": hid, "prior": prior} for hid, prior in priors.items()]


def _obs(obs_id, ratio, marks, *, family=None, reliability=1.0, observed=True):
    return {
        "id": obs_id,
        "family": family or f"family-{obs_id}",
        "observed": observed,
        "likelihood_ratio": ratio,
        "reliability": reliability,
        "hypothesis_results": marks,
    }


def _posterior(hyps, *evidence):
    return _score(hyps, list(evidence))[0]


def _odds(chance):
    return chance / (1.0 - chance)


def test_ratio_of_three_between_two_rivals_gives_three_to_one_not_nine():
    post = _posterior(
        _hyps(A=0.5, B=0.5), _obs("O", 3.0, {"A": "support", "B": "contradict"})
    )
    assert post["A"] == pytest.approx(0.75)
    assert post["B"] == pytest.approx(0.25)


@pytest.mark.parametrize("prior", [0.05, 0.4, 0.9])
@pytest.mark.parametrize("ratio", [0.25, 3.0, 5000.0])
def test_naming_the_only_rival_adds_nothing(prior, ratio):
    hyps = _hyps(A=prior, B=1.0 - prior)
    both = _posterior(hyps, _obs("O", ratio, {"A": "support", "B": "contradict"}))
    one = _posterior(hyps, _obs("O", ratio, {"A": "support"}))
    other = _posterior(hyps, _obs("O", ratio, {"B": "contradict"}))
    assert both == pytest.approx(one)
    assert both == pytest.approx(other)
    assert _odds(both["A"]) == pytest.approx(ratio * _odds(prior))


@pytest.mark.parametrize("neutral", [{}, {"C": "unknown"}])
@pytest.mark.parametrize("ratio", [0.2, 3.0, 40.0])
def test_with_a_neutral_hypothesis_both_sides_follow_the_spec(neutral, ratio):
    priors = {"A": 0.2, "B": 0.3, "C": 0.5}
    post = _posterior(
        _hyps(**priors),
        _obs("O", ratio, {"A": "support", "B": "contradict", **neutral}),
    )
    # Spec section 8: posterior_odds(H) = prior_odds(H) * LR.
    assert _odds(post["A"]) == pytest.approx(ratio * _odds(priors["A"]))
    assert _odds(post["B"]) == pytest.approx(_odds(priors["B"]) / ratio)
    assert sum(post.values()) == pytest.approx(1.0)


def test_several_hypotheses_on_a_side_share_one_ratio():
    priors = {"A1": 0.1, "A2": 0.2, "B1": 0.15, "B2": 0.25, "C": 0.3}
    marks = {"A1": "support", "A2": "support", "B1": "contradict", "B2": "contradict"}
    post = _posterior(_hyps(**priors), _obs("O", 4.0, marks))
    assert _odds(post["A1"] + post["A2"]) == pytest.approx(4.0 * _odds(0.3))
    assert _odds(post["B1"] + post["B2"]) == pytest.approx(_odds(0.4) / 4.0)
    # It says nothing about which hypothesis within a side is right.
    assert post["A2"] / post["A1"] == pytest.approx(2.0)
    assert post["B2"] / post["B1"] == pytest.approx(0.25 / 0.15)


def test_one_sided_and_uninformative_observations_are_unchanged():
    hyps = _hyps(A=0.2, B=0.3, C=0.5)
    post = _posterior(hyps, _obs("O", 4.0, {"A": "support", "B": "support"}))
    assert post == pytest.approx({"A": 0.8 / 2.5, "B": 1.2 / 2.5, "C": 0.5 / 2.5})
    post = _posterior(hyps, _obs("O", 4.0, {"A": "contradict"}))
    assert post["A"] == pytest.approx(0.05 / 0.85)
    marks = {"A": "support", "B": "contradict"}
    for nothing in (
        _obs("O", 1.0, marks),
        _obs("O", 4.0, marks, reliability=0.0),
        _obs("O", 4.0, dict.fromkeys("ABC", "support")),
    ):
        assert _posterior(hyps, nothing) == pytest.approx({"A": 0.2, "B": 0.3, "C": 0.5})


def test_swapping_the_sides_is_the_inverse_ratio():
    hyps = _hyps(A=0.2, B=0.3, C=0.5)
    ahead = _posterior(hyps, _obs("O", 5.0, {"A": "support", "B": "contradict"}))
    behind = _posterior(hyps, _obs("O", 0.2, {"A": "contradict", "B": "support"}))
    assert ahead == pytest.approx(behind)


def test_order_of_observations_does_not_matter():
    hyps = _hyps(A=0.2, B=0.3, C=0.5)
    rows = [
        _obs("O1", 3.0, {"A": "support", "B": "contradict"}),
        _obs("O2", 2.0, {"B": "support", "C": "contradict"}),
        _obs("O3", 5.0, {"A": "contradict"}),
    ]
    base = _posterior(hyps, *rows)
    for order in permutations(rows):
        assert _posterior(hyps, *order) == base


def test_only_the_strongest_observation_of_a_family_is_used_once():
    hyps = _hyps(A=0.5, B=0.5)
    marks = {"A": "support", "B": "contradict"}
    strong = _obs("O1", 4.0, marks, family="price")
    weak = _obs("O2", 3.0, marks, family="price")
    assert _posterior(hyps, weak, strong)["A"] == pytest.approx(0.8)


def test_a_side_that_sets_the_observation_aside_as_contested_does_not_count():
    # A has equally strong evidence both ways in this family, so it uses none.
    # O1 is then used by B alone, at its plain inverse ratio.
    post, details, contested = _score(
        _hyps(A=0.2, B=0.3, C=0.5),
        [
            _obs("O1", 4.0, {"A": "support", "B": "contradict"}, family="price"),
            _obs("O2", 4.0, {"A": "contradict"}, family="price"),
        ],
    )
    assert contested["A"] and not details["A"]
    assert [x["id"] for x in details["B"]] == ["O1"]
    assert _odds(post["B"]) == pytest.approx(_odds(0.3) / 4.0)


def test_family_removal_and_value_of_information_use_the_same_rule():
    marks = {"A": "support", "B": "contradict"}
    doc = {
        "hypotheses": {"hypotheses": _hyps(A=0.5, B=0.5)},
        "evidence": {
            "observations": [
                _obs("O1", 3.0, marks, family="price"),
                _obs("O2", 2.0, marks, family="macro"),
                _obs("O3", 4.0, marks, family="options", observed=False),
            ]
        },
    }
    result = apply(doc)["bayes"]
    assert result["method"] == "family_capped_likelihood_v2"
    assert result["hypotheses"]["A"]["posterior"] == pytest.approx(6 / 7, abs=1e-4)
    assert {
        x["remove_family"]: x["winner_posterior_without_family"]
        for x in result["counterfactuals"]
    } == {"price": pytest.approx(2 / 3, abs=1e-4), "macro": 0.75}
    # Seeing O3 would take the odds from 6 to 24.
    assert result["value_of_information"][0]["max_belief_shift"] == pytest.approx(
        24 / 25 - 6 / 7, abs=1e-4
    )


def test_election_case_of_5_november_2026():
    # Marks, ratios and reliabilities of the saved case under
    # research/runs/2026-11-05/election_spillover. It was stored as 0.6521,
    # weakly_supported, when three of its four observations were used twice.
    rows = [
        (2.5, 0.85, ("support", "contradict", "support", "support")),
        (2.0, 0.80, ("contradict", "contradict", "support", "support")),
        (1.8, 0.70, ("support", "contradict", "contradict", "support")),
        (1.7, 0.80, ("unknown", "support", "unknown", "support")),
    ]
    ids = ("H1", "H2", "H3", "H4")
    doc = {
        "hypotheses": {"hypotheses": _hyps(**dict.fromkeys(ids, 0.25))},
        "evidence": {
            "observations": [
                _obs(f"O{i}", lr, dict(zip(ids, marks, strict=True)), reliability=rel)
                for i, (lr, rel, marks) in enumerate(rows)
            ]
        },
    }
    result = apply(doc)["bayes"]
    assert {h: x["posterior"] for h, x in result["hypotheses"].items()} == {
        "H1": 0.1894,
        "H2": 0.0881,
        "H3": 0.2185,
        "H4": 0.5041,
    }
    assert result["winner"] == "H4"
    assert result["hypotheses"]["H4"]["status"] == "inconclusive"
