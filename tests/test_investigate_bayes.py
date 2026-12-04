"""Tests for pgmpy-based Bayesian causal graph evaluation."""
import pytest

pgmpy = pytest.importorskip("pgmpy")

from reflexive.bayes.investigate import bayes as bayes_mod
from reflexive.bayes.investigate.demo import build_demo
from reflexive.bayes.investigate.store import Store


def _case():
    s = Store(":memory:")
    cid = build_demo(s)
    return s, cid


def test_bn_builds_and_validates():
    s, cid = _case()
    model, info = bayes_mod.to_bayesian_network(s, cid)
    assert model.check_model()
    assert set(info["hypotheses"]) == {"HYP-001", "HYP-002"}
    assert "OBS-001" in info["variables"]
    assert "ISS-001" not in info["variables"]  # issue excluded by design
    s.close()


def test_belief_updates_with_evidence():
    s, cid = _case()
    base = bayes_mod.belief_state(s, cid, {})
    p0 = base["hypotheses"]["HYP-001"]["prior"]
    assert 0.0 < p0 < 1.0

    # strong supporting evidence raises belief in wash trading
    up = bayes_mod.belief_state(
        s, cid, {"OBS-001": True, "OBS-002": True})
    assert up["hypotheses"]["HYP-001"]["posterior"] > p0

    # adding the contradicting market-maker evidence lowers it again
    down = bayes_mod.belief_state(
        s, cid, {"OBS-001": True, "OBS-002": True, "OBS-004": True})
    assert (down["hypotheses"]["HYP-001"]["posterior"]
            < up["hypotheses"]["HYP-001"]["posterior"])

    # belief snapshots recorded: 2 hyps x 3 calls
    snaps = s.list_belief_snapshots(cid)
    assert len(snaps) == 6
    assert snaps[0]["hypothesis_id"] in ("HYP-001", "HYP-002")
    s.close()


def test_counterfactual_differs_from_observation():
    s, cid = _case()
    obs = bayes_mod.belief_state(s, cid, {"OBS-001": True})
    cf = bayes_mod.counterfactual(s, cid, {}, {"OBS-001": False})
    # intervening to remove the evidence is not the same as observing it
    assert (cf["hypotheses"]["HYP-001"]
            != obs["hypotheses"]["HYP-001"]["posterior"])
    # do(OBS-001=false) should push belief below the no-evidence prior
    base = bayes_mod.belief_state(s, cid, {})
    assert (cf["hypotheses"]["HYP-001"]
            < base["hypotheses"]["HYP-001"]["prior"])
    s.close()


def test_value_of_information_ranks_contradictor():
    s, cid = _case()
    voi = bayes_mod.value_of_information(s, cid, {"OBS-001": True})
    assert voi, "expected ranked candidates"
    names = [v["variable"] for v in voi]
    # the contradicting market-maker observation should be high-VOI:
    # it can swing the wash-trading hypothesis most
    assert "OBS-004" in names
    assert all(0.0 <= v["max_shift"] <= 1.0 for v in voi)
    s.close()


def test_unknown_observation_key_raises():
    s, cid = _case()
    with pytest.raises(KeyError):
        bayes_mod.belief_state(s, cid, {"NOPE-999": True})
    s.close()
