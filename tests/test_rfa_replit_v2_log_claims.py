"""Synthetic source/runtime log consistency regressions, not execution proof."""
import json

import pytest

from scripts.rfa_replit_v2_log_claims import runtime_claim_matches, source_claim_matches

HEAD, TREE = "a" * 40, "b" * 40
PINS = {"python": "3.13.5", "serial": 0, "nautilus_trader": "2.0.0rc9"}


def raw(value):
    return json.dumps(value).encode()


def source():
    state = {"head": HEAD, "tree": TREE, "clean": True, "tracked_blobs_verified": 957}
    return {"before": dict(state), "after": dict(state)}


def test_consistent_witnesses():
    assert source_claim_matches(raw(source()), HEAD, TREE)
    assert runtime_claim_matches(raw(PINS), PINS)


@pytest.mark.parametrize("field,value", [
    ("head", "c" * 40), ("tree", "c" * 40), ("clean", False), ("clean", 1),
    ("tracked_blobs_verified", 0), ("tracked_blobs_verified", True),
    ("tracked_blobs_verified", 957.0), ("tracked_blobs_verified", 958),
])
def test_wrong_source(field, value):
    data = source()
    data["after"][field] = value
    assert not source_claim_matches(raw(data), HEAD, TREE)


@pytest.mark.parametrize("value", [None, [], {}, {"before": {}}, b"not json", b"\xff"])
def test_malformed_source(value):
    assert not source_claim_matches(value if type(value) is bytes else raw(value), HEAD, TREE)


def test_duplicate_source_field():
    witness = raw(source()).replace(b'"clean": true', b'"clean": false, "clean": true')
    assert not source_claim_matches(witness, HEAD, TREE)


@pytest.mark.parametrize("override", [
    {"python": "3.13.6"}, {"serial": False}, {"serial": 0.0},
    {"nautilus_trader": "1.231.0"}, {"extra": True}, {"serial": float("nan")},
])
def test_wrong_runtime(override):
    assert not runtime_claim_matches(raw(PINS | override), PINS)


def test_duplicate_runtime_field():
    witness = raw(PINS).replace(b'"serial": 0', b'"serial": 1, "serial": 0')
    assert not runtime_claim_matches(witness, PINS)
