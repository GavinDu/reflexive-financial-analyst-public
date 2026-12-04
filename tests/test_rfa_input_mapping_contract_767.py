"""Preserve research input validation and public exception contracts."""
from __future__ import annotations

import io
from copy import deepcopy

import pytest

from rfa.io import load_json_object
from rfa.scenarios import apply


@pytest.mark.parametrize("source", ["[]", "null", "true", "7", '"text"'])
def test_json_ingress_non_object_remains_value_error(source):
    with pytest.raises(ValueError, match="RFA input must be one JSON object") as error:
        load_json_object(source)
    assert type(error.value) is ValueError


def test_binary_stream_remains_value_error():
    with pytest.raises(ValueError, match="RFA JSON document must be UTF-8 text") as error:
        load_json_object(io.BytesIO(b"{}"))
    assert type(error.value) is ValueError


@pytest.mark.parametrize("field", ["policy", "market", "scenarios"])
def test_scenario_source_non_mapping_remains_value_error(field):
    doc = {field: ["malformed"]}
    before = deepcopy(doc)
    with pytest.raises(ValueError, match="scenario source and policy must be mappings") as error:
        apply(doc, assets=["SPY"])
    assert type(error.value) is ValueError
    assert doc == before


def test_scenario_stress_non_mapping_remains_value_error():
    with pytest.raises(ValueError, match="scenario stress policy must be a mapping") as error:
        apply({"policy": {"allocation": ["malformed"]}}, assets=["SPY"])
    assert type(error.value) is ValueError


def test_scenario_root_non_mapping_remains_type_error():
    with pytest.raises(TypeError, match="scenario research requires a document mapping"):
        apply([], assets=["SPY"])


def test_valid_ingress_and_scenarios_are_non_authorizing():
    doc = load_json_object('{"market":{"returns":[[0.01,0.0]]}}')
    original = deepcopy(doc)
    result = apply(doc, assets=["SPY", "CASH"])
    assert result["scenarios"]["returns"] == [[0.01, 0.0], [-0.1, 0.0], [-0.05, 0.0]]
    assert result["scenarios"]["broker_execution_allowed"] is False
    assert result["scenarios"]["historical_source_first_known_attested"] is False
    assert doc == original
