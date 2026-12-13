"""#675: reject reordered or forged CI required-step evidence."""
from copy import deepcopy

import pytest

from rfa.ci_step_order import required_steps_in_order

REQUIRED = (
    "run actions/checkout@v6", "run actions/setup-python@v7",
    "verify exact supported python interpreter", "install pinned event engine",
    "verify pinned nautilustrader is actually installed",
    "run actual native and adversarial clock tests",
)


def steps(names=REQUIRED):
    return [{"name": name, "status": "completed", "conclusion": "success"}
            for name in names]


def test_actual_workflow_order_is_allowed():
    assert required_steps_in_order(steps(), REQUIRED)


def test_extra_complete_step_may_be_between_required_steps():
    value = steps()
    value.insert(3, {"name": "cache dependencies", "status": "completed",
                     "conclusion": "skipped"})
    assert required_steps_in_order(value, REQUIRED)


@pytest.mark.parametrize("swap", [(0, 1), (0, 3), (1, 2), (2, 3), (3, 4), (4, 5)])
def test_reordered_required_stages_never_attest(swap):
    value = steps()
    a, b = swap
    value[a], value[b] = value[b], value[a]
    assert not required_steps_in_order(value, REQUIRED)


def test_missing_required_test_stage_never_attests():
    assert not required_steps_in_order(steps(REQUIRED[:-1]), REQUIRED)


def test_duplicate_required_stage_never_attests():
    value = steps()
    value.insert(2, deepcopy(value[0]))
    assert not required_steps_in_order(value, REQUIRED)


@pytest.mark.parametrize("invalid", [None, 123, True, ["checkout"], {}])
def test_untyped_reported_step_name_never_attests(invalid):
    value = steps()
    value[0]["name"] = invalid
    assert not required_steps_in_order(value, REQUIRED)


def test_original_steps_are_not_mutated():
    value = steps()
    before = deepcopy(value)
    assert required_steps_in_order(value, REQUIRED)
    assert value == before


def test_original_ignored_optional_step_is_not_a_required_step():
    value = steps()
    value.append({"name": "publish notes", "status": "completed",
                  "conclusion": "skipped"})
    assert required_steps_in_order(value, REQUIRED)


def test_reject_non_plain_step_records_and_name_subclasses():
    value = steps()
    class BadDict(dict):
        pass
    value[0] = BadDict(value[0])
    assert not required_steps_in_order(value, REQUIRED)
    value = steps()
    class BadStr(str):
        pass
    value[0]["name"] = BadStr(value[0]["name"])
    assert not required_steps_in_order(value, REQUIRED)


def test_reject_extra_duplicate_optional_stage():
    value = steps()
    value += [{"name": "extra", "status": "completed", "conclusion": "success"},
              {"name": "EXTRA", "status": "completed", "conclusion": "success"}]
    assert not required_steps_in_order(value, REQUIRED)


def test_reject_non_tuple_required_names():
    assert not required_steps_in_order(steps(), list(REQUIRED))


def test_excessive_step_inventory_fails_closed():
    value = steps()
    value += [{"name": f"extra-{i}"} for i in range(513)]
    assert not required_steps_in_order(value, REQUIRED)


def test_excessive_required_contract_fails_closed():
    assert not required_steps_in_order(steps(), tuple(
        f"stage-{i}" for i in range(33)))
