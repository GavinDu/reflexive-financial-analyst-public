"""Direct Python CI metadata boundary must not trust overriding container/string methods.

These are deliberately synthetic in-process values, not claims about the
actual GitHub JSON API or signed runner logs.
"""
from copy import deepcopy

import pytest

from rfa.ci_job_evidence import JOBS, inspect_exact_head_ci

HEAD = "a" * 40


def _good():
    run = {"id": 1, "run_attempt": 1, "head_sha": HEAD,
           "status": "completed", "conclusion": "success"}
    jobs = []
    for i, (name, action_names) in enumerate(JOBS.items(), 1):
        jobs.append({
            "name": name, "head_sha": HEAD, "run_id": 1, "run_attempt": 1,
            "runner_name": f"github-runner-{i}", "runner_id": i,
            "status": "completed", "conclusion": "success",
            "steps": [{"name": n, "status": "completed", "conclusion": "success"}
                      for n in ("Run actions/checkout@v6",
                                "Run actions/setup-python@v7", *action_names)],
        })
    return run, {"jobs": jobs, "total_count": len(jobs)}


class MaskedDict(dict):
    def __init__(self, raw, trusted):
        super().__init__(raw)
        self.trusted = trusted

    def get(self, key, default=None):
        return self.trusted.get(key, default)


class MaskedSteps(list):
    def __init__(self, raw, trusted):
        super().__init__(raw)
        self.trusted = trusted

    def __iter__(self):
        return iter(self.trusted)

    def __len__(self):
        return len(self.trusted)


class SpoofStr(str):
    def __eq__(self, other):
        return True

    def __ne__(self, other):
        return False


@pytest.mark.parametrize("location", ["run", "jobs_payload"])
def test_outer_dict_subclass_get_cannot_erase_invalid_raw_evidence(location):
    run, payload = _good()
    if location == "run":
        bad = dict(run, status="queued", conclusion="failure", head_sha="b" * 40)
        run = MaskedDict(bad, run)
    else:
        payload = MaskedDict({"jobs": [], "total_count": 0}, payload)
    with pytest.raises(ValueError, match="plain|builtin|mapping|dict"):
        inspect_exact_head_ci(run, payload, expected_head_sha=HEAD)


@pytest.mark.parametrize("field, bad_value", [
    ("head_sha", "b" * 40), ("status", "queued"), ("conclusion", "failure"),
])
def test_job_dict_subclass_cannot_rewrite_actual_job_evidence(field, bad_value):
    run, payload = _good()
    good_job = payload["jobs"][0]
    payload["jobs"][0] = MaskedDict(dict(good_job, **{field: bad_value}), good_job)
    result = inspect_exact_head_ci(run, payload, expected_head_sha=HEAD)
    assert result["recorded_ci_execution_metadata_complete"] is False
    assert "invalid_actions_job_inventory" in result["reason_codes"]


def test_steps_list_subclass_cannot_produce_virtual_completed_steps():
    run, payload = _good()
    good = payload["jobs"][0]["steps"]
    payload["jobs"][0]["steps"] = MaskedSteps([], good)
    result = inspect_exact_head_ci(run, payload, expected_head_sha=HEAD)
    assert result["recorded_ci_execution_metadata_complete"] is False
    assert "no_executed_steps:Full original pytest suite (warnings are errors)" in result["reason_codes"]


@pytest.mark.parametrize("field, bad_value", [("status", "queued"), ("conclusion", "cancelled")])
def test_step_dict_subclass_cannot_forge_success(field, bad_value):
    run, payload = _good()
    good_step = payload["jobs"][0]["steps"][0]
    payload["jobs"][0]["steps"][0] = MaskedDict(dict(good_step, **{field: bad_value}), good_step)
    result = inspect_exact_head_ci(run, payload, expected_head_sha=HEAD)
    assert result["recorded_ci_execution_metadata_complete"] is False
    assert "malformed_step:Full original pytest suite (warnings are errors)" in result["reason_codes"]


@pytest.mark.parametrize("field", ["head_sha", "status", "conclusion"])
def test_run_string_subclass_cannot_imitate_valid_metadata(field):
    run, payload = _good()
    run[field] = SpoofStr("b" * 40 if field == "head_sha" else "failure")
    result = inspect_exact_head_ci(run, payload, expected_head_sha=HEAD)
    assert result["recorded_ci_execution_metadata_complete"] is False
    assert "invalid_or_unfinished_exact_head_run" in result["reason_codes"]


@pytest.mark.parametrize("field", ["head_sha", "status", "conclusion"])
def test_job_string_subclass_cannot_imitate_valid_metadata(field):
    run, payload = _good()
    payload["jobs"][0][field] = SpoofStr("b" * 40 if field == "head_sha" else "failure")
    result = inspect_exact_head_ci(run, payload, expected_head_sha=HEAD)
    assert result["recorded_ci_execution_metadata_complete"] is False
    assert "job_run_head_or_result_mismatch:Full original pytest suite (warnings are errors)" in result["reason_codes"]


@pytest.mark.parametrize("field", ["status", "conclusion"])
def test_step_string_subclass_cannot_imitate_completed_success(field):
    run, payload = _good()
    payload["jobs"][0]["steps"][0][field] = SpoofStr("failure")
    result = inspect_exact_head_ci(run, payload, expected_head_sha=HEAD)
    assert result["recorded_ci_execution_metadata_complete"] is False
    assert "recorded_unfinished_or_non_successful_step:Full original pytest suite (warnings are errors)" in result["reason_codes"]


def test_valid_plain_input_still_claims_metadata_only():
    run, payload = _good()
    before = deepcopy((run, payload))
    result = inspect_exact_head_ci(run, payload, expected_head_sha=HEAD)
    assert result["recorded_ci_execution_metadata_complete"] is True
    assert all(result[k] is False for k in (
        "full_pytest_log_attested", "ruff_log_attested", "source_pit_attested",
        "broker_execution_allowed", "promotion_authorized",
        "nautilus_trader_2_0_0rc10_installed_attested",
        "vectorbt_1_2_1_installed_attested",
    ))
    assert (run, payload) == before


def test_builtin_invalid_record_still_fails_closed():
    run, payload = _good()
    payload["jobs"][1]["steps"][0]["conclusion"] = "cancelled"
    result = inspect_exact_head_ci(run, payload, expected_head_sha=HEAD)
    assert result["recorded_ci_execution_metadata_complete"] is False
    assert "recorded_unfinished_or_non_successful_step:Native VectorBT 1.2.1" in result["reason_codes"]
