"""Approval policy, selection-bias statistics, paper screen and sandbox guard."""

from __future__ import annotations

import hashlib
from datetime import date

import numpy as np
import pytest

from reflexive.research.approvals import ApproverPolicy
from reflexive.research.papers.intake import IdeaSpec, PaperRef, screen_ideas
from reflexive.research.papers.sandbox import check_source, check_target
from reflexive.research.selection_bias import (
    deflated_sharpe_ratio,
    expected_max_sharpe,
    holm_adjust,
)


def test_automated_actor_cannot_approve():
    with pytest.raises(PermissionError):
        ApproverPolicy().check_reviewer("paper-pipeline")
    with pytest.raises(PermissionError):
        ApproverPolicy(approvers=frozenset({"Gavin"})).check_reviewer("Someone")
    ApproverPolicy(approvers=frozenset({"Gavin"})).check_reviewer("gavin")
    with pytest.raises(ValueError):
        ApproverPolicy(approvers=frozenset({"research"}))


def test_deflation_rises_with_trial_count():
    assert expected_max_sharpe(1, 0.01) == 0.0
    assert expected_max_sharpe(100, 0.01) > expected_max_sharpe(10, 0.01) > 0
    r = np.random.default_rng(0).normal(0.0005, 0.01, 756)
    one = deflated_sharpe_ratio(r, 1, 1 / 756)["dsr"]
    many = deflated_sharpe_ratio(r, 500, 1 / 756)["dsr"]
    assert many < one


def test_holm_adjust_order_and_bounds():
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def _idea(pid="2401.00001", published="2023-01-10T00:00:00+00:00", params=2):
    ref = PaperRef(
        source="arxiv", paper_id=pid, version="v1", title="t",
        published_at=published, retrieved_at="2026-12-01T00:00:00+00:00",
        sample_end="2022-12-31", content_sha256=hashlib.sha256(pid.encode()).hexdigest(),
    )
    return IdeaSpec(
        paper=ref, idea_summary=f"idea {pid}", method_kind="rule",
        required_datasets=("prices",), asset_universe=("SPY",),
        rebalance_days=21, free_parameters=params,
    )


def test_screen_gates_and_daily_cap():
    ideas = [_idea(f"2401.0000{i}") for i in range(5)]
    ideas.append(_idea("2612.00001", published="2026-11-01T00:00:00+00:00"))
    ideas.append(_idea("2401.00009", params=20))
    res = screen_ideas(ideas, asof=date(2026, 12, 13), available_datasets=["prices"])
    assert sum(r.selected for r in res) == 3
    by = {r.paper_key: r for r in res}
    assert "INSUFFICIENT_POST_PUBLICATION_HISTORY" in by["arxiv:2612.00001v1"].reasons
    assert "TOO_MANY_FREE_PARAMETERS" in by["arxiv:2401.00009v1"].reasons
    again = screen_ideas(ideas, asof=date(2026, 12, 13), available_datasets=["prices"])
    assert [r.selected for r in again] == [r.selected for r in res]


def test_sandbox_guard():
    assert check_target("reflexive.research.sandbox_candidates.ts_momentum.weights") == []
    assert check_target("reflexive.core.strategies.strategy_weekly_trend") == [
        "target_outside_sandbox_package"
    ]
    bad = "import os\nfrom reflexive.research.registry import Registry\nopen('x')\n"
    found = check_source(bad)
    assert "forbidden_import: os" in found
    assert "forbidden_import: reflexive.research.registry" in found
    assert "forbidden_call: open" in found
