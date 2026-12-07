"""Synthetic report coverage regression; no native engine execution."""

import pandas as pd
import pytest

from reflexive.research.nautilus_report_coverage import (
    _require_report_frames,
    require_execution_coverage,
)


def report(*ids):
    return pd.DataFrame({"evidence": [1] * len(ids)}, index=list(ids))


def test_explicit_empty_reports_are_required_for_no_trade_run():
    require_execution_coverage(report(), report(), 0)


@pytest.mark.parametrize(
    "orders,executions",
    [
        (None, report()),
        (report(), None),
        (None, None),
        (report(), report("unexpected")),
        (report("unexpected"), report()),
        (report(), pd.DataFrame(index=["hidden"])),
        ([], report()),
        (report(), []),
    ],
)
def test_zero_orders_cannot_hide_missing_or_orphan_execution_evidence(
    orders, executions
):
    with pytest.raises(RuntimeError, match="reports must both|count does not match"):
        require_execution_coverage(orders, executions, 0)


def test_final_order_and_execution_ids_need_not_share_report_order():
    require_execution_coverage(report("a", "b"), report("b", "a"), 2)


@pytest.mark.parametrize(
    "orders,executions",
    [
        (report("a", "b"), report("a")),
        (report("a", "b"), report("a", "c")),
        (report("a", "a"), report("a", "a")),
        (report("a", "b"), report("a", "a")),
        (report("a", None), report("a", None)),
    ],
)
def test_mismatched_or_duplicate_execution_receipts_are_rejected(orders, executions):
    with pytest.raises(RuntimeError, match="count does not match|one-to-one"):
        require_execution_coverage(orders, executions, 2)


def test_private_report_type_guard_and_public_runtime_contract():
    with pytest.raises(TypeError, match="reports must both"):
        _require_report_frames(None, report())
    with pytest.raises(RuntimeError, match="reports must both") as caught:
        require_execution_coverage(None, report(), 0)
    assert isinstance(caught.value.__cause__, TypeError)
    with pytest.raises(RuntimeError, match="count does not match") as count_error:
        require_execution_coverage(report(), report("unexpected"), 0)
    assert count_error.value.__cause__ is None
