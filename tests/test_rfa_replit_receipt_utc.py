"""Regression coverage for UTC-only receipt timestamp validation."""
from datetime import UTC, datetime

import pytest

from scripts.rfa_replit_receipt_gate import _utc


@pytest.mark.parametrize("value", [
    "2026-11-25T22:00:00Z", "2026-11-25T22:00:00+00:00",
    "2026-11-25T22:00:00-00:00",
])
def test_utc_values_keep_the_same_instant(value):
    assert _utc(value) == datetime(2026, 11, 25, 22, tzinfo=UTC)


@pytest.mark.parametrize("value", [
    "2026-11-25T22:00:00", "2026-11-25T22:00:00-05:00",
    "2026-11-25T22:00:00+01:00", "bad", None, True, 0,
])
def test_non_utc_or_malformed_values_remain_rejected(value):
    assert _utc(value) is None


@pytest.mark.parametrize("value", [
    "2026-11-25Z22:00:00Z", "2026-11-25Z22:00:00+00:00",
    "20261125Z220000Z", "2026-W48-3Z22:00:00Z",
    "2026-11-25T22:00:00ZZ",
])
def test_embedded_z_is_not_a_utc_designator(value):
    assert _utc(value) is None


@pytest.mark.parametrize("value", [
    "2026-11-25T22:00:00-00:00:00.000001",
    "2026-11-25T22:00:00+00:00:00.5",
    "2026-11-25T22:00:00.000000001Z",
])
def test_receipt_does_not_round_unsupported_precision(value):
    assert _utc(value) is None
