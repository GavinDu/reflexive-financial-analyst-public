"""#767: preserve clock identity at modeled datetime boundaries."""
from datetime import UTC, datetime

import pytest

from reflexive.research._clock_precision import require_microsecond_clock


@pytest.mark.parametrize("offset", [
    "-00:00:00.000001", "+00:00:00.5", "-000000,000001",
    "+00:01:00.5", "+000100,5", "+00:00.5", "+00.5",
])
def test_fractional_offsets_are_rejected(offset):
    with pytest.raises(ValueError, match="offset precision"):
        require_microsecond_clock("2026-11-06T14:02:00" + offset)


@pytest.mark.parametrize("clock", [
    "2026-11-06T14:02:00.000001Z", "2026-11-06T10:02:00.000001-04:00",
    "2026-11-06T14:02:00,000001+00:00", "2026-11-06T14:02:00.000001+0000",
])
def test_valid_wall_clock_microseconds_preserved(clock):
    require_microsecond_clock(clock)
    assert datetime.fromisoformat(clock).astimezone(UTC) == datetime(
        2026, 11, 6, 14, 2, 0, 1, tzinfo=UTC)


def test_submicrosecond_wall_clock_remains_rejected():
    with pytest.raises(ValueError, match="precision"):
        require_microsecond_clock("2026-11-06T14:02:00.000000001Z")
