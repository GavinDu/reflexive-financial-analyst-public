"""Source-governed clock parsers reject ``Z`` used as a date/time separator.

``datetime.fromisoformat`` accepts any single separator character, so
``2026-12-02Z12:34:56+00:00`` would otherwise parse as an aware instant.
A trailing ``Z`` remains the only accepted UTC designator.
"""

from datetime import UTC, datetime
from hashlib import sha256

import pytest

from data_loader.consumed_panels import read_consumed_eod_csv
from data_loader.market_calendar import _instant

EXPECTED = datetime(2026, 12, 2, 12, 34, 56, tzinfo=UTC)
EMBEDDED_Z = ("2026-12-02Z12:34:56+00:00", "2026-12-02Z12:34:56Z")


@pytest.mark.parametrize("value", EMBEDDED_Z)
def test_market_calendar_instant_rejects_embedded_z(value):
    with pytest.raises(ValueError, match="embedded Z"):
        _instant(value)


def test_market_calendar_instant_keeps_trailing_z_and_offsets():
    assert _instant("2026-12-02T12:34:56Z") == EXPECTED
    assert _instant("2026-12-02T07:34:56-05:00") == EXPECTED


@pytest.mark.parametrize("value", EMBEDDED_Z)
def test_consumed_eod_csv_rejects_embedded_z(tmp_path, value):
    path = tmp_path / "targets.csv"
    raw = f"asof,SPY\n{value},0.5\n".encode()
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="embedded Z"):
        read_consumed_eod_csv(
            path, role="targets", expected_sha256=sha256(raw).hexdigest(),
        )


def test_consumed_eod_csv_keeps_trailing_z(tmp_path):
    path = tmp_path / "targets.csv"
    raw = b"asof,SPY\n2026-12-02T12:34:56Z,0.5\n"
    path.write_bytes(raw)
    frame, _ = read_consumed_eod_csv(
        path, role="targets", expected_sha256=sha256(raw).hexdigest(),
    )
    assert frame.index[0] == EXPECTED
