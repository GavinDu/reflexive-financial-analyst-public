"""Paper execution clock parsers preserve UTC authority and reject sub-microseconds."""
from datetime import UTC, datetime
from pathlib import Path

import pytest

from reflexive.research._clock_precision import require_microsecond_clock
from reflexive.research.paper_bar_source_windows import _clock as bar_clock
from reflexive.research.paper_event_ledger import _utc as ledger_clock
from reflexive.research.paper_fill_event_bridge import _utc as bridge_clock
from reflexive.research.paper_fills import _utc as fill_clock

VALID_Z = "2026-12-02T12:34:56.123456Z"
VALID_UTC = "2026-12-02T12:34:56.123456+00:00"
VALID_OFFSET = "2026-12-02T07:34:56.123456-05:00"
EXPECTED = datetime(2026, 12, 2, 12, 34, 56, 123456, tzinfo=UTC)
SUBMICROSECOND = "2026-12-02T12:34:56.123456789Z"
BAD_CLOCKS = (
    "2026-12-02T12:34:56",
    "2026-12-02Z12:34:56",
    "2026-12-02Z12:34:56+00:00",
    "2026-12-02Z12:34:56Z",
)
PARSERS = [
    (bar_clock, "reflexive/research/paper_bar_source_windows.py"),
    (ledger_clock, "reflexive/research/paper_event_ledger.py"),
    (bridge_clock, "reflexive/research/paper_fill_event_bridge.py"),
    (fill_clock, "reflexive/research/paper_fills.py"),
]


@pytest.mark.parametrize(
    "parser,relative_path",
    PARSERS,
    ids=["bar-source-window", "paper-ledger", "paper-fill-bridge", "paper-fill-model"],
)
def test_paper_clock_parsers_preserve_aware_iso_contract(parser, relative_path):
    expected_path = Path(__file__).resolve().parents[1] / relative_path
    assert Path(parser.__code__.co_filename).resolve() == expected_path
    assert parser.__globals__["require_microsecond_clock"] is require_microsecond_clock
    assert "require_microsecond_clock" in parser.__code__.co_names
    with pytest.raises(ValueError, match="precision"):
        require_microsecond_clock(SUBMICROSECOND)
    for value in (VALID_Z, VALID_UTC, VALID_OFFSET):
        assert parser(value) == EXPECTED
    for value in BAD_CLOCKS:
        with pytest.raises(ValueError):
            parser(value)
    with pytest.raises(ValueError, match="precision"):
        parser(SUBMICROSECOND)
