"""Paper execution clock parsers preserve UTC authority and reject sub-microseconds."""
from datetime import UTC, datetime

import pytest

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


@pytest.mark.parametrize(
    "parser",
    [bar_clock, ledger_clock, bridge_clock, fill_clock],
    ids=["bar-source-window", "paper-ledger", "paper-fill-bridge", "paper-fill-model"],
)
def test_paper_clock_parsers_preserve_aware_iso_contract(parser):
    for value in (VALID_Z, VALID_UTC, VALID_OFFSET):
        assert parser(value) == EXPECTED
    for value in BAD_CLOCKS:
        with pytest.raises(ValueError):
            parser(value)
    with pytest.raises(ValueError, match="precision"):
        parser(SUBMICROSECOND)
