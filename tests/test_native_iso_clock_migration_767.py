"""Native ISO parsing must not broaden research or execution clock authority."""

from datetime import UTC, datetime
from hashlib import sha256
from importlib import import_module

import pytest

from data_loader.consumed_panels import read_consumed_eod_csv
from reflexive.research.governed_run_identity import _utc as governed_utc
from reflexive.research.hidden.walkforward_replay import _observed_utc_prices
from rfa.question import _decision_clock

VALID_Z = "2026-12-02T12:34:56.123456Z"
VALID_UTC = "2026-12-02T12:34:56.123456+00:00"
VALID_OFFSET = "2026-12-02T07:34:56.123456-05:00"
EXPECTED = datetime(2026, 12, 2, 12, 34, 56, 123456, tzinfo=UTC)
BAD_CLOCKS = (
    "2026-12-02T12:34:56",
    "2026-12-02Z12:34:56",
    "2026-12-02Z12:34:56+00:00",
    "2026-12-02Z12:34:56Z",
)
SUBMICROSECOND = "2026-12-02T12:34:56.123456789Z"


@pytest.mark.parametrize(("module_name", "function_name", "strict_precision"), [
    ("data_loader.market_calendar", "_instant", False),
    ("reflexive.platform.jobs.anomaly_scan", "_strict_utc", False),
    ("reflexive.research.final_target_risk", "_time", True),
    ("reflexive.research.independent_risk_guard", "_time", False),
    ("reflexive.research.local_replay", "_aware_iso", False),
    ("reflexive.research.paper_bar_source_windows", "_clock", True),
    ("reflexive.research.paper_event_ledger", "_utc", True),
    ("reflexive.research.paper_fill_event_bridge", "_utc", True),
    ("reflexive.research.paper_next_quote_preflight", "_utc", True),
    ("reflexive.research.regime_experiment", "_clock", False),
    ("rfa.gate", "_time", False),
    ("rfa.orders", "_utc", False),
])
def test_native_clock_parsers_preserve_aware_contract(
    module_name, function_name, strict_precision,
):
    parser = getattr(import_module(module_name), function_name)
    for value in (VALID_Z, VALID_UTC, VALID_OFFSET):
        assert parser(value) == EXPECTED
    if module_name == "reflexive.research.local_replay":
        assert parser(VALID_OFFSET).isoformat() == VALID_OFFSET
    else:
        assert parser(VALID_OFFSET).isoformat() == VALID_UTC
    for value in BAD_CLOCKS:
        with pytest.raises(ValueError):
            parser(value)
    if strict_precision:
        with pytest.raises(ValueError, match="precision"):
            parser(SUBMICROSECOND)


def test_governed_clock_canonical_identity_and_precision():
    for value in (VALID_Z, VALID_UTC, VALID_OFFSET):
        assert governed_utc(value, "asof") == VALID_UTC
    for value in BAD_CLOCKS:
        with pytest.raises(ValueError):
            governed_utc(value, "asof")
    with pytest.raises(ValueError, match="precision"):
        governed_utc(SUBMICROSECOND, "asof")


def test_question_clock_preserves_cutoff_and_rejects_embedded_z():
    assert _decision_clock({"asof": VALID_Z, "context": {"asof": VALID_OFFSET}}) == EXPECTED
    for value in BAD_CLOCKS:
        with pytest.raises(ValueError):
            _decision_clock({"asof": value})


def test_consumed_panel_clock_preserves_observation_digest(tmp_path):
    path = tmp_path / "targets.csv"
    receipts = []
    for value in (VALID_Z, VALID_UTC, VALID_OFFSET):
        raw = f"asof,SPY\n{value},0.5\n".encode()
        path.write_bytes(raw)
        frame, receipt = read_consumed_eod_csv(
            path, role="targets", expected_sha256=sha256(raw).hexdigest(),
        )
        assert frame.index[0] == EXPECTED
        assert receipt["source_sha256"] == sha256(raw).hexdigest()
        receipts.append(receipt["normalized_observations_sha256"])
    assert len(set(receipts)) == 1
    for value in BAD_CLOCKS:
        raw = f"asof,SPY\n{value},0.5\n".encode()
        path.write_bytes(raw)
        with pytest.raises(ValueError):
            read_consumed_eod_csv(
                path, role="targets", expected_sha256=sha256(raw).hexdigest(),
            )


def test_walkforward_source_requires_explicit_utc_and_no_embedded_z():
    for value in (VALID_Z, VALID_UTC):
        frame = _observed_utc_prices(f"timestamp,SPY\n{value},100\n".encode())
        assert frame.index[0] == EXPECTED
    for value in (*BAD_CLOCKS, VALID_OFFSET):
        with pytest.raises(ValueError):
            _observed_utc_prices(f"timestamp,SPY\n{value},100\n".encode())
