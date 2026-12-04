"""Reference mark barriers and sparse next-observed-session intent, no native fills."""
from dataclasses import FrozenInstanceError, replace
from datetime import UTC, datetime, timedelta

import pytest

from reflexive.research.execution_schedule import CloseMark, build_reference_schedule


def fixture():
    sessions = tuple(datetime(2026, 11, day, 21, tzinfo=UTC) for day in (6, 9, 10, 12, 13))
    prices = [(100, 200), (200, 400), (300, 500), (400, 600), (800, 900)]
    marks = tuple(CloseMark(s, symbol, p) for s, row in zip(sessions, prices, strict=True)
                  for symbol, p in zip(("SPY", "GLD"), row, strict=True))
    return {
        "sessions": sessions, "symbols": ("SPY", "GLD"), "marks": marks,
        "targets_ppm": {sessions[0]: {"SPY": 1_000_000, "GLD": 0},
                        sessions[2]: {"SPY": 0, "GLD": 1_000_000},
                        sessions[4]: {"SPY": 1_000_000, "GLD": 0}},
        "starting_cash_cents": 10000, "cost_bps": 0, "reserved_cash_cents": 1000,
    }


def test_next_observed_close_only_and_drift_without_daily_rebalancing():
    args = fixture()
    out = build_reference_schedule(**args)
    first, bought, drifted, rotated, last = out.sessions
    assert first.plan is None and first.nav_cents == 10000
    assert bought.decision_session == first.session
    assert bought.shares == (("GLD", 0), ("SPY", 45))
    assert bought.cash_cents == 1000
    assert bought.nav_cents == 10000  # no return from the decision-to-fill move
    assert drifted.plan is None and drifted.nav_cents == 14500
    assert drifted.shares == bought.shares
    assert rotated.decision_session == drifted.session
    assert [(o.symbol, o.signed_quantity) for o in rotated.plan.orders] == [("SPY", -45), ("GLD", 30)]
    assert rotated.nav_cents == 19000 and rotated.cash_cents == 1000
    assert last.plan is None and last.nav_cents == 28000
    assert out.unexecuted_final_target_session == last.session
    assert not out.source_truth_attested and not out.parity_certified
    assert not out.broker_execution_allowed and not out.settlement_attested


def test_in_session_arrival_and_input_symbol_order_do_not_change_intents():
    args = fixture()
    expected = build_reference_schedule(**args)
    args["marks"] = tuple(m for i in range(0, len(args["marks"]), 2)
                          for m in reversed(args["marks"][i:i + 2]))
    args["symbols"] = tuple(reversed(args["symbols"]))
    assert build_reference_schedule(**args) == expected


def test_future_price_change_does_not_rewrite_mature_prefix():
    args = fixture()
    expected = build_reference_schedule(**args)
    args["marks"] = (*args["marks"][:-1], replace(args["marks"][-1], price_cents=2000))
    changed = build_reference_schedule(**args)
    assert changed.sessions[:-1] == expected.sessions[:-1]
    assert changed.sessions[-1].nav_cents != expected.sessions[-1].nav_cents


def test_consecutive_targets_execute_once_each_at_next_observed_close():
    args = fixture()
    args["targets_ppm"][args["sessions"][1]] = {"SPY": 0, "GLD": 0}
    out = build_reference_schedule(**args)
    assert out.sessions[2].decision_session == args["sessions"][1]
    assert out.sessions[2].shares == (("GLD", 0), ("SPY", 0))
    assert out.sessions[2].cash_cents == 14500
    assert out.sessions[3].decision_session == args["sessions"][2]


def test_fees_and_reserve_carried_forward_exactly():
    args = fixture()
    args["cost_bps"] = 5
    out = build_reference_schedule(**args)
    before = args["starting_cash_cents"]
    for row in out.sessions:
        if row.plan:
            assert row.plan.opening_cash_cents == before
            assert row.nav_cents == row.plan.opening_nav_cents - row.plan.total_fee_cents
        assert row.cash_cents >= 1000
        assert row.nav_cents == row.cash_cents + sum(dict(row.marks_cents)[s] * q for s, q in row.shares)
        before = row.cash_cents


@pytest.mark.parametrize("change", ["missing", "extra", "duplicate", "wrong_symbol", "cross_session", "reversed_sessions", "zero", "float", "bool", "naive"])
def test_invalid_stream_cannot_create_plan(change):
    args = fixture()
    marks = list(args["marks"])
    if change == "missing":
        marks.pop(1)
    elif change == "extra":
        marks.append(marks[0])
    elif change == "duplicate":
        marks[1] = marks[0]
    elif change == "wrong_symbol":
        marks[1] = replace(marks[1], symbol="QQQ")
    elif change == "cross_session":
        marks[1] = replace(marks[1], session=args["sessions"][1])
    elif change == "reversed_sessions":
        marks[:4] = marks[2:4] + marks[:2]
    elif change == "zero":
        marks[1] = replace(marks[1], price_cents=0)
    elif change == "float":
        marks[1] = replace(marks[1], price_cents=200.)
    elif change == "bool":
        marks[1] = replace(marks[1], price_cents=True)
    else:
        marks[1] = replace(marks[1], session=marks[1].session.replace(tzinfo=None))
    args["marks"] = tuple(marks)
    with pytest.raises(ValueError, match="mark"):
        build_reference_schedule(**args)


@pytest.mark.parametrize("change", ["duplicate", "same_day", "unsorted", "naive", "short"])
def test_calendar_requires_exact_ordered_one_utc_session_per_day(change):
    args = fixture()
    s = list(args["sessions"])
    if change == "duplicate":
        s[1] = s[0]
    elif change == "same_day":
        s[1] = s[0] + timedelta(hours=1)
    elif change == "unsorted":
        s[1], s[0] = s[0], s[1]
    elif change == "naive":
        s[1] = s[1].replace(tzinfo=None)
    else:
        s = s[:1]
    args["sessions"] = tuple(s)
    with pytest.raises(ValueError, match="source sessions"):
        build_reference_schedule(**args)


@pytest.mark.parametrize("change", ["off_calendar", "missing_symbol", "overweight", "float", "bool", "negative", "naive"])
def test_even_unexecuted_final_target_is_validated(change):
    args = fixture()
    final = args["sessions"][-1]
    weights = args["targets_ppm"][final]
    if change == "off_calendar":
        args["targets_ppm"][final + timedelta(days=1)] = weights
    elif change == "missing_symbol":
        del weights["GLD"]
    elif change == "overweight":
        weights["GLD"] = 1
    elif change == "float":
        weights["GLD"] = 0.
    elif change == "bool":
        weights["GLD"] = False
    elif change == "negative":
        weights["GLD"] = -1
    else:
        args["targets_ppm"][final.replace(tzinfo=None)] = weights
    with pytest.raises(ValueError, match="source target"):
        build_reference_schedule(**args)


@pytest.mark.parametrize("key,value", [("starting_cash_cents", True), ("starting_cash_cents", 0), ("cost_bps", 5.), ("reserved_cash_cents", 10001), ("symbols", ("SPY", "SPY")), ("symbols", ("CASH", "GLD"))])
def test_invalid_contract_inputs_are_rejected(key, value):
    args = fixture()
    args[key] = value
    with pytest.raises(ValueError, match="reference schedule"):
        build_reference_schedule(**args)


def test_reference_receipt_is_immutable_and_non_authorizing():
    args = fixture()
    out = build_reference_schedule(**args)
    args["targets_ppm"].clear()
    assert out.sessions[1].plan is not None
    with pytest.raises(FrozenInstanceError):
        out.sessions[1].cash_cents = 0
    with pytest.raises(TypeError):
        replace(out, parity_certified=True)


def test_no_targets_no_trade_and_no_phantom_return():
    args = fixture()
    args["targets_ppm"] = {}
    out = build_reference_schedule(**args)
    assert all(row.plan is None and row.nav_cents == 10000 for row in out.sessions)
    assert out.unexecuted_final_target_session is None
