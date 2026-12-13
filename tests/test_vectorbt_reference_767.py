"""Mocked native boundary with independent order replay, not native qualification."""
import sys
from datetime import UTC, datetime
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from reflexive.research import vectorbt_reference as adapter
from reflexive.research.execution_schedule import CloseMark


def inputs():
    sessions = tuple(datetime(2026, 11, d, 21, tzinfo=UTC) for d in (6, 9, 10, 12))
    return {
        "sessions": sessions, "symbols": ("SPY", "GLD"),
        "marks": tuple(CloseMark(t, s, p) for t, prices in zip(sessions, [(100, 200), (200, 400), (300, 500), (400, 600)], strict=True)
                       for s, p in zip(("SPY", "GLD"), prices, strict=True)),
        "targets_ppm": {sessions[0]: {"SPY": 1_000_000, "GLD": 0},
                        sessions[1]: {"SPY": 0, "GLD": 1_000_000}},
        "starting_cash_cents": 10000, "reserved_cash_cents": 1000, "cost_bps": 5,
    }


def install_mock(monkeypatch, corrupt=None):
    calls = []

    def from_orders(close, **kw):
        calls.append(kw)
        assert kw["size_type"] == "amount" and kw["direction"] == "longonly"
        assert kw["fees"] == 0 and kw["slippage"] == 0
        assert kw["allow_partial"] is False and kw["raise_reject"] is True
        assert kw["cash_sharing"] and kw["group_by"] and kw["size_granularity"] == 1
        balance = kw["init_cash"]
        held = np.zeros(len(close.columns))
        positions, cash, nav, records = [], [], [], []
        for i, seq in enumerate(kw["call_seq"]):
            assert sorted(seq) == list(range(len(held)))
            seen_buy = False
            for j in seq:
                q = kw["size"].iat[i, j]
                if np.isnan(q):
                    continue
                assert q != 0 and q.is_integer()
                if q > 0:
                    seen_buy = True
                else:
                    assert not seen_buy
                p = kw["price"].iat[i, j]
                fee = kw["fixed_fees"].iat[i, j]
                balance -= q * p + fee
                held[j] += q
                assert balance >= 10 - 1e-9 and held[j] >= 0
                records.append((len(records), j, i, abs(q), p, fee, int(q < 0)))
            positions.append(held.copy())
            cash.append(balance)
            nav.append(balance + held @ close.iloc[i].to_numpy())
        rec = pd.DataFrame.from_records(np.array(records, dtype=[("id", "i8"), ("col", "i8"), ("idx", "i8"), ("size", "f8"), ("price", "f8"), ("fees", "f8"), ("side", "i8")]))
        assets = pd.DataFrame(positions, index=close.index, columns=close.columns)
        cash = pd.Series(cash, index=close.index)
        nav = pd.Series(nav, index=close.index)
        if corrupt in ("size", "price", "fees"):
            rec.loc[0, corrupt] += .01
        elif corrupt == "side":
            rec.loc[0, "side"] = 1
        elif corrupt == "session":
            rec.loc[0, "idx"] = 0
        elif corrupt == "missing":
            rec = rec.iloc[1:]
        elif corrupt == "duplicate":
            extra = rec.iloc[:1].copy()
            extra["id"] = 99
            rec = pd.concat([rec, extra], ignore_index=True)
        elif corrupt == "positions":
            assets.iloc[1, 1] += 1
        elif corrupt == "cash":
            cash.iloc[1] += .01
        elif corrupt == "NAV":
            nav.iloc[1] += .01
        elif corrupt == "clock":
            cash.index = cash.index + pd.Timedelta(hours=1)
        elif corrupt == "text":
            nav = nav.astype(str)
        return SimpleNamespace(orders=SimpleNamespace(records=rec), assets=lambda: assets,
                               cash=lambda: cash, value=lambda: nav)

    vbt = ModuleType("vectorbt")
    vbt.Portfolio = SimpleNamespace(from_orders=from_orders)
    enums = ModuleType("vectorbt.portfolio.enums")
    enums.SizeType = SimpleNamespace(Amount="amount")
    enums.Direction = SimpleNamespace(LongOnly="longonly")
    monkeypatch.setitem(sys.modules, "vectorbt", vbt)
    monkeypatch.setitem(sys.modules, "vectorbt.portfolio.enums", enums)
    monkeypatch.setattr(adapter, "version", lambda _: "1.2.1")
    return calls


def test_quantity_replay_uses_actual_mock_native_results(monkeypatch):
    calls = install_mock(monkeypatch)
    result = adapter.run_vectorbt_reference(**inputs())
    assert len(calls) == 1
    assert result["modeled_reference_reconciled"] is True
    assert result["n_reconciled_orders"] == 3
    assert result["n_reconciled_sessions"] == 4
    assert result["native_orders"]["side"].tolist() == [0, 1, 0]
    assert result["native_orders"]["size"].tolist() == [44., 44., 26.]
    assert result["native_orders"]["fees"].tolist() == [.05, .07, .07]
    assert all(result[k] is False for k in ("intrabar_order_sequence_attested", "settlement_attested", "source_truth_attested", "parity_certified", "broker_execution_allowed", "promotion_authorized"))


@pytest.mark.parametrize("corrupt", ["size", "price", "fees", "side", "session", "missing", "duplicate", "positions", "cash", "NAV", "clock", "text"])
def test_corrupt_native_receipts_cannot_pass(monkeypatch, corrupt):
    install_mock(monkeypatch, corrupt)
    with pytest.raises(ValueError, match="reference replay"):
        adapter.run_vectorbt_reference(**inputs())


def test_invalid_marks_fail_before_engine_call(monkeypatch):
    calls = install_mock(monkeypatch)
    args = inputs()
    args["marks"] = args["marks"][:-1]
    with pytest.raises(ValueError, match="mark"):
        adapter.run_vectorbt_reference(**args)
    assert not calls


def test_unsafe_float_bridge_rejected_before_engine_call(monkeypatch):
    calls = install_mock(monkeypatch)
    args = inputs()
    args["starting_cash_cents"] = 10**12 + 1
    with pytest.raises(ValueError, match="precision"):
        adapter.run_vectorbt_reference(**args)
    assert not calls


def test_wrong_version_refused(monkeypatch):
    calls = install_mock(monkeypatch)
    monkeypatch.setattr(adapter, "version", lambda _: "0.28.0")
    with pytest.raises(RuntimeError, match="1.2.1"):
        adapter.run_vectorbt_reference(**inputs())
    assert not calls


def test_no_orders_preserves_native_cash(monkeypatch):
    install_mock(monkeypatch)
    args = inputs()
    args["targets_ppm"] = {}
    out = adapter.run_vectorbt_reference(**args)
    assert out["n_reconciled_orders"] == 0
    assert out["native_cash_usd"].tolist() == [100.] * 4
    assert out["native_nav_usd"].tolist() == [100.] * 4
