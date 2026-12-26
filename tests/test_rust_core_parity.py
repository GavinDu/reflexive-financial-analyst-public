"""Parity tests for the optional Rust research core."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from reflexive.research import allocator, registry, rust_core, selection_bias
from reflexive.research.papers import fates
from reflexive.research.papers.simulation import (
    _python_holding_value as python_holding_value,
)
from reflexive.research.papers.simulation import (
    _python_portfolio_series as python_portfolio_series,
)
from reflexive.research.papers.simulation import (
    reallocation_log as python_reallocation_log,
)
from reflexive.research.selection_bias import max_drawdown as python_max_drawdown


@pytest.fixture(scope="module")
def native_extension():
    """Skip native parity tests when the optional extension is unavailable."""
    return pytest.importorskip("rfa_core_native")


def _panel(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    n_days = int(rng.integers(30, 121))
    n_tickers = int(rng.integers(2, 7))
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    tickers = [f"T{i}" for i in range(n_tickers)]

    increments = rng.normal(0.0005, 0.02, size=(n_days, n_tickers))
    prices = 100.0 * np.exp(np.cumsum(increments, axis=0))
    close = pd.DataFrame(prices, index=dates, columns=tickers)
    close = close.mask(rng.random(size=close.shape) < 0.04)

    weights_array = rng.random(size=(n_days, n_tickers))
    weights_array[rng.random(size=weights_array.shape) < 0.25] = 0.0
    row_sums = weights_array.sum(axis=1)
    weights_array = np.divide(
        weights_array * 0.95,
        row_sums[:, None],
        out=np.zeros_like(weights_array),
        where=row_sums[:, None] > 0,
    )
    weights = pd.DataFrame(weights_array, index=dates, columns=tickers)
    return weights, close


def _assert_panel_parity(weights: pd.DataFrame, close: pd.DataFrame) -> None:
    expected_gross, expected_turnover = python_portfolio_series(weights, close)
    actual_gross, actual_turnover = rust_core.portfolio_series(weights, close)
    pd.testing.assert_series_equal(
        actual_gross, expected_gross, check_exact=False, atol=1e-12, rtol=0
    )
    pd.testing.assert_series_equal(
        actual_turnover, expected_turnover, check_exact=False, atol=1e-12, rtol=0
    )

    for cost_bps in (0, 5, 25):
        expected_value = python_holding_value(
            expected_gross, expected_turnover, cost_bps
        )
        actual_value = rust_core.holding_value(
            actual_gross, actual_turnover, cost_bps
        )
        pd.testing.assert_series_equal(
            actual_value, expected_value, check_exact=False, atol=1e-12, rtol=0
        )

        expected_log = python_reallocation_log(expected_value, expected_turnover)
        actual_log = rust_core.reallocation_log(actual_value, actual_turnover)
        pd.testing.assert_frame_equal(
            actual_log, expected_log, check_exact=False, check_freq=False,
            atol=1e-12, rtol=0
        )

    expected_drawdown = python_max_drawdown(expected_gross.to_numpy())
    actual_drawdown = rust_core.max_drawdown(expected_gross.to_numpy())
    assert actual_drawdown == pytest.approx(expected_drawdown, abs=1e-12, rel=0)


def test_three_session_weights_earn_next_session_only(native_extension) -> None:
    dates = pd.bdate_range("2024-01-01", periods=3)
    close = pd.DataFrame({"AAA": [100.0, 110.0, 99.0]}, index=dates)
    weights = pd.DataFrame({"AAA": [1.0, 0.0, 0.0]}, index=dates)

    _assert_panel_parity(weights, close)
    gross, turnover = rust_core.portfolio_series(weights, close)
    assert gross.tolist() == pytest.approx([0.0, 0.10, 0.0])
    assert turnover.tolist() == pytest.approx([0.0, 1.0, 1.0])


@pytest.mark.parametrize("seed", range(50))
def test_random_panels_match_python(seed: int, native_extension) -> None:
    weights, close = _panel(seed)
    _assert_panel_parity(weights, close)


def test_reallocation_log_rejects_different_lengths(native_extension) -> None:
    index = pd.bdate_range("2024-01-01", periods=3)
    value = pd.Series([1.0, 1.01, 1.02], index=index)
    turnover = pd.Series([0.0, 0.1], index=index[:2])
    with pytest.raises(ValueError):
        rust_core.reallocation_log(value, turnover)


def test_python_fallback_matches_references(monkeypatch: pytest.MonkeyPatch) -> None:
    weights, close = _panel(17)
    monkeypatch.setattr(rust_core, "_native", None)
    _assert_panel_parity(weights, close)

    gross, turnover = python_portfolio_series(weights, close)
    value = python_holding_value(gross, turnover, 5)
    pd.testing.assert_series_equal(rust_core.holding_value(gross, turnover, 5), value)
    pd.testing.assert_frame_equal(
        rust_core.reallocation_log(value, turnover),
        python_reallocation_log(value, turnover),
    )
    assert rust_core.max_drawdown(gross.to_numpy()) == pytest.approx(
        python_max_drawdown(gross.to_numpy()), abs=1e-12, rel=0
    )


def _assert_backtest_parity(native_result, python_result):
    from pandas.testing import assert_frame_equal, assert_series_equal

    assert native_result.keys() == python_result.keys()
    for key in native_result:
        actual, expected = native_result[key], python_result[key]
        if isinstance(expected, pd.DataFrame):
            assert_frame_equal(actual, expected, check_exact=False,
                               atol=1e-12, rtol=0)
        elif isinstance(expected, pd.Series):
            assert_series_equal(actual, expected, check_exact=False,
                                atol=1e-12, rtol=0)
        elif key == "stats":
            assert actual.keys() == expected.keys()
            for stat, value in expected.items():
                if isinstance(value, (int, float, np.number)):
                    assert actual[stat] == pytest.approx(
                        value, abs=1e-12, nan_ok=True)
                else:
                    assert actual[stat] == value
        elif key == "execution_assumptions":
            assert actual == expected
        else:
            assert actual == expected


def test_backtest_from_returns_native_parity(native_extension):
    from reflexive.research.backtest import backtest_from_returns

    for seed in range(50):
        rng = np.random.default_rng(seed)
        n_rows = int(rng.integers(8, 35))
        n_assets = int(rng.integers(2, 6))
        include_cash = bool(rng.integers(0, 2))
        columns = [f"ASSET_{i}" for i in range(n_assets)]
        if include_cash:
            columns.append("CASH")
        returns = rng.normal(0.0005, 0.02, size=(n_rows, len(columns)))
        returns = np.clip(returns, -0.899999, None)
        if include_cash:
            returns[:, -1] = 0.0

        weights = rng.normal(0.0, 0.25, size=(n_rows, len(columns)))
        if include_cash:
            weights[:, -1] = np.abs(weights[:, -1])
        if rng.random() < 0.5:
            weights = np.abs(weights)
            if include_cash:
                weights[:, -1] = np.abs(weights[:, -1])
        row_norms = np.abs(weights).sum(axis=1)
        weights *= (rng.uniform(0.05, 0.95, size=n_rows) /
                    np.maximum(row_norms, 1e-15))[:, None]

        index = pd.date_range("2020-01-01", periods=n_rows, freq="B")
        asset_returns = pd.DataFrame(returns, index=index, columns=columns)
        positions = pd.DataFrame(weights, index=index, columns=columns)
        flags = (None if rng.random() < 0.25 else
                 pd.Series(rng.random(n_rows) < 0.35, index=index))
        cost_bps = float(rng.choice([0, 5, 25]))
        borrow_bps = float(rng.choice([0, 30]))
        risk_free = float(rng.choice([0, 0.03]))

        for rebalance_at in ("interval_start", "interval_end"):
            kwargs = {
                "cost_bps": cost_bps,
                "risk_free": risk_free,
                "rebalance_flags": flags,
                "borrow_bps": borrow_bps,
                "rebalance_at": rebalance_at,
            }
            expected = backtest_from_returns(asset_returns, positions, **kwargs)
            actual = rust_core.backtest_from_returns(
                asset_returns, positions, **kwargs)
            _assert_backtest_parity(actual, expected)


def test_backtest_from_returns_invalid_rebalance_at_matches(native_extension):
    from reflexive.research.backtest import backtest_from_returns

    index = pd.date_range("2020-01-01", periods=3, freq="B")
    returns = pd.DataFrame({"A": [0.01, -0.02, 0.01]}, index=index)
    positions = pd.DataFrame({"A": [0.5, 0.5, 0.5]}, index=index)
    with pytest.raises(ValueError) as python_error:
        backtest_from_returns(returns, positions, rebalance_at="bad")
    with pytest.raises(ValueError) as native_error:
        rust_core.backtest_from_returns(returns, positions, rebalance_at="bad")
    assert str(native_error.value) == str(python_error.value)


def test_backtest_from_returns_python_fallback(monkeypatch):
    from reflexive.research.backtest import backtest_from_returns

    index = pd.date_range("2020-01-01", periods=5, freq="B")
    returns = pd.DataFrame(
        {"A": [0.01, -0.02, 0.03, 0.01, -0.01],
         "B": [-0.01, 0.02, 0.01, -0.02, 0.03]}, index=index)
    positions = pd.DataFrame(
        {"A": [0.4, 0.3, 0.5, 0.2, 0.4],
         "B": [0.3, 0.4, 0.2, 0.5, 0.3]}, index=index)
    monkeypatch.setattr(rust_core, "_native", None)
    expected = backtest_from_returns(
        returns, positions, cost_bps=5, rebalance_at="interval_end")
    actual = rust_core.backtest_from_returns(
        returns, positions, cost_bps=5, rebalance_at="interval_end")
    _assert_backtest_parity(actual, expected)


def test_block_bootstrap_pvalue_parity(native_extension):
    _ = native_extension
    for seed in range(20):
        rng = np.random.default_rng(seed)
        diffs = rng.normal(0.0002, 0.01, 300)
        actual = rust_core.block_bootstrap_pvalue(diffs, block=21, n_boot=199, seed=seed)
        expected = selection_bias.block_bootstrap_pvalue(diffs, block=21, n_boot=199, seed=seed)
        assert actual["p_value"] == expected["p_value"]
        assert actual["n"] == expected["n"]
        assert actual["block"] == expected["block"]
        assert abs(actual["mean"] - expected["mean"]) <= 1e-12


def test_block_bootstrap_short_series_parity(native_extension):
    _ = native_extension
    rng = np.random.default_rng(0)
    diffs = rng.normal(0.0002, 0.01, 30)
    actual = rust_core.block_bootstrap_pvalue(diffs, block=21, n_boot=199, seed=0)
    expected = selection_bias.block_bootstrap_pvalue(diffs, block=21, n_boot=199, seed=0)
    assert actual == expected


def test_paired_block_bootstrap_pvalue_parity(native_extension):
    _ = native_extension
    margin = 0.02 / 252
    for seed in range(10):
        rng = np.random.default_rng(seed)
        x = rng.normal(0.0003, 0.01, 260)
        y = rng.normal(0.0003, 0.01, 260)

        actual_dg = rust_core.paired_block_bootstrap_pvalue(
            x,
            y,
            statistic=fates._overlay_downside_gain,
            kernel="downside_gain",
            block=21,
            n_boot=199,
            seed=seed,
        )
        expected_dg = selection_bias.paired_block_bootstrap_pvalue(
            x,
            y,
            statistic=fates._overlay_downside_gain,
            block=21,
            n_boot=199,
            seed=seed,
        )
        assert actual_dg["p_value"] == expected_dg["p_value"]
        assert actual_dg["n"] == expected_dg["n"]
        assert actual_dg["block"] == expected_dg["block"]

        stat_gg = lambda a, c: fates._overlay_growth_gap(a, c, margin)
        actual_gg = rust_core.paired_block_bootstrap_pvalue(
            x,
            y,
            statistic=stat_gg,
            kernel="growth_gap",
            margin_daily=margin,
            block=21,
            n_boot=199,
            seed=seed,
        )
        expected_gg = selection_bias.paired_block_bootstrap_pvalue(
            x,
            y,
            statistic=stat_gg,
            block=21,
            n_boot=199,
            seed=seed,
        )
        assert actual_gg["p_value"] == expected_gg["p_value"]
        assert actual_gg["n"] == expected_gg["n"]
        assert actual_gg["block"] == expected_gg["block"]


def test_bootstrap_fallback_when_native_none(monkeypatch):
    rng = np.random.default_rng(42)
    diffs = rng.normal(0.0002, 0.01, 120)
    x = rng.normal(0.0003, 0.01, 120)
    y = rng.normal(0.0003, 0.01, 120)
    expected_block = selection_bias.block_bootstrap_pvalue(diffs, block=21, n_boot=199, seed=42)
    expected_paired = selection_bias.paired_block_bootstrap_pvalue(
        x, y, statistic=fates._overlay_downside_gain, block=21, n_boot=199, seed=42
    )
    monkeypatch.setattr(rust_core, "_native", None)
    actual_block = rust_core.block_bootstrap_pvalue(diffs, block=21, n_boot=199, seed=42)
    actual_paired = rust_core.paired_block_bootstrap_pvalue(
        x,
        y,
        statistic=fates._overlay_downside_gain,
        kernel="downside_gain",
        block=21,
        n_boot=199,
        seed=42,
    )
    assert actual_block == expected_block
    assert actual_paired == expected_paired


def test_next_status_native_parity(native_extension):
    assert native_extension is not None
    if not rust_core.available():
        pytest.skip("rfa_core_native unavailable")
    statuses = [*rust_core._STATUSES, "x"]
    events = [*rust_core._STATUS_RULES.keys(), "y"]
    for status in statuses:
        for event in events:
            try:
                expected = rust_core._python_next_status(status, event)
            except ValueError:
                with pytest.raises(ValueError):
                    rust_core._native.next_status(status, event)
            else:
                assert rust_core._native.next_status(status, event) == expected


def test_next_status_registry_agreement():
    assert registry.Candidate.__dataclass_fields__["status"].default == "candidate"
    for status in rust_core._STATUSES:
        if status == "backtested":
            assert rust_core.next_status(status, "request_approval") == "in_review"
        else:
            with pytest.raises(ValueError):
                rust_core.next_status(status, "request_approval")


def test_next_status_fallback_when_native_none(monkeypatch):
    monkeypatch.setattr(rust_core, "_native", None)
    assert rust_core.next_status("candidate", "backtest") == "backtested"
    with pytest.raises(ValueError):
        rust_core.next_status("rejected", "promote")


_AXIOM_PREV_STATES = [None, "shadow", "probation", "active", "retired", "x"]
_AXIOM_TO_STATES = ["shadow", "probation", "active", "retired", "x"]


def _ledger_path_to(state):
    if state is None:
        return []
    if state == "shadow":
        return [(None, "shadow")]
    if state == "probation":
        return [(None, "shadow"), ("shadow", "probation")]
    if state == "active":
        return [(None, "shadow"), ("shadow", "probation"), ("probation", "active")]
    if state == "retired":
        return [(None, "shadow"), ("shadow", "retired")]
    return [(None, "x")]


def test_axiom_transition_native_parity(native_extension):
    assert native_extension is not None
    if not rust_core.available():
        pytest.skip("rfa_core_native unavailable")
    for prev in _AXIOM_PREV_STATES:
        for to in _AXIOM_TO_STATES:
            assert rust_core._native.axiom_transition_allowed(prev, to) == rust_core._python_axiom_transition_allowed(prev, to)
            assert rust_core._native.axiom_is_promotion(prev, to) == rust_core._python_axiom_is_promotion(prev, to)


def test_axiom_transition_validator_agreement():
    from rfa import axioms

    for prev in _AXIOM_PREV_STATES:
        for to in _AXIOM_TO_STATES:
            prefix = _ledger_path_to(prev)
            events = [
                {
                    "id": "A",
                    "date": f"2026-01-{idx + 1:02d}",
                    "from": src,
                    "to": dst,
                    "evidence": "pre-registered test",
                }
                for idx, (src, dst) in enumerate(prefix)
            ]
            events.append(
                {
                    "id": "A",
                    "date": f"2026-01-{len(prefix) + 1:02d}",
                    "from": prev,
                    "to": to,
                    "evidence": "pre-registered test",
                }
            )
            errors: list[str] = []
            axioms._validate_ledger_path({"id": "A", "status": to}, events, {}, errors)
            assert (f"transition {prev!r} -> {to!r} is not allowed" in " ".join(errors)) == (
                not rust_core.axiom_transition_allowed(prev, to)
            )


def test_axiom_transition_fallback_when_native_none(monkeypatch):
    monkeypatch.setattr(rust_core, "_native", None)
    assert rust_core.axiom_transition_allowed(None, "shadow") is True
    assert rust_core.axiom_transition_allowed("active", "probation") is False
    assert rust_core.axiom_is_promotion("shadow", "probation") is True
    assert rust_core.axiom_is_promotion("shadow", "retired") is False


SHA = "0" * 64


def _manifest(snapshot_id="s1", generated_at="2026-12-01T09:00:00+00:00", *, supersedes=(), window=None, **overrides):
    from datetime import timedelta

    from data_loader.providers import SnapshotManifest

    if window is not None:
        gen = generated_at if not isinstance(generated_at, str) else datetime.fromisoformat(generated_at)
        start, end = window
        end = min(end, gen)
        if start > end:
            start = end - timedelta(hours=1)
        window = (start, end)
    fields = {
        "provider_id": "p",
        "dataset_id": "d",
        "snapshot_id": snapshot_id,
        "generated_at": generated_at,
        "window_start": None if window is None else window[0],
        "window_end": None if window is None else window[1],
        "status": "partial",
        "record_count": 1,
        "content_sha256": SHA,
        "supersedes": tuple(supersedes),
    }
    fields.update(overrides)
    return SnapshotManifest(**fields)


def test_select_snapshots_asof_native_parity(native_extension):
    import random
    from datetime import UTC

    from data_loader.providers import contract

    assert native_extension is not None
    if not rust_core.available():
        pytest.skip("rfa_core_native unavailable")
    t0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
    t1 = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    manifests = [
        _manifest("s1", t0, window=(t0, t1)),
        _manifest("s2", t1, supersedes=("s1",), window=(t0, t1)),
    ]
    for asof in (None, "2026-12-01T09:05:00+00:00"):
        expected = [m.snapshot_id for m in contract.select_snapshots_asof(manifests, asof)]
        actual = [m.snapshot_id for m in rust_core.select_snapshots_asof(manifests, asof)]
        assert actual == expected

    hours = [datetime(2026, 12, 1, h, 0, tzinfo=UTC) for h in range(6)]
    windows = [
        None,
        (hours[0], hours[2]),
        (hours[1], hours[4]),
        (hours[2], hours[5]),
    ]
    for seed in range(50):
        rng = random.Random(seed)
        ids = [f"s{i}" for i in range(12)]
        rand_manifests = []
        for i, sid in enumerate(ids):
            gen = rng.choice(hours)
            win = rng.choice(windows)
            sup_count = rng.randint(0, 2)
            sups = rng.sample(ids[:i], min(sup_count, i)) if i else ()
            rand_manifests.append(_manifest(sid, gen, supersedes=sups, window=win))
        for asof in [None, *hours]:
            expected = [m.snapshot_id for m in contract.select_snapshots_asof(rand_manifests, asof)]
            actual = [m.snapshot_id for m in rust_core.select_snapshots_asof(rand_manifests, asof)]
            assert actual == expected


def test_select_snapshots_asof_naive_cutoff_raises():
    from datetime import UTC

    from data_loader.providers import contract

    t0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
    manifests = [_manifest("s1", t0)]
    naive = datetime(2026, 12, 1, 9, 5)
    with pytest.raises(ValueError):
        contract.select_snapshots_asof(manifests, naive)
    with pytest.raises(ValueError):
        rust_core.select_snapshots_asof(manifests, naive)


def test_select_snapshots_asof_fallback_when_native_none(monkeypatch):
    from datetime import UTC

    from data_loader.providers import contract

    t0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
    manifests = [_manifest("s1", t0)]
    monkeypatch.setattr(rust_core, "_native", None)
    expected = [m.snapshot_id for m in contract.select_snapshots_asof(manifests, t0)]
    actual = [m.snapshot_id for m in rust_core.select_snapshots_asof(manifests, t0)]
    assert actual == expected


def _assert_cvar_parity(ref, got, es_budget):
    if ref is None:
        assert got is None
        return
    assert got is not None
    assert abs(got["net_exp_ret"] - ref["net_exp_ret"]) < 1e-7
    assert got["cvar"] <= es_budget + 1e-6
    assert abs(sum(got["w"]) - 1) < 1e-6


@pytest.mark.skipif(allocator._native is None, reason="native rust_core unavailable")
def test_cvar_allocate_parity_seeds():
    N = 4
    S = 60
    w_prev = np.full(N, 0.25)
    cost = np.full(N, 0.001)
    w_max = np.full(N, 0.6)
    es_budget = 0.05
    for seed in range(30):
        rng = np.random.default_rng(seed)
        R = rng.normal(0.002, 0.03, (S, N))
        mu = rng.normal(0.003, 0.002, N)
        for turnover_cap in (None, 0.3):
            ref = allocator.cvar_allocate(
                R, mu, w_prev, cost, es_budget, w_max, turnover_cap=turnover_cap
            )
            got = allocator.cvar_allocate_native(
                R, mu, w_prev, cost, es_budget, w_max, turnover_cap=turnover_cap
            )
            _assert_cvar_parity(ref, got, es_budget)


@pytest.mark.skipif(allocator._native is None, reason="native rust_core unavailable")
def test_cvar_allocate_sell_constraints_and_cost():
    N = 4
    S = 60
    w_prev = np.full(N, 0.25)
    cost = np.full(N, 0.001)
    w_max = np.full(N, 0.6)
    es_budget = 0.05
    rng = np.random.default_rng(0)
    R = rng.normal(0.002, 0.03, (S, N))
    mu = rng.normal(0.003, 0.002, N)

    sell_allowed = [False, True, True, True]
    ref = allocator.cvar_allocate(
        R, mu, w_prev, cost, es_budget, w_max, sell_allowed=sell_allowed
    )
    got = allocator.cvar_allocate_native(
        R, mu, w_prev, cost, es_budget, w_max, sell_allowed=sell_allowed
    )
    _assert_cvar_parity(ref, got, es_budget)

    sell_cost = np.full(N, 0.002)
    ref_sc = allocator.cvar_allocate(
        R, mu, w_prev, cost, es_budget, w_max, sell_cost=sell_cost
    )
    got_sc = allocator.cvar_allocate_native(
        R, mu, w_prev, cost, es_budget, w_max, sell_cost=sell_cost
    )
    _assert_cvar_parity(ref_sc, got_sc, es_budget)


def test_cvar_allocate_fallback_when_native_none(monkeypatch):
    N = 4
    S = 60
    rng = np.random.default_rng(0)
    R = rng.normal(0.002, 0.03, (S, N))
    mu = rng.normal(0.003, 0.002, N)
    w_prev = np.full(N, 0.25)
    cost = np.full(N, 0.001)
    w_max = np.full(N, 0.6)
    es_budget = 0.05

    ref = allocator.cvar_allocate(R, mu, w_prev, cost, es_budget, w_max)
    monkeypatch.setattr(allocator, "_native", None)
    got = allocator.cvar_allocate_native(R, mu, w_prev, cost, es_budget, w_max)
    assert ref is not None and got is not None
    assert np.array_equal(got["w"], ref["w"])


def test_tax_brackets_parity_seeds():
    import random

    import pytest

    from rfa.tax import law

    if law._native is None:
        pytest.skip("rfa_core_native not available")

    for seed in range(100):
        rng = random.Random(seed)
        n_rows = rng.randint(1, 6)
        floors = [0.0]
        for _ in range(n_rows - 1):
            floors.append(floors[-1] + rng.uniform(1000.0, 50000.0))
        brackets = [[f, rng.uniform(0.0, 0.5)] for f in floors]
        incomes = [-1000.0, 0.0]
        for f in floors:
            incomes.append(f)
            incomes.append(f + 0.5)
        incomes.append(rng.uniform(0.0, 400000.0))
        for inc in incomes:
            assert law.bracket_tax_native(brackets, inc) == law.bracket_tax(brackets, inc)
            assert law.marginal_bracket_rate_native(brackets, inc) == law.marginal_bracket_rate(brackets, inc)


def test_net_capital_parity_seeds():
    import random

    import pytest

    from rfa.tax import engine, law

    if law._native is None:
        pytest.skip("rfa_core_native not available")

    for seed in range(500):
        rng = random.Random(seed)
        st = rng.uniform(-20000.0, 20000.0)
        lt28 = rng.uniform(-20000.0, 20000.0)
        ltg = rng.uniform(-20000.0, 20000.0)
        carry_st = rng.uniform(0.0, 5000.0)
        carry_lt = rng.uniform(0.0, 5000.0)
        limit = rng.choice([0.0, 1500.0, 3000.0])
        got = engine.net_capital_native(st, lt28, ltg, limit, carry_st=carry_st, carry_lt=carry_lt)
        ref = engine.net_capital(st, lt28, ltg, limit, carry_st=carry_st, carry_lt=carry_lt)
        assert list(got.keys()) == list(ref.keys())
        assert got == ref


def test_tax_native_fallback_when_none(monkeypatch):
    from rfa.tax import engine, law

    brackets = [[0.0, 0.1], [10000.0, 0.2], [50000.0, 0.35]]
    monkeypatch.setattr(law, "_native", None)
    monkeypatch.setattr(engine, "_native", None)
    assert law.bracket_tax_native(brackets, 25000.0) == law.bracket_tax(brackets, 25000.0)
    assert law.marginal_bracket_rate_native(brackets, 25000.0) == law.marginal_bracket_rate(brackets, 25000.0)
    assert engine.net_capital_native(-5000.0, 1000.0, 2000.0, 3000.0, carry_st=100.0, carry_lt=200.0) == engine.net_capital(-5000.0, 1000.0, 2000.0, 3000.0, carry_st=100.0, carry_lt=200.0)


def _paper_panel_with_edge_cases(seed: int):
    weights, close = _panel(seed)
    weights = weights.drop(columns=[weights.columns[-1]])
    weights["ZERO"] = 0.0
    return weights, close


def test_paper_simulation_portfolio_series_matches_python_reference(native_extension) -> None:
    from reflexive.research.papers.simulation import portfolio_series

    assert native_extension is not None
    for seed in range(10):
        weights, close = _paper_panel_with_edge_cases(seed)
        expected_gross, expected_turnover = python_portfolio_series(weights, close)
        actual_gross, actual_turnover = portfolio_series(weights, close)
        np.testing.assert_allclose(actual_gross.to_numpy(), expected_gross.to_numpy(), rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual_turnover.to_numpy(), expected_turnover.to_numpy(), rtol=0, atol=1e-12)
        assert actual_gross.index.equals(expected_gross.index)
        assert actual_turnover.index.equals(expected_turnover.index)


def test_paper_simulation_holding_value_matches_python_reference(native_extension) -> None:
    from reflexive.research.papers.simulation import holding_value

    assert native_extension is not None
    for seed in range(10):
        weights, close = _paper_panel_with_edge_cases(seed)
        gross, turnover = python_portfolio_series(weights, close)
        for cost_bps in (0, 5, 25):
            expected = python_holding_value(gross, turnover, cost_bps)
            actual = holding_value(gross, turnover, cost_bps)
            np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), rtol=0, atol=1e-12)
            assert actual.index.equals(expected.index)


def _paper_bundle(monkeypatch, use_native: bool, tmp_path):
    import hashlib
    from datetime import date

    from reflexive.research.papers import simulation as sim_module
    from reflexive.research.papers.intake import IdeaSpec, PaperRef
    from reflexive.research.papers.simulation import SimulatedEvaluator, build_world
    from reflexive.research.registry import Registry

    if not use_native:
        monkeypatch.setattr(sim_module, "_native", None)
    world = build_world([], asof=date(2026, 12, 11), tickers=("AAA", "BBB", "CCC"), mode="replay", seed=1)
    ref = PaperRef(source="arxiv", paper_id="bundle", version="v1", title="news sentiment", published_at="2023-06-01T00:00:00+00:00", retrieved_at="2026-12-01T00:00:00+00:00", sample_end="2022-12-31", content_sha256=hashlib.sha256(b"bundle").hexdigest())
    idea = IdeaSpec(paper=ref, idea_summary="news sentiment bundle", method_kind="rule", required_datasets=("prices", "news"), asset_universe=("AAA", "BBB", "CCC"), rebalance_days=1, free_parameters=2)
    cand = Registry(tmp_path).register(name="n", kind="strategy", target="reflexive.research.sandbox_candidates.news_sentiment.weights", params={"threshold": 0.02})
    return SimulatedEvaluator(world)(cand, idea)


def _assert_bundle_parity(actual, expected) -> None:
    assert actual.dates == expected.dates
    assert actual.candidate_id == expected.candidate_id
    assert actual.paper_key == expected.paper_key
    assert actual.holdout_start == expected.holdout_start
    assert actual.cost_bps == expected.cost_bps
    for field in ("gross", "turnover", "baseline", "main", "replication"):
        np.testing.assert_allclose(getattr(actual, field), getattr(expected, field), rtol=0, atol=1e-12)
    assert (actual.skill_panel is None) == (expected.skill_panel is None)
    if actual.skill_panel is not None:
        assert actual.skill_panel.dates == expected.skill_panel.dates
        assert actual.skill_panel.instruments == expected.skill_panel.instruments
        for field in ("positions", "asset_returns"):
            for a_row, e_row in zip(getattr(actual.skill_panel, field), getattr(expected.skill_panel, field)):
                np.testing.assert_allclose(a_row, e_row, rtol=0, atol=1e-12)


def test_paper_simulation_evaluator_bundle_matches_python_reference(native_extension, monkeypatch, tmp_path) -> None:
    assert native_extension is not None
    native_bundle = _paper_bundle(monkeypatch, True, tmp_path / "native")
    python_bundle = _paper_bundle(monkeypatch, False, tmp_path / "python")
    _assert_bundle_parity(native_bundle, python_bundle)


def test_news_sentiment_weights_match_python_reference(native_extension) -> None:
    if native_extension is None:
        pytest.skip("rfa_core_native extension not built")
    from reflexive.research.sandbox_candidates import news_sentiment

    rng = np.random.default_rng(42)
    idx = pd.date_range("2026-01-01", periods=12, freq="D")
    cols = ["AAA", "BBB", "CCC", "DDD"]
    close = pd.DataFrame(rng.uniform(50.0, 150.0, size=(12, 4)), index=idx, columns=cols)

    for threshold in (0.0, 0.02, 0.1):
        for long_only in (False, True):
            for gross in (1.0, 2.0):
                news = pd.DataFrame(
                    rng.normal(0.0, 0.15, size=(12, 5)),
                    index=idx,
                    columns=cols + ["EXTRA_ONLY_IN_NEWS"],
                )
                # Inject NaNs and an all-below-threshold row.
                news.iloc[0, 0] = np.nan
                news.iloc[2, 1] = np.nan
                news.iloc[5, :4] = 0.005
                expected = news_sentiment._python_weights(
                    close, news, threshold=threshold, gross=gross, long_only=long_only
                )
                actual = news_sentiment.weights(
                    close, news, threshold=threshold, gross=gross, long_only=long_only
                )
                assert actual.index.equals(expected.index)
                assert actual.columns.equals(expected.columns)
                np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), rtol=0, atol=1e-12)


def test_news_sentiment_candidate_passes_the_sandbox_check() -> None:
    from reflexive.research.papers.sandbox import check_target

    problems = check_target("reflexive.research.sandbox_candidates.news_sentiment.weights")
    assert problems == []
