"""The Rust core against the Python versions still in use, and those kept for tests."""

from __future__ import annotations

import random
from datetime import UTC, date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
import python_reference as reference

from data_loader.providers import SnapshotManifest, contract
from reflexive.research import registry, target_mix
from reflexive.research.papers import simulation
from rfa.tax import engine, law, lots
from rfa_core import native as _native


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
    expected_gross, expected_turnover = reference.portfolio_series(weights, close)
    actual_gross, actual_turnover = simulation.portfolio_series(weights, close)
    pd.testing.assert_series_equal(
        actual_gross, expected_gross, check_exact=False, atol=1e-12, rtol=0
    )
    pd.testing.assert_series_equal(
        actual_turnover, expected_turnover, check_exact=False, atol=1e-12, rtol=0
    )

    for cost_bps in (0, 5, 25):
        expected_value = reference.holding_value(
            expected_gross, expected_turnover, cost_bps
        )
        actual_value = simulation.holding_value(
            actual_gross, actual_turnover, cost_bps
        )
        pd.testing.assert_series_equal(
            actual_value, expected_value, check_exact=False, atol=1e-12, rtol=0
        )

        expected_log = reference.reallocation_log(expected_value, expected_turnover)
        actual_log = simulation.reallocation_log(actual_value, actual_turnover)
        pd.testing.assert_frame_equal(
            actual_log, expected_log, check_exact=False, check_freq=False,
            atol=1e-12, rtol=0
        )



def test_three_session_weights_earn_next_session_only() -> None:
    dates = pd.bdate_range("2024-01-01", periods=3)
    close = pd.DataFrame({"AAA": [100.0, 110.0, 99.0]}, index=dates)
    weights = pd.DataFrame({"AAA": [1.0, 0.0, 0.0]}, index=dates)

    _assert_panel_parity(weights, close)
    gross, turnover = simulation.portfolio_series(weights, close)
    assert gross.tolist() == pytest.approx([0.0, 0.10, 0.0])
    assert turnover.tolist() == pytest.approx([0.0, 1.0, 1.0])


@pytest.mark.parametrize("seed", range(50))
def test_random_panels_match_python(seed: int) -> None:
    weights, close = _panel(seed)
    _assert_panel_parity(weights, close)


def test_reallocation_log_rejects_different_lengths() -> None:
    index = pd.bdate_range("2024-01-01", periods=3)
    value = pd.Series([1.0, 1.01, 1.02], index=index)
    turnover = pd.Series([0.0, 0.1], index=index[:2])
    with pytest.raises(ValueError):
        simulation.reallocation_log(value, turnover)


@pytest.mark.parametrize("status", [*reference.STATUSES, "x"])
@pytest.mark.parametrize("event", [*reference.STATUS_RULES, "y"])
def test_status_steps(status, event):
    candidate = registry.Candidate(id="C", name="n", kind="strategy", target="t", status=status)
    try:
        expected = reference.next_status(status, event)
    except ValueError:
        expected = None
    assert candidate.after(event) == expected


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


def test_axiom_steps():
    for prev in _AXIOM_PREV_STATES:
        for to in _AXIOM_TO_STATES:
            for rule in ("axiom_transition_allowed", "axiom_is_promotion"):
                assert getattr(_native, rule)(prev, to) == getattr(reference, rule)(prev, to)


@pytest.mark.parametrize("to", [None, 3, True])
def test_an_axiom_state_that_is_no_word_is_an_error_not_a_crash(to):
    from rfa import axioms

    errors: list[str] = []
    axioms._validate_ledger_path(
        {"id": "A", "status": "shadow"},
        [{"id": "A", "date": "2026-01-01", "from": None, "to": to}], {}, errors)
    assert f"A: transition None -> {to!r} is not allowed" in errors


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
                not reference.axiom_transition_allowed(prev, to)
            )


SHA = "0" * 64


def _manifest(snapshot_id="s1", generated_at="2026-12-01T09:00:00+00:00", *, supersedes=(), window=None, **overrides):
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


@pytest.mark.parametrize("rule", ["snapshot-selection/1", "snapshot-selection/2"])
def test_snapshot_choice(rule):
    hours = [datetime(2026, 12, 1, h, tzinfo=UTC) for h in range(6)]
    abroad = timezone(timedelta(hours=-5))  # the same moments, written in another zone
    windows = [None, (hours[0], hours[2]), (hours[1], hours[4]),
               (hours[0].astimezone(abroad), hours[2].astimezone(abroad))]
    for seed in range(100):
        rng = random.Random(seed)
        ids = [f"s{i}" for i in range(12)]
        manifests = [
            _manifest(
                sid, rng.choice(hours), window=rng.choice(windows),
                producer=rng.choice([None, "gdelt", "rss"]),
                supersedes=rng.sample(ids[:i], min(rng.randint(0, 2), i)))
            for i, sid in enumerate(ids)]
        rng.shuffle(manifests)
        for asof in [None, *hours]:
            got = contract.select_snapshots_asof(manifests, asof, rule=rule)
            assert got == reference.select_snapshots_asof(manifests, asof, rule=rule)
        ordered = sorted(manifests, key=lambda m: (m.generated_at, m.snapshot_id))
        got = contract.replaced_snapshots(ordered, rule=rule)
        assert list(got.items()) == list(
            reference.replaced_snapshots(ordered, rule=rule).items())


def test_snapshot_choice_needs_a_time_zone():
    with pytest.raises(ValueError, match="UTC offset"):
        contract.select_snapshots_asof([_manifest()], datetime(2026, 12, 1, 9, 5))


def test_tax_brackets():
    for seed in range(100):
        rng = random.Random(seed)
        floors = [0.0]
        for _ in range(rng.randint(0, 5)):
            floors.append(floors[-1] + rng.uniform(1000.0, 50000.0))
        brackets = [[f, rng.uniform(0.0, 0.5)] for f in floors]
        incomes = [-1000.0, 0, 0.0, 25000, rng.uniform(0.0, 400000.0)]
        for income in [*incomes, *floors, *(f + 0.5 for f in floors)]:
            for rule in ("bracket_tax", "marginal_bracket_rate"):
                assert getattr(law, rule)(brackets, income) == getattr(
                    reference, rule)(brackets, income)


def test_lots_sold_and_wash_sales():
    rng = random.Random(1)
    days = [None, date(2020, 1, 1), date(2024, 2, 29), date(2025, 2, 28), date(2025, 3, 1)]
    for _ in range(1500):
        held = [lots.Lot("T", rng.choice([0.0, 100.0, rng.uniform(1, 5000)]),
                         rng.choice([None, 0.0, 100.0, rng.uniform(1, 5000)]), rng.choice(days))
                for _ in range(rng.randint(0, 6))]
        args = (held, rng.choice([-5.0, 0.0, 250.0, 1e5, rng.uniform(1, 9000)]),
                rng.choice([date(2025, 2, 28), date(2025, 3, 1), date(2026, 3, 2)]),
                {"short": 0.45, "long": 0.25}, rng.choice(["min_tax", "fifo", "hifo"]))
        assert lots.plan_sale(*args) == reference.plan_sale(*args)
        assert [lots.holding_term(d, args[2]) for d in days] == [
            reference.holding_term(d, args[2]) for d in days]
    asof = date(2026, 11, 8)
    for gap in (-31, -30, 0, 30, 31):
        bought = [{"ticker": "iau", "date": (asof + timedelta(days=gap)).isoformat()},
                  {"ticker": "GLD", "date": asof}, {"ticker": "IAU"}]
        for loss in (-1.0, 0.0, 5):
            for applies in (False, True):
                args = ("IAU", loss, asof, bought, applies)
                assert lots.wash_sale_flag(*args) == reference.wash_sale_flag(*args)


def test_a_lot_without_a_number_is_an_error():
    with pytest.raises(ValueError, match="finite"):
        lots.plan_sale([lots.Lot("T", float("nan"))], 1.0, date(2026, 1, 1),
                       {"short": 0.4, "long": 0.2})


def test_gains_netting():
    rng = random.Random(0)
    edge = [-3000, -1500.0, 0, 0.0, 1500.0, 3000]
    cases = [[rng.uniform(-20000, 20000) for _ in range(3)] + [rng.choice([0.0, 1500.0, 3000])]
             + [rng.uniform(0, 5000) for _ in range(2)] for _ in range(500)]
    cases += [[a, b, c, 3000, 0.0, d] for a in edge for b in edge for c in edge
              for d in (0.0, 1500.0)]
    for case in cases:
        got, expected = engine.net_capital(*case), reference.net_capital(*case)
        assert list(got.items()) == list(expected.items())


def test_news_sentiment_weights_match_python_reference() -> None:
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
                expected = reference.news_weights(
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


# ---------- the allocation rules: every number the same, not just close ----------
def test_lots_at_todays_price():
    rng = random.Random(11)
    for _ in range(1500):
        rows = [{"ticker": "T", "quantity": rng.choice([1.0, 0.1, rng.uniform(1e-3, 900)]),
                 "cost_basis_per_unit": rng.choice([0.0, rng.uniform(0, 700)]),
                 "acquired_at": rng.choice(["2020-01-01", "2026-10-01"]), "account": "a",
                 "tax_character": rng.choice(["long_term", lots.TAX_ADVANTAGED])}
                for _ in range(rng.randint(0, 7))]
        shares = sum(row["quantity"] for row in rows) * rng.choice([1.0, 1.00009, 1.0002, 0.9])
        args = ("T", rng.choice([None, 0.0, rng.uniform(1, 1e6)]), shares, rows)
        try:
            expected = reference.held_lots(*args)
        except ValueError as exc:
            with pytest.raises(ValueError) as raised:
                lots.held_lots(*args)
            assert str(raised.value) == str(exc)
        else:
            assert lots.held_lots(*args) == expected


def test_tax_on_a_sale():
    rng = random.Random(12)
    days = [None, date(2020, 1, 1), date(2025, 2, 28), date(2026, 3, 1)]
    refused = 0
    for _ in range(3000):
        held = [lots.Lot("T", rng.choice([0.0, 100.0, rng.uniform(1, 5000)]),
                         rng.choice([None, 0.0, 100.0, rng.uniform(1, 9000)]), rng.choice(days))
                for _ in range(rng.randint(0, 6))]
        total = sum(lot.value for lot in held)
        args = (held, total * rng.choice([0.0, 0.3, 1.0, 1.0 + 1e-8, rng.random(), 1.1]),
                date(2026, 3, 2), {"short": rng.random(), "long": rng.random()})
        try:
            expected = reference.sale_tax(*args)
        except ValueError:
            refused += 1
            with pytest.raises(ValueError, match="larger than the lots held"):
                lots.sale_tax(*args)
        else:
            assert lots.sale_tax(*args) == expected
    assert 0 < refused < 1500


def _mix(rng: random.Random, n: int) -> list[float]:
    raw = [rng.choice([0.0, rng.random()]) for _ in range(n)]
    total = sum(raw)
    return [x / total for x in raw] if total else [1.0, *[0.0] * (n - 1)]


def test_target_mix_bounds_and_what_blocks_them():
    rng = random.Random(13)
    seen = set()
    for _ in range(4000):
        n = rng.randint(1, 8)
        names = [f"A{i}" for i in range(n)]
        mix = [w * rng.choice([1.0, 1.0, 1.0, 1.0 + 9e-7, 1.01]) for w in _mix(rng, n)]
        band = rng.choice([0.0, 0.05, rng.random(), 1.0, -0.1, 1.1, float("nan")])
        args = (names, dict(zip(names, mix)), band)
        try:
            expected = reference.target_bounds(*args)
        except ValueError:
            seen.add("refused")
            with pytest.raises(ValueError):
                target_mix.target_bounds(*args)
            continue
        low, high = target_mix.target_bounds(*args)
        assert (low, high) == expected
        now = _mix(rng, n)
        assert target_mix.outside_band(now, low, high) == reference.outside_band(now, low, high)
        floor = [rng.choice([0.0, 0.0, rng.random() / n]) for _ in range(n)]
        cap = [rng.choice([1.0, 1.0, rng.random()]) for _ in range(n)]
        narrowed = _native.narrow_bounds(floor, cap, low, high)
        assert narrowed == reference.narrow_bounds(floor, cap, low, high)
        seen.add(narrowed is None)
        obstacle = (now, low, high, [rng.random() < 0.8 for _ in range(n)],
                    rng.choice([None, 0.0, rng.random(), 2.0]))
        assert _native.target_obstacle(*obstacle) == reference.target_obstacle(*obstacle)
        seen.add(_native.target_obstacle(*obstacle))
    assert seen == {"refused", True, False, None, "target_mix_needs_a_blocked_sale",
                    "target_mix_needs_more_turnover"}


def test_what_a_trade_improves_and_restores():
    rng = random.Random(14)
    seen = set()
    for _ in range(3000):
        n = rng.randint(1, 9)
        args = ([rng.uniform(-0.05, 0.05) for _ in range(n)], _mix(rng, n), _mix(rng, n))
        assert _native.trade_improvement(*args) == reference.trade_improvement(*args)
        budget = rng.choice([0.1, rng.random()])
        losses = [budget + rng.choice([0.0, 1e-9, 2e-9, 3e-9, -1e-9, rng.uniform(-0.2, 0.2)])
                  for _ in range(2)]
        restored = _native.restores_loss_budget(*losses, budget)
        assert restored is reference.restores_loss_budget(*losses, budget)
        seen.add(restored)
    assert seen == {True, False}


def test_weights_without_the_solvers_noise():
    rng = random.Random(15)
    for _ in range(5000):
        n = rng.randint(1, 12)
        mix = _mix(rng, n)
        low = [rng.choice([0.0, w, max(0.0, w - 0.05)]) for w in mix]
        high = [rng.choice([1.0, w, min(1.0, w + 0.05)]) for w in mix]
        solved = [w + rng.choice([0.0, 1e-17, rng.uniform(-1e-8, 1e-8)]) for w in mix]
        assert _native.exact_weights(solved, low, high) == reference.exact_weights(
            solved, low, high)
