"""#147: equity v1 cannot silently model crypto aliases or weekend trades."""

from __future__ import annotations

from hashlib import sha256

import pandas as pd
import pytest

from reflexive.research import engine_comparison, nautilus


def _panels(symbols=("GLD", "VOO", "IBIT"), *, index=None):
    idx = pd.bdate_range("2026-11-09", periods=5, tz="UTC") if index is None else index
    prices = pd.DataFrame(
        {symbol: [100.0 + i for i in range(len(idx))] for symbol in symbols},
        index=idx,
        dtype=float,
    )
    targets = pd.DataFrame(
        {symbol: [0.2] for symbol in symbols}, index=idx[:1], dtype=float
    )
    return prices, targets


def _preflight(prices, weights):
    return nautilus._validate_inputs(
        prices, weights, starting_balance=1_000_000.0, cost_bps=5.0
    )


@pytest.mark.parametrize(
    "alias",
    [
        "BTC",
        "ETH",
        "SOL",
        "PAXG",
        "DOGE",
        "USDT",
        "USDC",
        "btc",
        "eth",
        "BTC-USD",
        "ETH-USD",
        "PAXG-USD",
    ],
)
def test_ambiguous_spot_alias_refused_before_native_library_import(monkeypatch, alias):
    close, targets = _panels((alias,))
    monkeypatch.setattr(
        nautilus,
        "_validate_installed_engine",
        lambda: (_ for _ in ()).throw(
            AssertionError("must not import or instantiate native engine")
        ),
    )
    with pytest.raises(ValueError, match="equity-only"):
        _preflight(close, targets)
    with pytest.raises(ValueError, match="equity-only"):
        nautilus.run_nautilus_backtest(close, targets)


def test_familiar_etfs_and_explicitly_listed_crypto_etp_stay_equity_candidates():
    close, targets = _panels()
    assert _preflight(close, targets) is None


@pytest.mark.parametrize("weekend", ["2026-11-14", "2026-11-15"])
def test_weekend_marks_rejected_before_native_or_order_creation(monkeypatch, weekend):
    idx = pd.DatetimeIndex(
        [
            pd.Timestamp("2026-11-12T20:00:00Z"),
            pd.Timestamp("2026-11-13T20:00:00Z"),
            pd.Timestamp(weekend + "T20:00:00Z"),
            pd.Timestamp("2026-11-16T20:00:00Z"),
        ]
    )
    close, weights = _panels(("GLD",), index=idx)
    monkeypatch.setattr(
        nautilus,
        "_validate_installed_engine",
        lambda: (_ for _ in ()).throw(
            AssertionError("native event engine called before weekend denial")
        ),
    )
    with pytest.raises(ValueError, match="weekend bar"):
        _preflight(close, weights)
    with pytest.raises(ValueError, match="weekend bar"):
        nautilus.run_nautilus_backtest(close, weights)


def _write_source(tmp_path, prices, targets):
    a = tmp_path / "prices.csv"
    b = tmp_path / "targets.csv"

    def save(path, frame):
        lines = ["asof," + ",".join(frame.columns)]
        for stamp, series in frame.iterrows():
            lines.append(
                stamp.isoformat().replace("+00:00", "Z")
                + ","
                + ",".join(str(float(v)) for v in series)
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return sha256(path.read_bytes()).hexdigest()

    return a, b, save(a, prices), save(b, targets)


@pytest.mark.parametrize("bad_kind", ["untyped-crypto", "weekend-equity"])
def test_source_bound_three_engine_comparison_fails_before_any_engine(
    tmp_path, monkeypatch, bad_kind
):
    if bad_kind == "untyped-crypto":
        close, weights = _panels(("BTC",))
        reason = "equity-only"
    else:
        idx = pd.DatetimeIndex(
            [
                pd.Timestamp("2026-11-12T20:00:00Z"),
                pd.Timestamp("2026-11-13T20:00:00Z"),
                pd.Timestamp("2026-11-14T20:00:00Z"),
                pd.Timestamp("2026-11-16T20:00:00Z"),
            ]
        )
        close, weights = _panels(("GLD",), index=idx)
        reason = "weekend bar"
    prices, targets, ph, th = _write_source(tmp_path, close, weights)
    invoked = []

    def no_engine(*args, **kwargs):
        invoked.append(True)
        raise AssertionError("no engine should run for invalid event clock")

    monkeypatch.setattr(engine_comparison, "run_engine_comparison", no_engine)
    with pytest.raises(ValueError, match=reason):
        engine_comparison.run_consumed_source_engine_comparison(
            str(prices),
            str(targets),
            expected_prices_sha256=ph,
            expected_targets_sha256=th,
        )
    assert invoked == []
