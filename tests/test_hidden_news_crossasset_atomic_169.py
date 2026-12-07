"""#169: cross-asset row repetition cannot manufacture independent news lift."""

from __future__ import annotations

import pandas as pd

from reflexive.research.hidden.effectiveness import (
    _summarize_incremental,
    _verdict,
)


def _matched_two():
    days = pd.date_range("2024-01-02", periods=2, freq="90D", tz="UTC")
    base = pd.DataFrame({"date": days, "ll_gain": [0.0, 0.0]})
    news = pd.DataFrame({"date": days, "ll_gain": [0.10, 0.10]})
    return _summarize_incremental(base, news)


def test_many_cross_asset_copies_cannot_manufacture_independent_effectiveness():
    one = _matched_two()
    assert one["verdict"].startswith("INCONCLUSIVE")
    repeated = {
        f"asset{i:03d}": {
            "news_incremental": one,
            "news_incremental_shrunk_k20": one,
        }
        for i in range(100)
    }
    statement = _verdict(repeated)
    assert statement.startswith("INCONCLUSIVE (original source PIT")
    assert statement.count("MODELED_POSITIVE_UNVERIFIED") == 0
    assert "cross-asset/event dependence" in statement
    assert "model-trial multiplicity" in statement
    assert "asset000/news_incremental" in statement
    assert "asset099/news_incremental_shrunk_k20" in statement


def test_many_duplicated_six_fold_positive_assets_not_global_effectiveness():
    dates = pd.date_range("2024-01-02", periods=6, freq="90D", tz="UTC")
    base = pd.DataFrame({"date": dates, "ll_gain": [0.0] * 6})
    news = pd.DataFrame({"date": dates, "ll_gain": [0.1] * 6})
    modeled = _summarize_incremental(base, news)
    assert modeled["verdict"] == "EFFECTIVE"  # local descriptive statistic
    one_asset = {"GLD": {"news_incremental": modeled}}
    statement = _verdict(one_asset)
    assert statement.startswith("INCONCLUSIVE")
    assert "MODELED_POSITIVE_UNVERIFIED" in statement
    assert "EFFECTIVE" not in statement
    # Adding 50 correlated assets makes no false global statistical pass.
    expanded = {f"ETF-{i}": {"news_incremental": modeled} for i in range(50)}
    pooled = _verdict(expanded)
    assert pooled.startswith("INCONCLUSIVE")
    assert "MODELED_POSITIVE_UNVERIFIED" in pooled
    assert "EFFECTIVE" not in pooled


def test_negative_missing_and_no_assets_are_not_promoted():
    assert _verdict({}) == "NO DATA"
    analysis = {
        "GLD": {"news_incremental": {"n_folds": 6, "verdict": "NOT EFFECTIVE"}},
        "VOO": {
            "news_incremental": {
                "n_folds": 0,
                "verdict": "INCONCLUSIVE (unmatched folds)",
            }
        },
    }
    result = _verdict(analysis)
    assert result.startswith("INCONCLUSIVE")
    assert "GLD/news_incremental: MODELED_NEGATIVE" in result
    assert "VOO/news_incremental: INCONCLUSIVE" in result
    assert "MODELED_POSITIVE_UNVERIFIED" not in result
