"""Model preparation must never exempt SPY/QQQ sells without local lots."""

from copy import deepcopy

import pytest
import yaml

from rfa.tax import prepare


def _sources(tmp_path, lot_lines):
    law_dir = tmp_path / "law"
    law_dir.mkdir()
    (law_dir / "2026.yaml").write_text(
        yaml.safe_dump(
            {
                "year": 2026,
                "asset_rates": {
                    "ordinary": 0.4,
                    "long_term": 0.2,
                    "gold_long_term": 0.2,
                },
                "inputs_to_confirm": [],
            }
        )
    )
    profile = tmp_path / "tax_profile.yaml"
    profile.write_text("tax_year: 2026\ninputs_to_confirm: []\n")
    lots = tmp_path / "lots.csv"
    lots.write_text(
        "ticker,quantity,cost_basis_per_unit,acquired_at,account,tax_character\n"
        + lot_lines
    )
    return profile, lots, law_dir


def _book():
    return {
        "schema": "rfa/1",
        "book": {
            "positions": [
                {"ticker": "SPY", "weight": 0.5},
                {"ticker": "QQQ", "weight": 0.3},
                {"ticker": "CASH", "weight": 0.2},
            ]
        },
    }


def test_spy_and_qqq_are_not_tax_basis_exempt_and_cash_is(tmp_path):
    profile, lots, law_dir = _sources(tmp_path, "")
    original = _book()
    before = deepcopy(original)
    result = prepare(original, profile_path=profile, lots_path=lots, law_dir=law_dir)
    assert original == before
    assert result["tax_costs"]["sell_blocked_tickers"] == ["QQQ", "SPY"]
    assert result["tax_costs"]["lot_ready_by_ticker"]["CASH"] is False
    assert result["tax_costs"]["status"] == "needs_confirmation"
    for key in (
        "original_broker_lot_receipts_attested",
        "lot_quantity_reconciled_to_book",
        "tax_basis_independently_verified",
    ):
        assert result["tax_costs"][key] is False


def test_only_fully_local_format_valid_etf_is_unblocked(tmp_path):
    profile, lots, law_dir = _sources(
        tmp_path, "SPY,10,500,2022-01-01,taxable,long_term\n"
    )
    result = prepare(_book(), profile_path=profile, lots_path=lots, law_dir=law_dir)
    assert result["tax_costs"]["lot_ready_by_ticker"]["SPY"] is True
    assert result["tax_costs"]["sell_blocked_tickers"] == ["QQQ"]


@pytest.mark.parametrize(
    "lot",
    [
        "SPY,,,2022-01-01,taxable,long_term\n",
        "SPY,10,500,2022-01-01,,long_term\n",
        "SPY,10,500,,taxable,long_term\n",
    ],
)
def test_incomplete_held_etf_lot_never_marked_ready(tmp_path, lot):
    profile, lots, law_dir = _sources(tmp_path, lot)
    result = prepare(_book(), profile_path=profile, lots_path=lots, law_dir=law_dir)
    assert "SPY" in result["tax_costs"]["sell_blocked_tickers"]
    assert result["tax_costs"]["lot_ready_by_ticker"]["SPY"] is False


def test_bogus_etf_lot_basis_rejected_before_prepared_status(tmp_path):
    profile, lots, law_dir = _sources(
        tmp_path, "SPY,10,nan,2022-01-01,taxable,long_term\n"
    )
    with pytest.raises(ValueError, match="cost basis"):
        prepare(_book(), profile_path=profile, lots_path=lots, law_dir=law_dir)
