"""#217: composed candidate cost estimator with hardened law/lot/profile inputs."""

from copy import deepcopy

import pytest

from rfa.tax import evaluate, prepare

LAW = """year: 2026
asset_rates:
  ordinary: 0.4
  long_term: 0.2
  gold_long_term: 0.3
inputs_to_confirm: []
"""
PROFILE = "tax_year: 2026\nstatus: planned\ninputs_to_confirm: []\n"
HEADER = "ticker,quantity,cost_basis_per_unit,acquired_at,account,tax_character\n"


def _sources(tmp_path):
    law_dir = tmp_path / "law"
    law_dir.mkdir(exist_ok=True)
    (law_dir / "2026.yaml").write_text(LAW)
    profile = tmp_path / "profile.yaml"
    profile.write_text(PROFILE)
    lots = tmp_path / "lots.csv"
    lots.write_text(HEADER + "SPY,10,400,2020-01-01,taxable,long_term\n")
    return law_dir, profile, lots


def _doc():
    return {
        "schema": "rfa/1",
        "book": {
            "total_market_value": 10000.0,
            "positions": [
                {"ticker": "SPY", "weight": 0.5, "market_value": 5000.0},
                {"ticker": "GLD", "weight": 0.3, "market_value": 3000.0},
                {"ticker": "CASH", "weight": 0.2, "market_value": 2000.0},
            ],
        },
        "proposal": {
            "status": "candidate",
            "assets": ["SPY", "GLD", "CASH"],
            "weights": [0.4, 0.4, 0.2],
            "trading_cost": 0.001,
        },
    }


def _prepared(tmp_path):
    law, profile, lots = _sources(tmp_path)
    return prepare(_doc(), law_dir=law, profile_path=profile, lots_path=lots)


def test_pit_source_flags_and_modeled_costs_integrated(tmp_path):
    src = _prepared(tmp_path)
    copy = deepcopy(src)
    ev = evaluate(src)["tax_costs"]
    assert src == copy
    assert ev["profile_source_sha256"] == copy["tax_costs"]["profile_source_sha256"]
    assert ev["law_source_sha256"] == copy["tax_costs"]["law_source_sha256"]
    assert ev["original_profile_custody_attested"] is False
    assert ev["original_tax_authority_attested"] is False
    assert ev["original_broker_lot_receipts_attested"] is False
    assert ev["sell_blocked_tickers"] == ["GLD"]
    assert ev["evaluation_status"] == "complete"  # GLD is bought, not sold
    assert ev["evaluation"]["estimated_tax"] == pytest.approx(400)
    assert ev["evaluation"]["estimated_trading_cost"] == pytest.approx(10)
    assert ev["evaluation"]["estimated_all_in_cost"] == pytest.approx(410)
    assert "broker_execution_allowed" not in ev["evaluation"]


def test_blocked_etf_sale_remains_unknown_tax_not_zero(tmp_path):
    doc = _prepared(tmp_path)
    doc["proposal"]["weights"] = [0.5, 0.2, 0.3]
    ev = evaluate(doc)["tax_costs"]["evaluation"]
    assert ev["blocked_sales"] == ["GLD"]
    assert ev["estimated_tax"] is None
    assert ev["estimated_all_in_cost"] is None


@pytest.mark.parametrize(
    "bad", [None, True, False, "0", float("nan"), float("inf"), -0.1, 1.5]
)
def test_coercive_cost_never_becomes_free_trade(tmp_path, bad):
    doc = _prepared(tmp_path)
    doc["proposal"]["trading_cost"] = bad
    with pytest.raises(ValueError, match="trading cost"):
        evaluate(doc)


@pytest.mark.parametrize("flag", ["false", "true", 0, 1, None, [], {}])
def test_untrusted_repair_metadata_rejected(tmp_path, flag):
    doc = _prepared(tmp_path)
    doc["proposal"]["risk_budget_repair"] = flag
    with pytest.raises(ValueError, match="risk_budget_repair"):
        evaluate(doc)


@pytest.mark.parametrize("bad", [[0.4], [0.4, 0.4], [0.4, 0.4, 0.2, 0.0]])
def test_truncated_or_extra_targets_rejected(tmp_path, bad):
    doc = _prepared(tmp_path)
    doc["proposal"]["weights"] = bad
    with pytest.raises(ValueError, match="lengths differ"):
        evaluate(doc)


def test_omitted_held_symbol_and_forged_book_rejected(tmp_path):
    doc = _prepared(tmp_path)
    doc["proposal"]["assets"] = ["SPY", "GLD"]
    doc["proposal"]["weights"] = [0.6, 0.4]
    with pytest.raises(ValueError, match="omitted an existing"):
        evaluate(doc)
    doc = _prepared(tmp_path)
    doc["book"]["positions"][0]["market_value"] += 100
    with pytest.raises(ValueError, match="do not reconcile"):
        evaluate(doc)


def test_explicit_repair_boolean_is_not_broker_policy(tmp_path):
    doc = _prepared(tmp_path)
    doc["proposal"]["risk_budget_repair"] = True
    tax = evaluate(doc)["tax_costs"]
    assert tax["evaluation"]["risk_budget_exempt"] is True
    assert tax["original_profile_custody_attested"] is False
    assert tax["original_broker_lot_receipts_attested"] is False


def test_non_candidate_remains_not_applicable(tmp_path):
    doc = _prepared(tmp_path)
    doc["proposal"]["status"] = "not_candidate"
    assert evaluate(doc)["tax_costs"]["evaluation_status"] == "not_applicable"
