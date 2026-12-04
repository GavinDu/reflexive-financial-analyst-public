"""P40 challenger: paper adapter must never duplicate or conceal order inputs."""
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from rfa.paper_simulation import apply


NOW = "2026-11-06T14:03:00Z"


def order(ident="o1"):
    return {"order_id": ident, "symbol": "SPY", "side": "BUY",
            "quantity": 10, "limit_price": 101.0,
            "lot_size": 1, "plan_asof": "2026-11-06T14:00:00Z"}


def bar():
    return {"start_at": "2026-11-06T14:01:00Z",
            "end_at": "2026-11-06T14:02:00Z",
            "quote_asof": "2026-11-06T14:00:59Z",
            "bid": 99.9, "ask": 100.1, "volume": 10000,
            "volatility": 0.01, "halted": False}


def doc(orders=None):
    return {"schema": "rfa/1", "asof": "2026-11-06T14:00:00Z",
            "order_plan": {"mode": "paper_only",
                           "orders": orders if orders is not None else [order()]}}


def run(tmp_path, document, events=None, assumptions=None):
    path = tmp_path / "bars.json"
    path.write_text(json.dumps(events if events is not None else {"o1": bar()}))
    return apply(document, bars=path, evaluated_at=NOW, assumptions=assumptions)


def test_unique_valid_paper_order_and_bar_remain_research_only(tmp_path):
    document = doc()
    before = deepcopy(document)
    result = run(tmp_path, document)["paper_simulation"]
    assert result["n_fills"] == 1
    assert result["fills"][0]["order_id"] == "o1"
    assert result["broker_execution_allowed"] is False
    assert result["promotion_authorized"] is False
    assert document == before


def test_duplicate_order_id_cannot_reuse_one_bar_as_two_fills(tmp_path):
    with pytest.raises(ValueError, match="duplicate or invalid"):
        run(tmp_path, doc(orders=[order(), order()]))


@pytest.mark.parametrize("bad", [None, False, 0, "", {}, (1,)])
def test_present_malformed_order_inventory_refused(tmp_path, bad):
    document = doc()
    document["order_plan"]["orders"] = bad
    with pytest.raises(ValueError, match="malformed paper simulation order list"):
        run(tmp_path, document)


@pytest.mark.parametrize("bad", [None, False, 0, "", []])
def test_present_malformed_order_plan_refused(tmp_path, bad):
    document = doc()
    document["order_plan"] = bad
    with pytest.raises(ValueError, match="malformed paper simulation order plan"):
        run(tmp_path, document)


@pytest.mark.parametrize("bad", [False, 0, "", []])
def test_invalid_assumption_container_not_silently_defaulted(tmp_path, bad):
    with pytest.raises(ValueError, match="assumptions must be a mapping"):
        run(tmp_path, doc(), assumptions=bad)


def test_nonpaper_order_list_is_not_silently_discarded(tmp_path):
    document = doc()
    document["order_plan"]["mode"] = "live"
    with pytest.raises(ValueError, match="refuses non-paper"):
        run(tmp_path, document)


def test_unknown_execution_bar_id_is_refused(tmp_path):
    with pytest.raises(ValueError, match="unmatched paper order IDs"):
        run(tmp_path, doc(), events={"o1": bar(), "unrelated": bar()})


def test_missing_bar_is_explicitly_blocked_not_reused_or_filled(tmp_path):
    result = run(tmp_path, doc(), events={})["paper_simulation"]
    assert result["n_fills"] == 0
    assert result["fills"][0]["status"] == "blocked"
    assert result["fills"][0]["reason_code"] == "missing_or_invalid_paper_fill_inputs"
    assert result["broker_execution_allowed"] is False


def test_duplicate_source_json_bar_or_ask_key_is_rejected(tmp_path):
    path = tmp_path / "double.json"
    row = json.dumps(bar())
    path.write_text('{"o1":' + row + ',"o1":' + row + '}')
    with pytest.raises(ValueError, match="duplicate paper execution bar JSON key"):
        apply(doc(), bars=path, evaluated_at=NOW)
    path.write_text('{"o1":{"ask":100.0,"ask":101.0}}')
    with pytest.raises(ValueError, match="duplicate paper execution bar JSON key"):
        apply(doc(), bars=path, evaluated_at=NOW)


def test_python_and_cli_reject_duplicate_order_id_equally(tmp_path):
    document = doc(orders=[order(), order()])
    bars = tmp_path / "bars.json"
    bars.write_text(json.dumps({"o1": bar()}))
    with pytest.raises(ValueError, match="duplicate or invalid"):
        apply(document, bars=bars, evaluated_at=NOW)
    root = Path(__file__).resolve().parents[1]
    process = subprocess.run(
        [sys.executable, "scripts/rfa-paper-sim", "--bars", str(bars),
         "--evaluated-at", NOW],
        cwd=root, input=json.dumps(document), capture_output=True, text=True)
    assert process.returncode != 0
    assert "duplicate or invalid simulated paper order IDs" in process.stderr
