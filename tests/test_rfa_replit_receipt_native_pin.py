"""An operator-selected native engine policy must not be chosen by a receipt."""
from __future__ import annotations

import json

import pytest
from test_manifest_evidence_forwarding import HEAD, bundle, write_evidence

from scripts.rfa_replit_receipt_gate import evaluate, main

RC9 = "2.0.0rc9"
V1 = "1.231.0"


def good():
    return bundle(V1)[0]


@pytest.mark.parametrize("expected,reported,accepted", [
    (RC9, RC9, True), (RC9, V1, False), (V1, RC9, False), (V1, V1, True),
])
def test_exact_native_pin(expected, reported, accepted):
    receipt = good()
    receipt["replit"]["nautilus_trader"] = reported
    result = evaluate(receipt, expected_head=HEAD, expected_nautilus=expected, **bundle(V1)[2])
    assert result["expected_nautilus"] == expected
    assert (result["status"] == "REVIEW_UNTRUSTED_RECEIPT") is accepted
    assert ("NATIVE_DISTRIBUTION_PINS_UNVERIFIED" in result["issues"]) is not accepted
    assert result["merge_permitted"] is False
    assert result["e2e_independently_verified"] is False
    assert result["broker_execution_allowed"] is False


@pytest.mark.parametrize("bad", [None, True, [], "latest", "2.0.0", "2.0.0rc10"])
def test_unsupported_operator_pin_rejected(bad):
    with pytest.raises(ValueError, match="expected_nautilus"):
        evaluate(good(), expected_head=HEAD, expected_nautilus=bad)


def test_receipt_cannot_select_own_pin_or_bypass_other_gates():
    receipt = good()
    receipt["expected_nautilus"] = RC9
    receipt["replit"].update(nautilus_trader=RC9, clean_checkout=False)
    receipt["tests"]["ruff"]["status"] = "failed"
    report = evaluate(receipt, expected_head=HEAD, **bundle(V1)[2])
    assert "NATIVE_DISTRIBUTION_PINS_UNVERIFIED" in report["issues"]
    report = evaluate(receipt, expected_head=HEAD, expected_nautilus=RC9, **bundle(V1)[2])
    assert report["status"] == "BLOCKED"
    assert "NOT_CLEAN_ORIGINAL_RFA_CHECKOUT" in report["issues"]
    assert "RUFF_NOT_CLEAN" in report["issues"]
    assert report["merge_permitted"] is False


def test_cli_rc9_explicit_policy_stays_nonzero(tmp_path, capsys):
    receipt = good()
    receipt["replit"]["nautilus_trader"] = RC9
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(receipt), encoding="utf-8")
    assert main(["--receipt", str(path), "--expected-head", HEAD,
                 "--expected-nautilus", RC9, *write_evidence(tmp_path, bundle(V1)[2])]) == 3
    assert json.loads(capsys.readouterr().out)["expected_nautilus"] == RC9
