"""#227: tax profile is untrusted local research, not tax/broker evidence."""

from __future__ import annotations

import os
from copy import deepcopy

import pytest

from rfa.tax import prepare
from rfa.tax_profile_sources import (
    MAX_PROFILE_BYTES,
    load_local_profile,
    validate_profile,
)

PROFILE = """tax_year: 2026
filing_status: single
state: CA
zip: '00000'
w2_wages: 185000
status: planned
llc:
  status: planned
  start_date: null
  annual_net_profit: null
  professional_services: true
other_inputs:
  retirement_contributions: null
  savings_yield: null
  mortgage_interest: null
  property_tax: null
  realized_gains_this_year: null
inputs_to_confirm:
  - filing status
"""
LAW = """year: 2026
asset_rates:
  ordinary: 0.4
  long_term: 0.2
  gold_long_term: 0.3
inputs_to_confirm: []
"""


def _write(tmp_path, text=PROFILE):
    path = tmp_path / "profile.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_typed_profile_custody_and_nonmutation(tmp_path):
    path = _write(tmp_path)
    out = load_local_profile(path)
    assert out["tax_year"] == 2026 and out["zip"] == "00000"
    assert out["original_profile_custody_attested"] is False
    assert len(out["source_sha256"]) == 64
    assert load_local_profile(path) == out
    doc = {
        "tax_year": 2026,
        "llc": {"professional_services": False},
        "other_inputs": {"realized_gains_this_year": -20},
    }
    before = deepcopy(doc)
    assert validate_profile(doc) == before and doc == before


@pytest.mark.parametrize(
    "bad",
    [
        "tax_year: false\n",
        "tax_year: '2026'\n",
        "tax_year: 2026.0\n",
        "tax_year: 2200\n",
        "filing_status: single\n",
        PROFILE.replace("w2_wages: 185000", "w2_wages: .nan"),
        PROFILE.replace("w2_wages: 185000", "w2_wages: .inf"),
        PROFILE.replace("w2_wages: 185000", "w2_wages: -1"),
        PROFILE.replace("w2_wages: 185000", "w2_wages: '185000'"),
        PROFILE.replace(
            "w2_wages: 185000", "w2_wages: 100000000000000000000000000000000000000"
        ),
        PROFILE.replace("zip: '00000'", "zip: true"),
        PROFILE.replace("zip: '00000'", "zip: '0792'"),
        PROFILE.replace("state: CA", "state: NYC"),
        PROFILE.replace("status: planned", "status: approved"),
        PROFILE.replace(
            "  professional_services: true", "  professional_services: yes"
        ),
        PROFILE.replace("  professional_services: true", "  professional_services: 1"),
        PROFILE.replace("  start_date: null", "  start_date: tomorrow"),
        PROFILE.replace("  start_date: null", "  start_date: 2026-01-02"),
        PROFILE.replace("  annual_net_profit: null", "  annual_net_profit: .nan"),
        PROFILE.replace("  savings_yield: null", "  savings_yield: -1"),
        PROFILE.replace("  property_tax: null", "  property_tax: false"),
        PROFILE.replace("  savings_yield: null", "  unexpected_field: 1"),
        PROFILE + "broker_execution_allowed: true\n",
        PROFILE.replace("  - filing status", "  - " + "x" * 300),
        "tax_year: 2026\ntax_year: 2027\n",
        "tax_year: &year 2026\nfiling_status: *year\n",
        "tax_year: 2026\n---\nstatus: planned\n",
        "tax_year: 2026\n\x00\n",
    ],
)
def test_malformed_profile_fails_closed(tmp_path, bad):
    with pytest.raises(ValueError):
        load_local_profile(_write(tmp_path, bad))


def test_duplicated_confirmation_and_bare_zero_zip(tmp_path):
    bad = PROFILE.replace("  - filing status", "  - filing status\n  - filing status")
    with pytest.raises(ValueError, match="duplicate"):
        load_local_profile(_write(tmp_path, bad))
    valid = PROFILE.replace("zip: '00000'", "zip: 07928")
    assert load_local_profile(_write(tmp_path, valid))["zip"] == "07928"


def test_absent_vs_unsafe_path(tmp_path):
    absent = tmp_path / "absent.yaml"
    assert load_local_profile(absent) == {
        "status": "missing",
        "original_profile_custody_attested": False,
    }
    absent.symlink_to(tmp_path / "gone")
    with pytest.raises(ValueError, match="linked"):
        load_local_profile(absent)
    file = _write(tmp_path)
    other = tmp_path / "hardlink.yaml"
    os.link(file, other)
    with pytest.raises(ValueError, match="linked"):
        load_local_profile(file)
    other.unlink()
    file.write_bytes(b"\xff")
    with pytest.raises(ValueError, match="UTF-8"):
        load_local_profile(file)
    file.write_bytes(b"x" * (MAX_PROFILE_BYTES + 1))
    with pytest.raises(ValueError, match="bounded"):
        load_local_profile(file)


def test_prepare_source_hash_and_absent_profile_fail_closed(tmp_path):
    law_dir = tmp_path / "law"
    law_dir.mkdir()
    (law_dir / "2026.yaml").write_text(LAW)
    lots = tmp_path / "lots.csv"
    lots.write_text(
        "ticker,quantity,cost_basis_per_unit,acquired_at,account,tax_character\n"
    )
    doc = {"book": {"positions": [{"ticker": "CASH"}]}}
    before = deepcopy(doc)
    valid = prepare(doc, profile_path=_write(tmp_path), law_dir=law_dir, lots_path=lots)
    assert doc == before
    assert (
        valid["tax_costs"]["profile_source_sha256"]
        == valid["tax_costs"]["profile"]["source_sha256"]
    )
    assert valid["tax_costs"]["original_profile_custody_attested"] is False
    absent = prepare(
        doc, profile_path=tmp_path / "absent", law_dir=law_dir, lots_path=lots
    )
    assert absent["tax_costs"]["status"] == "needs_confirmation"
    assert absent["tax_costs"]["profile_source_sha256"] is None
    assert any(
        "Tax profile source missing" in s
        for s in absent["tax_costs"]["inputs_to_confirm"]
    )
