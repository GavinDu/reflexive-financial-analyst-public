"""Atomic strict tax-rate source contract, no legal or brokerage authority."""

from __future__ import annotations

import os
from copy import deepcopy

import pytest

from rfa.tax import load_law, prepare
from rfa.tax_law_sources import MAX_LAW_BYTES, validated_asset_rates

VALID = """year: 2026
verified: false
asset_rates:
  ordinary: 0.452
  long_term: 0.252
  gold_long_term: 0.382
  llc_profit: 0.444
  by_ticker:
    SPY: 0.32
inputs_to_confirm:
  - verify legal authority
"""


def law_file(tmp_path, body: str = VALID):
    dest = tmp_path / "2026.yaml"
    dest.write_text(body, encoding="utf-8")
    return dest


def test_valid_planning_rate_snapshot_is_explicitly_not_authority(tmp_path):
    law_file(tmp_path)
    law = load_law(2026, law_dir=tmp_path)
    rates = validated_asset_rates(law)
    assert rates["default"] == 0.452
    assert rates["SPY"] == 0.32
    assert rates["GLD"] == 0.382
    assert rates["BTC-USD"] == 0.252
    assert law["original_tax_authority_attested"] is False
    assert len(law["source_sha256"]) == 64
    assert law == load_law("2026", law_dir=tmp_path)


@pytest.mark.parametrize(
    "line",
    [
        "  ordinary: nan",
        "  ordinary: .nan",
        "  ordinary: .inf",
        "  ordinary: -.inf",
        "  ordinary: -0.3",
        "  ordinary: 1.2",
        "  ordinary: true",
        "  ordinary: '0.45'",
        "  ordinary: null",
        "  ordinary: 1e1000000",
    ],
)
def test_ordinary_rate_never_becomes_coerced_or_invalid(tmp_path, line):
    law_file(tmp_path, VALID.replace("  ordinary: 0.452", line))
    with pytest.raises(ValueError, match="rate"):
        load_law(2026, law_dir=tmp_path)


@pytest.mark.parametrize("key", ["ordinary", "long_term", "gold_long_term"])
def test_absent_required_rate_denied(tmp_path, key):
    content = "\n".join(x for x in VALID.split("\n") if not x.startswith(f"  {key}:"))
    law_file(tmp_path, content)
    with pytest.raises(ValueError, match="missing explicit"):
        load_law(2026, law_dir=tmp_path)


def test_duplicate_nested_keys_not_overridden_by_last_wins(tmp_path):
    law_file(
        tmp_path,
        VALID.replace("  ordinary: 0.452", "  ordinary: 0.452\n  ordinary: 0.0"),
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_law(2026, law_dir=tmp_path)


def test_duplicated_by_ticker_after_case_fold_denied(tmp_path):
    law_file(tmp_path, VALID.replace("    SPY: 0.32", "    SPY: 0.32\n    spy: 0.12"))
    with pytest.raises(ValueError, match="duplicate symbol"):
        load_law(2026, law_dir=tmp_path)


@pytest.mark.parametrize(
    "fragment",
    [
        "  custom: 0.11",
        "  by_ticker: [0.1, 0.2]",
        "  by_ticker:\n    SPY: false",
    ],
)
def test_unknown_or_coercive_rate_contract_denied(tmp_path, fragment):
    law_file(tmp_path, VALID.replace("  by_ticker:\n    SPY: 0.32", fragment))
    with pytest.raises(ValueError):
        load_law(2026, law_dir=tmp_path)


def test_yaml_aliases_cannot_smuggle_conflicting_assumptions(tmp_path):
    law_file(
        tmp_path,
        VALID.replace("  ordinary: 0.452", "  ordinary: &rate 0.452").replace(
            "  long_term: 0.252", "  long_term: *rate"
        ),
    )
    with pytest.raises(ValueError, match="aliases"):
        load_law(2026, law_dir=tmp_path)


@pytest.mark.parametrize(
    "year", [True, False, "../2026", "2026/../../x", "2199", 2026.0]
)
def test_year_requires_bounded_exact_vintage(tmp_path, year):
    law_file(tmp_path)
    with pytest.raises(ValueError, match="year"):
        load_law(year, law_dir=tmp_path)


def test_mismatched_file_year_and_coercive_year_denied(tmp_path):
    law_file(tmp_path, VALID.replace("year: 2026", "year: '2026'"))
    with pytest.raises(ValueError, match="year"):
        load_law(2026, law_dir=tmp_path)


def test_symlink_hardlink_and_oversized_law_sources_denied(tmp_path):
    source = law_file(tmp_path)
    other = tmp_path / "other.yaml"
    other.symlink_to(source)
    with pytest.raises(ValueError, match="linked"):
        _unsafe_path(other)
    extra = tmp_path / "hardlink.yaml"
    os.link(source, extra)
    with pytest.raises(ValueError, match="linked"):
        load_law(2026, tmp_path)
    extra.unlink()
    source.write_text(VALID + "#" * MAX_LAW_BYTES)
    with pytest.raises(ValueError, match="bounded|limit"):
        load_law(2026, tmp_path)


def _unsafe_path(path):
    # Exercise the source reader through the public contract using a symlink
    # named 2026.yaml in a distinct parent directory.
    fake = path.parent / "fake"
    fake.mkdir(exist_ok=True)
    alias = fake / "2026.yaml"
    alias.symlink_to(path)
    return load_law(2026, fake)


def test_forged_verified_flag_not_accepted_as_tax_authority(tmp_path):
    law_file(tmp_path, VALID.replace("verified: false", "verified: true"))
    with pytest.raises(ValueError, match="self-attest"):
        load_law(2026, tmp_path)


@pytest.mark.parametrize(
    "key,value",
    [
        ("source_file", "forged-source"),
        ("source_sha256", "a" * 64),
        ("original_tax_authority_attested", "true"),
    ],
)
def test_forged_source_metadata_must_not_enter_law_receipts(tmp_path, key, value):
    law_file(tmp_path, VALID + f"{key}: {value}\n")
    with pytest.raises(ValueError, match="provenance"):
        load_law(2026, tmp_path)


def test_local_prepare_honors_provenance_without_mutating_input(tmp_path):
    law_dir = tmp_path / "law"
    law_dir.mkdir()
    law_file(law_dir)
    profile = tmp_path / "profile.yaml"
    profile.write_text("tax_year: 2026\ninputs_to_confirm: []\n")
    lots = tmp_path / "lots.csv"
    lots.write_text(
        "ticker,quantity,cost_basis_per_unit,acquired_at,account,tax_character\n"
    )
    document = {"book": {"positions": [{"ticker": "CASH", "weight": 1.0}]}}
    snap = deepcopy(document)
    result = prepare(document, profile_path=profile, lots_path=lots, law_dir=law_dir)
    assert document == snap
    assert result["tax_costs"]["asset_rates"]["SPY"] == 0.32
    assert result["tax_costs"]["original_tax_authority_attested"] is False
    assert (
        result["tax_costs"]["law_source_sha256"]
        == load_law(2026, law_dir)["source_sha256"]
    )


def test_rate_mapping_function_does_not_mutate_input():
    law = {"asset_rates": {"ordinary": 0.5, "long_term": 0.3, "gold_long_term": 0}}
    snapshot = deepcopy(law)
    result = validated_asset_rates(law)
    assert law == snapshot
    assert result["IAU"] == 0.0


@pytest.mark.parametrize("bad", [False, True, 0, "", 2026.0])
def test_explicit_invalid_prepare_year_never_falls_back_to_profile(tmp_path, bad):
    law_dir = tmp_path / "law"
    law_dir.mkdir()
    law_file(law_dir)
    profile = tmp_path / "profile.yaml"
    profile.write_text("tax_year: 2026\n")
    lots = tmp_path / "lots.csv"
    lots.write_text(
        "ticker,quantity,cost_basis_per_unit,acquired_at,account,tax_character\n"
    )
    with pytest.raises(ValueError, match="year"):
        prepare(
            {"book": {"positions": []}},
            profile_path=profile,
            lots_path=lots,
            law_dir=law_dir,
            year=bad,
        )
