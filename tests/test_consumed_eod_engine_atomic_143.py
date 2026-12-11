"""#143: exact local source bytes, not DataFrame attrs, feed the engine."""

from __future__ import annotations

import os
from hashlib import sha256

import pandas as pd
import pytest

from data_loader.consumed_panels import read_consumed_eod_csv
from reflexive.research import engine_comparison


def _csv(tmp_path, name="prices", *, value=100.0):
    path = tmp_path / f"{name}.csv"
    if name == "prices":
        body = (
            "asof,SPY,GLD\n"
            f"2026-10-01T20:00:00Z,{value},100\n"
            "2026-10-02T20:00:00Z,101,101\n"
            "2026-10-05T20:00:00Z,102,101\n"
            "2026-10-06T20:00:00Z,103,102\n"
        )
    else:
        body = (
            "asof,SPY,GLD\n2026-10-01T20:00:00Z,0.4,0.2\n2026-10-05T20:00:00Z,0.3,0.5\n"
        )
    path.write_text(body, encoding="utf-8")
    return path, sha256(path.read_bytes()).hexdigest()


def test_content_receipt_is_actual_parsed_model_input_not_caller_attr(tmp_path):
    price, ph = _csv(tmp_path)
    source, receipt = read_consumed_eod_csv(price, role="prices", expected_sha256=ph)
    assert receipt["source_sha256"] == ph
    assert (
        receipt["normalized_observations_sha256"]
        == (source.attrs["analysis_observations_sha256"])
    )
    assert source.loc[pd.Timestamp("2026-10-01T20:00:00Z"), "SPY"] == 100.0
    assert receipt["local_source_bytes_parsed_into_frame"] is True
    assert receipt["vendor_first_available_attested"] is False
    assert receipt["first_available_at"] is None
    assert receipt["license_id"] == "unknown"
    assert receipt["redistribution_allowed"] is False
    assert receipt["broker_execution_allowed"] is False
    assert receipt["receipt_sha256"]
    again, same = read_consumed_eod_csv(price, role="prices", expected_sha256=ph)
    assert source.equals(again)
    assert same["source_sha256"] == receipt["source_sha256"]
    assert same["content_sha256"] == receipt["content_sha256"]
    assert same["receipt_sha256"] != receipt["receipt_sha256"]


def test_source_bound_facade_passes_real_parsed_frames_not_external_claim(
    tmp_path, monkeypatch
):
    price, ph = _csv(tmp_path)
    target, th = _csv(tmp_path, name="targets")
    called = []

    def fake_engine(close, weights, *, cost_bps, assumed_volume_per_bar=None):
        called.append((close.copy(), weights.copy(), cost_bps))
        assert close.iloc[0]["SPY"] == 100.0
        assert weights.iloc[-1]["GLD"] == 0.5
        return {
            "comparison": {
                "broker_execution_allowed": False,
                "promotion_authorized": False,
            }
        }

    monkeypatch.setattr(engine_comparison, "run_engine_comparison", fake_engine)
    out = engine_comparison.run_consumed_source_engine_comparison(
        str(price),
        str(target),
        expected_prices_sha256=ph,
        expected_targets_sha256=th,
        cost_bps=7.0,
    )
    assert len(called) == 1
    assert called[0][2] == 7.0
    receipts = out["comparison"]["source_consumption_receipts"]
    assert receipts["prices"]["source_sha256"] == ph
    assert receipts["targets"]["source_sha256"] == th
    assert out["comparison"]["local_parser_to_engine_input_bytes_bound"] is True
    assert out["comparison"]["actual_vendor_pit_publication_attested"] is False
    assert out["comparison"]["broker_execution_allowed"] is False

    # A claimed digest from a different "decorative" file must not authorize
    # use of the actual source bytes, even if an in-memory frame attr is forged.
    _other, other_hash = _csv(tmp_path, name="other", value=15.0)
    assert other_hash != ph
    with pytest.raises(ValueError, match="differ from pinned"):
        engine_comparison.run_consumed_source_engine_comparison(
            str(price),
            str(target),
            expected_prices_sha256=other_hash,
            expected_targets_sha256=th,
        )
    assert len(called) == 1


@pytest.mark.parametrize(
    "bad,reason",
    [
        ("asof,SPY\n2026-10-01,100\n", "offset-aware"),
        ("asof,SPY\n2026-10-01T20:00:00Z,nan\n", "invalid price"),
        ("asof,SPY\n2026-10-01T20:00:00Z,inf\n", "invalid price"),
        ("asof,SPY\n2026-10-01T20:00:00Z,-1\n", "invalid price"),
        ("asof,SPY\n2026-10-01T20:00:00Z,abc\n", "finite numeric"),
        ("asof,SPY\n2026-10-01T20:00:00Z,100,100\n", "row length"),
        ("asof,SPY,SPY\n2026-10-01T20:00:00Z,100,100\n", "distinct"),
        ("asof,CASH\n2026-10-01T20:00:00Z,100\n", "distinct"),
        (
            "asof,SPY\n2026-10-01T20:00:00Z,100\n2026-10-01T22:00:00Z,101\n",
            "strictly increasing",
        ),
        (
            "asof,SPY\n2026-10-01T20:00:00Z,100\n2026-09-30T20:00:00Z,101\n",
            "strictly increasing",
        ),
    ],
)
def test_malformed_price_panel_rejected_before_models(tmp_path, bad, reason):
    path = tmp_path / "bad.csv"
    path.write_text(bad)
    with pytest.raises(ValueError, match=reason):
        read_consumed_eod_csv(
            path, role="prices", expected_sha256=sha256(path.read_bytes()).hexdigest()
        )


def test_invalid_sparse_target_and_unknown_symbol_refuse_engine(tmp_path, monkeypatch):
    p, ph = _csv(tmp_path)
    t, _ = _csv(tmp_path, name="targets")
    t.write_text("asof,BTC\n2026-10-01T20:00:00Z,0.4\n")
    th = sha256(t.read_bytes()).hexdigest()
    monkeypatch.setattr(
        engine_comparison,
        "run_engine_comparison",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("engine must not run")
        ),
    )
    with pytest.raises(ValueError, match="universe"):
        engine_comparison.run_consumed_source_engine_comparison(
            str(p), str(t), expected_prices_sha256=ph, expected_targets_sha256=th
        )
    t.write_text("asof,SPY\n2026-10-01T20:00:00Z,1.1\n")
    with pytest.raises(ValueError, match="invalid price or target"):
        read_consumed_eod_csv(
            t, role="targets", expected_sha256=sha256(t.read_bytes()).hexdigest()
        )


@pytest.mark.parametrize("kind", ["symlink", "hardlink"])
def test_source_aliases_not_accepted_as_immutable_inputs(tmp_path, kind):
    original, ph = _csv(tmp_path)
    link = tmp_path / "linked.csv"
    if kind == "symlink":
        link.symlink_to(original)
    else:
        os.link(original, link)
    with pytest.raises(ValueError, match="linked|unsafe"):
        read_consumed_eod_csv(link, role="prices", expected_sha256=ph)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO required")
def test_named_pipe_fails_nonblocking_without_writer(tmp_path):
    source = tmp_path / "data.csv"
    os.mkfifo(source)
    with pytest.raises(ValueError, match="non-regular"):
        read_consumed_eod_csv(source, role="prices", expected_sha256="0" * 64)


def test_sparse_oversize_source_refused_before_hash_and_parse(tmp_path):
    source = tmp_path / "giant.csv"
    with source.open("wb") as fh:
        fh.truncate(8 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="bounded byte limit"):
        read_consumed_eod_csv(source, role="prices", expected_sha256="0" * 64)


@pytest.mark.parametrize(
    ("digest", "error"),
    [
        (None, TypeError),
        ("f" * 63, ValueError),
        ("ABCDEF" * 10 + "abcd", ValueError),
        (True, TypeError),
        ({}, TypeError),
    ],
)
def test_unpinned_source_rejected_without_read(tmp_path, digest, error):
    path = tmp_path / "missing.csv"
    with pytest.raises(error, match="SHA-256"):
        read_consumed_eod_csv(path, role="prices", expected_sha256=digest)


def test_consumed_panel_license_is_bound_into_receipt(tmp_path):
    price, digest = _csv(tmp_path)
    terms = sha256(b"approved redistribution terms").hexdigest()
    _frame, receipt = read_consumed_eod_csv(
        price,
        role="prices",
        expected_sha256=digest,
        source_id="vendor-a",
        source_version="vendor-a-v2",
        revision_id="revision-2026-10-06",
        license_id="CC-BY-4.0",
        license_terms_sha256=terms,
        redistribution_allowed=True,
        attribution_required=True,
    )
    assert receipt["license_id"] == "CC-BY-4.0"
    assert receipt["license_terms_sha256"] == terms
    assert receipt["redistribution_allowed"] is True
    assert receipt["receipt_sha256"]
    from data_loader.consumed_panels import require_consumed_panel_redistributable

    with pytest.raises(PermissionError, match="requires attribution"):
        require_consumed_panel_redistributable(receipt)
    require_consumed_panel_redistributable(
        receipt, attribution_provided=True
    )

    with pytest.raises(ValueError, match="pinned license terms"):
        read_consumed_eod_csv(
            price,
            role="prices",
            expected_sha256=digest,
            license_id="CC-BY-4.0",
            redistribution_allowed=True,
        )


def test_consumed_panel_license_guard_rejects_tampered_receipt(tmp_path):
    price, digest = _csv(tmp_path)
    terms = sha256(b"approved redistribution terms").hexdigest()
    _frame, receipt = read_consumed_eod_csv(
        price,
        role="prices",
        expected_sha256=digest,
        source_id="vendor-a",
        source_version="vendor-a-v2",
        revision_id="revision-2026-10-06",
        license_id="CC-BY-4.0",
        license_terms_sha256=terms,
        redistribution_allowed=True,
        attribution_required=True,
    )
    from data_loader.consumed_panels import require_consumed_panel_redistributable

    tampered = {**receipt, "license_id": "unknown"}
    with pytest.raises(ValueError, match="receipt checksum mismatch"):
        require_consumed_panel_redistributable(
            tampered, attribution_provided=True
        )
