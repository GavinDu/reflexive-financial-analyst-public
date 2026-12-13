"""Content-bound local EOD CSV observation panels for research-only engine input.

A receipt here means exact bytes were opened and parsed into the returned
DataFrame, not that an upstream vendor published the observation when claimed,
that the bars were executable, or that a broker authorized any capital.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Literal

import pandas as pd

from rfa.source_files import read_regular_source

MAX_EOD_CSV_BYTES = 8 * 1024 * 1024
MAX_EOD_ROWS = 20_000
MAX_EOD_ASSETS = 64
_HASH = re.compile(r"[0-9a-f]{64}")
_SYMBOL = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}")


def _digest(payload: object) -> str:
    raw = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return sha256(raw).hexdigest()


def read_consumed_eod_csv(
    path: str | Path,
    *,
    role: Literal["prices", "targets"],
    expected_sha256: str,
    source_id: str = "local_file",
    source_version: str = "unversioned",
    revision_id: str = "unversioned",
    license_id: str = "unknown",
    license_terms_sha256: str | None = None,
    redistribution_allowed: bool = False,
    attribution_required: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Parse exactly one pinned source into a fully checked EOD DataFrame.

    Input columns: `asof,SYMBOL1,SYMBOL2,...`. Every row's asof MUST
    have a UTC offset and represent one unique UTC session. Sparse targets
    means sparse *rows*, not partial/missing numeric fields.
    """
    if role not in ("prices", "targets"):
        raise ValueError("unsupported consumed EOD source role")
    if not isinstance(expected_sha256, str):
        raise TypeError("consumed EOD SHA-256 must be a string")
    if not _HASH.fullmatch(expected_sha256):
        raise ValueError("consumed EOD source requires pinned SHA-256")
    raw = read_regular_source(
        path,
        context=f"consumed {role} EOD CSV",
        max_bytes=MAX_EOD_CSV_BYTES,
    )
    raw_sha = sha256(raw).hexdigest()
    if raw_sha != expected_sha256:
        raise ValueError("consumed EOD source bytes differ from pinned SHA-256")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("consumed EOD source must be valid UTF-8") from exc

    dates: list[pd.Timestamp] = []
    records: list[list[float]] = []
    previous_day = None
    try:
        with io.StringIO(text, newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader, None)
            if (
                not header
                or len(header) < 2
                or len(header) > MAX_EOD_ASSETS + 1
                or header[0] != "asof"
                or len(set(header)) != len(header)
                or any(
                    not _SYMBOL.fullmatch(name) or name == "CASH" for name in header[1:]
                )
            ):
                raise ValueError(
                    "consumed EOD CSV requires distinct named risky asset columns"
                )
            for row in reader:
                if len(records) >= MAX_EOD_ROWS:
                    raise ValueError("consumed EOD CSV exceeds bounded row inventory")
                if len(row) != len(header):
                    raise ValueError("consumed EOD CSV row length mismatch")
                if "Z" in row[0][:-1]:
                    raise ValueError("consumed EOD CSV asof contains embedded Z")
                try:
                    dt = datetime.fromisoformat(row[0])
                except ValueError as exc:
                    raise ValueError("consumed EOD CSV invalid asof timestamp") from exc
                if dt.tzinfo is None or dt.utcoffset() is None:
                    raise ValueError("consumed EOD CSV requires offset-aware asof")
                timestamp = pd.Timestamp(dt).tz_convert(UTC)
                utc_day = timestamp.normalize()
                if previous_day is not None and utc_day <= previous_day:
                    raise ValueError(
                        "consumed EOD CSV requires strictly increasing UTC sessions"
                    )
                previous_day = utc_day
                try:
                    values = [float(value) for value in row[1:]]
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(
                        "consumed EOD CSV needs finite numeric cells"
                    ) from exc
                if (
                    not all(math.isfinite(x) for x in values)
                    or (role == "prices" and any(x <= 0 for x in values))
                    or (
                        role == "targets"
                        and (
                            any(x < 0 or x > 1 for x in values)
                            or math.fsum(values) > 1.0 + 1e-12
                        )
                    )
                ):
                    raise ValueError(
                        "consumed EOD CSV invalid price or target economics"
                    )
                dates.append(timestamp)
                records.append(values)
    except csv.Error as exc:
        raise ValueError("consumed EOD CSV invalid CSV syntax") from exc
    if len(records) < (3 if role == "prices" else 1):
        raise ValueError("consumed EOD CSV requires nonempty observed sessions")

    frame = pd.DataFrame(
        records, index=pd.DatetimeIndex(dates), columns=header[1:], dtype=float
    )
    normalized_sha = _digest(
        {
            "schema": "rfa/consumed-eod-observations/1",
            "role": role,
            "utc_asof": [ts.isoformat() for ts in dates],
            "columns": header[1:],
            "values": records,
        }
    )
    if any(
        not isinstance(value, str) or not value.strip()
        for value in (source_id, source_version, revision_id, license_id)
    ):
        raise ValueError("consumed panel source and license identities are required")
    if not isinstance(redistribution_allowed, bool) or not isinstance(
        attribution_required, bool
    ):
        raise TypeError("consumed panel license permissions must be explicit booleans")
    if license_terms_sha256 is not None and not _HASH.fullmatch(license_terms_sha256):
        raise ValueError("consumed panel license terms require a SHA-256 digest")
    if redistribution_allowed and not license_terms_sha256:
        raise ValueError("redistribution requires a pinned license terms digest")
    ingested_at = datetime.now(UTC).isoformat()
    receipt = {
        "schema": "rfa/local-consumed-eod-receipt/2",
        "role": role,
        "source_id": source_id,
        "source_version": source_version,
        "revision_id": revision_id,
        "source_sha256": raw_sha,
        "normalized_observations_sha256": normalized_sha,
        "content_sha256": normalized_sha,
        "source_published_at": None,
        "first_available_at": None,
        "vendor_first_available_attested": False,
        "event_time_semantics": "UTC session timestamp parsed locally; upstream publication unverified",
        "ingested_at": ingested_at,
        "decision_asof": None,
        "license_id": license_id,
        "license_terms_sha256": license_terms_sha256,
        "redistribution_allowed": redistribution_allowed,
        "attribution_required": attribution_required,
        "source_byte_count": len(raw),
        "n_sessions": len(records),
        "n_assets": len(header) - 1,
        "local_source_bytes_parsed_into_frame": True,
        "original_market_venue_executability_attested": False,
        "broker_execution_allowed": False,
    }
    receipt["receipt_sha256"] = _digest(receipt)
    # For the existing tri-engine snapshot checker. These *local* attrs are
    # not independently signed source custody receipts.
    frame.attrs["analysis_input_sha256"] = raw_sha
    frame.attrs["analysis_observations_sha256"] = normalized_sha
    frame.attrs["source_receipt"] = receipt
    return frame, receipt


def require_consumed_panel_redistributable(
    receipt: dict, *, attribution_provided: bool = False
) -> None:
    """Check pinned source rights and attribution before exporting a consumed panel."""
    if not isinstance(receipt, dict):
        raise TypeError("consumed-panel redistribution check requires a receipt")
    if not isinstance(attribution_provided, bool):
        raise TypeError("attribution acknowledgement must be boolean")
    receipt_hash = receipt.get("receipt_sha256")
    payload = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    if not isinstance(receipt_hash, str) or _digest(payload) != receipt_hash:
        raise ValueError("consumed-panel source receipt checksum mismatch")
    license_id = receipt.get("license_id")
    if (
        not isinstance(license_id, str)
        or license_id.lower() in {"", "unknown", "unverified"}
        or not receipt.get("license_terms_sha256")
        or receipt.get("redistribution_allowed") is not True
    ):
        raise PermissionError("consumed-panel source license does not authorize redistribution")
    if receipt.get("attribution_required") is True and not attribution_provided:
        raise PermissionError("consumed-panel license requires attribution before redistribution")
