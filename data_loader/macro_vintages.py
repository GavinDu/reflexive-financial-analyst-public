"""Point-in-time macro alignment from explicit source-vintage receipts."""

from __future__ import annotations

from hashlib import sha256
import math

import pandas as pd

from data_loader.source_vintage import make_source_vintage, select_asof_vintage


def make_synthetic_macro_vintage_records(macro: pd.DataFrame) -> list[dict]:
    """Create locally observed synthetic vintage records for deterministic tests."""
    if not isinstance(macro, pd.DataFrame):
        raise TypeError("synthetic macro vintage input must be a DataFrame")
    records = []
    terms_hash = sha256(b"RFA synthetic fixture; unrestricted redistribution").hexdigest()
    # Macro fixtures are monthly observations, not falsely daily releases.
    monthly = macro.resample("ME").last().dropna(how="all")
    for observation_time, row in monthly.iterrows():
        event_time = pd.Timestamp(observation_time)
        if event_time.tzinfo is None:
            event_time = event_time.tz_localize("UTC")
        else:
            event_time = event_time.tz_convert("UTC")
        published_at = event_time + pd.Timedelta(minutes=5)
        first_available_at = published_at + pd.Timedelta(minutes=5)
        ingested_at = first_available_at + pd.Timedelta(minutes=5)
        for series_id, raw_value in row.items():
            value = float(raw_value)
            if not math.isfinite(value):
                continue
            content_hash = sha256(
                f"{series_id}|{event_time.isoformat()}|{value:.17g}".encode("utf-8")
            ).hexdigest()
            records.append(
                {
                    "source_id": "synthetic_fixture",
                    "source_version": "synthetic-v1",
                    "series_id": str(series_id),
                    "observation_id": f"{series_id}|{event_time.isoformat()}",
                    "event_time": event_time,
                    "source_published_at": published_at,
                    "first_available_at": first_available_at,
                    "ingested_at": ingested_at,
                    "revision_id": f"synthetic-r1-{event_time:%Y%m%d}",
                    "license_id": "RFA-SYNTHETIC-1",
                    "license_terms_sha256": terms_hash,
                    "redistribution_allowed": True,
                    "attribution_required": False,
                    "content_sha256": content_hash,
                    "vendor_first_available_attested": False,
                    "availability_evidence_sha256": None,
                    "value": value,
                }
            )
    return records


def align_macro_vintages_to_daily(
    vintage_records,
    price_index,
    *,
    decision_asof_index=None,
    source_id=None,
    allow_unattested_synthetic=False,
) -> pd.DataFrame:
    """Select each macro observation revision available at each decision time."""
    records = (
        vintage_records.to_dict("records")
        if isinstance(vintage_records, pd.DataFrame)
        else list(vintage_records)
    )
    if not records:
        raise ValueError("point-in-time macro alignment requires vintage records")
    if not isinstance(allow_unattested_synthetic, bool):
        raise TypeError("synthetic vintage policy must be explicit")

    price_idx = pd.DatetimeIndex(price_index)
    decision_idx = pd.DatetimeIndex(
        price_idx if decision_asof_index is None else decision_asof_index
    )
    if len(price_idx) != len(decision_idx):
        raise ValueError("decision-as-of index must match price index length")
    if decision_idx.tz is None:
        if not allow_unattested_synthetic:
            raise ValueError("point-in-time decision timestamps must be timezone-aware")
        decision_idx = decision_idx.tz_localize("UTC")
    else:
        decision_idx = decision_idx.tz_convert("UTC")

    source_vintages = []
    values_by_receipt = {}
    series_by_observation = {}
    required = {
        "source_id", "source_version", "series_id", "observation_id",
        "event_time", "source_published_at", "first_available_at",
        "ingested_at", "revision_id", "license_id", "license_terms_sha256",
        "redistribution_allowed", "attribution_required", "content_sha256",
        "vendor_first_available_attested", "availability_evidence_sha256",
        "value",
    }
    for record in records:
        missing = required - set(record)
        if missing:
            raise ValueError(f"macro vintage record missing fields: {sorted(missing)}")
        value = float(record["value"])
        if not math.isfinite(value):
            raise ValueError("macro vintage value must be finite")
        vintage = make_source_vintage(
            source_id=record["source_id"],
            source_version=record["source_version"],
            observation_id=record["observation_id"],
            event_time=record["event_time"],
            source_published_at=record["source_published_at"],
            first_available_at=record["first_available_at"],
            ingested_at=record["ingested_at"],
            revision_id=record["revision_id"],
            license_id=record["license_id"],
            license_terms_sha256=record["license_terms_sha256"],
            redistribution_allowed=record["redistribution_allowed"],
            attribution_required=record["attribution_required"],
            content_sha256=record["content_sha256"],
            vendor_first_available_attested=record["vendor_first_available_attested"],
            availability_evidence_sha256=record["availability_evidence_sha256"],
        )
        if allow_unattested_synthetic and not vintage.source_id.startswith("synthetic"):
            raise ValueError("unattested local availability is restricted to synthetic fixtures")
        source_vintages.append(vintage)
        values_by_receipt[vintage.source_receipt_sha256] = value
        series_by_observation.setdefault(
            (str(record["series_id"]), vintage.observation_id), []
        ).append(vintage)

    series_ids = sorted({series_id for series_id, _ in series_by_observation})
    aligned = pd.DataFrame(index=price_idx, columns=series_ids, dtype=float)
    use_receipts = []
    for position, decision_asof in enumerate(decision_idx):
        for series_id in series_ids:
            selected = []
            for (candidate_series, observation_id), candidates in series_by_observation.items():
                if candidate_series != series_id:
                    continue
                try:
                    use = select_asof_vintage(
                        candidates,
                        observation_id=observation_id,
                        decision_asof=decision_asof,
                        source_id=source_id,
                        require_vendor_attestation=not allow_unattested_synthetic,
                        allow_local_first_observed=allow_unattested_synthetic,
                    )
                except ValueError as exc:
                    if str(exc).startswith("no source vintage is verifiably available"):
                        continue
                    raise
                selected.append(use)
            if not selected:
                continue
            latest_event = max(use.vintage.event_time for use in selected)
            latest = [use for use in selected if use.vintage.event_time == latest_event]
            if len(latest) != 1:
                raise ValueError(
                    f"ambiguous macro observation for {series_id} at {decision_asof}"
                )
            use = latest[0]
            aligned.iat[position, aligned.columns.get_loc(series_id)] = values_by_receipt[
                use.vintage.source_receipt_sha256
            ]
            use_receipts.append(
                {
                    "series_id": series_id,
                    "decision_asof": use.decision_asof.isoformat(),
                    "source_id": use.vintage.source_id,
                    "source_version": use.vintage.source_version,
                    "observation_id": use.vintage.observation_id,
                    "revision_id": use.vintage.revision_id,
                    "license_id": use.vintage.license_id,
                    "content_sha256": use.vintage.content_sha256,
                    "availability_basis": use.availability_basis,
                    "source_receipt_sha256": use.vintage.source_receipt_sha256,
                    "use_receipt_sha256": use.use_receipt_sha256,
                }
            )
    aligned.attrs["source_use_receipts"] = use_receipts
    aligned.attrs["source_vintage_count"] = len(source_vintages)
    aligned.attrs["vendor_vintages_attested"] = not allow_unattested_synthetic
    aligned.attrs["point_in_time_attested"] = not allow_unattested_synthetic
    aligned.attrs["availability_policy"] = (
        "synthetic_local_first_observed"
        if allow_unattested_synthetic
        else "vendor_attested_first_available"
    )
    aligned.attrs["macro_fill_policy"] = "latest_available_observation_no_backfill"
    return aligned
