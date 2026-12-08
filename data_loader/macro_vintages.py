"""Point-in-time macro alignment from explicit source-vintage receipts."""

from __future__ import annotations

import heapq
import math
from hashlib import sha256

import pandas as pd

from data_loader.source_vintage import make_source_vintage, select_asof_vintage


def make_synthetic_macro_vintage_records(macro: pd.DataFrame) -> list[dict]:
    """Create locally observed synthetic vintage records for deterministic tests."""
    if not isinstance(macro, pd.DataFrame):
        raise TypeError("synthetic macro vintage input must be a DataFrame")
    records = []
    terms_hash = sha256(b"RFA synthetic fixture; unrestricted redistribution").hexdigest()
    # Macro fixtures are monthly observations, retaining the actual source date.
    grouping_index = (
        macro.index.tz_localize(None) if macro.index.tz is not None else macro.index
    )
    monthly = macro.groupby(grouping_index.to_period("M"), sort=True).tail(1).dropna(
        how="all"
    )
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
                f"{series_id}|{event_time.isoformat()}|{value:.17g}".encode()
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

    if decision_asof_index is None:
        raise ValueError("point-in-time macro alignment requires explicit decision-as-of timestamps")
    price_idx = pd.DatetimeIndex(price_index)
    decision_idx = pd.DatetimeIndex(decision_asof_index)
    if len(price_idx) != len(decision_idx):
        raise ValueError("decision-as-of index must match price index length")
    if price_idx.hasnans:
        raise ValueError("price index contains missing timestamps")
    if decision_idx.hasnans:
        raise ValueError("decision-as-of index contains missing timestamps")
    if decision_idx.tz is None:
        if not allow_unattested_synthetic:
            raise ValueError("point-in-time decision timestamps must be timezone-aware")
        decision_idx = decision_idx.tz_localize("UTC")
    else:
        decision_idx = decision_idx.tz_convert("UTC")

    source_vintages = []
    values_by_receipt = {}
    series_by_observation: dict[str, dict[str, list]] = {}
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
        series_id = str(record["series_id"])
        event_time = pd.Timestamp(record["event_time"])
        if event_time.tzinfo is None:
            raise ValueError("macro vintage event time must be timezone-aware")
        event_time = event_time.tz_convert("UTC")
        if not series_id or "|" in series_id:
            raise ValueError("macro series identity is invalid")
        expected_observation_id = f"{series_id}|{event_time.isoformat()}"
        if record["observation_id"] != expected_observation_id:
            raise ValueError(
                "macro observation identity does not match "
                "series and event time"
            )
        expected_content_sha256 = sha256(
            f"{series_id}|{event_time.isoformat()}|{value:.17g}".encode()
        ).hexdigest()
        if record["content_sha256"] != expected_content_sha256:
            raise ValueError("macro vintage content hash does not match observation value")
        vintage = make_source_vintage(
            source_id=record["source_id"],
            source_version=record["source_version"],
            observation_id=record["observation_id"],
            event_time=event_time,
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
            series_id, {}
        ).setdefault(vintage.observation_id, []).append(vintage)

    series_ids = sorted(series_by_observation)
    aligned = pd.DataFrame(index=price_idx, columns=series_ids, dtype=float)
    use_receipts = []
    use_receipt_objects = []
    for series_id in series_ids:
        observations = series_by_observation[series_id]
        provider_ids = {
            vintage.source_id
            for revisions in observations.values()
            for vintage in revisions
        }
        if source_id is None and len(provider_ids) > 1:
            raise ValueError(
                f"source provider is ambiguous for macro series {series_id}"
            )

        eligible_vintages = []
        event_time_by_observation = {}
        for observation_id, revisions in observations.items():
            for vintage in revisions:
                if source_id is not None and vintage.source_id != source_id:
                    continue
                previous_event_time = event_time_by_observation.setdefault(
                    observation_id, vintage.event_time
                )
                if previous_event_time != vintage.event_time:
                    raise ValueError(
                        f"macro observation event time changed across revisions: {observation_id}"
                    )
                if vintage.vendor_first_available_attested:
                    if (
                        vintage.first_available_at is None
                        or vintage.availability_evidence_sha256 is None
                        or vintage.source_version.lower() in {"", "unknown"}
                        or vintage.revision_id.lower() in {"", "unversioned"}
                    ):
                        continue
                    availability_time = max(vintage.first_available_at, vintage.ingested_at)
                else:
                    if not allow_unattested_synthetic:
                        continue
                    availability_time = vintage.ingested_at
                eligible_at = max(
                    vintage.event_time,
                    vintage.source_published_at or vintage.event_time,
                    availability_time,
                )
                eligible_vintages.append(
                    (eligible_at, observation_id, vintage.event_time)
                )

        eligible_vintages.sort(key=lambda item: (item[0], item[1]))
        available_observations = {}
        available_heap = []
        next_vintage = 0
        ordered_positions = sorted(
            range(len(decision_idx)), key=lambda position: decision_idx[position]
        )
        for position in ordered_positions:
            decision_asof = decision_idx[position]
            while (
                next_vintage < len(eligible_vintages)
                and eligible_vintages[next_vintage][0] <= decision_asof
            ):
                _available_at, observation_id, event_time = eligible_vintages[
                    next_vintage
                ]
                if observation_id not in available_observations:
                    available_observations[observation_id] = event_time
                    heapq.heappush(
                        available_heap,
                        (-event_time.timestamp(), observation_id),
                    )
                next_vintage += 1

            if not available_heap:
                continue
            latest_event_timestamp = -available_heap[0][0]
            if (
                len(available_heap) > 1
                and -available_heap[1][0] == latest_event_timestamp
            ):
                raise ValueError(
                    f"ambiguous macro observation for {series_id} at {decision_asof}"
                )
            observation_id = available_heap[0][1]
            use = select_asof_vintage(
                observations[observation_id],
                observation_id=observation_id,
                decision_asof=decision_asof,
                source_id=source_id,
                require_vendor_attestation=not allow_unattested_synthetic,
                allow_local_first_observed=allow_unattested_synthetic,
            )
            aligned.iat[position, aligned.columns.get_loc(series_id)] = values_by_receipt[
                use.vintage.source_receipt_sha256
            ]
            use_receipt_objects.append(use)
            use_receipts.append(
                {
                    "series_id": series_id,
                    "decision_asof": use.decision_asof.isoformat(),
                    "source_id": use.vintage.source_id,
                    "source_version": use.vintage.source_version,
                    "observation_id": use.vintage.observation_id,
                    "revision_id": use.vintage.revision_id,
                    "license_id": use.vintage.license_id,
                    "license_terms_sha256": use.vintage.license_terms_sha256,
                    "redistribution_allowed": use.vintage.redistribution_allowed,
                    "attribution_required": use.vintage.attribution_required,
                    "content_sha256": use.vintage.content_sha256,
                    "availability_basis": use.availability_basis,
                    "source_receipt_sha256": use.vintage.source_receipt_sha256,
                    "use_receipt_sha256": use.use_receipt_sha256,
                }
            )
    aligned.attrs["source_use_receipts"] = use_receipts
    aligned.attrs["source_use_receipt_objects"] = use_receipt_objects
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


def require_macro_redistributable(
    aligned: pd.DataFrame, *, attribution_provided: bool = False
) -> None:
    """Fail closed before exporting aligned macro observations or derived panels."""
    if not isinstance(aligned, pd.DataFrame):
        raise TypeError("macro redistribution check requires an aligned DataFrame")
    if not isinstance(attribution_provided, bool):
        raise TypeError("attribution acknowledgement must be boolean")
    receipts = aligned.attrs.get("source_use_receipts")
    receipt_objects = aligned.attrs.get("source_use_receipt_objects")
    if (
        not isinstance(receipts, list)
        or not receipts
        or not isinstance(receipt_objects, list)
        or len(receipt_objects) != len(receipts)
    ):
        raise PermissionError("macro source license receipts are unavailable or incomplete")
    from data_loader.source_vintage import require_redistributable

    for receipt in receipt_objects:
        require_redistributable(
            receipt, attribution_provided=attribution_provided
        )
