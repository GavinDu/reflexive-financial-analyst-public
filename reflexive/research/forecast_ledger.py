"""Immutable, bitemporal forecast and outcome evidence for research calibration.

This is an OFFLINE, untrusted-source evidence ledger. Recorded-at timestamps are
set by this process and cannot be backdated by CSV/LLM payloads. Outcome labels
are separate from model predictions and cannot be overwritten or backfilled
into an earlier as-of view. Vendor/model/key attestation is NOT implemented.
Nothing in this file can authorize model promotion, paper risk-on or brokers.
"""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from data_loader.receipts import receipt_sha256


def _utc(value: datetime | str) -> datetime:
    parsed = datetime.fromisoformat(value) if isinstance(value, str) else value
    if not isinstance(parsed, datetime) or parsed.tzinfo is None:
        raise ValueError("forecast ledger timestamps require an explicit UTC offset")
    return parsed.astimezone(UTC)


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha(value: object) -> str:
    return sha256(_canonical(value).encode("utf-8")).hexdigest()


def _sha_required(value: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(ch not in "0123456789abcdef" for ch in value)
    ):
        raise ValueError("evidence digest must be lowercase SHA-256")
    return value


class ForecastEvidence(BaseModel):
    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )

    schema_version: Literal["rfa/forecast-evidence/1"] = "rfa/forecast-evidence/1"
    forecast_id: str
    event_id: str
    issued_at: datetime
    horizon_sessions: int
    outcome_definition: str
    model_version: str
    feature_snapshot_sha256: str
    score: float
    regime: str = "unclassified"

    @field_validator("horizon_sessions", mode="before")
    @classmethod
    def strictly_typed_horizon(cls, value):
        # Pydantic's default int accepts bool, 21.0 or "21"; none is
        # a witnessed training/forecast session count.
        if type(value) is not int:
            raise ValueError("forecast horizon must be strictly typed integer sessions")
        return value

    @field_validator("score", mode="before")
    @classmethod
    def strictly_typed_score(cls, value):
        # A research score is not a probability by declaration, but it
        # must be a real numeric measurement, not coerced LLM/CSV text.
        if type(value) not in (float, int):
            raise ValueError("forecast score must be strictly typed numeric evidence")
        try:
            valid = math.isfinite(value)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("forecast score must be finite") from exc
        if not valid:
            raise ValueError("forecast score must be finite")
        return value

    @field_validator("issued_at", mode="before")
    @classmethod
    def timezone_required(cls, value):
        return _utc(value)

    @field_validator(
        "forecast_id", "event_id", "outcome_definition", "model_version", "regime"
    )
    @classmethod
    def nonblank(cls, value):
        if not value or not value.strip():
            raise ValueError("forecast identity/definition/version must be nonblank")
        return value

    @field_validator("feature_snapshot_sha256")
    @classmethod
    def valid_digest(cls, value):
        return _sha_required(value)

    @model_validator(mode="after")
    def valid_numeric(self):
        if self.horizon_sessions < 1 or self.horizon_sessions > 1000:
            raise ValueError("forecast horizon sessions outside supported range")
        if not math.isfinite(self.score):
            raise ValueError("forecast score must be finite")
        return self


class OutcomeEvidence(BaseModel):
    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )

    schema_version: Literal["rfa/outcome-evidence/1"] = "rfa/outcome-evidence/1"
    forecast_id: str
    event_id: str
    outcome_definition: str
    outcome_at: datetime
    label_available_at: datetime
    label_source_id: str
    label_source_sha256: str
    outcome: Literal[0, 1]

    @field_validator("outcome", mode="before")
    @classmethod
    def strictly_typed_binary_outcome(cls, value):
        # Literal[0, 1] alone coerces True -> 1 and 1.0 -> 1.
        # Independent outcome evidence must be exactly an integer label.
        if type(value) is not int or value not in (0, 1):
            raise ValueError("binary outcome must be exactly integer zero or one")
        return value

    @field_validator("outcome_at", "label_available_at", mode="before")
    @classmethod
    def timezone_required(cls, value):
        return _utc(value)

    @field_validator("forecast_id", "event_id", "outcome_definition", "label_source_id")
    @classmethod
    def nonblank(cls, value):
        if not value or not value.strip():
            raise ValueError("label identity/source must be nonblank")
        return value

    @field_validator("label_source_sha256")
    @classmethod
    def valid_digest(cls, value):
        return _sha_required(value)

    @model_validator(mode="after")
    def label_timing(self):
        if self.label_available_at < self.outcome_at:
            raise ValueError("label cannot be available before event outcome")
        return self


_SCHEMA = """
CREATE TABLE IF NOT EXISTS forecast_evidence (
    forecast_id TEXT PRIMARY KEY,
    event_id TEXT NOT NULL,
    issued_at TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    payload TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL,
    receipt_sha256 TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_forecast_event ON forecast_evidence(event_id);
CREATE TABLE IF NOT EXISTS forecast_outcomes (
    forecast_id TEXT PRIMARY KEY REFERENCES forecast_evidence(forecast_id),
    recorded_at TEXT NOT NULL,
    payload TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL,
    receipt_sha256 TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS forecast_evidence_no_update BEFORE UPDATE
ON forecast_evidence BEGIN SELECT RAISE(ABORT,'forecast evidence append only'); END;
CREATE TRIGGER IF NOT EXISTS forecast_evidence_no_delete BEFORE DELETE
ON forecast_evidence BEGIN SELECT RAISE(ABORT,'forecast evidence append only'); END;
CREATE TRIGGER IF NOT EXISTS forecast_outcomes_no_update BEFORE UPDATE
ON forecast_outcomes BEGIN SELECT RAISE(ABORT,'outcome evidence append only'); END;
CREATE TRIGGER IF NOT EXISTS forecast_outcomes_no_delete BEFORE DELETE
ON forecast_outcomes BEGIN SELECT RAISE(ABORT,'outcome evidence append only'); END;
"""


class ForecastEvidenceLedger:
    """Single-writer SQLite evidence reference; not an externally attested store."""

    def __init__(self, path: str | Path, *, clock=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(_SCHEMA)
        self.conn.commit()
        self._clock = clock or (lambda: datetime.now(UTC))
        for table in ("forecast_evidence", "forecast_outcomes"):
            columns = {
                row[1] for row in self.conn.execute(f"PRAGMA table_info({table})")
            }
            if "receipt_sha256" not in columns:
                if self.conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone():
                    self.conn.close()
                    raise ValueError(
                        "legacy forecast ledger lacks time-bound receipts; "
                        "quarantine and reimport original source evidence"
                    )
                # Empty legacy ledgers may be migrated without inventing a
                # historical observation time for existing data.
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN receipt_sha256 TEXT")
                self.conn.commit()

    @staticmethod
    def _verify_row(table: str, row: sqlite3.Row) -> None:
        """Protect the first-recorded clock and identity, not only payload.

        Local SHA is not a vendor attestation or privileged-attacker proof.
        """
        try:
            body = row["payload"]
            digest = row["payload_sha256"]
            recorded = row["recorded_at"]
            record_id = row["forecast_id"]
            if (
                not isinstance(body, str)
                or not isinstance(record_id, str)
                or not record_id
                or sha256(body.encode()).hexdigest() != digest
                or _utc(recorded).isoformat() != recorded
            ):
                raise ValueError("invalid forecast evidence metadata or payload")
            kind = (
                "forecast_evidence"
                if table == "forecast_evidence"
                else "forecast_outcome"
            )
            envelope = receipt_sha256(
                kind=kind,
                identity=[record_id],
                recorded_at=recorded,
                payload_sha256=digest,
            )
            if envelope != row["receipt_sha256"]:
                raise ValueError("forecast evidence recorded-at receipt mismatch")
            if table == "forecast_evidence":
                value = ForecastEvidence.model_validate_json(body)
                if (
                    value.forecast_id != record_id
                    or row["event_id"] != value.event_id
                    or row["issued_at"] != value.issued_at.isoformat()
                ):
                    raise ValueError("forecast identity or issued-at mismatch")
            else:
                value = OutcomeEvidence.model_validate_json(body)
                if value.forecast_id != record_id:
                    raise ValueError("outcome evidence identity mismatch")
            if body != _canonical(value.model_dump(mode="json")):
                raise ValueError("noncanonical forecast/outcome evidence")
        except (KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("forecast/outcome receipt integrity failure") from exc

    def _verify_history(self) -> None:
        """Validate ALL versions before cutoff filtering or idempotent retry.

        An altered future/hidden record must not become invisible to an
        earlier PIT read. This offline correctness-first scan is unoptimized.
        """
        forecast_rows: dict[str, tuple[ForecastEvidence, datetime]] = {}
        for row in self.conn.execute("SELECT * FROM forecast_evidence"):
            self._verify_row("forecast_evidence", row)
            value = ForecastEvidence.model_validate_json(row["payload"])
            recorded_at = _utc(row["recorded_at"])
            if recorded_at < value.issued_at:
                raise ValueError(
                    "forecast archive evidence predates claimed forecast issuance"
                )
            forecast_rows[value.forecast_id] = (value, recorded_at)
        for row in self.conn.execute("SELECT * FROM forecast_outcomes"):
            self._verify_row("forecast_outcomes", row)
            value = OutcomeEvidence.model_validate_json(row["payload"])
            prior = forecast_rows.get(value.forecast_id)
            if prior is None:
                raise ValueError("orphaned outcome with missing forecast evidence")
            forecast, forecast_recorded = prior
            # Verify provenance relationships before filtering for a cutoff.
            # Every pairing must remain coherent even with a locally
            # recomputed SHA receipt and a future/off-filter source.
            if (
                value.event_id != forecast.event_id
                or value.outcome_definition != forecast.outcome_definition
                or value.outcome_at <= forecast.issued_at
            ):
                raise ValueError(
                    "outcome archive identity/timing disagrees with forecast"
                )
            label_recorded = _utc(row["recorded_at"])
            if (
                label_recorded < value.label_available_at
                or label_recorded < forecast_recorded
            ):
                raise ValueError(
                    "outcome archive evidence predates its availability or forecast"
                )

    def _record(
        self,
        table: str,
        record_id: str,
        value: ForecastEvidence | OutcomeEvidence,
        *,
        allowed_at: datetime,
    ) -> bool:
        ingested = _utc(self._clock())
        if allowed_at > ingested:
            raise ValueError(
                "evidence cannot be recorded before its asserted availability"
            )
        payload = _canonical(value.model_dump(mode="json"))
        digest = sha256(payload.encode()).hexdigest()
        if table not in ("forecast_evidence", "forecast_outcomes"):
            raise ValueError("unsupported evidence table")
        recorded = ingested.isoformat()
        receipt = receipt_sha256(
            kind=(
                "forecast_evidence"
                if table == "forecast_evidence"
                else "forecast_outcome"
            ),
            identity=[record_id],
            recorded_at=recorded,
            payload_sha256=digest,
        )
        try:
            self.conn.execute("BEGIN IMMEDIATE")
            # Replayed imports cannot retroactively change availability. New
            # records must never have an ingestion clock before the last write.
            self._check_monotonic_clock(ingested)
            prior = self.conn.execute(
                f"SELECT payload FROM {table} WHERE forecast_id=?", (record_id,)
            ).fetchone()
            if prior is not None:
                if prior["payload"] != payload:
                    raise ValueError(
                        "immutable forecast/label identity reused with different contents"
                    )
                self.conn.commit()
                return False
            if table == "forecast_evidence":
                if not isinstance(value, ForecastEvidence):
                    raise TypeError("forecast row requires ForecastEvidence")
                self.conn.execute(
                    "INSERT INTO forecast_evidence(forecast_id,event_id,issued_at,"
                    "recorded_at,payload,payload_sha256,receipt_sha256)"
                    " VALUES(?,?,?,?,?,?,?)",
                    (
                        record_id,
                        value.event_id,
                        value.issued_at.isoformat(),
                        recorded,
                        payload,
                        digest,
                        receipt,
                    ),
                )
            else:
                self.conn.execute(
                    "INSERT INTO forecast_outcomes(forecast_id,recorded_at,payload,"
                    "payload_sha256,receipt_sha256) VALUES(?,?,?,?,?)",
                    (record_id, recorded, payload, digest, receipt),
                )
            self.conn.commit()
            return True
        except BaseException:
            self.conn.rollback()
            raise

    def _check_monotonic_clock(self, current: datetime) -> None:
        self._verify_history()
        row = self.conn.execute(
            "SELECT MAX(available) FROM ("
            "SELECT MAX(recorded_at) AS available FROM forecast_evidence "
            "UNION ALL SELECT MAX(recorded_at) FROM forecast_outcomes)"
        ).fetchone()
        if row[0] is not None and current < _utc(row[0]):
            raise ValueError("evidence ingestion clock moved backward")

    def append_forecast(self, forecast: ForecastEvidence) -> bool:
        if not isinstance(forecast, ForecastEvidence):
            raise TypeError("must provide validated ForecastEvidence")
        # model_copy(update=...) in Pydantic intentionally skips validation.
        # Revalidate at the persistence boundary; even a typed Python caller
        # must not persist a NaN score or an invalid timestamp.
        # Do not JSON-serialize an unvalidated model_copy before checking:
        # Pydantic's serializer warns before validation when a copied model has
        # invalid fields. Revalidate the raw field mapping so booleans/text
        # remain visible to strict validators.
        clean = ForecastEvidence.model_validate(forecast.__dict__)
        return self._record(
            "forecast_evidence", clean.forecast_id, clean, allowed_at=clean.issued_at
        )

    def append_outcome(self, label: OutcomeEvidence) -> bool:
        if not isinstance(label, OutcomeEvidence):
            raise TypeError("must provide validated OutcomeEvidence")
        # Preserve native field types through raw field mapping validation; only
        # then does _record serialize a fully validated immutable payload.
        label = OutcomeEvidence.model_validate(label.__dict__)
        # Independent label providers must be authenticated outside this
        # SQLite demo. Never permit self-reported outcome fields in a
        # ForecastEvidence request.
        self._verify_history()
        forecast = self.conn.execute(
            "SELECT payload FROM forecast_evidence WHERE forecast_id=?",
            (label.forecast_id,),
        ).fetchone()
        if forecast is None:
            raise ValueError("outcome without previously recorded forecast")
        prior = ForecastEvidence.model_validate_json(forecast["payload"])
        if (
            label.event_id != prior.event_id
            or label.outcome_definition != prior.outcome_definition
            or label.outcome_at <= prior.issued_at
        ):
            raise ValueError("label event/definition/timing disagrees with prediction")
        return self._record(
            "forecast_outcomes",
            label.forecast_id,
            label,
            allowed_at=label.label_available_at,
        )

    def calibration_records(self, asof: str | datetime) -> dict:
        """Export only pairs actually recorded and labeled by asof.

        Distinct forecast IDs are NOT enough to guarantee independent OOS
        samples. Fail if the same event/horizon/outcome definition appears
        more than once: repeated horizons need a preregistered cluster
        sampling protocol instead of a false effective sample size.
        """
        cutoff = _utc(asof)
        # Never time-filter an unverified row: tampering with recorded_at
        # could silently hide an outcome or backdate a future observation.
        self._verify_history()
        pairs = self.conn.execute(
            """SELECT f.recorded_at AS fr, f.payload AS fp,
                      f.payload_sha256 AS fh,
                      o.recorded_at AS lr, o.payload AS lp,
                      o.payload_sha256 AS lh
               FROM forecast_evidence f
               JOIN forecast_outcomes o USING(forecast_id)
               WHERE f.recorded_at<=? AND o.recorded_at<=?
               ORDER BY f.issued_at, f.forecast_id""",
            (cutoff.isoformat(), cutoff.isoformat()),
        ).fetchall()
        rows = []
        sources = []
        hindsight_count = 0
        event_keys: set[str] = set()
        issue_times: set[str] = set()
        for pair in pairs:
            if (
                sha256(pair["fp"].encode()).hexdigest() != pair["fh"]
                or sha256(pair["lp"].encode()).hexdigest() != pair["lh"]
            ):
                raise ValueError("forecast/outcome payload integrity failure")
            forecast = ForecastEvidence.model_validate_json(pair["fp"])
            label = OutcomeEvidence.model_validate_json(pair["lp"])
            if (
                forecast.issued_at > cutoff
                or label.label_available_at > cutoff
                or label.outcome_at > cutoff
            ):
                continue
            if (
                label.event_id != forecast.event_id
                or label.outcome_definition != forecast.outcome_definition
            ):
                raise ValueError("mismatched outcome identity")
            # Even different forecast horizons on the same event share an
            # outcome mechanism. Do not count them as independent trials.
            event_key = forecast.event_id
            if event_key in event_keys:
                raise ValueError("repeated event labels require clustered OOS protocol")
            event_keys.add(event_key)
            if forecast.issued_at.isoformat() in issue_times:
                raise ValueError(
                    "multiple forecasts at same issue timestamp require cohort protocol"
                )
            issue_times.add(forecast.issued_at.isoformat())
            # The claim 'issued_at' is not proof of ex-ante issuance.
            # A first-ever local write AFTER the outcome is hindsight.
            # Preserve for investigation; refuse calibrated eligibility.
            hindsight = _utc(pair["fr"]) >= label.outcome_at
            hindsight_count += int(hindsight)
            rows.append(
                {
                    "issued_at": forecast.issued_at.isoformat(),
                    "first_recorded_at": pair["fr"],
                    "recorded_after_outcome": hindsight,
                    "label_available_at": max(
                        label.label_available_at, _utc(pair["lr"])
                    ).isoformat(),
                    "score": forecast.score,
                    "outcome": label.outcome,
                    "regime": forecast.regime,
                    "case_id": forecast.event_id,
                }
            )
            sources.append(
                [forecast.forecast_id, pair["fh"], pair["lh"], pair["fr"], pair["lr"]]
            )
        return {
            "schema": "rfa/forecast-ledger-snapshot/1",
            "asof": cutoff.isoformat(),
            "n_outcomes": len(rows),
            "n_retrospective_forecasts": hindsight_count,
            "records": rows,
            "evidence_sha256": _sha(sources),
            "source_truth_attested": False,
            "prediction_issuance_attested": False,
            "promotion_authorized": False,
            "broker_execution_allowed": False,
        }

    def close(self):
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def __del__(self):
        connection = getattr(self, "conn", None)
        if connection is not None:
            connection.close()
