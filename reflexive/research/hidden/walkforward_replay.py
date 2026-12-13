"""Research-only evaluator binding source bars, *all* OOS folds and scores.

Use with local_replay.create_local_manifest/replay_local_manifest and a trusted
caller. No vendor first-known evidence, signed custody, or broker permission.
"""
from __future__ import annotations

import csv
import io
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from numbers import Integral

import numpy as np
import pandas as pd

from .oos_sample_support import require_density_sample_support
from .walkforward import walk_forward_event_score


def _observed_utc_prices(data: bytes) -> pd.DataFrame:
    if type(data) is not bytes:
        raise ValueError("walk-forward replay requires exact CSV source bytes")
    try:
        reader = csv.reader(io.StringIO(data.decode("utf-8", errors="strict")))
        header = next(reader)
        if (len(header) < 2 or header[0] != "timestamp"
                or len(set(header)) != len(header)
                or any(not col.strip() for col in header)):
            raise ValueError("replay requires unique timestamp-first asset columns")
        times = []
        records = []
        for row in reader:
            if len(row) != len(header):
                raise ValueError("replay CSV rows must have complete measured marks")
            if "Z" in row[0][:-1]:
                raise ValueError("invalid ISO timestamp: embedded Z")
            instant = datetime.fromisoformat(row[0])
            if instant.tzinfo is None or instant.utcoffset() != timedelta(0):
                raise ValueError("replay market timestamps require explicit UTC instants")
            times.append(instant.astimezone(UTC))
            parsed = []
            for source_mark in row[1:]:
                measured = float(source_mark)
                # Preserve source-decimal magnitude and significant price
                # digits before sending this CSV into the binary64 scorer.
                # For integral marks, compare the exact binary64 integer
                # (not its shortened display repr, which can hide 2**64).
                if np.isfinite(measured) and measured > 0:
                    try:
                        original = Decimal(source_mark)
                    except InvalidOperation as exc:
                        raise ValueError("replay source has invalid decimal price") from exc
                    if original == original.to_integral_value():
                        preserved = int(measured) == int(original)
                    else:
                        # Decimal(str(float)) is the scorer's shortest decimal
                        # representation; it retains ordinary 0.1 inputs.
                        preserved = Decimal(str(measured)) == original
                    if not preserved:
                        raise ValueError("replay source decimal price loses precision")
                parsed.append(measured)
            records.append(parsed)
    except (UnicodeDecodeError, StopIteration, csv.Error, OverflowError) as exc:
        raise ValueError("replay requires complete UTF-8 UTC price CSV") from exc
    if not records:
        raise ValueError("replay requires observed market price rows")
    values = np.asarray(records, dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("replay requires complete finite positive source prices")
    # This protocol models one observed CLOSE per UTC source session.
    # Distinct intraday timestamps on the same day must not create extra
    # H5 observations or make a response mature a day too early.
    observed = pd.DatetimeIndex(times)
    if not observed.normalize().is_unique:
        raise ValueError("replay requires one observed UTC source bar per day")
    return pd.DataFrame(values, index=observed, columns=header[1:])


def evaluate_hidden_oos_replay(spec: dict, sources: dict[str, bytes]) -> tuple[dict, dict]:
    """Trusted deterministic evaluator for a source-observed price-only study.

    Requires a frozen PCA *selection*, not external source attestation. Missing
    full RFA dependencies fail normally; only known modeling exceptions yield
    INCONCLUSIVE with their scheduled-fold reason codes intact.
    """
    if type(spec) is not dict or type(sources) is not dict or set(sources) != {"prices"}:
        raise ValueError("OOS replay requires one explicitly named prices source")
    if (type(spec.get("source_revision_ids")) is not dict
            or set(spec["source_revision_ids"]) != {"prices"}):
        raise ValueError("OOS replay requires a source-revision ID for the prices artifact")
    cfg = spec.get("config")
    keys = {"target", "horizon", "step", "n_factors", "min_events", "min_assets", "factor_basis"}
    if (type(cfg) is not dict or set(cfg) != keys
            or cfg.get("factor_basis") != "train_frozen"
            or type(cfg.get("target")) is not str
            or type(cfg.get("horizon")) is not int or cfg["horizon"] != 5
            or any(type(cfg.get(k)) is not int or cfg[k] < 1
                   for k in ("step", "n_factors", "min_events", "min_assets"))):
        raise ValueError("OOS replay requires explicit price-only frozen H5 research protocol")
    revision = spec["source_revision_ids"]["prices"]
    if type(revision) is not str or not revision.strip():
        raise ValueError("OOS replay requires typed source revision identity")
    close = _observed_utc_prices(sources["prices"])
    # This evaluator is directly callable, not only reachable through the
    # manifest API. A source digest is not enough if a caller can forge an
    # overlapping or out-of-panel train/test split before fitting any fold.
    split = spec.get("train_test_split")
    if type(split) is not dict or set(split) != {"train_end", "test_start", "test_end"}:
        raise ValueError("OOS replay requires observed source split clocks")

    def observed_clock(value: object) -> pd.Timestamp:
        if type(value) is not str:
            raise ValueError("OOS replay requires aware source split clocks")
        try:
            instant = pd.Timestamp(value)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("OOS replay requires aware source split clocks") from exc
        if pd.isna(instant) or instant.tz is None:
            raise ValueError("OOS replay requires aware source split clocks")
        return instant.tz_convert("UTC")

    train_end, test_start, test_end = (
        observed_clock(split[key]) for key in ("train_end", "test_start", "test_end"))
    decision = observed_clock(spec.get("decision_asof"))
    if (not close.index.is_monotonic_increasing or close.index.has_duplicates
            or train_end not in close.index or test_start not in close.index
            or test_end not in close.index or not train_end < test_start <= test_end
            or test_end != close.index[-1] or test_end > decision):
        raise ValueError("OOS replay requires ordered observed source split clocks")
    audit: list[dict] = []
    reason = "OK"
    try:
        result = walk_forward_event_score(
            close, cfg["target"], horizon=cfg["horizon"], step=cfg["step"],
            n_factors=cfg["n_factors"], min_events=cfg["min_events"],
            min_assets=cfg["min_assets"], factor_basis="train_frozen",
            news_db=None, fold_audit=audit,
        )
    except ValueError as exc:
        # These recognized modeling failures are research inconclusive, not
        # invalid raw-source evidence or a positive economic signal.
        lookup = {
            "synthetic analog unavailable": ("ANALOG_INCONCLUSIVE", "synthetic_analog_inconclusive"),
            "kernel fit unavailable": ("KDE_FIT_INCONCLUSIVE", "kde_fit_inconclusive"),
            "finite nonnegative kernel densities": ("KDE_DENSITY_INCONCLUSIVE", "kde_density_inconclusive"),
        }
        # Text alone is not evidence that a scorer model failure occurred:
        # only the matching reason in the recorded, scheduled fold is eligible
        # to be persisted as a controlled INCONCLUSIVE modeling outcome.
        latest = audit[-1]["status"] if audit else None
        reason = next((code for message, (code, status) in lookup.items()
                       if message in str(exc) and latest == status), None)
        if reason is None:
            raise
        result = None
    # Every fold produced by the canonical scorer is explicitly research-only.
    # The top-level report being False does not protect downstream consumers
    # from forged True/missing/coercive approval flags embedded in fold_audit.
    # Validate all fold statuses, including skipped and known inconclusive.
    for fold in audit:
        if (type(fold) is not dict
                or fold.get("original_source_first_known_attested") is not False
                or fold.get("promotion_authorized") is not False
                or fold.get("broker_execution_allowed") is not False):
            raise ValueError("OOS fold audit authority or source attestation invalid")
    # The canonical scorer schedules EVERY source-observed attempt from a
    # fixed warm-up, horizon and step. A missing or re-ordered fold cannot be
    # disguised as a shorter honest OOS study. A known terminal model error
    # may stop early, but its audit must be an exact source-scheduled prefix.
    scheduled = [close.index[i].isoformat() for i in range(
        252 + cfg["horizon"], len(close) - cfg["horizon"], cfg["step"])]
    attempted = [fold.get("decision_date") for fold in audit]
    if (attempted != scheduled if reason == "OK"
            else attempted != scheduled[:len(attempted)]):
        raise ValueError("OOS audit does not cover source scheduled folds")
    start = pd.Timestamp(spec["train_test_split"]["test_start"])
    end = pd.Timestamp(spec["train_test_split"]["test_end"])
    if any(not start <= pd.Timestamp(record["decision_date"]) <= end
           for record in audit if record["status"] != "insufficient_history"):
        raise ValueError("OOS scheduled evaluation outside declared test fold")
    score_rows = []
    if result is not None:
        for record in result.itertuples(index=False):
            row = {
                "decision_date": record.date.isoformat(),
                "ll_cond": float(record.ll_cond),
                "ll_uncond": float(record.ll_uncond),
                "ll_gain": float(record.ll_gain),
                "eligible_events": int(record.n_events),
                "ess": float(record.ess),
            }
            # This is an evidence boundary: never publish NaN/Inf JSON or
            # silently truncate fractional event counts into valid supports.
            # The source scorer separately rounds both log-density fields
            # and their *unrounded* difference to four decimal places, so
            # a genuine ll_gain may differ by up to 3*0.5e-4 from the
            # subtraction of the two displayed values.
            if (not all(np.isfinite(row[key]) for key in
                        ("ll_cond", "ll_uncond", "ll_gain", "ess"))
                    or isinstance(record.n_events, (bool, np.bool_))
                    or not isinstance(record.n_events, Integral)
                    or row["eligible_events"] < 1
                    or row["ess"] < 1
                    or abs(row["ll_gain"] - (
                        row["ll_cond"] - row["ll_uncond"])) > 0.000150000001):
                raise ValueError("OOS scored evidence contains invalid log likelihood or support")
            # The canonical fitted scorer emits round(ll_*, 4) for three
            # likelihood fields and round(ess, 1). Accepting extra decimals
            # can hide noncanonical/forged score evidence even when its gain
            # agrees within the conservative rounding-arithmetic tolerance.
            if (any(row[key] != round(row[key], 4) for key in
                    ("ll_cond", "ll_uncond", "ll_gain"))
                    or row["ess"] != round(row["ess"], 1)):
                raise ValueError("OOS scored evidence violates fitted score output precision")
            score_rows.append(row)
    scored_audit = [r for r in audit if r["status"] == "scored"]
    scored_dates = [r["decision_date"] for r in scored_audit]
    if reason == "OK" and (
            scored_dates != [r["decision_date"] for r in score_rows]
            or len(set(scored_dates)) != len(scored_dates)
            or any(type(fold.get("eligible_events")) is not int
                   or fold["eligible_events"] != score["eligible_events"]
                   or pd.Timestamp(fold["decision_date"]) not in close.index
                   for fold, score in zip(scored_audit, score_rows, strict=True))):
        raise ValueError("OOS score output does not reconcile with scheduled fold ledger")
    if reason == "OK":
        for fold, score in zip(scored_audit, score_rows, strict=True):
            decision_row = int(close.index.get_indexer([pd.Timestamp(score["decision_date"])])[0])
            require_density_sample_support(
                ess=score["ess"], fold=fold,
                available_h5_rows=decision_row + 1 - cfg["horizon"],
            )
    report = {
        "schema": "rfa/hidden-oos-replay/v1",
        "performance_verdict": "INCONCLUSIVE",
        "result_reason": reason if reason != "OK" else ("UNVERIFIED_SOURCE" if score_rows else "NO_OOS_SCORES"),
        "n_scheduled": len(audit),
        # A later failed fold invalidates the *whole published cohort*, but
        # earlier attempts remain visible in the reason-coded ledger.
        "n_scored_attempted": len(scored_dates),
        "n_scored_published": len(score_rows),
        "original_source_first_known_attested": False,
        "promotion_authorized": False,
        "broker_execution_allowed": False,
    }
    evidence = {
        "fold_audit": audit,
        "scored_rows": score_rows,
        "source_observed_rows": len(close),
        "source_first_known_attested": False,
    }
    return report, evidence
