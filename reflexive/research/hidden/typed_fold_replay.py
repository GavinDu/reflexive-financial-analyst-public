"""Strict offline rerun of the actual canonical typed/frozen research scorer.

A SHA256-matched rerun demonstrates local source/math repeatability, NOT that
input bars were first-known on their dates, a locked runtime was verified,
that a broker accepted orders, or that net-of-cost alpha exists.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import pandas as pd

from .fold_audit_seal import (
    _HEX64,
    TypedFoldAuditSeal,
    _canonical,
    _source_sha,
    _validate_config,
    _validated_source,
    seal_typed_walkforward_research_run,
)
from .fold_audit_seal import (
    _SCHEMA as _SEAL_SCHEMA,
)

_REQUIRED = frozenset({
    "target", "event_response_family", "factor_basis", "horizon",
    "n_factors", "min_events", "step", "min_assets", "z_thresh",
})
_ALLOWED = _REQUIRED | {"shrink_k"}
_REPLAY_SCHEMA = "rfa/typed-frozen-walkforward-local-executed-replay/v1"


def _validated_replay_config(config: object, source: pd.DataFrame) -> dict:
    if (type(config) is not dict or not _REQUIRED <= config.keys()
            or config.keys() - _ALLOWED):
        raise ValueError("local typed replay requires exact allowlisted scorer settings")
    try:
        safe = _validate_config(config)
    except ValueError as exc:
        raise ValueError("local typed replay requires finite literal scorer settings") from exc
    assets = [a for a in source.columns if a != "^VIX"]
    for key in ("n_factors", "min_events", "step", "min_assets"):
        if type(safe[key]) is not int or safe[key] < 1:
            raise ValueError("local typed replay requires literal positive integer settings")
    if (safe["step"] < 5 or safe["n_factors"] > len(assets)
            or safe["min_assets"] > len(assets)
            or safe["target"] not in assets):
        raise ValueError("local typed replay settings differ from source universe")
    for key in ("z_thresh", "shrink_k"):
        value = safe.get(key)
        if value is None and key == "shrink_k":
            continue
        if (type(value) not in (int, float) or not np.isfinite(value)
                or value <= 0):
            raise ValueError("local typed replay requires finite literal positive scalar settings")
    return safe


@dataclass(frozen=True, slots=True)
class LocalTypedResearchReplay:
    """Observed local byte-matched rerun; emphatically not production release."""

    schema: str
    original_content_sha256: str
    regenerated_content_sha256: str
    local_source_sha256: str
    scheduled_folds: int
    scored_folds: int
    fold_source_prefixes: tuple[tuple[str, str], ...]
    model_only: bool = True
    original_source_first_known_attested: bool = False
    broker_execution_allowed: bool = False
    promotion_authorized: bool = False

    def __post_init__(self) -> None:
        if (self.schema != _REPLAY_SCHEMA or self.model_only is not True
                or self.original_source_first_known_attested is not False
                or self.broker_execution_allowed is not False
                or self.promotion_authorized is not False
                or self.original_content_sha256 != self.regenerated_content_sha256):
            raise ValueError("forged or mismatched local research replay authority")
        if (type(self.original_content_sha256) is not str
                or not _HEX64.fullmatch(self.original_content_sha256)
                or type(self.local_source_sha256) is not str
                or not _HEX64.fullmatch(self.local_source_sha256)
                or type(self.scheduled_folds) is not int
                or type(self.scored_folds) is not int
                or self.scheduled_folds < 1
                or not 0 <= self.scored_folds <= self.scheduled_folds
                or type(self.fold_source_prefixes) is not tuple
                or len(self.fold_source_prefixes) != self.scheduled_folds):
            raise ValueError("forged local replay source or fold count metadata")
        previous = None
        for row in self.fold_source_prefixes:
            if (type(row) is not tuple or len(row) != 2
                    or type(row[0]) is not str or type(row[1]) is not str
                    or not _HEX64.fullmatch(row[1])):
                raise ValueError("forged local replay fold prefix digest")
            try:
                at = pd.Timestamp(row[0])
            except (ValueError, TypeError, OverflowError) as exc:
                raise ValueError("forged local replay fold clock") from exc
            if pd.isna(at) or at.tz is None or (previous is not None and at <= previous):
                raise ValueError("forged local replay fold clock chronology")
            previous = at


def replay_sealed_typed_walkforward_local(
    sealed: TypedFoldAuditSeal,
    source_close: pd.DataFrame,
    *,
    declared_code_sha: str,
    declared_dependency_sha: str,
    experiment_config: dict,
) -> LocalTypedResearchReplay:
    """Recompute the actual scorer, never accept caller-provided audit or scores.

    Only typed frozen CAR/raw-price H5 scorer options are allowed, with all
    dynamic news, remote/plugin/broker and legacy modes denied. The source,
    code digest and dependency lock are supplied assertions, not signatures.
    """
    if type(sealed) is not TypedFoldAuditSeal:
        raise ValueError("local typed replay requires an original typed fold seal")
    if (sealed.schema != _SEAL_SCHEMA
            or sha256(sealed._payload_bytes).hexdigest() != sealed.content_sha256):
        raise ValueError("local typed replay original evidence payload is corrupted")
    payload = sealed.evidence_copy
    if (payload.get("schema") != _SEAL_SCHEMA
            or payload.get("original_source_first_known_attested") is not False
            or payload.get("broker_execution_allowed") is not False
            or payload.get("promotion_authorized") is not False
            or payload.get("local_source_sha256") != sealed.local_source_sha256
            or payload.get("source_rows") != sealed.source_rows
            or len(payload.get("fold_audit", [])) != sealed.scheduled_folds
            or len(payload.get("scored", [])) != sealed.scored_folds):
        raise ValueError("local typed replay original metadata contradicts sealed bytes")
    index, _ = _validated_source(source_close)
    config = _validated_replay_config(experiment_config, source_close)
    if (type(declared_code_sha) is not str
            or type(declared_dependency_sha) is not str
            or payload.get("declared_code_sha") != declared_code_sha
            or payload.get("declared_dependency_sha") != declared_dependency_sha
            or _canonical(payload.get("experiment_config")) != _canonical(config)
            or payload.get("source_assets") != list(source_close.columns)
            or _source_sha(source_close) != sealed.local_source_sha256
            or payload.get("source_rows") != len(index)):
        raise ValueError("local typed replay manifest/source/config declared revision mismatch")

    # Intentional late import to ensure this invokes the original scorer, not
    # a second invented factor/beta/KDE calculation. No broker SDK is loaded.
    from .walkforward import walk_forward_event_score
    audit: list[dict] = []
    try:
        scores = walk_forward_event_score(
            source_close.copy(deep=True),
            config["target"],
            horizon=config["horizon"],
            step=config["step"],
            n_factors=config["n_factors"],
            min_events=config["min_events"],
            z_thresh=config["z_thresh"],
            min_assets=config["min_assets"],
            shrink_k=config.get("shrink_k"),
            news_db=None,
            factor_basis="train_frozen",
            event_response_family="typed_car_h5",
            fold_audit=audit,
        )
    except ValueError as exc:
        raise ValueError("local typed replay scorer INCONCLUSIVE, no matching completed run") from exc

    try:
        regenerated = seal_typed_walkforward_research_run(
            source_close, audit, scores, declared_code_sha=declared_code_sha,
            declared_dependency_sha=declared_dependency_sha, experiment_config=config,
        )
    except ValueError as exc:
        raise ValueError("local typed replay INCONCLUSIVE: newly scored fold evidence invalid") from exc
    if (regenerated.content_sha256 != sealed.content_sha256
            or regenerated.local_source_sha256 != sealed.local_source_sha256
            or regenerated.scheduled_folds != sealed.scheduled_folds
            or regenerated.scored_folds != sealed.scored_folds
            or regenerated._payload_bytes != sealed._payload_bytes):
        raise ValueError("local typed replay DIVERGED from original fold source, models or scores")
    prefixes = tuple((rec["decision_date"], rec["decision_source_prefix_sha256"])
                     for rec in regenerated.evidence_copy["fold_audit"])
    return LocalTypedResearchReplay(
        _REPLAY_SCHEMA, sealed.content_sha256, regenerated.content_sha256,
        regenerated.local_source_sha256, regenerated.scheduled_folds,
        regenerated.scored_folds, prefixes,
    )
