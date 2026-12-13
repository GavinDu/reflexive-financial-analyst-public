"""Fail-closed local tax-profile input, without tax/legal or broker authority."""

from __future__ import annotations

import hashlib
import math
import os
import re
from datetime import date
from pathlib import Path
from typing import Any

from rfa.source_files import read_regular_source
from rfa.strict_yaml_source import decode_strict_yaml

MAX_PROFILE_BYTES = 65_536
MAX_CONFIRMATIONS = 100
_ALLOWED_ROOT = frozenset(
    {
        "tax_year",
        "filing_status",
        "state",
        "zip",
        "w2_wages",
        "status",
        "llc",
        "other_inputs",
        "inputs_to_confirm",
    }
)
_ALLOWED_LLC = frozenset(
    {
        "status",
        "start_date",
        "annual_net_profit",
        "professional_services",
    }
)
_ALLOWED_OTHER = frozenset(
    {
        "retirement_contributions",
        "savings_yield",
        "mortgage_interest",
        "property_tax",
        "realized_gains_this_year",
    }
)
_ZIP = re.compile(r"[0-9]{5}(?:-[0-9]{4})?\Z")
_STATE = re.compile(r"[A-Z]{2}\Z")


def _optional_money(value: object, *, field: str, nonnegative: bool) -> None:
    if value is None:
        return
    if type(value) not in (int, float):
        raise ValueError(f"{field} must be a typed financial estimate or null")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} invalid numeric bounds") from exc
    if (
        not math.isfinite(numeric)
        or abs(numeric) > 1e15
        or (nonnegative and numeric < 0)
    ):
        raise ValueError(
            f"{field} must be finite" + (" nonnegative" if nonnegative else "")
        )


def _limited_string(value: object, *, field: str, max_len: int = 96) -> None:
    if (
        type(value) is not str
        or not 1 <= len(value) <= max_len
        or value != value.strip()
        or not value.isprintable()
    ):
        raise ValueError(f"{field} must be a bounded nonblank string")


def _known_keys(mapping: object, *, fields: frozenset[str], name: str) -> dict:
    if type(mapping) is not dict or set(mapping) - fields:
        raise ValueError(f"{name} has unknown or invalid source fields")
    return mapping


def validate_profile(value: object) -> dict[str, Any]:
    """Validate only the *structure* of self-reported local tax assumptions."""
    p = _known_keys(value, fields=_ALLOWED_ROOT, name="tax profile")
    year = p.get("tax_year")
    if type(year) is not int or not 2000 <= year <= 2099:
        raise ValueError("tax profile requires an exact integer tax_year")
    if "status" in p and p["status"] not in ("planned", "draft"):
        raise ValueError("tax profile status must not imply verified authority")
    if "filing_status" in p:
        _limited_string(p["filing_status"], field="filing_status")
    if "state" in p and (
        type(p["state"]) is not str or _STATE.fullmatch(p["state"]) is None
    ):
        raise ValueError("tax profile state must be a two-letter code")
    if "zip" in p and (type(p["zip"]) is not str or _ZIP.fullmatch(p["zip"]) is None):
        raise ValueError("tax profile zip must retain string leading zeros")
    if "w2_wages" in p:
        _optional_money(p["w2_wages"], field="w2_wages", nonnegative=True)
    if "llc" in p:
        llc = _known_keys(p["llc"], fields=_ALLOWED_LLC, name="llc")
        if "status" in llc and llc["status"] not in ("planned", "draft", "inactive"):
            raise ValueError("llc status must be self-reported planning")
        if llc.get("start_date") is not None:
            value_date = llc["start_date"]
            if type(value_date) is not str or len(value_date) != 10:
                raise ValueError("llc start_date requires ISO date text")
            try:
                parsed = date.fromisoformat(value_date)
            except ValueError as exc:
                raise ValueError("llc start_date requires ISO date text") from exc
            if parsed.isoformat() != value_date:
                raise ValueError("llc start_date requires canonical date")
        if (
            "professional_services" in llc
            and type(llc["professional_services"]) is not bool
        ):
            raise ValueError("llc professional_services must be boolean")
        if "annual_net_profit" in llc:
            _optional_money(
                llc["annual_net_profit"],
                field="llc.annual_net_profit",
                nonnegative=False,
            )
    if "other_inputs" in p:
        other = _known_keys(
            p["other_inputs"], fields=_ALLOWED_OTHER, name="other_inputs"
        )
        for field, amount in other.items():
            _optional_money(
                amount,
                field=f"other_inputs.{field}",
                nonnegative=(field != "realized_gains_this_year"),
            )
    confirmations = p.get("inputs_to_confirm", [])
    if type(confirmations) is not list or len(confirmations) > MAX_CONFIRMATIONS:
        raise ValueError("tax profile inputs_to_confirm must be bounded list")
    seen = set()
    for item in confirmations:
        _limited_string(item, field="inputs_to_confirm", max_len=256)
        if item in seen:
            raise ValueError("duplicate tax profile confirmation")
        seen.add(item)
    return p


def load_local_profile(path: str | Path) -> dict[str, Any]:
    """Missing profile is explicit unconfirmed research, not a valid empty source."""
    file = Path(path)
    # Distinguish a genuinely absent file from an inaccessible/linked input.
    # The shared descriptor reader then independently enforces no-follow,
    # single-link, regular-file type, size, and unchanged bytes.
    try:
        os.lstat(file)
    except FileNotFoundError:
        return {"status": "missing", "original_profile_custody_attested": False}
    except OSError as exc:
        raise ValueError("tax profile unsafe source path") from exc
    raw = read_regular_source(file, context="tax profile", max_bytes=MAX_PROFILE_BYTES)
    profile = validate_profile(decode_strict_yaml(raw, context="tax profile"))
    return {
        **profile,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "original_profile_custody_attested": False,
    }
