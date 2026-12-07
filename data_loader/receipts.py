"""Local bitemporal receipt-envelope integrity, not upstream attestation.

A source payload hash alone does not protect the asserted first-observed
timestamp or observation identity. Bind those fields to the payload checksum
so accidental or ordinary privileged metadata edits are detectable. This
checksum is not a signature and a privileged attacker could recompute it;
independent signed/WORM timestamp custody remains required.
"""

from __future__ import annotations

import hashlib
import json


def receipt_sha256(
    *, kind: str, identity: list[str], recorded_at: str, payload_sha256: str
) -> str:
    if (
        not isinstance(kind, str)
        or not kind
        or not isinstance(identity, list)
        or not identity
        or any(not isinstance(x, str) or not x for x in identity)
        or not isinstance(recorded_at, str)
        or not recorded_at
        or not isinstance(payload_sha256, str)
        or len(payload_sha256) != 64
        or any(c not in "0123456789abcdef" for c in payload_sha256)
    ):
        raise ValueError("invalid local source receipt envelope")
    envelope = {
        "schema": "rfa/local-observation-receipt/1",
        "kind": kind,
        "identity": identity,
        "recorded_at": recorded_at,
        "payload_sha256": payload_sha256,
    }
    return hashlib.sha256(
        json.dumps(
            envelope,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
