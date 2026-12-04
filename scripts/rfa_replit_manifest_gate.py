"""Derive receipt policy from a separately retrieved, exact-head manifest.

The operator must obtain the head-to-blob mapping from the authenticated Git
repository, never from the Replit receipt. Hash checks protect the supplied
bytes; this offline tool does not independently authenticate that mapping.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tomllib
from pathlib import Path

if __package__:
    from .rfa_replit_receipt_gate import MAX_INVENTORY_BYTES, evaluate, parse_receipt, read_receipt
    from .stage_log_evidence import read_stage_logs
else:
    from rfa_replit_receipt_gate import MAX_INVENTORY_BYTES, evaluate, parse_receipt, read_receipt
    from stage_log_evidence import read_stage_logs

SHA40 = re.compile(r"[a-f0-9]{40}\Z")
MAX_MANIFEST = 256_000
NAUTILUS = ("1.231.0", "2.0.0rc9")
VECTORBT = "1.2.1"


def git_blob_sha(raw: bytes) -> str:
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_MANIFEST:
        raise ValueError("manifest must be bounded nonempty bytes")
    return hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest()


def derive_native_pins(
    raw: bytes, *, expected_head: str, manifest_head: str, expected_blob: str,
) -> dict[str, str]:
    for value in (expected_head, manifest_head, expected_blob):
        if type(value) is not str or not SHA40.fullmatch(value):
            raise ValueError("invalid trusted Git SHA")
    if manifest_head != expected_head:
        raise ValueError("manifest head mismatch")
    if git_blob_sha(raw) != expected_blob:
        raise ValueError("manifest blob mismatch")
    try:
        project = tomllib.loads(raw.decode("utf-8")).get("project")
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ValueError("invalid target TOML") from exc
    if type(project) is not dict:
        raise ValueError("missing project table")
    if project.get("name") != "reflexive-financial-analyst":
        raise ValueError("wrong project identity")
    if project.get("requires-python") not in (">=3.13,<3.14", "==3.13.5"):
        raise ValueError("unsupported Python policy")
    dynamic = project.get("dynamic", [])
    if type(dynamic) is not list or any(type(x) is not str for x in dynamic):
        raise ValueError("invalid dynamic metadata")
    if set(dynamic) & {"dependencies", "optional-dependencies", "requires-python"}:
        raise ValueError("dynamic dependency policy")
    extras = project.get("optional-dependencies")
    if type(extras) is not dict:
        raise ValueError("missing native extras")
    # A deliberately narrow grammar: no aliases, markers, URL requirements,
    # extras, or additional requirements in these three audited groups.
    n = extras.get("nautilus")
    v = extras.get("vectorbt")
    both = extras.get("backtest_engines")
    if type(n) is not list or len(n) != 1 or type(n[0]) is not str:
        raise ValueError("ambiguous Nautilus pin")
    candidates = {f"nautilus_trader=={pin}": pin for pin in NAUTILUS}
    if n[0] not in candidates:
        raise ValueError("unsupported Nautilus pin")
    if v != [f"vectorbt=={VECTORBT}"]:
        raise ValueError("unsupported VectorBT pin")
    if type(both) is not list or len(both) != 2 or not all(type(x) is str for x in both):
        raise ValueError("ambiguous combined native extras")
    if set(both) != {n[0], v[0]}:
        raise ValueError("native extras mismatch")
    # Reject engine requirements outside the audited groups, including aliases.
    other = [project.get("dependencies", [])]
    other.extend(value for key, value in extras.items()
                 if key not in {"nautilus", "vectorbt", "backtest_engines"})
    for group in other:
        if type(group) is not list or not all(type(x) is str for x in group):
            raise ValueError("invalid dependency list")
        for requirement in group:
            name = re.match(r"\s*([A-Za-z0-9_.-]+)", requirement)
            if not name:
                raise ValueError("invalid dependency name")
            normalized = re.sub(r"[-_.]+", "-", name[1]).lower()
            if normalized in {"nautilus-trader", "vectorbt"}:
                raise ValueError("engine declared outside audited extras")
    return {"nautilus_trader": candidates[n[0]], "vectorbt": VECTORBT}


def evaluate_from_manifest(receipt, raw: bytes, *, expected_head: str,
                           manifest_head: str, expected_blob: str,
                           stage_logs: dict[str, bytes] | None = None,
                           inventory: str | None = None,
                           expected_inventory: str | None = None) -> dict:

    pins = derive_native_pins(raw, expected_head=expected_head,
                              manifest_head=manifest_head, expected_blob=expected_blob)
    result = evaluate(receipt, expected_head=expected_head,
                      expected_nautilus=pins["nautilus_trader"], stage_logs=stage_logs,
                      inventory=inventory, expected_inventory=expected_inventory)
    result["target_manifest_blob"] = expected_blob
    result["target_manifest_head"] = manifest_head
    result["expected_vectorbt"] = pins["vectorbt"]
    result["manifest_mapping_independently_authenticated"] = False
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-head", required=True)
    parser.add_argument("--manifest-head", required=True)
    parser.add_argument("--expected-blob", required=True)
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--expected-inventory", type=Path)
    args = parser.parse_args(argv)
    if sys.implementation.name != "cpython" or sys.version_info[:3] != (3, 13, 5):
        parser.error("only CPython 3.13.5 is supported")
    try:
        receipt = parse_receipt(read_receipt(args.receipt))
        # read_receipt uses bounded regular-file reads with mutation checks;
        # UTF-8 decoding/encoding preserves the exact manifest bytes.
        raw = read_receipt(args.manifest).encode("utf-8")
        report = evaluate_from_manifest(receipt, raw, expected_head=args.expected_head,
                                        manifest_head=args.manifest_head,
                                        expected_blob=args.expected_blob,
                                        stage_logs=read_stage_logs(args.log_dir) if args.log_dir else None,
                                        inventory=read_receipt(args.inventory, max_bytes=MAX_INVENTORY_BYTES) if args.inventory else None,
                                        expected_inventory=read_receipt(args.expected_inventory, max_bytes=MAX_INVENTORY_BYTES) if args.expected_inventory else None)
    except (OSError, ValueError, UnicodeError) as exc:
        parser.error(f"invalid manifest or receipt: {exc}")
    print(json.dumps(report, sort_keys=True))
    return 3 if report["status"] == "REVIEW_UNTRUSTED_RECEIPT" else 1


if __name__ == "__main__":
    raise SystemExit(main())
