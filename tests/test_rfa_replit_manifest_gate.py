"""Offline target-manifest policy checks; no simulated native execution."""
from __future__ import annotations

import hashlib

import pytest

from scripts.rfa_replit_manifest_gate import derive_native_pins, git_blob_sha

HEAD = "a" * 40


def manifest(pin="2.0.0rc9"):
    return f'''[project]
name = "reflexive-financial-analyst"
requires-python = ">=3.13,<3.14"
dependencies = ["pandas==3.1.0"]
[project.optional-dependencies]
nautilus = ["nautilus_trader=={pin}"]
vectorbt = ["vectorbt==1.2.1"]
backtest_engines = ["nautilus_trader=={pin}", "vectorbt==1.2.1"]
dev = ["pytest>=8.0"]
'''.encode()


def sha(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


def derive(raw, **overrides):
    kwargs = {"expected_head": HEAD, "manifest_head": HEAD, "expected_blob": sha(raw)}
    kwargs.update(overrides)
    return derive_native_pins(raw, **kwargs)


@pytest.mark.parametrize("pin", ["1.231.0", "2.0.0rc9"])
def test_historical_and_current_pin(pin):
    raw = manifest(pin)
    assert git_blob_sha(raw) == sha(raw)
    assert derive(raw) == {"nautilus_trader": pin, "vectorbt": "1.2.1"}


@pytest.mark.parametrize("kwargs", [
    {"manifest_head": "b" * 40}, {"expected_head": "b" * 40},
    {"expected_blob": "b" * 40}, {"manifest_head": True},
    {"expected_blob": "A" * 40}, {"expected_head": []},
])
def test_forged_binding(kwargs):
    with pytest.raises(ValueError):
        derive(manifest(), **kwargs)


@pytest.mark.parametrize("raw", [
    b"not TOML", b"\xff", b"[project]\n[project]\n", b"x" * 256001,
    manifest("2.0.0rc10"), manifest("2.0.0"),
    manifest().replace(b"vectorbt==1.2.1", b"vectorbt>=1.2.1"),
    manifest().replace(b'nautilus = ["nautilus_trader==2.0.0rc9"]',
                       b'nautilus = ["nautilus_trader==2.0.0rc9", "nautilus_trader==1.231.0"]'),
    manifest().replace(b'backtest_engines = ["nautilus_trader==2.0.0rc9"',
                       b'backtest_engines = ["nautilus_trader==1.231.0"'),
    manifest().replace(b'"pandas==3.1.0"', b'"Nautilus.Trader==1.231.0"'),
    manifest().replace(b'"pytest>=8.0"', b'"VECTORBT==1.2.1"'),
    manifest().replace(b'name = ', b'dynamic = ["optional-dependencies"]\nname = '),
    manifest().replace(b'>=3.13,<3.14', b'>=3.12'),
    manifest().replace(b'reflexive-financial-analyst', b'foreign-project'),
    manifest().replace(b'"vectorbt==1.2.1"', b'"vectorbt==1.2.1; python_version >= 3.13"'),
    manifest().replace(b'dev = ["pytest>=8.0"]', b'dev = true'),
])
def test_invalid_or_ambiguous_manifest(raw):
    with pytest.raises(ValueError):
        derive(raw)


def test_mutation_after_blob_verification_rejected():
    raw = manifest()
    with pytest.raises(ValueError, match="blob mismatch"):
        derive(raw + b"\n", expected_blob=sha(raw))


def complete_receipt(pin):
    from scripts.rfa_replit_receipt_gate import APP, REPO

    return {
        "replit": {
            "app_id": APP, "agent_model": "free agent model",
            "free_mode_verified": True, "no_charge_verified": True,
            "workspace_repo": REPO, "workspace_head": HEAD, "clean_checkout": True,
            "python": "3.13.5", "vectorbt": "1.2.1", "nautilus_trader": pin,
        },
        "tests": {
            "head_sha": HEAD, "executed_locally": True,
            "pytest": {"status": "passed", "passed": 100, "failed": 0,
                       "skipped": 0, "xfailed": 0, "deselected": 0, "warnings": 0},
            "ruff": {"status": "passed", "executed": True},
            "vectorbt_native": {"status": "passed", "executed": 2, "actual_import": True},
            "nautilus_native": {"status": "passed", "executed": 2, "actual_import": True},
            "source_receipt_sha256": "b" * 64,
            "started_utc": "2026-11-25T03:00:00Z", "finished_utc": "2026-11-25T04:00:00Z",
        },
    }


@pytest.mark.parametrize("reported,expected,status", [
    ("2.0.0rc9", "2.0.0rc9", "REVIEW_UNTRUSTED_RECEIPT"),
    ("1.231.0", "2.0.0rc9", "BLOCKED"),
    ("2.0.0rc9", "1.231.0", "BLOCKED"),
    ("1.231.0", "1.231.0", "REVIEW_UNTRUSTED_RECEIPT"),
])
def test_actual_receipt_gate(reported, expected, status):
    from scripts.rfa_replit_manifest_gate import evaluate_from_manifest

    raw = manifest(expected)
    receipt = complete_receipt(reported)
    receipt["expected_nautilus"] = reported
    report = evaluate_from_manifest(receipt, raw, expected_head=HEAD,
                                    manifest_head=HEAD, expected_blob=sha(raw))
    assert report["status"] == status
    assert report["expected_nautilus"] == expected
    assert report["target_manifest_blob"] == sha(raw)
    assert report["manifest_mapping_independently_authenticated"] is False
    assert report["merge_permitted"] is False
    assert report["e2e_independently_verified"] is False
    assert report["broker_execution_allowed"] is False


def test_cli_is_non_authorizing_and_rejects_wrong_blob(tmp_path, capsys):
    import json

    from scripts.rfa_replit_manifest_gate import main

    raw = manifest()
    manifest_path = tmp_path / "pyproject.toml"
    manifest_path.write_bytes(raw)
    receipt_path = tmp_path / "receipt.json"
    receipt_path.write_text(json.dumps(complete_receipt("2.0.0rc9")), encoding="utf-8")
    args = ["--receipt", str(receipt_path), "--manifest", str(manifest_path),
            "--expected-head", HEAD, "--manifest-head", HEAD, "--expected-blob"]
    assert main(args + [sha(raw)]) == 3
    assert json.loads(capsys.readouterr().out)["merge_permitted"] is False
    with pytest.raises(SystemExit) as exc:
        main(args + ["f" * 40])
    assert exc.value.code == 2
