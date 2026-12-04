"""Combined patch staging must never guess a source or a target."""
from __future__ import annotations

import hashlib
import json
import os

import pytest

from scripts import rfa_dependency_candidate as candidate_tools
from scripts.rfa_dependency_candidate import apply_exact_hunk, digest


def _fixture():
    source = b"import warnings\nwarnings.simplefilter('ignore')\n"
    patched = b"import warnings\nwarnings.simplefilter('ignore', append=True)\n"
    patch = (b"--- a/demo.py\n+++ b/demo.py\n@@ -1,2 +1,2 @@\n"
             b" import warnings\n-warnings.simplefilter('ignore')\n"
             b"+warnings.simplefilter('ignore', append=True)\n")
    row = {"path": "demo.py", "before_sha256": digest(source),
           "after_sha256": digest(patched),
           "git_blob": hashlib.sha1(b"blob " + str(len(patch)).encode() + b"\0" + patch,
                                    usedforsecurity=False).hexdigest()}
    return source, patch, patched, row


def test_exact_hunk_has_expected_output_and_preserves_source():
    source, patch, patched, row = _fixture()
    assert apply_exact_hunk(source, patch, row) == patched
    assert digest(source) == row["before_sha256"]


@pytest.mark.parametrize("field", ["before_sha256", "after_sha256", "git_blob", "path"])
def test_wrong_identity_refuses_patch(field):
    source, patch, _, row = _fixture()
    row[field] = "wrong"
    with pytest.raises(ValueError):
        apply_exact_hunk(source, patch, row)


def test_changed_source_is_not_fuzzily_patched():
    source, patch, _, row = _fixture()
    with pytest.raises(ValueError, match="original dependency source hash"):
        apply_exact_hunk(b"# different\n" + source, patch, row)


@pytest.fixture
def candidate_layout(tmp_path, monkeypatch):
    source, patch, patched, row = _fixture()
    row.update(package="demo", version="1.0", artifact="demo.patch")
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "demo.patch").write_bytes(patch)
    manifest = {"patches": [row], "additional_dependency": {"name": "PySocks"}}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(candidate_tools, "ROOT", root)
    monkeypatch.setattr(candidate_tools, "_versions", lambda _: {"demo": "1.0"})
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    for folder in (baseline, candidate):
        folder.mkdir()
        (folder / "demo.py").write_bytes(source)
    staged = tmp_path / "staged"
    candidate_tools.stage(baseline, staged)
    return baseline, candidate, staged, tmp_path / "applied.json", source, patched


def test_apply_candidate_preserves_original_and_reconciles_hashes(candidate_layout):
    baseline, candidate, staged, receipt, source, patched = candidate_layout
    result = candidate_tools.apply_candidate(baseline, candidate, staged, receipt)
    assert result["status"] == "applied_to_candidate_not_qualified"
    assert result["qualification_certified"] is False
    assert (baseline / "demo.py").read_bytes() == source
    assert (candidate / "demo.py").read_bytes() == patched
    assert json.loads(receipt.read_text(encoding="utf-8")) == result


@pytest.mark.parametrize("kind", ["same_root", "hardlink", "symlink", "bytecode", "changed"])
def test_candidate_alias_or_stale_source_fails_before_writes(candidate_layout, kind):
    baseline, candidate, staged, receipt, source, _ = candidate_layout
    target = candidate / "demo.py"
    if kind == "same_root":
        candidate = baseline
    elif kind in {"hardlink", "symlink"}:
        target.unlink()
        if kind == "hardlink":
            os.link(baseline / "demo.py", target)
        else:
            target.symlink_to(baseline / "demo.py")
    elif kind == "bytecode":
        cache = candidate / "__pycache__"
        cache.mkdir()
        (cache / "demo.cpython-313.pyc").write_bytes(b"stale")
    else:
        target.write_bytes(b"changed")
    with pytest.raises(ValueError):
        candidate_tools.apply_candidate(baseline, candidate, staged, receipt)
    assert not receipt.exists()
    assert (baseline / "demo.py").read_bytes() == source
