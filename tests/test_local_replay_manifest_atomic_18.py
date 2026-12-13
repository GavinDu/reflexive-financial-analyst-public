"""Atomic #18: content-addressed research fixture replay without remote custody."""
from __future__ import annotations

import hashlib
import json

import pytest

from reflexive.research.local_replay import (
    ReplayError,
    create_local_manifest,
    replay_local_manifest,
)


def spec():
    return {
        'code_commit': 'a' * 40,
        'dirty_tree_sha256': 'b' * 64,
        'config': {'alpha': 0.10, 'portfolio': ['GLD', 'VOO']},
        'model': {'kind': 'frozen_pca', 'version': 'pca-v4'},
        'source_revision_ids': {'prices': 'vendor-vintage-2026-03-20T21:00Z'},
        'calendar': 'XNYS-2026-observed-local-only',
        'seed': 42,
        'train_test_split': {
            'train_end': '2026-03-01T21:00:00+00:00',
            'test_start': '2026-03-02T21:00:00+00:00',
            'test_end': '2026-03-19T21:00:00+00:00',
        },
        'decision_asof': '2026-03-20T21:00:00+00:00',
    }


def evaluator(run_spec, sources):
    observed = sum(int(x) for x in sources['prices'].decode().split(','))
    return ({'sum': observed + run_spec['seed'], 'model': run_spec['model']['version']},
            {'observations': 3, 'input_digest': hashlib.sha256(sources['prices']).hexdigest()})


@pytest.fixture
def fixture_root(tmp_path):
    (tmp_path / 'prices.csv').write_bytes(b'1,2,3')
    return tmp_path


def create(root, *, spec_override=None, evaluator_override=None, paths=None, private=None):
    return create_local_manifest(root, spec_override if spec_override is not None else spec(),
                                 paths if paths is not None else {'prices': 'prices.csv'},
                                 evaluator_override if evaluator_override is not None else evaluator,
                                 private_metadata=private)


def test_identical_fixture_run_is_content_addressed_replayable(fixture_root):
    m1 = create(fixture_root)
    m2 = create(fixture_root)
    assert m1 == m2
    assert len(m1.stem) == 64
    assert m1.name == json.loads(m1.read_text())['manifest_id'] + '.json'
    outcome = replay_local_manifest(fixture_root, m1, evaluator)
    assert outcome['reproduced'] is True
    assert outcome['report'] == {'sum': 48, 'model': 'pca-v4'}
    assert not outcome['broker_execution_allowed']
    assert not outcome['source_first_known_attested']
    assert (m1.stat().st_mode & 0o777) == 0o600


def test_hash_covers_code_config_model_calendar_seed_fold_and_clock(fixture_root):
    baseline = create(fixture_root)
    for name, value in [
        ('code_commit', 'c' * 40), ('dirty_tree_sha256', 'c' * 64),
        ('calendar', 'OTHER'), ('seed', 7), ('decision_asof', '2026-03-20T22:00:00+00:00'),
    ]:
        altered = spec()
        altered[name] = value
        assert create(fixture_root, spec_override=altered) != baseline
    for name, value in [
        ('config', {'alpha': 0.2}), ('model', {'kind': 'frozen_pca', 'version': 'v5'}),
        ('source_revision_ids', {'prices': 'different-vintage'}),
        ('train_test_split', {**spec()['train_test_split'], 'test_start': '2026-03-03T21:00:00+00:00'}),
    ]:
        altered = spec()
        altered[name] = value
        assert create(fixture_root, spec_override=altered) != baseline


def test_edit_source_changes_new_manifest_and_breaks_prior_replay(fixture_root):
    old = create(fixture_root)
    (fixture_root / 'prices.csv').write_bytes(b'1,2,4')
    new = create(fixture_root)
    assert old != new
    with pytest.raises(ReplayError, match='CORRUPT_ARTIFACT'):
        replay_local_manifest(fixture_root, old, evaluator)
    assert replay_local_manifest(fixture_root, new, evaluator)['report']['sum'] == 49


def test_deleted_source_fails_with_reason(fixture_root):
    old = create(fixture_root)
    (fixture_root / 'prices.csv').unlink()
    with pytest.raises(ReplayError, match='MISSING_ARTIFACT'):
        replay_local_manifest(fixture_root, old, evaluator)


def test_tampered_receipt_is_detected_without_running_model(fixture_root):
    old = create(fixture_root)
    raw = json.loads(old.read_text())
    raw['spec']['seed'] = 99
    old.write_text(json.dumps(raw, sort_keys=True, separators=(',', ':')) + '\n')
    with pytest.raises(ReplayError, match='MANIFEST_TAMPERED'):
        replay_local_manifest(fixture_root, old, evaluator)


def test_report_replay_mismatch_is_not_accepted(fixture_root):
    path = create(fixture_root)
    def changed(s, files):
        report, evidence = evaluator(s, files)
        return {**report, 'sum': report['sum'] + 1}, evidence
    with pytest.raises(ReplayError, match='REPORT_MISMATCH'):
        replay_local_manifest(fixture_root, path, changed)


def test_evidence_replay_mismatch_is_not_accepted(fixture_root):
    path = create(fixture_root)
    def changed(s, files):
        report, evidence = evaluator(s, files)
        return report, {**evidence, 'observations': 0}
    with pytest.raises(ReplayError, match='EVIDENCE_MISMATCH'):
        replay_local_manifest(fixture_root, path, changed)


def test_private_metadata_redacted_but_publicly_digest_bound(fixture_root):
    confidential = 'PRIVATE-CUSTODY-REF-6573-QW'
    m = create(fixture_root, private={'custody_reference': confidential})
    blob = m.read_bytes()
    assert confidential.encode() not in blob
    manifest = json.loads(blob)
    assert len(manifest['private_sha256']['custody_reference']) == 64
    assert replay_local_manifest(fixture_root, m, evaluator)['reproduced']
    assert create(fixture_root, private={'custody_reference': confidential + 'X'}) != m


@pytest.mark.parametrize('bad', ['../outside.csv', '/etc/passwd', 'prices.csv/..', 'a//b', './prices.csv', 'a\\b'])
def test_path_traversal_or_noncanonical_path_refused(fixture_root, bad):
    with pytest.raises(ReplayError, match='INVALID_PATH'):
        create(fixture_root, paths={'prices': bad})


def test_symlinked_input_is_not_valid_local_receipt(fixture_root, tmp_path):
    (tmp_path / 'other.csv').write_bytes(b'1,2,3')
    (fixture_root / 'sneaky.csv').symlink_to(tmp_path / 'other.csv')
    with pytest.raises(ReplayError, match='INVALID_PATH'):
        create(fixture_root, paths={'prices': 'sneaky.csv'})


@pytest.mark.parametrize('what', ['naive_clock', 'overlap', 'boolean_seed', 'missing_revision', 'nonfinite_config'])
def test_invalid_run_contract_denied_without_writing_manifest(fixture_root, what):
    source = spec()
    if what == 'naive_clock':
        source['decision_asof'] = '2026-03-20 21:00:00'
    elif what == 'overlap':
        source['train_test_split']['train_end'] = source['train_test_split']['test_start']
    elif what == 'boolean_seed':
        source['seed'] = True
    elif what == 'missing_revision':
        source['source_revision_ids'] = {}
    else:
        source['config']['alpha'] = float('inf')
    with pytest.raises(ReplayError, match='INVALID_SPEC|INVALID_JSON'):
        create(fixture_root, spec_override=source)
    assert not (fixture_root / 'manifests').exists()


def test_nondeterministic_evaluator_is_caught_by_replay(fixture_root):
    path = create(fixture_root)
    def bad(s, files):
        report, evidence = evaluator(s, files)
        report['random'] = 123
        return report, evidence
    with pytest.raises(ReplayError, match='REPORT_MISMATCH'):
        replay_local_manifest(fixture_root, path, bad)


def test_secret_text_never_appears_in_reason_codes(fixture_root):
    value = 'SUPER-SECRET-PRIVATE-TEXT-442'
    m = create(fixture_root, private={'token_id': value})
    assert value not in str(json.loads(m.read_text()))
    (fixture_root / 'prices.csv').write_text('wrong')
    with pytest.raises(ReplayError) as e:
        replay_local_manifest(fixture_root, m, evaluator)
    assert value not in str(e.value)
    assert e.value.reason == 'CORRUPT_ARTIFACT'


def test_existing_manifest_id_cannot_be_overwritten_with_other_bytes(fixture_root):
    m = create(fixture_root)
    m.write_bytes(b'corrupt')
    with pytest.raises(ReplayError, match='MANIFEST_CONFLICT'):
        create(fixture_root)


def test_public_spec_rejects_secret_plaintext_in_nested_config(fixture_root):
    source = spec()
    source['config']['broker'] = {'api_key': 'PRIVATE-AUTH-SECRET-123'}
    with pytest.raises(ReplayError, match='SECRET_IN_SPEC'):
        create(fixture_root, spec_override=source)
    assert not (fixture_root / 'manifests').exists()


def test_replay_refuses_symlinked_manifest_storage(fixture_root, tmp_path):
    m = create(fixture_root)
    other = tmp_path / 'external'
    other.mkdir()
    target = other / m.name
    target.write_bytes(m.read_bytes())
    m.unlink()
    (fixture_root / 'manifests').rmdir()
    (fixture_root / 'manifests').symlink_to(other, target_is_directory=True)
    with pytest.raises(ReplayError, match='INVALID_PATH'):
        replay_local_manifest(fixture_root, fixture_root / 'manifests' / m.name, evaluator)
