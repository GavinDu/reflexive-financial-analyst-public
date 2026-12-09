"""Fail closed on malformed, missing, cyclic, or stale-like PR graph inputs."""
import importlib.util
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / 'scripts' / 'epic2_pr_merge_plan.py'
spec = importlib.util.spec_from_file_location('merge_plan', PATH)
module = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(module)


def row(n, head, base, *, draft=True, sha=None):
    return {
        "number": n,
        "state": "open",
        "draft": draft,
        "head": {
            "ref": head,
            "sha": sha or f"{n:040x}",
            "repo": {"full_name": "Synthetic-RFA/reflexive-financial-analyst"},
        },
        "base": {
            "ref": base,
            "repo": {"full_name": "Synthetic-RFA/reflexive-financial-analyst"},
        },
    }


def valid():
    return [row(511, 'fix/child', 'fix/middle'),
            row(200, 'migration', 'main'),
            row(509, 'fix/middle', 'migration'),
            row(1, 'original', 'main')]


def test_parent_first_root_sorted_and_all_authorities_false():
    p = valid()
    original = deepcopy(p)
    result = module.plan_open_prs(p)
    assert p == original
    assert result['root_prs'] == [1, 200]
    assert result['stacked_prs'] == 2
    assert [x['number'] for x in result['review_order']] == [1, 200, 509, 511]
    assert not result['merge_authorized']
    assert not result['native_e2e_attested']
    assert not result['human_release_authorized']
    assert not any(x['merge_authorized'] for x in result['review_order'])
    assert result == module.plan_open_prs(list(reversed(p)))


def test_even_nondraft_pr_not_merged():
    p = valid()
    p[1]['draft'] = False
    r = module.plan_open_prs(p)
    item = next(x for x in r['review_order'] if x['number'] == 200)
    assert not item['merge_authorized']
    assert item['reason'] == 'unverified_exact_head_e2e_and_review'


@pytest.mark.parametrize('mutation,code', [
    (lambda p: p.append(deepcopy(p[0])), 'duplicate_pr_number'),
    (lambda p: p[0]['head'].update(ref='migration'), 'duplicate_head_ref'),
    (lambda p: p[0]['head']['repo'].update(full_name='Untrusted/fork'), 'untrusted_or_cross_repository_pr'),
    (lambda p: p[0]['base'].update(repo=None), 'untrusted_or_cross_repository_pr'),
    (lambda p: p[0]['base'].update(ref='deleted-branch'), 'missing_open_parent_branch'),
    (lambda p: p[1].update(number=True), 'invalid_pr_number'),
    (lambda p: p[1].update(draft=1), 'invalid_draft_flag'),
    (lambda p: p[1].update(state='closed'), 'non_open_pr'),
    (lambda p: p[0]['head'].update(sha='bad'), 'invalid_head_sha'),
    (lambda p: p[0]['head'].update(sha='F' * 40), 'invalid_head_sha'),
    (lambda p: p[0]['head'].update(ref='fix/../evil'), 'invalid_head_ref'),
    (lambda p: p[0]['base'].update(ref='fix/child'), 'self_or_root_head'),
    (lambda p: p[2]['base'].update(ref='fix/child'), 'cyclic_pr_dependency'),
])
def test_fail_closed(mutation, code):
    p = valid()
    mutation(p)
    with pytest.raises(module.InvalidPullGraph, match=code):
        module.plan_open_prs(p)


@pytest.mark.parametrize('bad', [[], {}, None, [None], [False], [1], [row(1, 'solo', 'absent')],
                                [row(1, 'main', 'main')]])
def test_bad_inventory(bad):
    with pytest.raises(module.InvalidPullGraph):
        module.plan_open_prs(bad)


def test_size_limit():
    p = [row(n, f'pr-{n}', 'main') for n in range(1, 502)]
    with pytest.raises(module.InvalidPullGraph, match='invalid_or_unbounded'):
        module.plan_open_prs(p)


def test_real_cli_json_offline_only(tmp_path):
    inp = tmp_path/'pulls.json'
    inp.write_text(json.dumps(valid()), encoding='utf-8')
    r = subprocess.run([sys.executable, str(PATH), str(inp)], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
    obj = json.loads(r.stdout)
    assert obj['count'] == 4 and not obj['merge_authorized']
    assert obj['root_prs'] == [1, 200]


def test_invalid_json_cli_does_not_pass(tmp_path):
    inp = tmp_path/'pulls.json'
    inp.write_text('{', encoding='utf-8')
    r = subprocess.run([sys.executable, str(PATH), str(inp)], capture_output=True, text=True, check=False)
    assert r.returncode == 2 and not json.loads(r.stdout)['merge_authorized']


def test_symlink_cli_refused(tmp_path):
    real = tmp_path/'actual.json'
    real.write_text(json.dumps(valid()), encoding='utf-8')
    link = tmp_path/'link.json'
    link.symlink_to(real)
    r = subprocess.run([sys.executable, str(PATH), str(link)], capture_output=True, text=True, check=False)
    assert r.returncode == 2 and not json.loads(r.stdout)['merge_authorized']
