"""Arena hashes opaque bundles and never interprets model features or training."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil

import pytest

from generals_arena.policies import artifacts as artifacts
from generals_arena.matches.config import MatchConfig
from generals_arena.policies.entries import prepare_entrant
from generals_arena.policies.entries import verify_artifacts
from generals_arena.policies.entries import load_controller
from generals_arena.util import file_digest
from policy_test_utils import make_bundle


def test_anonymous_v2_is_history_only(tmp_path):
    legacy = {'name': 'anonymous-v2', 'category': 'baseline', 'kind': 'package',
              'factory_kwargs': {'bundle': str(tmp_path / 'old'), 'device': 'cpu'},
              'execution': {'decision_budget_ms': 5000, 'decision_timeout_ms': 8000}}
    for selector in ('baseline/anonymous-v2', '@anonymous-v2'):
        with pytest.raises(ValueError, match="historical baseline"):
            artifacts.select_policy(tmp_path, selector, entries={'old': legacy})
    with pytest.raises(ValueError, match="unknown baseline"):
        artifacts.select_policy(tmp_path, 'baseline/anonymous-v2')
    assert legacy['kind'] == 'package'
    assert legacy['execution']['decision_budget_ms'] == 5000


def test_package_loads_from_its_installed_path_on_each_device(tmp_path):
    source = make_bundle(tmp_path/'source')
    expected = artifacts.validate_bundle(source)
    first = artifacts.snapshot_bundle(tmp_path/'catalog', source)
    moved = tmp_path/'moved'
    shutil.copytree(source, moved)
    second = artifacts.snapshot_bundle(tmp_path/'other', moved, device='cuda:0')
    assert first['kind'] == 'package'
    assert first['version'] == second['version'] == expected['policy_id']
    assert Path(first['bundle']) == source.resolve()
    entry = prepare_entrant(first)
    assert load_controller(entry, MatchConfig()).player_id == 0
    verify_artifacts(entry)
    (source/'actor.pt').write_bytes(b'changed')
    with pytest.raises(ValueError, match='SHA256'):
        verify_artifacts(entry)
    assert not (tmp_path/'catalog').exists()


def test_declared_capabilities_are_generic_and_config_is_never_parsed(tmp_path):
    source = make_bundle(tmp_path/'source', width=11, height=7, players=(4, 8))
    info = artifacts.validate_bundle(source)
    caps = info['manifest']['capabilities']
    assert artifacts.capabilities_supports(caps, 11, 7, 4)
    assert not artifacts.capabilities_supports(caps, 9, 9, 2)
    manifest = info['manifest']
    manifest['capabilities']['maps'] = {'width': [7, 15], 'height': [5, 9]}
    (source/'manifest.json').write_text(json.dumps(manifest))
    assert artifacts.capabilities_supports(artifacts.validate_bundle(source)['manifest']['capabilities'], 9, 9, 8)


@pytest.mark.parametrize('role', ['weights', 'config', 'code'])
def test_mutation_is_rejected_before_publication(tmp_path, role):
    source = make_bundle(tmp_path/'source')
    manifest = json.loads((source/'manifest.json').read_text())
    manifest['artifacts'][role]['sha256'] = '0'*64
    (source/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='SHA256'):
        artifacts.snapshot_bundle(tmp_path/'catalog', source)
    assert not (tmp_path/'catalog').exists()


def test_installed_package_can_update_without_creating_an_archive(tmp_path):
    source = make_bundle(tmp_path/'source')
    artifacts.snapshot_bundle(tmp_path/'catalog', source)
    (source/'actor.pt').write_bytes(b'new')
    manifest = json.loads((source/'manifest.json').read_text())
    manifest['artifacts']['weights']['sha256'] = file_digest(source/'actor.pt')
    (source/'manifest.json').write_text(json.dumps(manifest))
    changed = artifacts.snapshot_bundle(tmp_path/'catalog', source)
    assert changed['bundle'] == str(source.resolve())
    assert not (tmp_path/'catalog').exists()


def test_atomic_concurrent_import_is_idempotent(tmp_path):
    source = make_bundle(tmp_path/'source')
    with ThreadPoolExecutor(max_workers=4) as pool:
        specs = list(pool.map(lambda _: artifacts.snapshot_bundle(tmp_path/'catalog', source), range(8)))
    assert all(spec == specs[0] for spec in specs)
    assert not (tmp_path/'catalog').exists()


@pytest.mark.parametrize('path', ['../outside', '/outside', 'policy/../weights', 'actor.pt/child'])
def test_manifest_paths_cannot_escape_or_overlap(tmp_path, path):
    source = make_bundle(tmp_path/'source')
    manifest = json.loads((source/'manifest.json').read_text())
    manifest['artifacts']['config']['path'] = path
    with pytest.raises(ValueError):
        artifacts.load_manifest(manifest)


def test_symlinks_are_rejected_but_loader_updates_are_allowed(tmp_path, monkeypatch):
    source = make_bundle(tmp_path/'source')
    path = source/'actor.pt'
    outside = tmp_path/'outside'
    path.rename(outside)
    path.symlink_to(outside)
    with pytest.raises(ValueError, match='symlink'):
        artifacts.validate_bundle(source)
    path.unlink()
    outside.rename(path)
    entry = prepare_entrant({'name':'test','kind':'package','bundle':str(source)})
    monkeypatch.setattr('generals_arena.policies.entries._policy_implementation', lambda _: {'changed': True})
    verify_artifacts(entry)


def test_selection_uses_an_explicit_archive_path_and_supplied_entries(tmp_path):
    from generals_arena.policies.builtin import wait_spec
    source = make_bundle(tmp_path/'source')
    directory = tmp_path/'archive'
    selected = artifacts.select_policy(directory, source, device='cuda:0')
    entry = prepare_entrant(selected)
    entries = {entry['entrant_id']: entry}
    assert artifacts.select_policy(directory, 'policy/' + selected['version'], entries=entries)['device'] == 'cuda:0'
    assert artifacts.select_policy(directory, '@' + entry['name'], entries=entries)['device'] == 'cuda:0'
    assert artifacts.select_policy(directory, '@' + entry['name'], entries=entries, device='cpu')['device'] == 'cpu'
    assert artifacts.select_policy(directory, 'baseline/wait') == wait_spec()
    assert artifacts.select_policy(directory, 'baseline/aggressive')['policy'] == 'aggressive'
    with pytest.raises(ValueError, match='registered'):
        artifacts.select_policy(directory, '@missing', entries=entries)
    with pytest.raises(ValueError, match='native policies'):
        artifacts.select_policy(directory, source, parameters={})


def test_native_registration_tracks_the_installed_source(tmp_path):
    source = tmp_path/'policy.cpp'
    example = Path(__file__).resolve().parents[1]/'examples'/'cpp_wait'/'policy.cpp'
    source.write_bytes(example.read_bytes())
    directory = tmp_path/'archive'
    first = artifacts.snapshot_policy(directory, source)
    assert artifacts.snapshot_policy(directory, source) == first
    entry = prepare_entrant(first)
    selected = artifacts.select_policy(directory, '@' + entry['name'], entries={entry['entrant_id']: entry})
    assert selected['source']['path'] == str(source)
    source.write_text(source.read_text()+'\n// an updated installed source\n')
    assert artifacts.snapshot_policy(directory, source)['version'] != first['version']
    assert prepare_entrant(selected)['entrant_id'] == entry['entrant_id']
    assert not directory.exists()


def test_failed_rule_admission_closes_the_created_controller(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    closed = []
    class Controller:
        def reset(self, player_id, seed): pass
        def act(self, observation): pass
        def on_result(self, move): pass
        def validate_rules(self, *args): raise ValueError('unsupported geometry')
        def close(self): closed.append(True)
    monkeypatch.setitem(sys.modules, 'admission_test_factory', SimpleNamespace(create=lambda **kwargs: Controller()))
    entry = prepare_entrant({'name': 'failure', 'kind': 'custom', 'version': 'v1',
                             'factory': 'admission_test_factory:create'})
    with pytest.raises(ValueError, match='unsupported geometry'):
        load_controller(entry, MatchConfig())
    assert closed == [True]


def test_registered_package_baseline_keeps_its_identity_and_execution_limits(tmp_path):
    source = make_bundle(tmp_path/'source')
    spec = {**artifacts.snapshot_bundle(tmp_path/'catalog', source), 'name': 'external-baseline',
            'execution': {'decision_budget_ms': 125, 'decision_timeout_ms': 250}}
    entry = prepare_entrant({**spec, 'category': 'baseline'})
    assert entry['entrant_id'] == prepare_entrant(spec)['entrant_id']
    selected = artifacts.select_policy(tmp_path/'catalog', 'baseline/external-baseline',
                                       entries={entry['entrant_id']: entry})
    assert prepare_entrant(selected) == entry
