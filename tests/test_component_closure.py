"""Actual Git/source and full-gradient negative checks, with no framework import."""
import importlib.util
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'tools/protocol'


def _module(monkeypatch, name):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec = importlib.util.spec_from_file_location('closure_' + name, SCRIPTS / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _commit(root, files):
    root.mkdir()
    for name in files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('fixture only\n')
    subprocess.run(['git', '-C', str(root), 'init', '-q'], check=True)
    subprocess.run(['git', '-C', str(root), 'add', *files], check=True)
    subprocess.run(['git', '-C', str(root), '-c', 'user.name=Fixture', '-c',
                    'user.email=fixture@example.invalid', 'commit', '-qm', 'fixture'], check=True)
    return subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()


def test_framework_and_integration_bytes_are_bound(monkeypatch, tmp_path):
    module = _module(monkeypatch, '_component_installation')
    core, integration = tmp_path / 'core', tmp_path / 'integration'
    core_sha = _commit(core, ['python/jittor/__init__.py', 'compat/torch/__init__.py', 'src/op.cc'])
    integration_sha = _commit(integration, ['tools/run_component_gate.py', 'jittor_adapter/__init__.py'])
    monkeypatch.setenv('JITTOR_COMPONENT_CORE', str(core))
    snapshot = module.framework_snapshot(integration, baseline=integration_sha)
    assert snapshot['framework/@commit'] == core_sha
    assert snapshot['@commit'] == integration_sha
    assert 'jittor_adapter/__init__.py' in snapshot
    assert 'framework/src/op.cc' in snapshot
    (core / 'src/op.cc').write_text('changed native operator\n')
    with pytest.raises(ValueError, match='clean'):
        module.framework_snapshot(integration, baseline=integration_sha)


@pytest.mark.parametrize('fault', ['missing-gradient', 'wrong-gradient', 'nan-gradient'])
def test_complete_comparison_rejects_bad_gradient(monkeypatch, tmp_path, fault):
    module = _module(monkeypatch, 'collect_component_scorecard')
    ref, cand = tmp_path / 'ref.npz', tmp_path / 'cand.npz'
    expected = {'__output__': np.ones(3, dtype=np.float32),
                'ingrad::sample': np.ones(3, dtype=np.float32)}
    np.savez(ref, **expected)
    actual = {key: value.copy() for key, value in expected.items()}
    if fault == 'missing-gradient':
        del actual['ingrad::sample']
    elif fault == 'wrong-gradient':
        actual['ingrad::sample'] *= -1
    else:
        actual['ingrad::sample'][0] = np.nan
    np.savez(cand, **actual)
    with pytest.raises(ValueError):
        module.compare_arrays(ref, cand, list(expected), .002, .01)
