"""Offline source pin and exact release-tag provisioning contracts."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest
ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture
def provision(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'tools/protocol'))
    spec = importlib.util.spec_from_file_location('component_provision', ROOT / 'tools/provision_component.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

@pytest.mark.parametrize('valid', (True, False))
def test_official_source_and_real_release_tag(provision, tmp_path, monkeypatch, valid):
    calls = []
    monkeypatch.setattr(provision, 'checkout', lambda *args: calls.append(('checkout', args)))
    monkeypatch.setattr(provision, 'official_wheel', lambda *_: tmp_path / 'official.whl')
    monkeypatch.setattr(provision, 'source_descriptor', lambda repo, *_: {'repo': repo})
    sha = provision.PINS[provision.REPO][1]
    monkeypatch.setattr(provision.subprocess, 'check_output', lambda *a, **k: (sha if valid else '0' * 40) + '\n')
    commands = SimpleNamespace(run=lambda *args: calls.append(('command', args)))
    if provision.REPO == 'tensordict' and not valid:
        with pytest.raises(ValueError, match='release tag differs'):
            provision.source_checkout(commands, tmp_path, None, tmp_path)
    else:
        path, wheel, source = provision.source_checkout(commands, tmp_path, None, tmp_path)
        assert source == {'repo': provision.REPO}
        assert path.name == provision.REPO
        assert calls[0][1][3] == sha
        if provision.REPO == 'tensordict':
            assert calls[1][1][-1] == 'refs/tags/v0.10.0:refs/tags/v0.10.0'
