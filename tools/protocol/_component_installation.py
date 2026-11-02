"""Fixed official payloads for the existing Metrics/TensorDict components."""
import ast
from functools import lru_cache
import hashlib
from importlib import metadata
import os
from pathlib import Path
import re
import subprocess
import zipfile
from _installed_source_proof import package_path, require, wheel_distribution_binding
PINS = {'torchmetrics': ('1.7.4', '986eb900b8bc660ff8174c95ec8f702e0e5cb6ca', 'Lightning-AI/torchmetrics', '9298ad0e893b0cf2956bee95b0f7eecdc65205ab84ddb4f6762eff157c240518')}

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def wheel_pin(source, wheel):
    repo = source['repo']
    (version, commit, remote, expected) = PINS[repo]
    upstream = source['upstream']
    require(upstream.get('version') == version and upstream.get('commit') == commit and (upstream.get('remote') in ('git@github.com:' + remote + '.git', 'https://github.com/' + remote + '.git')), 'Unexpected official component source: ' + repo)
    require(digest(wheel) == expected, 'Component wheel differs from fixed official bytes: ' + repo)
    return expected

def source_descriptor(repo, checkout, wheel):
    from registry_inventory import inventory
    (checkout, wheel) = (Path(checkout).resolve(), Path(wheel).resolve())
    source = inventory(repo, checkout)
    require(not subprocess.check_output(['git', '-C', str(checkout), 'status', '--porcelain']), 'Dirty official component checkout')
    expected = wheel_pin(source, wheel)
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), 'Duplicate official component wheel member')
        payload = {name[len(repo) + 1:]: hashlib.sha256(archive.read(name)).hexdigest() for name in names if name.startswith(repo + '/') and (not name.endswith('/'))}
        known = {package_path(row['path'])[1]: row['sha256'] for row in source['package_files']}
        require(all((payload.get(package_path(row['path'])[1]) == row['sha256'] for row in source['package_sources'])), 'Official component wheel/source mismatch')
        generated = set(payload) - set(known)
        allowed = {'_version.py', '_C.so'} if repo == 'tensordict' else set()
        require(generated <= allowed, 'Unbound official component package payload')
        require(all((payload[name] == sha for (name, sha) in known.items() if name in payload)), 'Official component resource/source mismatch')
        source['generated_sources'] = []
    source['official_wheel'] = {'path': str(wheel), 'sha256': expected, 'package_files_sha256': payload}
    return source

def validate_captured(binding, source, wheel):
    """Use real captured prefixes; do not substitute the auditor's installation."""
    from component_measure import package_files
    expected = wheel_pin(source, wheel)
    package = Path(binding.get('package', ''))
    metadata_path = Path(binding.get('metadata', ''))
    require(package.is_absolute() and metadata_path.is_absolute() and (metadata_path.name == 'METADATA') and (metadata_path.parent.parent == package.parent), 'Component metadata belongs to another installation')
    require(package_files(package) == binding.get('installed_files_sha256'), 'Actual component payload differs from captured installation')
    actual = wheel_distribution_binding(source, wheel, binding, metadata.PathDistribution(metadata_path.parent), expected_wheel_sha256=expected)
    for key in ('wheel_sha256', 'distribution_name', 'distribution_version', 'metadata', 'metadata_sha256', 'record', 'record_sha256'):
        require(binding.get(key) == actual[key], 'Missing or changed actual component distribution: ' + key)

def framework_snapshot(root, *, baseline=None):
    root = Path(root).resolve()
    core = Path(os.environ['JITTOR_COMPONENT_CORE']).resolve()
    require((core / 'python/jittor/__init__.py').is_file(), 'Missing explicit Jittor source')
    result = {}
    for checkout, prefix, selected, expected in (
            (root, '', ('.',), baseline),
            (core, 'framework/', ('python', 'compat', 'src', 'backends', 'pyproject.toml'), None)):
        require(not subprocess.check_output(['git', '-C', str(checkout), 'status', '--porcelain']),
                'Measured source must be clean and committed')
        commit = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip()
        require(expected is None or commit == expected, 'Measurement baseline differs from checkout')
        names = subprocess.check_output(['git', '-C', str(checkout), 'ls-tree', '-r', '--name-only', commit, '--', *selected], text=True).splitlines()
        require(bool(names), 'Empty measured source closure')
        result[prefix + '@commit'] = commit
        for name in names:
            path = checkout / name
            payload = os.fsencode(os.readlink(path)) if path.is_symlink() else path.read_bytes()
            committed = subprocess.check_output(['git', '-C', str(checkout), 'show', commit + ':' + name])
            require(payload == committed, 'Measured source differs from committed bytes: ' + name)
            result[prefix + name] = hashlib.sha256(payload).hexdigest()
    require('tools/run_component_gate.py' in result, 'Missing committed component runner')
    return result


def validate_measurement_source(value, baseline):
    require(value.get('integration_commit') == baseline, 'Component runtime baseline mismatch')
    root = Path(__file__).resolve().parents[2]
    require(value.get('measurement_source_sha256') == framework_snapshot(root, baseline=baseline), 'Component measurement source differs from committed framework bytes')

    if value.get('runtime') == 'jittor':
        from component_measure import package_files
        package = root / 'jittor_torchmetrics'
        expected = {name.split('/', 1)[1]: item
                    for name, item in value['measurement_source_sha256'].items()
                    if name.startswith('jittor_torchmetrics/')}
        require(value.get('adapter_source') == str(package)
                and value.get('adapter_source_sha256') == expected
                and package_files(package) == expected,
                'Actual adapter installation is missing or differs from source')

def validate_runtime_metadata(value, baseline, expected_platform=None, *, source_validator=None):
    (validate_measurement_source if source_validator is None else source_validator)(value, baseline)
    (runtime, device) = (value.get('runtime'), value.get('device'))
    require(runtime in ('torch', 'jittor') and device in ('cpu', 'cuda'), 'Wrong component runtime/device')
    identity = value.get('interpreter', {})
    require(identity.get('is_shim') is (runtime == 'jittor') and type(identity.get('pid')) is int and (identity['pid'] > 0), 'Missing independent actual component process identity')
    if runtime == 'torch':
        binary = identity.get('binary_extension')
        require(binary and Path(binary).is_file() and (digest(binary) == identity.get('binary_sha256')), 'Missing actual independent binary Torch extension')
    paths = value.get('runtime_environment', {})
    require(set(paths) == {'HOME', 'JITTOR_HOME', 'TMPDIR', 'XDG_CACHE_HOME'} and all((isinstance(path, str) and Path(path).is_absolute() for path in paths.values())), 'Missing actual isolated component runtime paths')
    platform = value.get('platform', {})
    controls = value.get('device_controls', {})
    observations = value.get('tensor_observations', [])
    require(platform.get('precision') == value.get('tf32') and observations and all((row.get('device') == device for row in observations)), 'Missing actual component precision/tensor device observations')
    if runtime == 'jittor':
        require(value.get('fallback_policy') == 'error' and value.get('fallback_count') == 0 and (value.get('native_runtime_flags', {}).get('use_cuda') == int(device == 'cuda')) and all((row.get('dispatch') == device and row.get('location') == ('device' if device == 'cuda' else 'cpu') for row in observations)), 'Missing native component residency/zero-fallback proof')
    if device == 'cpu':
        require(controls.get('cuda_visible_devices') == '' and controls.get('cuda_available') is False and (platform.get('card_count') == 0) and (platform.get('card_indices') == []), 'CPU component did not explicitly hide CUDA')
    else:
        physical = platform.get('physical_devices', [])
        require(controls.get('cuda_available') is True and len(physical) == platform.get('card_count') == 1 and (controls.get('cuda_device', {}).get('uuid') == physical[0]['uuid']) and all((row.get('pointer_device') == 0 for row in observations)), 'Component tensor pointers differ from the allocated physical CUDA device')
    if expected_platform is not None:
        if runtime == 'jittor':
            require(platform == {key: item for (key, item) in expected_platform.items() if key != 'oracle'}, 'Record platform differs from actual candidate worker')
        else:
            for key in ('os', 'cpu', 'accelerator_model', 'card_count', 'card_indices', 'physical_devices', 'driver', 'cann', 'precision'):
                require(platform.get(key) == expected_platform.get(key), 'Oracle/candidate physical platform mismatch')
            oracle = expected_platform.get('oracle', {})
            require(oracle.get('is_shim') is False and oracle.get('torch_version') == identity['torch_version'] and (oracle.get('binary_extension') == identity['binary_extension']), 'Record oracle differs from actual independent process')
