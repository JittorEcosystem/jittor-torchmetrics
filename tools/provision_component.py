"""Provision the fixed CPU component protocol with independent runtimes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'tools/protocol'
TORCH = '2.11.0+cpu'
sys.path.insert(0, str(SCRIPTS))
from _component_installation import PINS, source_descriptor
REPO = 'torchmetrics'

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def external(path):
    path = Path(path).expanduser().resolve()
    require(path != ROOT and ROOT not in path.parents,
            'State, caches, checkouts and environments must be outside the source checkout')
    return path

def environment(state):
    # Do not inherit an editable source, package overlay, shim or selected GPU.
    env = dict(os.environ)
    for key in list(env):
        if key.startswith(('JITTOR_', 'JT_', 'VERL_')) or key in (
                'PYTHONPATH', 'PYTHONHOME', 'REAL_TORCH_SITE', 'REAL_TORCH_PYTHON',
                'cache_name', 'use_cuda', 'nvcc_path', 'backend_fallback', 'VIRTUAL_ENV',
                'PYTEST_ADDOPTS', 'PIP_INDEX_URL', 'PIP_EXTRA_INDEX_URL', 'PIP_FIND_LINKS',
                'PIP_CONFIG_FILE', 'PIP_TRUSTED_HOST'):
            env.pop(key)
    for name, folder in (('HOME', 'home'), ('TMPDIR', 'tmp'), ('XDG_CACHE_HOME', 'xdg'),
                         ('PIP_CACHE_DIR', 'pip-cache'), ('HF_HOME', 'huggingface'),
                         ('TORCH_HOME', 'torch-home'), ('JITTOR_HOME', 'unit-cache')):
        path = state / folder
        path.mkdir(parents=True, exist_ok=True)
        env[name] = str(path)
    env.update(PYTHONPATH='', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
               JITTOR_TORCH_SHIM='0', CUDA_VISIBLE_DEVICES='', JT_BACKEND='cpu',
               JT_USE_CUDA='0', use_cuda='0', JT_BUILD_NVCC_PATH='', nvcc_path='',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               HF_DATASETS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', USE_TF='0', USE_FLAX='0',
               PIP_DISABLE_PIP_VERSION_CHECK='1', PIP_NO_INPUT='1',
               PIP_CONFIG_FILE=os.devnull,
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    return env

class Commands:
    def __init__(self, state, env):
        self.state, self.env = state, env
        history = state / 'commands.json'
        self.rows = json.loads(history.read_text()) if history.exists() else []

    def run(self, *command, cwd=ROOT):
        command = [str(value) for value in command]
        log = self.state / 'logs' / ('%03d.log' % len(self.rows))
        log.parent.mkdir(parents=True, exist_ok=True)
        row = {'argv': command, 'cwd': str(cwd), 'log': str(log.relative_to(self.state))}
        self.rows.append(row)
        print('Run', len(self.rows), command[:4], flush=True)
        with log.open('w') as stream:
            result = subprocess.run(command, cwd=cwd, env=self.env, stdout=stream,
                                    stderr=subprocess.STDOUT, timeout=7200)
        row['returncode'] = result.returncode
        (self.state / 'commands.json').write_text(json.dumps(self.rows, indent=2) + '\n')
        require(result.returncode == 0, 'Command failed; see ' + str(log))
        return log

def checkout(commands, directory, remote, sha, cache=None):
    require(len(sha) == 40, 'Full upstream commit required')
    if cache is not None:
        def cached_git(*args):
            return subprocess.check_output(['git', '-C', str(cache), *args], text=True).strip()
        cached_remote = cached_git('remote', 'get-url', 'origin')
        cached_remote = cached_remote.replace('git@github.com:', 'https://github.com/')
        require(cached_remote == remote and cached_git('rev-parse', 'HEAD') == sha
                and not cached_git('status', '--porcelain'),
                'Read-only Git cache must have the exact clean official source')
    if not directory.exists():
        commands.run('git', 'init', directory)
        commands.run('git', '-C', directory, 'remote', 'add', 'origin', remote)
        commands.run('git', '-C', directory, 'fetch', '--depth', '1', cache or 'origin', sha)
        commands.run('git', '-C', directory, 'checkout', '--detach', 'FETCH_HEAD')
    def git(*args):
        return subprocess.check_output(['git', '-C', str(directory), *args], text=True).strip()
    require(git('remote', 'get-url', 'origin') == remote and git('rev-parse', 'HEAD') == sha
            and not git('status', '--porcelain'), 'Upstream must be clean and exactly pinned')

def official_wheel(repo, version, expected_hash, folder):
    with urllib.request.urlopen('https://pypi.org/pypi/%s/%s/json' % (repo, version), timeout=60) as stream:
        release = json.load(stream)
    candidates = [item for item in release['urls'] if item['packagetype'] == 'bdist_wheel'
                  and item['digests']['sha256'] == expected_hash]
    require(len(candidates) == 1, 'Missing exact pinned official wheel: ' + repo)
    item = candidates[0]
    require(item['url'].startswith('https://files.pythonhosted.org/'), 'Unexpected wheel host')
    wheel = folder / item['filename']
    if not wheel.exists():
        temporary = wheel.with_suffix('.download')
        with urllib.request.urlopen(item['url'], timeout=120) as stream, temporary.open('wb') as out:
            shutil.copyfileobj(stream, out)
        require(digest(temporary) == expected_hash, 'Downloaded wheel SHA256 mismatch')
        temporary.rename(wheel)
    require(digest(wheel) == expected_hash, 'Pinned wheel bytes changed')
    return wheel

def install_wheels(commands, candidate, oracle, wheels, requirements):
    all_wheels = sorted(Path(wheels).glob('*.whl'))
    torch_wheels = [path for path in all_wheels if path.name.startswith('torch-')]
    require(len(torch_wheels) == 1 and torch_wheels[0].name.startswith('torch-' + TORCH),
            'Exactly one pinned official CPU Torch wheel required')
    require('torch==' + TORCH in requirements, 'Pinned CPU Torch must remain an install root')
    # Real distribution metadata is required by downstream availability checks.
    # The candidate activates the official shim only at gate execution; the
    # oracle stays independent. Never synthesize Torch dist-info.
    for interpreter in (oracle, candidate):
        commands.run(interpreter, '-m', 'pip', 'install', '--no-index',
                     '--find-links', wheels, *requirements)

def source_checkout(commands, state, source_cache, wheels):
    version, sha, remote, wheel_hash = PINS[REPO]
    path = state / 'upstream' / REPO
    checkout(commands, path, 'https://github.com/' + remote + '.git', sha, source_cache)
    if REPO == 'tensordict':
        commands.run('git', '-C', path, 'fetch', '--depth', '1', source_cache or 'origin',
                     'refs/tags/v0.10.0:refs/tags/v0.10.0')
        actual = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'v0.10.0^{}'], text=True).strip()
        require(actual == sha, 'TensorDict release tag differs from pinned commit')
    wheel = official_wheel(REPO, version, wheel_hash, wheels)
    return path, wheel, source_descriptor(REPO, path, wheel)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state-root', type=Path, required=True)
    parser.add_argument('--jittor-source', type=Path, required=True)
    parser.add_argument('--source-cache', type=Path)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args(argv)
    state, core = external(args.state_root), args.jittor_source.resolve()
    require(core != state and core not in state.parents, 'State must be outside Jittor source')
    require(not state.exists() or not any(state.iterdir()), 'Use a fresh empty state root')
    require((core / 'python/jittor/__init__.py').is_file(), 'Explicit Jittor source required')
    for checkout_root in (ROOT, core):
        require(not subprocess.check_output(['git', '-C', str(checkout_root), 'status', '--porcelain']),
                'Provisioning requires clean committed sources')
    state.mkdir(parents=True, exist_ok=True)
    commands = Commands(state, environment(state))
    wheels = state / 'wheels'
    wheels.mkdir()
    candidate, oracle = (state / side / 'bin/python' for side in ('candidate', 'oracle'))
    for interpreter in (candidate, oracle):
        commands.run(args.python, '-m', 'venv', interpreter.parents[1])
    upstream, wheel, proof = source_checkout(commands, state, args.source_cache, wheels)
    (state / 'upstream-proof.json').write_text(json.dumps(proof, indent=2) + '\n')
    commands.run(oracle, '-m', 'pip', 'download', '--index-url', 'https://download.pytorch.org/whl/cpu',
                 '--only-binary=:all:', '--no-deps', '--dest', wheels, 'torch==' + TORCH)
    requirements = [wheel, 'torch==' + TORCH, 'numpy==1.26.4', 'astunparse==1.6.3',
                    'pillow==11.0.0', 'tqdm==4.67.1', 'setuptools==80.9.0', 'wheel==0.45.1']
    commands.run(oracle, '-m', 'pip', 'wheel', '--index-url', 'https://pypi.org/simple',
                 '--wheel-dir', wheels, '--find-links', wheels, *requirements)
    install_wheels(commands, candidate, oracle, wheels, requirements)
    commands.run(candidate, '-m', 'pip', 'install', '--no-deps', '--no-build-isolation',
                 '--config-settings', 'editable_mode=compat', '-e', core)
    commands.run(candidate, '-m', 'pip', 'install', '--no-deps', '--no-build-isolation', '-e', core / 'compat')
    commands.run(candidate, '-m', 'pip', 'install', '--no-deps', '--no-build-isolation', '-e', ROOT)
    for side, interpreter in (('candidate', candidate), ('oracle', oracle)):
        commands.run(interpreter, '-m', 'pip', 'check')
        log = commands.run(interpreter, '-m', 'pip', 'list', '--format=freeze')
        (state / ('resolved-lock-' + side + '.txt')).write_bytes(log.read_bytes())
    commands.run(oracle, '-c', "import torch; assert not hasattr(torch, '_torch_compat_install_context'); "
                 "assert torch.__version__ == '" + TORCH + "'; assert torch._C.__file__")
    if args.run:
        commands.run(candidate, ROOT / 'tools/run_component_gate.py', '--jittor-source', core,
                     '--candidate-python', candidate, '--oracle-python', oracle, '--device', 'cpu',
                     '--checkout', upstream, '--wheel', wheel, '--output', state / 'evidence',
                     '--cache-root', state / 'benchmark-cache')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
