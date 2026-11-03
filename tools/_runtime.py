"""Strict runtime identity/device checks shared by official tests and benchmarks."""
from contextlib import ExitStack, contextmanager
from importlib import metadata
import os
import platform
import sys
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def require_identity(torch, backend, jt=None):
    candidate = jt is not None and issubclass(torch.Tensor, jt.Var)
    if candidate != (backend == 'jittor'):
        raise RuntimeError('requested backend does not match tensor owner; use separate candidate/reference environments')

def configure(backend):
    if backend=='jittor':
        os.environ['JITTOR_TORCH_SHIM']='1'
    elif os.environ.get('JITTOR_TORCH_SHIM')=='1':
        raise RuntimeError('reference environment inherits the Jittor shim')

@contextmanager
def runtime_context(backend, device):
    if device not in ('cpu','cuda'):
        raise ValueError('runner currently supports CPU/CUDA only')
    configure(backend)
    os.environ['TASK_DEVICE'] = device
    import torch
    jt=None
    if backend=='jittor':
        import jittor as jt
    else:
        jt=sys.modules.get('jittor')
    require_identity(torch,backend,jt)
    with ExitStack() as stack:
        before=None
        if backend=='jittor':
            stack.enter_context(jt.runtime.scope(use_cuda=int(device=='cuda'),backend_fallback='error'))
            before=int(jt.core.backend_fallback_count())
        if device=='cuda':
            # The example scripts name no device. Both runtimes default new
            # tensors to CPU even when CUDA is enabled, so place everything the
            # script creates -- including weights loaded by transformers -- on
            # the measured GPU; the probe below then verifies placement.
            torch.set_default_device('cuda')
        torch,selected,identity=prepare(backend,device)
        identity['placement_scope']='Probe/workload and parent fallback counters; not all official tests or subprocesses.'
        identity['fallback_before']=before
        try:
            yield torch,selected,identity
        finally:
            synchronize(torch,device)
            if backend=='jittor':
                jt.sync_all()
                identity['fallback_after']=int(jt.core.backend_fallback_count())
                if identity['fallback_after']!=before:
                    raise RuntimeError('Jittor backend fallback occurred')


def synchronize(torch, device):
    jt = sys.modules.get('jittor')
    if jt is not None and issubclass(torch.Tensor, jt.Var):
        jt.sync_all()
    if device == 'cpu':
        return
    owner = torch.npu if device == 'ascend' else torch.cuda
    owner.synchronize()

def prepare(backend, device):
    import torch
    config = json.loads((ROOT/'compatibility.json').read_text())
    library = config['upstream']['package']
    version = metadata.version(library)
    if version != config['upstream']['default_version']:
        raise RuntimeError('installed upstream version differs from pinned snapshot: '+version)
    if device == 'cuda' and getattr(torch.version, 'hip', None):
        raise RuntimeError('CUDA requested but runtime reports HIP; ROCm runner is not implemented')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('requested CUDA backend is unavailable')
    selected = device
    probe = torch.ones(4, device=selected)
    if probe.device.type != selected:
        raise RuntimeError('device probe fell back to another device')
    if (probe+probe).sum().item() != 8:
        raise RuntimeError('device probe computation failed')
    synchronize(torch, device)
    versions = {library:version, 'torch':str(torch.__version__)}
    if backend == 'jittor':
        for name in ('jittor','jittor-compat',config['package']):
            versions[name] = metadata.version(name)
    runtime_hashes={}
    if backend == 'jittor':
        framework_commit=config['framework_source']['commit']
        for name in ('jittor','jittor-compat'):
            direct=json.loads(metadata.distribution(name).read_text('direct_url.json') or '{}')
            if framework_commit not in direct.get('url','') and direct.get('vcs_info',{}).get('commit_id')!=framework_commit:
                raise RuntimeError('framework installation is not pinned to the declared source: '+name)
        dist=metadata.distribution(config['package'])
        for path in (ROOT/config['module']).rglob('*.py'):
            installed=Path(dist.locate_file(path.relative_to(ROOT)))
            runtime_hashes[str(path.relative_to(ROOT))]=hashlib.sha256(installed.read_bytes()).hexdigest()
            if not installed.is_file() or hashlib.sha256(installed.read_bytes()).digest()!=hashlib.sha256(path.read_bytes()).digest():
                raise RuntimeError('installed integration differs from this checkout: '+path.name)
    hardware=(torch.cuda.get_device_name(torch.cuda.current_device()) if device=='cuda' else platform.processor() or platform.machine())
    identity = dict(hardware=hardware,runtime_files_sha256=runtime_hashes,backend=backend, device=device, tensor_device=str(probe.device), versions=versions,
                    upstream_commit=json.loads((ROOT/'upstream/lock.json').read_text())['commit'],
                    framework_source_commit=config['framework_source']['commit'] if backend=='jittor' else None)
    return torch, selected, identity

def check_tensor_device(tensor, selected):
    if tensor.device.type != selected:
        raise RuntimeError('workload tensor is not on requested device')

def outside_output(path):
    path = Path(path).expanduser().resolve()
    if ROOT == path or ROOT in path.parents:
        raise ValueError('write raw results outside the checkout')
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
