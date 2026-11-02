"""Four-axis verification of a per-repo torch-compat runbook.

A runbook that has not been run is a hypothesis. This driver executes the
repo's registered ecosystem cases on **both** runtimes and reports the four
axes the team signs off on:

* 支持的模型/case 清单 -- which cases the repo covers, and whether each ran;
* 精度 -- max abs / max scaled-relative error of every output and gradient
  against the independent PyTorch oracle, from the *same* weights and inputs;
* 显存 -- device memory of the child process on the same two axes for both
  runtimes: live bytes, and the runtime's own pool. Each runtime is asked
  through its per-device API so the pair means the same thing on both sides;
* 速度 -- minimum wall time over repeated samples, and the jittor/torch ratio.

The single-case execution is delegated to the project's own
`tools/protocol/_ecosystem_runner.py`, so the numbers come from the same
code path the ecosystem gate uses, not from a private reimplementation.

Usage:
    python verify_repo.py --repo transformers         --cases transformers_gpt2,transformers_bert         --oracle-python <real-torch>/bin/python         --device cuda --repeats 5 --out <dir>

Notes / honest limits:
* Device memory is asked of each runtime rather than sampled externally: on this
  box `nvidia-smi --query-compute-apps` does not list the process, and per-GPU
  `memory.used` includes co-tenants. Both runtimes are asked for live bytes and
  for their own pool, so `*_peak_bytes` is finally like-for-like. It used to
  pair torch's `max_memory_allocated` against Jittor's `total_cuda_used`, which
  is used+cached-free summed over every device -- reserved against live -- and
  that inflated the Jittor side. Numbers in reports written before this change
  are that old pair and must not be quoted as a memory ratio. Jittor's profiling
  can perturb timing, so the memory pass is a separate run from the timing pass.
* Wall clock on a shared host is contention-sensitive. Quote the minimum and keep
  the CPU/GPU and the case identical between the two runtimes.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
RUNNER = REPO / 'tools' / 'protocol' / '_ecosystem_runner.py'
RESULT_RE = re.compile('ECOSYSTEM_RESULT (\\{[^\\n]*\\})')
PEAK_RE = re.compile('^MEMORY_PEAK_BYTES (-?\\d+)$', re.M)
RESERVED_RE = re.compile('^MEMORY_RESERVED_BYTES (-?\\d+)$', re.M)
UNMEASURABLE_RE = re.compile('^MEMORY_UNMEASURABLE (.+)$', re.M)
_MEMORY_WRAPPER = '\nimport os, runpy, sys, threading, time\n\n# Resolve the runtime exactly as `_ecosystem_runner._import_torch` does, and do\n# it here in the main thread: the sampler must not be the first thing to import\n# `torch`, or the shim\'s "import Jittor before torch" rule is violated.\nunmeasurable = None\n\nif os.environ.get("VERIFY_RUNTIME") == "jittor":\n    os.environ["JITTOR_TORCH_SHIM"] = "1"\n    import jittor as jt\n    import torch\n    jt.flags.profile_memory_enable = 1\n    if hasattr(jt.core, "device_memory_used"):\n        device = int(jt.current_device())\n\n        def read():\n            return (int(jt.core.device_memory_used(device)),\n                    int(jt.core.device_memory_reserved(device)))\n\n        def reserved():\n            return int(jt.core.device_memory_reserved(device))\n    else:\n        unmeasurable = (\n            "jittor has no device_memory_used; its only counter "\n            "(get_mem_info().total_cuda_used) is used+cached-free summed over "\n            "every device, which cannot be compared with torch\'s "\n            "max_memory_allocated")\n\n    if hasattr(jt.core, "get_peak_device_used_memory"):\n        # The peak has to come from the runtime, not from this thread. The\n        # sampler below only runs when the interpreter releases the GIL -- which\n        # during a step means only at device waits -- so on a fast step it\n        # reports whichever intermediate value it happened to catch, while\n        # torch\'s `max_memory_allocated` is maintained exactly by its allocator.\n        # Measured on an 8-layer llama step: this sampler\'s max was 3406.5 MiB\n        # and the runtime\'s own high-water was 7272 MiB, against torch\'s 6655.\n        def peak():\n            return int(jt.core.get_peak_device_used_memory(device))\n    elif not unmeasurable:\n        unmeasurable = (\n            "this jittor predates get_peak_device_used_memory, whose absence "\n            "leaves no exact peer for torch\'s max_memory_allocated -- a python "\n            "sampler misses the peak on any fast step, so report no number "\n            "rather than one that is not the peak")\nelse:\n    os.environ.pop("JITTOR_TORCH_SHIM", None)\n    import torch\n\n    def read():\n        return (int(torch.cuda.max_memory_allocated()),\n                int(torch.cuda.max_memory_reserved()))\n\n    def peak():\n        return int(torch.cuda.max_memory_allocated())\n\n    def reserved():\n        return int(torch.cuda.max_memory_reserved())\n\npool = []\nstop = threading.Event()\n\n\ndef sampler():\n    # The sampler\'s only job is the pool: the peak comes from the runtime\'s own\n    # high-water (`peak`, see above). A pool reading is still taken here rather\n    # than read once at the end, because `memory_reserved` can *fall* when a\n    # runtime releases cached blocks, so the high-water is not always the value\n    # at the end. Sampling can only ever *miss*, never invent, which is why the\n    # terminal read is unioned with these below.\n    while not stop.is_set():\n        try:\n            _, b = read()\n        except Exception:\n            time.sleep(0.01)\n            continue\n        pool.append(b)\n        time.sleep(0.01)\n\n\nthread = threading.Thread(target=sampler, daemon=True)\nthread.start()\nrunner, rest = sys.argv[1], sys.argv[2:]\nsys.argv = [runner] + rest\ntry:\n    runpy.run_path(runner, run_name="__main__")\nfinally:\n    stop.set()\n    thread.join(timeout=2)\n    if unmeasurable:\n        print("MEMORY_PEAK_BYTES -1")\n        print("MEMORY_RESERVED_BYTES -1")\n        print("MEMORY_UNMEASURABLE " + unmeasurable)\n    else:\n        # Both numbers now come from the runtime rather than from `max(live)` and\n        # `max(pool)`. The peak has to -- this thread only runs when the\n        # interpreter releases the GIL, so it misses it on any step with short\n        # device waits. The pool\'s terminal reading is unioned in for the same\n        # reason: on a 5-step probe the sampler caught the pool at 512 MiB while\n        # the runtime held 1536 MiB.\n        print("MEMORY_PEAK_BYTES %d" % peak())\n        print("MEMORY_RESERVED_BYTES %d" % max(pool + [reserved()]))\n'

def _cases_module():
    """Import `_ecosystem_cases` from the runner's directory."""
    sys.path.insert(0, str(RUNNER.parent))
    import _ecosystem_cases
    return _ecosystem_cases

def _runtime_environment(env, runtime, device, directory):
    run_env = dict(env)
    if 'LD_LIBRARY_PATH' not in run_env and 'LD_LIBRARY_PATH' in os.environ:
        run_env['LD_LIBRARY_PATH'] = os.environ['LD_LIBRARY_PATH']
    if runtime == 'jittor':
        cache_root = run_env.get('JITTOR_ECOSYSTEM_CACHE_ROOT', '').strip()
        cache_directory = Path(cache_root).expanduser().resolve() / device if cache_root else directory
        run_env['PYTHONPATH'] = str(Path(os.environ['JITTOR_COMPONENT_CORE']) / 'python')
        run_env['JITTOR_HOME'] = str(cache_directory / 'jittor-cache')
        run_env['JITTOR_TORCH_CACHE_ROOT'] = str(cache_directory / 'shim-cache')
        run_env['cache_name'] = 'downstream-verify-' + device
        if device == 'cpu':
            run_env['nvcc_path'] = ''
            run_env['JT_BUILD_NVCC_PATH'] = ''
            run_env['use_cuda'] = '0'
    else:
        run_env['PYTHONPATH'] = ''
        for name in ('JITTOR_SOURCE_ROOT', 'JITTOR_HOME', 'JITTOR_TORCH_SHIM', 'JITTOR_ECOSYSTEM_CACHE_ROOT', 'JITTOR_TORCH_CACHE_ROOT', 'JT_BACKEND', 'JT_USE_CUDA', 'JT_BUILD_NVCC_PATH', 'use_cuda', 'nvcc_path'):
            run_env.pop(name, None)
    return run_env

def _run_case(runner_python, case, out_npz, env, device, repeats, seed, weights=None):
    """Run one case in one runtime; return (result_dict, wall_s)."""
    cmd = [runner_python, str(RUNNER), case, str(out_npz), '--runtime', 'jittor' if weights else 'torch', '--device', device, '--repeats', str(repeats), '--seed', str(seed)]
    if weights:
        cmd += ['--weights', str(weights)]
    run_env = _runtime_environment(env, 'jittor' if weights else 'torch', device, out_npz.parent)
    started = time.perf_counter()
    proc = subprocess.run(cmd, env=run_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=1800)
    out_npz.with_suffix('.log').write_text(proc.stdout or '', encoding='utf-8')
    wall = time.perf_counter() - started
    match = RESULT_RE.search(proc.stdout or '')
    if proc.returncode != 0 or match is None:
        tail = '\n'.join((proc.stdout or '').splitlines()[-15:])
        raise SystemExit('[verify] %s failed (exit %s):\n%s' % (case, proc.returncode, tail))
    return (json.loads(match.group(1)), wall)

def _peak_memory_bytes(runner_python, runtime, case, env, device, seed, npz):
    """Device memory for one case in one runtime.

    Returns ``{"live": bytes, "reserved": bytes, "note": str|None}``. ``live`` is
    the axis the two runtimes can be compared on; ``reserved`` is each runtime's
    own pool and is reported beside it, never instead of it. Either is -1 when
    the runtime could not answer, with ``note`` saying why.
    """
    cmd = [runner_python, '-c', _MEMORY_WRAPPER, str(RUNNER), case, str(npz), '--runtime', runtime, '--device', device, '--repeats', '1', '--seed', str(seed)]
    run_env = _runtime_environment(env, runtime, device, npz.parent)
    run_env['VERIFY_RUNTIME'] = runtime
    proc = subprocess.run(cmd, env=run_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=1800)
    npz.with_suffix('.log').write_text(proc.stdout or '', encoding='utf-8')
    if proc.returncode:
        raise SystemExit('memory probe failed with exit %d: %s' % (proc.returncode, case))
    text = proc.stdout or ''
    peak = PEAK_RE.search(text)
    reserved = RESERVED_RE.search(text)
    note = UNMEASURABLE_RE.search(text)
    return {'live': int(peak.group(1)) if peak else -1, 'reserved': int(reserved.group(1)) if reserved else -1, 'note': note.group(1) if note else None}

def _compare(reference_path, candidate_path):
    """Max abs error, and max error relative to the whole field's magnitude.

    The relative figure is divided by the largest magnitude in the *entire*
    reference field, not by each array's own scale. A near-zero gradient would
    otherwise report a relative error of ~1 while agreeing to 1e-5 absolute,
    which is the classic way a correct run gets read as a failure.
    """
    import numpy as np
    ref = np.load(reference_path)
    cand = np.load(candidate_path)
    (rows, worst_abs, worst_rel, worst_key, worst_abs_key) = ([], 0.0, 0.0, '-', '-')
    global_scale = 1e-12
    for key in ref.files:
        if key in cand.files:
            global_scale = max(global_scale, float(np.abs(ref[key].astype('float64')).max()))
    for key in sorted(set(ref.files) & set(cand.files)):
        (a, b) = (ref[key], cand[key])
        if a.shape != b.shape:
            raise SystemExit('tensor shape mismatch: %s: %s vs %s' % (key, a.shape, b.shape))
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise SystemExit('non-finite tensor: ' + key)
        diff = np.abs(a.astype('float64') - b.astype('float64'))
        abs_err = float(diff.max()) if diff.size else 0.0
        rel_err = abs_err / global_scale
        rows.append((key, abs_err, rel_err))
        if abs_err > worst_abs:
            (worst_abs, worst_abs_key) = (abs_err, key)
        if rel_err > worst_rel:
            (worst_rel, worst_key) = (rel_err, key)
    missing = sorted(set(ref.files) ^ set(cand.files))
    return (rows, worst_abs, worst_rel, worst_key, worst_abs_key, missing)

def _case_list(cases_module, repo):
    """Cases whose name mentions the repo, with their required distributions.

    Case names use underscores where the distribution uses dashes (``ms-swift``
    registers ``ms_swift_lora_llama``), so normalise before matching.
    """
    key = repo.replace('-', '_')
    names = [n for n in cases_module.CASES if n.startswith(key + '_') or n.startswith('large_' + key + '_')]
    return [(n, cases_module.CASES[n][1]) for n in sorted(names)]

def _pair_problems(reference, candidate, device):
    problems = []
    if reference.get('device') != device or candidate.get('device') != device:
        problems.append('requested/observed device mismatch')
    if not reference.get('case') or reference.get('case') != candidate.get('case'):
        problems.append('case mismatch')
    for key in ('runtime_conditions', 'dependencies', 'tf32'):
        (a, b) = (reference.get(key), candidate.get(key))
        if not isinstance(a, dict) or not isinstance(b, dict):
            problems.append('missing ' + key)
        elif key == 'runtime_conditions' and (not all((field in a and field in b for field in ('affinity', 'runtime_threads', 'thread_env', 'precision')))):
            problems.append('incomplete runtime_conditions')
        elif key == 'dependencies':
            versions_a = {name: item.get('version') for (name, item) in a.items()}
            versions_b = {name: item.get('version') for (name, item) in b.items()}
            if versions_a != versions_b or any((version in (None, '', 'unknown') for version in versions_a.values())):
                problems.append('dependency version mismatch or unknown version')
        elif a != b:
            problems.append(key + ' mismatch')
    for report in (reference, candidate):
        seconds = report.get('seconds')
        if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
            problems.append('invalid timing sample')
    if candidate.get('fallback_count') != 0 or candidate.get('fallback_policy') != 'error':
        problems.append('fallback guard absent or nonzero')
    return problems

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', required=True)
    parser.add_argument('--cases', default='')
    parser.add_argument('--oracle-python', default=os.environ.get('REAL_TORCH_PYTHON', ''))
    parser.add_argument('--shim-python', default=sys.executable)
    parser.add_argument('--device', default='cuda', choices=('cpu', 'cuda', 'npu'))
    parser.add_argument('--atol', type=float, default=0.002)
    parser.add_argument('--rtol', type=float, default=0.01)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', default='')
    parser.add_argument('--no-memory', dest='memory', action='store_false', help='skip the separate peak-memory pass')
    parser.add_argument('--list-only', action='store_true')
    options = parser.parse_args()
    if options.repeats < 1 or any((not math.isfinite(value) or value < 0 for value in (options.atol, options.rtol))):
        parser.error('repeats must be positive and tolerances must be finite and nonnegative')
    cases_module = _cases_module()
    available = _case_list(cases_module, options.repo)
    if options.list_only:
        for (name, deps) in available:
            print('CASE %-28s requires %s' % (name, ','.join(deps) or '-'))
        return 0
    if not options.out:
        raise SystemExit('--out is required')
    if not options.oracle_python:
        raise SystemExit('--oracle-python or REAL_TORCH_PYTHON is required; comparing the shim against itself proves nothing')
    wanted = [c for c in options.cases.split(',') if c]
    unknown = set(wanted) - {name for (name, _) in available}
    if unknown:
        raise SystemExit('unregistered requested cases: ' + ', '.join(sorted(unknown)))
    chosen = [(n, d) for (n, d) in available if not wanted or n in wanted]
    if not chosen:
        raise SystemExit('no cases matched for %s' % options.repo)
    out_dir = Path(options.out).expanduser().resolve()
    if out_dir == REPO or REPO in out_dir.parents:
        raise SystemExit('--out must be outside the checkout')
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.setdefault('HF_HUB_OFFLINE', '1')
    env.setdefault('TRANSFORMERS_OFFLINE', '1')
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    report = {'repo': options.repo, 'device': options.device, 'baseline': subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip(), 'seed': options.seed, 'atol': options.atol, 'rtol': options.rtol, 'repeats': options.repeats, 'scorecard_eligible': False, 'scorecard_note': 'Single forward/backward probe; no fixed platform block, input perturbation, multi-step training or whole-process memory evidence. Not an L3/L4/L5 claim.', 'cases': []}
    for (name, deps) in chosen:
        entry = {'case': name, 'requires': list(deps)}
        try:
            ref_npz = out_dir / ('%s.ref.npz' % name)
            (ref, _) = _run_case(options.oracle_python, name, ref_npz, env, options.device, options.repeats, options.seed)
            weights = Path(str(ref_npz)[:-len('.npz')] + '.weights.npz')
            cand_npz = out_dir / ('%s.shim.npz' % name)
            (cand, _) = _run_case(options.shim_python, name, cand_npz, env, options.device, options.repeats, options.seed, weights=weights)
            (rows, worst_abs, worst_rel, worst_key, worst_abs_key, missing) = _compare(ref_npz, cand_npz)
            problems = _pair_problems(ref, cand, options.device)
            if missing:
                problems.append('missing tensors: ' + ', '.join(missing))
            if not rows:
                problems.append('no tensors compared')
            if any((abs_err > options.atol and rel_err > options.rtol for (_, abs_err, rel_err) in rows)):
                problems.append('numerical agreement exceeds tolerance')
            mem = {'live': -1, 'reserved': -1, 'note': None}
            ref_mem = cand_mem = mem
            if options.memory:
                ref_mem = _peak_memory_bytes(options.oracle_python, 'torch', name, env, options.device, options.seed, out_dir / ('%s.ref.mem.npz' % name))
                cand_mem = _peak_memory_bytes(options.shim_python, 'jittor', name, env, options.device, options.seed, out_dir / ('%s.shim.mem.npz' % name))
            entry.update({'status': 'failed' if problems else 'passed', 'problems': problems, 'oracle_result': ref, 'jittor_result': cand, 'tensors': len(rows), 'missing': missing, 'worst_abs_err': worst_abs, 'worst_abs_key': worst_abs_key, 'worst_rel_err_vs_field': worst_rel, 'worst_rel_key': worst_key, 'torch_seconds': ref.get('seconds'), 'jittor_seconds': cand.get('seconds'), 'speed_ratio': cand.get('seconds') / ref['seconds'] if not problems and ref.get('seconds') else None, 'torch_peak_bytes': ref_mem['live'], 'torch_reserved_bytes': ref_mem['reserved'], 'jittor_peak_bytes': cand_mem['live'], 'jittor_reserved_bytes': cand_mem['reserved'], 'memory_note': cand_mem['note'] or ref_mem['note'], 'jittor_fallback_count': cand.get('fallback_count'), 'device_agreement': ref.get('device') == cand.get('device')})
        except (SystemExit, subprocess.TimeoutExpired) as exc:
            entry.update({'status': 'failed', 'error': str(exc)})
        report['cases'].append(entry)
        print('[verify] ' + json.dumps(entry, ensure_ascii=False), flush=True)
    (out_dir / 'verify-report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print('[verify] wrote %s' % (out_dir / 'verify-report.json'))
    return int(any((entry['status'] != 'passed' for entry in report['cases'])))
if __name__ == '__main__':
    raise SystemExit(main())
