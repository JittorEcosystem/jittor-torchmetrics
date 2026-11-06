"""Fixed CUDA workload matrix for the Jittor candidate and native PyTorch.

One process measures one backend. Inputs come from a seeded NumPy generator so
both sides score byte-identical tensors; every timed iteration is synchronized.
The first call of each task is recorded as cold start (it includes any JIT
compilation), then warmup iterations are discarded and at least 20 iterations
are timed. Raw results must be written outside the checkout.

Run the candidate side with ``JITTOR_TORCH_SHIM=1`` and the reference side
without it; ``tools/_runtime.py`` rejects a runtime that does not match.
"""
import argparse
import json
import sys
import time
import traceback

import numpy as np

from _measure import measure
from _runtime import runtime_context, check_tensor_device, synchronize, outside_output

TASKS = ('accuracy', 'precision', 'recall', 'f1', 'confusion_matrix', 'auroc',
         'mse', 'mae', 'perplexity', 'psnr', 'ssim')


def _dynamo_counters():
    """A plain copy of torch._dynamo's compile counters, or {} if absent."""
    try:
        from torch._dynamo import utils as dynamo_utils
        def plain(value):
            if isinstance(value, dict):
                return {str(key): plain(item) for key, item in value.items()}
            return int(value) if isinstance(value, int) else str(value)
        return plain(dynamo_utils.counters)
    except Exception:
        return {}


def _counter_delta(before, after):
    delta = {}
    for key, value in after.items():
        if isinstance(value, dict):
            old = before.get(key, {}) if isinstance(before.get(key), dict) else {}
            delta[key] = {}
            for name, item in value.items():
                previous = old.get(name, 0)
                delta[key][name] = (item - previous
                                    if isinstance(item, int) and isinstance(previous, int)
                                    else item)
        else:
            delta[key] = value
    return delta


def numpy_workload(task, args):
    rng = np.random.default_rng(args.seed)
    if task in ('accuracy', 'precision', 'recall', 'f1', 'confusion_matrix'):
        preds = rng.standard_normal((args.samples, args.classes), dtype=np.float32)
        target = rng.integers(0, args.classes, args.samples, dtype=np.int64)
        return preds, target, args.samples, 'samples'
    if task == 'auroc':
        preds = rng.standard_normal((args.samples, args.labels), dtype=np.float32)
        target = rng.integers(0, 2, (args.samples, args.labels), dtype=np.int64)
        return preds, target, args.samples, 'samples'
    if task in ('mse', 'mae'):
        preds = rng.standard_normal(args.samples, dtype=np.float32)
        target = rng.standard_normal(args.samples, dtype=np.float32)
        return preds, target, args.samples, 'samples'
    if task == 'perplexity':
        shape = (args.batch_size, args.sequence_length, args.vocab_size)
        preds = rng.standard_normal(shape, dtype=np.float32)
        target = rng.integers(0, args.vocab_size, shape[:2], dtype=np.int64)
        return preds, target, args.batch_size * args.sequence_length, 'tokens'
    if task in ('psnr', 'ssim'):
        shape = (args.images, args.channels, args.image_size, args.image_size)
        target = rng.random(shape, dtype=np.float32)
        preds = np.clip(target + 0.05 * rng.standard_normal(shape, dtype=np.float32), 0.0, 1.0)
        return preds.astype(np.float32), target, args.images, 'images'
    raise ValueError('unknown task: ' + task)


def make_operation(task, preds, target, args):
    # Imported after runtime_context so the candidate shim is already active.
    from torchmetrics.functional.classification import (
        multiclass_accuracy, multiclass_precision, multiclass_recall,
        multiclass_f1_score, multiclass_confusion_matrix, multilabel_auroc)
    from torchmetrics.functional.regression import mean_squared_error, mean_absolute_error
    from torchmetrics.functional.text import perplexity
    from torchmetrics.functional.image import peak_signal_noise_ratio, structural_similarity_index_measure
    if task == 'accuracy':
        return lambda: multiclass_accuracy(preds, target, num_classes=args.classes, average='macro')
    if task == 'precision':
        return lambda: multiclass_precision(preds, target, num_classes=args.classes, average='macro')
    if task == 'recall':
        return lambda: multiclass_recall(preds, target, num_classes=args.classes, average='macro')
    if task == 'f1':
        return lambda: multiclass_f1_score(preds, target, num_classes=args.classes, average='macro')
    if task == 'confusion_matrix':
        return lambda: multiclass_confusion_matrix(preds, target, num_classes=args.classes)
    if task == 'auroc':
        return lambda: multilabel_auroc(preds, target, num_labels=args.labels, average='macro')
    if task == 'mse':
        return lambda: mean_squared_error(preds, target)
    if task == 'mae':
        return lambda: mean_absolute_error(preds, target)
    if task == 'perplexity':
        return lambda: perplexity(preds, target)
    if task == 'psnr':
        return lambda: peak_signal_noise_ratio(preds, target, data_range=1.0)
    if task == 'ssim':
        return lambda: structural_similarity_index_measure(preds, target, data_range=1.0)
    raise ValueError('unknown task: ' + task)


def check_result_device(result, selected):
    if isinstance(result, dict):
        for value in result.values():
            check_result_device(value, selected)
        return
    if not hasattr(result, 'device'):
        return
    # torch exposes a device object, the Jittor shim a device string; compare
    # both by their text form without relaxing the placement claim.
    if not str(result.device).startswith(selected):
        raise RuntimeError('result tensor is not on requested device: ' + str(result.device))


def summarize(result):
    if isinstance(result, dict):
        return {key: summarize(value) for key, value in sorted(result.items())}
    shape = [int(size) for size in result.shape]
    if result.numel() == 1:
        return dict(value=float(result))
    return dict(shape=shape, sum=float(result.float().sum()))


def measure_task(torch, selected, task, args):
    preds_np, target_np, units, unit = numpy_workload(task, args)
    preds = torch.tensor(preds_np, device=selected)
    target = torch.tensor(target_np, device=selected)
    check_tensor_device(preds, selected)
    check_tensor_device(target, selected)
    operation = make_operation(task, preds, target, args)
    compile_info = None
    mark_step = None
    if args.compile:
        compile_info = dict(mode=args.compile_mode, fullgraph=True, before=_dynamo_counters())
        if args.compile_mode == 'reduce-overhead':
            mark_step = getattr(getattr(torch, 'compiler', None), 'cudagraph_mark_step_begin', None)
            compile_info['cudagraph_mark_step_begin'] = callable(mark_step)
        operation = torch.compile(operation, fullgraph=True, mode=args.compile_mode)

    def step():
        if mark_step is not None:
            mark_step()
        result = operation()
        check_result_device(result, selected)
        return result

    synchronize(torch, args.device)
    start = time.perf_counter()
    first = step()
    synchronize(torch, args.device)
    cold_start_seconds = time.perf_counter() - start
    summary = summarize(first)
    synchronize(torch, args.device)
    del first

    result = measure(step, lambda: synchronize(torch, args.device), args.warmup, args.iterations)
    if compile_info is not None:
        delta = _counter_delta(compile_info.pop('before'), _dynamo_counters())
        compile_info['delta'] = delta
        # torch 2.11 dropped counters['frames']['ok']; stats.calls_captured is
        # the equivalent "a compiled callable actually ran" signal.
        frames_ok = int(delta.get('frames', {}).get('ok', 0) or 0)
        compiled_calls = int(delta.get('stats', {}).get('calls_captured', 0) or 0)
        compile_info['frames_ok'] = frames_ok
        compile_info['compiled_calls'] = compiled_calls
        compile_info['inductor_triton_kernels'] = int(
            delta.get('inductor', {}).get('triton_bundler_save_kernel', 0) or 0)
        compile_info['graph_breaks'] = delta.get('graph_break', {})
        if frames_ok <= 0 and compiled_calls <= 0:
            raise RuntimeError('torch.compile compiled no frame; refusing an eager-fallback timing')
        result['compile'] = compile_info
    result['cold_start_seconds'] = cold_start_seconds
    result['result'] = summary
    result['units_per_second'] = units * args.iterations / result['total_seconds']
    result['unit'] = unit
    result['status'] = 'completed'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['jittor', 'torch'], required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--tasks', default=','.join(TASKS))
    parser.add_argument('--samples', type=int, default=65536)
    parser.add_argument('--classes', type=int, default=10)
    parser.add_argument('--labels', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--sequence-length', type=int, default=128)
    parser.add_argument('--vocab-size', type=int, default=50257)
    parser.add_argument('--images', type=int, default=32)
    parser.add_argument('--channels', type=int, default=3)
    parser.add_argument('--image-size', type=int, default=256)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--iterations', type=int, default=20)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--compile', action='store_true',
                        help='wrap each reference task in torch.compile(fullgraph=True); rejected graphs are recorded as failures')
    parser.add_argument('--compile-mode', choices=['default', 'reduce-overhead'], default='default',
                        help='torch.compile mode used with --compile')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    tasks = [task for task in args.tasks.split(',') if task]
    if not tasks or set(tasks) - set(TASKS):
        parser.error('tasks must be a subset of ' + ','.join(TASKS))
    if args.warmup < 0 or args.iterations < 20:
        parser.error('warmup >= 0 and iterations >= 20 are required')
    if args.compile and args.backend != 'torch':
        parser.error('--compile requires --backend torch')
    for name in ('samples', 'classes', 'labels', 'batch_size', 'sequence_length',
                 'vocab_size', 'images', 'channels', 'image_size'):
        if getattr(args, name) < 1:
            parser.error(name.replace('_', '-') + ' must be positive')
    output = outside_output(args.output)
    record = dict(
        schema_version=1,
        configuration=dict(tasks=tasks, samples=args.samples, classes=args.classes,
                           labels=args.labels, batch_size=args.batch_size,
                           sequence_length=args.sequence_length, vocab_size=args.vocab_size,
                           images=args.images, channels=args.channels, image_size=args.image_size,
                           dtype='float32', target_dtype='int64', seed=args.seed,
                           warmup=args.warmup, iterations=args.iterations,
                           compile=bool(args.compile),
                           compile_mode=args.compile_mode if args.compile else 'none'),
        status='running',
        measurement=('One cold call per task (includes JIT compilation), then discarded warmup '
                     'and synchronized timed iterations; median/p90 over timed iterations; '
                     'inputs generated once from a seeded NumPy generator; caller sets strict '
                     'CUDA math on Jittor and disables TF32 on the reference.'))
    try:
        with runtime_context(args.backend, args.device) as (torch, selected, identity):
            record['runtime'] = identity
            if args.backend == 'jittor':
                record['execution_mode'] = dict(
                    framework='jittor', mode='default-jit', torch_compile='none',
                    graph_replay=dict(
                        engaged=False,
                        reason='functional metric calls; no jt.graph_replay capture or step capture is used'))
            else:
                record['execution_mode'] = dict(
                    framework='torch',
                    mode='torch.compile(fullgraph=True, mode=%s)' % args.compile_mode if args.compile else 'eager',
                    torch_compile=args.compile_mode if args.compile else 'none',
                    cuda_graphs=bool(args.compile and args.compile_mode == 'reduce-overhead'))
            if args.backend == 'torch' and args.device == 'cuda':
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                torch.set_float32_matmul_precision('highest')
            matmul = getattr(getattr(getattr(torch, 'backends', None), 'cuda', None), 'matmul', None)
            record['reference_settings'] = dict(
                tf32=bool(getattr(matmul, 'allow_tf32', False)),
                float32_matmul_precision=str(getattr(torch, 'get_float32_matmul_precision', lambda: 'unknown')()))
            results = {}
            with torch.no_grad():
                for task in tasks:
                    try:
                        results[task] = measure_task(torch, selected, task, args)
                    except Exception as error:
                        results[task] = dict(status='failed', error=type(error).__name__ + ': ' + str(error),
                                             traceback=traceback.format_exc())
            record['results'] = results
        record['status'] = 'completed' if all(row['status'] == 'completed' for row in results.values()) else 'partial'
    except Exception as error:
        record.update(status='failed', error=type(error).__name__ + ': ' + str(error))
        raise
    finally:
        with output.open('x') as handle:
            handle.write(json.dumps(record, indent=2, sort_keys=True) + '\n')
    if record['status'] != 'completed':
        print('failed tasks: ' + ', '.join(name for name, row in results.items() if row['status'] != 'completed'))
        sys.exit(1)


if __name__ == '__main__':
    main()
