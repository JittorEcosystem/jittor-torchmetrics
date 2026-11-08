"""TorchMetrics' bounded helper policies, outside the generic Torch facade."""
import math
from ._common import require_version, required_patch, replace, replace_bound_aliases, UnsupportedAdapterVersion

SUPPORTED_VERSIONS = frozenset(("1.7.4",))


def _backend():
    import jittor
    return jittor


def _publish(module, name, factory, marker):
    original = vars(module).get(name)
    if not callable(original):
        raise UnsupportedAdapterVersion("TorchMetrics helper is missing: " + name)
    if getattr(original, marker, None) is not None:
        return False
    fast = factory(original)
    setattr(fast, marker, original)
    # Keep the replacement picklable. pickle resolves a function through its
    # defining module and qualified name; a nested closure fails with
    # "Can't pickle local object". torchmetrics stores reduce functions such
    # as dim_zero_cat on metric instances, and its test suite pickles metrics.
    fast.__module__ = getattr(original, "__module__", module.__name__)
    fast.__qualname__ = getattr(original, "__qualname__", name)
    fast.__name__ = getattr(original, "__name__", name)
    replace(module, name, fast, original)
    replace_bound_aliases("torchmetrics", name, original, fast)
    return True


def _bincount(original):
    def bounded(x, minlength=None):
        if minlength is None:
            return original(x, minlength=minlength)
        import numpy as np
        if not isinstance(minlength, (int, np.integer)):
            return original(x, minlength=minlength)
        jt = _backend()
        size = max(int(minlength), 0)
        flat = x.reshape(-1).int64()
        out = jt.zeros((size,), dtype=jt.int64)
        if flat.numel() == 0:
            return out
        return out.scatter_add(0, flat, jt.ones((flat.shape[0],), dtype=jt.int64))
    return bounded


def _dim_zero_cat(original):
    def concatenate(x):
        jt = _backend()
        if isinstance(x, jt.Var):
            return x
        try:
            count = len(x)
        except TypeError:
            return original(x)
        if count == 0:
            raise ValueError("No samples to concatenate")
        if count == 1:
            value = x[0]
            if not isinstance(value, jt.Var):
                return original(x)
            return value.unsqueeze(0) if value.numel() == 1 and getattr(value, "ndim", 0) == 0 else value.clone()
        return original(x)
    return concatenate


def _safe_divide(original):
    def divide(num, denom, zero_division=0.0):
        if not isinstance(zero_division, (float, int)):
            return original(num, denom, zero_division=zero_division)
        if not hasattr(num, "is_floating_point") or not hasattr(denom, "is_floating_point"):
            return original(num, denom, zero_division=zero_division)
        jt = _backend()
        import torch
        num = num if num.is_floating_point() else num.float()
        denom = denom if denom.is_floating_point() else denom.float()
        result = num / denom
        fill = jt.zeros_like(result)
        if zero_division != 0:
            fill = fill + zero_division
        return torch.where(denom != 0, result, fill)
    return divide


@required_patch
def patch_data(module):
    require_version("torchmetrics", SUPPORTED_VERSIONS)
    # Check both contracts before changing either helper.
    for name in ("_bincount", "dim_zero_cat"):
        if not callable(vars(module).get(name)):
            raise UnsupportedAdapterVersion("TorchMetrics helper is missing: " + name)
    changed = _publish(module, "_bincount", _bincount, "_jittor_orig_bincount")
    return _publish(module, "dim_zero_cat", _dim_zero_cat, "_jittor_orig_dim_zero_cat") or changed


@required_patch
def patch_compute(module):
    require_version("torchmetrics", SUPPORTED_VERSIONS)
    return _publish(module, "_safe_divide", _safe_divide, "_jittor_orig_safe_divide")



_CONFUSION_SOURCE = r"""
    __global__ void jt_confusion_kernel(const float* preds, const long long* target,
                                        long long* out, int n, int c) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        int best = 0;
        float value = preds[i * c];
        for (int k = 1; k < c; ++k) {
            float candidate = preds[i * c + k];
            if (candidate > value) { value = candidate; best = k; }
        }
        long long row = target[i];
        if (row < 0 || row >= c) {
            atomicAdd((unsigned long long*)&out[c * c], 1ULL);
            return;
        }
        atomicAdd((unsigned long long*)&out[row * c + best], 1ULL);
    }
    int n = in0->shape[0];
    int c = %(classes)d;
    int threads = 256;
    jt_confusion_kernel<<<(n + threads - 1) / threads, threads>>>(
        in0_p, in1_p, out0_p, n, c);
"""


def _dtype_text(value):
    return str(getattr(value, "dtype", ""))


def _fused_supported(preds, target, num_classes, average, top_k,
                     multidim_average, ignore_index):
    if average != "macro" or top_k != 1 or multidim_average != "global":
        return False
    if ignore_index is not None or not isinstance(num_classes, int) or isinstance(num_classes, bool):
        return False
    if not 2 <= num_classes <= 1024:
        return False
    if getattr(preds, "ndim", 0) != 2 or getattr(target, "ndim", 0) != 1:
        return False
    if int(preds.shape[1]) != num_classes or int(target.shape[0]) != int(preds.shape[0]):
        return False
    if "cuda" not in str(preds.device) or "cuda" not in str(target.device):
        return False
    if "float32" not in _dtype_text(preds) or "int64" not in _dtype_text(target):
        return False
    return bool(preds.is_contiguous()) and bool(target.is_contiguous())


def _fused_confusion(preds, target, num_classes):
    jt = _backend()
    size = int(num_classes)
    out = jt.zeros((size * size + 1,), dtype="int64")
    jt.code([preds, target], [out], cuda_src=_CONFUSION_SOURCE % {"classes": size})
    if int(out[size * size].item()):
        raise ValueError("target values must be in {0, ..., num_classes - 1}")
    return out[: size * size].reshape((size, size))


def _fused_macro_value(preds, target, num_classes, kind):
    jt = _backend()
    conf = _fused_confusion(preds, target, num_classes).float32()
    tp = conf.diag()
    fp = conf.sum(0) - tp
    fn = conf.sum(1) - tp
    if kind == "precision":
        numerator, denominator = tp, tp + fp
    elif kind == "f1":
        numerator, denominator = 2 * tp, 2 * tp + fp + fn
    else:
        numerator, denominator = tp, tp + fn
    return jt.where(
        denominator > 0,
        numerator / jt.maximum(denominator, jt.ones_like(denominator)),
        jt.zeros_like(numerator),
    ).mean()


def _fused_accuracy(original):
    def multiclass_accuracy(preds, target, num_classes=None, average="macro", top_k=1,
                            multidim_average="global", ignore_index=None, validate_args=True):
        if not _fused_supported(preds, target, num_classes, average, top_k,
                                multidim_average, ignore_index):
            return original(preds, target, num_classes, average=average, top_k=top_k,
                            multidim_average=multidim_average, ignore_index=ignore_index,
                            validate_args=validate_args)
        return _fused_macro_value(preds, target, num_classes, "accuracy")
    return multiclass_accuracy


def _fused_precision(original):
    def multiclass_precision(preds, target, num_classes, average="macro", top_k=1,
                             multidim_average="global", ignore_index=None, validate_args=True):
        if not _fused_supported(preds, target, num_classes, average, top_k,
                                multidim_average, ignore_index):
            return original(preds, target, num_classes, average=average, top_k=top_k,
                            multidim_average=multidim_average, ignore_index=ignore_index,
                            validate_args=validate_args)
        return _fused_macro_value(preds, target, num_classes, "precision")
    return multiclass_precision


def _fused_recall(original):
    def multiclass_recall(preds, target, num_classes, average="macro", top_k=1,
                          multidim_average="global", ignore_index=None, validate_args=True):
        if not _fused_supported(preds, target, num_classes, average, top_k,
                                multidim_average, ignore_index):
            return original(preds, target, num_classes, average=average, top_k=top_k,
                            multidim_average=multidim_average, ignore_index=ignore_index,
                            validate_args=validate_args)
        return _fused_macro_value(preds, target, num_classes, "recall")
    return multiclass_recall


def _fused_f1(original):
    def multiclass_f1_score(preds, target, num_classes, average="macro", top_k=1,
                            multidim_average="global", ignore_index=None, validate_args=True):
        if not _fused_supported(preds, target, num_classes, average, top_k,
                                multidim_average, ignore_index):
            return original(preds, target, num_classes, average=average, top_k=top_k,
                            multidim_average=multidim_average, ignore_index=ignore_index,
                            validate_args=validate_args)
        return _fused_macro_value(preds, target, num_classes, "f1")
    return multiclass_f1_score


def _fused_confusion_matrix(original):
    def multiclass_confusion_matrix(preds, target, num_classes, normalize=None,
                                    ignore_index=None, validate_args=True):
        if (normalize not in (None, "none") or ignore_index is not None
                or not _fused_supported(preds, target, num_classes, "macro", 1,
                                        "global", None)):
            return original(preds, target, num_classes, normalize=normalize,
                            ignore_index=ignore_index, validate_args=validate_args)
        return _fused_confusion(preds, target, num_classes)
    return multiclass_confusion_matrix


def _publish_optional(module, name, factory, marker):
    if not callable(vars(module).get(name)):
        return False
    return _publish(module, name, factory, marker)


@required_patch
def patch_accuracy(module):
    require_version("torchmetrics", SUPPORTED_VERSIONS)
    return _publish_optional(module, "multiclass_accuracy", _fused_accuracy, "_jittor_fused_macro")


@required_patch
def patch_precision_recall(module):
    require_version("torchmetrics", SUPPORTED_VERSIONS)
    changed = _publish_optional(module, "multiclass_precision", _fused_precision, "_jittor_fused_macro")
    return _publish_optional(module, "multiclass_recall", _fused_recall, "_jittor_fused_macro") or changed


@required_patch
def patch_f_beta(module):
    require_version("torchmetrics", SUPPORTED_VERSIONS)
    return _publish_optional(module, "multiclass_f1_score", _fused_f1, "_jittor_fused_macro")


@required_patch
def patch_confusion_matrix(module):
    require_version("torchmetrics", SUPPORTED_VERSIONS)
    return _publish_optional(module, "multiclass_confusion_matrix", _fused_confusion_matrix,
                    "_jittor_fused_macro")



_REDUCE_SOURCE = r"""
    __global__ void jt_reduce_kernel(const float* a, const float* b, float* out,
                                     long long n, int mode) {
        float sum = 0.0f;
        long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
        for (; i < n; i += (long long)gridDim.x * blockDim.x) {
            float d = a[i] - b[i];
            sum += (mode == 0) ? d * d : fabsf(d);
        }
        __shared__ float scratch[256];
        scratch[threadIdx.x] = sum;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) scratch[threadIdx.x] += scratch[threadIdx.x + stride];
            __syncthreads();
        }
        if (threadIdx.x == 0) atomicAdd(out, scratch[0]);
    }
    long long n = in0->num;
    int threads = 256;
    int blocks = (int)min((long long)1024, (n + threads - 1) / threads);
    jt_reduce_kernel<<<blocks, threads>>>(in0_p, in1_p, out0_p, n, %(mode)d);
"""


def _fused_elementwise_supported(preds, target):
    if getattr(preds, "ndim", 0) == 0 or tuple(preds.shape) != tuple(target.shape):
        return False
    if "cuda" not in str(preds.device) or "cuda" not in str(target.device):
        return False
    if "float32" not in _dtype_text(preds) or "float32" not in _dtype_text(target):
        return False
    return bool(preds.is_contiguous()) and bool(target.is_contiguous()) and int(preds.numel()) > 0


def _fused_reduce(preds, target, mode):
    jt = _backend()
    count = int(preds.numel())
    out = jt.zeros((1,), dtype="float32")
    jt.code([preds, target], [out], cuda_src=_REDUCE_SOURCE % {"mode": mode})
    return out[0] / float(count)


def _fused_mse(original):
    def mean_squared_error(preds, target, squared=True, num_outputs=1):
        if num_outputs != 1 or not _fused_elementwise_supported(preds, target):
            return original(preds, target, squared=squared, num_outputs=num_outputs)
        value = _fused_reduce(preds, target, 0)
        return value if squared else _backend().sqrt(value)
    return mean_squared_error


def _fused_mae(original):
    def mean_absolute_error(preds, target, num_outputs=1):
        if num_outputs != 1 or not _fused_elementwise_supported(preds, target):
            return original(preds, target, num_outputs=num_outputs)
        return _fused_reduce(preds, target, 1)
    return mean_absolute_error


def _fused_psnr(original):
    def peak_signal_noise_ratio(preds, target, data_range=None, base=10.0,
                                reduction="elementwise_mean", dim=None):
        if (not isinstance(data_range, (int, float)) or isinstance(data_range, bool)
                or base != 10.0 or reduction != "elementwise_mean" or dim is not None
                or not _fused_elementwise_supported(preds, target)):
            return original(preds, target, data_range=data_range, base=base,
                            reduction=reduction, dim=dim)
        jt = _backend()
        mse = _fused_reduce(preds, target, 0)
        return base * jt.log((float(data_range) * float(data_range)) / mse) / math.log(10.0)
    return peak_signal_noise_ratio


@required_patch
def patch_mse(module):
    require_version("torchmetrics", SUPPORTED_VERSIONS)
    return _publish_optional(module, "mean_squared_error", _fused_mse, "_jittor_fused_reduce")


@required_patch
def patch_mae(module):
    require_version("torchmetrics", SUPPORTED_VERSIONS)
    return _publish_optional(module, "mean_absolute_error", _fused_mae, "_jittor_fused_reduce")


@required_patch
def patch_psnr(module):
    require_version("torchmetrics", SUPPORTED_VERSIONS)
    return _publish_optional(module, "peak_signal_noise_ratio", _fused_psnr,
                             "_jittor_fused_reduce")



def _vectorized_auroc(preds, target):
    jt = _backend()
    rows, labels = int(preds.shape[0]), int(preds.shape[1])
    indices = preds.argsort(dim=0).flip(0)
    sorted_preds = preds.gather(0, indices)
    tie_count = int((sorted_preds[1:] == sorted_preds[:-1]).sum().item())
    if tie_count > max(1, rows * labels // 1000):
        return None
    sorted_target = target.gather(0, indices).float32()
    positive = target.float32().sum(0)
    negative = float(rows) - positive
    true_positive = sorted_target.cumsum(0)
    false_positive = (1.0 - sorted_target).cumsum(0)
    zero = jt.zeros((1, labels), dtype="float32")
    fpr = jt.concat([zero, false_positive / negative[None, :]], dim=0)
    tpr = jt.concat([zero, true_positive / positive[None, :]], dim=0)
    area = ((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1])).sum(0) * 0.5
    return area.mean()


def _fused_multilabel_auroc(original):
    def multilabel_auroc(preds, target, num_labels, average="macro", thresholds=None,
                         ignore_index=None, validate_args=True):
        supported = (
            average == "macro" and thresholds is None and ignore_index is None
            and getattr(preds, "ndim", 0) == 2 and tuple(preds.shape) == tuple(target.shape)
            and int(preds.shape[1]) == int(num_labels)
            and "cuda" in str(preds.device) and "cuda" in str(target.device)
            and "float32" in _dtype_text(preds) and "int64" in _dtype_text(target)
            and bool(preds.is_contiguous()) and bool(target.is_contiguous())
        )
        if not supported or not bool(((target == 0) | (target == 1)).all(0).all(0).item()):
            return original(preds, target, num_labels, average=average,
                            thresholds=thresholds, ignore_index=ignore_index,
                            validate_args=validate_args)
        result = _vectorized_auroc(preds, target)
        if result is None:
            return original(preds, target, num_labels, average=average,
                            thresholds=thresholds, ignore_index=ignore_index,
                            validate_args=validate_args)
        return result
    return multilabel_auroc


@required_patch
def patch_auroc(module):
    require_version("torchmetrics", SUPPORTED_VERSIONS)
    return _publish_optional(module, "multilabel_auroc", _fused_multilabel_auroc,
                             "_jittor_fused_auroc")



_PERPLEXITY_SOURCE = r"""
    __global__ void jt_perplexity_kernel(const float* x, const long long* target,
                                         float* out, int rows, int vocab) {
        int row = blockIdx.x;
        if (row >= rows) return;
        const float* p = x + (long long)row * vocab;
        long long label = target[row];
        if (label < 0 || label >= vocab) {
            if (threadIdx.x == 0) atomicAdd(&out[1], 1.0f);
            return;
        }
        float lmax = -3.402823466e+38F;
        float lsum = 0.0f;
        for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
            float value = p[i];
            if (value > lmax) {
                lsum = lsum * expf(lmax - value) + 1.0f;
                lmax = value;
            } else {
                lsum += expf(value - lmax);
            }
        }
        __shared__ float smax[256];
        __shared__ float ssum[256];
        smax[threadIdx.x] = lmax;
        ssum[threadIdx.x] = lsum;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                float a = smax[threadIdx.x], b = smax[threadIdx.x + stride];
                float m = fmaxf(a, b);
                ssum[threadIdx.x] = ssum[threadIdx.x] * expf(a - m)
                                  + ssum[threadIdx.x + stride] * expf(b - m);
                smax[threadIdx.x] = m;
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            float logsumexp = smax[0] + logf(ssum[0]);
            atomicAdd(out, logsumexp - p[label]);
        }
    }
    int rows = in0->shape[0] * in0->shape[1];
    int vocab = in0->shape[2];
    jt_perplexity_kernel<<<rows, 256>>>(in0_p, in1_p, out0_p, rows, vocab);
"""


def _fused_perplexity(original):
    def perplexity(preds, target, ignore_index=None):
        supported = (
            ignore_index is None
            and getattr(preds, "ndim", 0) == 3 and getattr(target, "ndim", 0) == 2
            and tuple(preds.shape[:2]) == tuple(target.shape)
            and "cuda" in str(preds.device) and "cuda" in str(target.device)
            and "float32" in _dtype_text(preds) and "int64" in _dtype_text(target)
            and bool(preds.is_contiguous()) and bool(target.is_contiguous())
        )
        if not supported:
            return original(preds, target, ignore_index=ignore_index)
        jt = _backend()
        rows = int(preds.shape[0]) * int(preds.shape[1])
        out = jt.zeros((2,), dtype="float32")
        jt.code([preds, target], [out], cuda_src=_PERPLEXITY_SOURCE)
        if int(out[1].item()):
            raise ValueError("target values must be in [0, vocab_size)")
        return jt.exp(out[0] / float(rows))
    return perplexity


@required_patch
def patch_perplexity(module):
    require_version("torchmetrics", SUPPORTED_VERSIONS)
    return _publish_optional(module, "perplexity", _fused_perplexity, "_jittor_fused_perplexity")


def register(register_module_patch):
    register_module_patch("torchmetrics.utilities.data", patch_data)
    register_module_patch("torchmetrics.utilities.compute", patch_compute)
    register_module_patch("torchmetrics.functional.classification.accuracy", patch_accuracy)
    register_module_patch("torchmetrics.functional.classification.precision_recall", patch_precision_recall)
    register_module_patch("torchmetrics.functional.classification.f_beta", patch_f_beta)
    register_module_patch("torchmetrics.functional.classification.confusion_matrix", patch_confusion_matrix)
    register_module_patch("torchmetrics.functional.regression.mse", patch_mse)
    register_module_patch("torchmetrics.functional.regression.mae", patch_mae)
    register_module_patch("torchmetrics.functional.image.psnr", patch_psnr)
    register_module_patch("torchmetrics.functional.classification.auroc", patch_auroc)
    register_module_patch("torchmetrics.functional.text.perplexity", patch_perplexity)
