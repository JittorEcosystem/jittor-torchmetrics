"""Run one repository example in a candidate or independent reference runtime.

The example prints one ``RESULT_JSON {...}`` line per metric.  ``--reference``
compares a candidate record with a native-PyTorch record produced by the same
script and fails unless every declared tolerance holds.
"""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import runpy
import sys

from _runtime import ROOT, outside_output, runtime_context

RESULT_PREFIX = "RESULT_JSON "


def read_results(stdout):
    results = []
    for line in stdout.splitlines():
        if not line.startswith(RESULT_PREFIX):
            continue
        row = json.loads(line[len(RESULT_PREFIX) :])
        if not isinstance(row.get("metric"), str) or not isinstance(row.get("values"), dict):
            raise ValueError("RESULT_JSON needs a metric and a values mapping")
        if not row["values"]:
            raise ValueError("RESULT_JSON values are empty")
        for value in row["values"].values():
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError("RESULT_JSON values must be numbers")
        results.append(row)
    if not results:
        raise RuntimeError("example produced no RESULT_JSON assertions")
    return results


def compare(candidate, reference):
    if candidate["metric"] != reference["metric"]:
        raise ValueError("metric names differ: %r vs %r" % (candidate["metric"], reference["metric"]))
    tolerance = candidate.get("tolerance") or {}
    atol = float(tolerance.get("atol", 0.0))
    rtol = float(tolerance.get("rtol", 0.0))
    rows = []
    passed = True
    for name, value in candidate["values"].items():
        if name not in reference["values"]:
            raise ValueError("reference lacks %r" % name)
        expected = float(reference["values"][name])
        difference = abs(float(value) - expected)
        limit = atol + rtol * abs(expected)
        ok = difference <= limit
        passed = passed and ok
        rows.append(dict(name=name, candidate=float(value), reference=expected,
                         abs_difference=difference, limit=limit, passed=ok))
    return dict(atol=atol, rtol=rtol, passed=passed, values=rows)


def reference_block(path, script_sha, device):
    reference = json.loads(Path(path).read_text())
    if reference.get("kind") != "example" or reference.get("backend") != "torch":
        raise ValueError("reference must be a native-PyTorch example record")
    if reference.get("device") != device:
        raise ValueError("reference was measured on another device")
    if reference.get("script_sha256") != script_sha:
        raise ValueError("reference used different script bytes")
    if reference.get("exit_code") != 0:
        raise ValueError("reference did not complete")
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["jittor", "torch"], required=True)
    parser.add_argument("--device", choices=["cpu", "cuda", "ascend"], default="cpu")
    parser.add_argument("--script", required=True, help="repository example path")
    parser.add_argument("--upstream-example", required=True, help="official example this script represents")
    parser.add_argument("--reference", type=Path, help="native-PyTorch record for numerical comparison")
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()

    output = outside_output(args.evidence)
    script = (ROOT / args.script).resolve()
    if ROOT not in script.parents or not script.is_file() or not args.script.startswith("examples/"):
        raise ValueError("script must be a repository example under examples/")
    lock = json.loads((ROOT / "upstream/lock.json").read_text())
    script_sha = hashlib.sha256(script.read_bytes()).hexdigest()
    record = dict(schema_version=1, kind="example", backend=args.backend, device=args.device,
                  upstream_commit=lock["commit"], upstream_example=args.upstream_example,
                  script=args.script, script_sha256=script_sha)
    captured = io.StringIO()
    identity = None
    try:
        reference = reference_block(args.reference, script_sha, args.device) if args.reference else None
        del sys.argv[1:]
        with runtime_context(args.backend, args.device) as (torch, _, identity):
            record.update(identity)
            if args.device == "cuda":
                # Keep both candidate and native reference on deterministic
                # strict FP32 CUDA math (matching tools/benchmark_cuda.py and
                # upstream tests/unittests/__init__.py) so TF32 tensor-op
                # conversion and cuDNN algorithm autotuning do not inject
                # cross-run or cross-runtime drift.
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                torch.backends.cudnn.benchmark = False
                torch.set_float32_matmul_precision("highest")
            with contextlib.redirect_stdout(captured):
                runpy.run_path(str(script), run_name="__main__")
        record.update(identity)
        record["stdout"] = captured.getvalue()
        record["assertions"] = read_results(record["stdout"])
        if reference is not None:
            if len(record["assertions"]) != len(reference["assertions"]):
                raise ValueError("candidate and reference assertion counts differ")
            record["reference"] = dict(
                backend=reference["backend"], device=reference["device"], script_sha256=script_sha,
                hardware=reference["hardware"], versions=reference.get("versions", {}),
                assertions=reference["assertions"])
            record["comparison"] = [compare(candidate, expected)
                                    for candidate, expected in zip(record["assertions"], reference["assertions"])]
            if not all(row["passed"] for row in record["comparison"]):
                raise AssertionError("candidate differs from the native reference beyond declared tolerance")
        record["exit_code"] = 0
        return 0
    except Exception as error:
        if identity is not None:
            record.update(identity)
        record.setdefault("stdout", captured.getvalue())
        record.update(exit_code=1, error=type(error).__name__ + ": " + str(error))
        raise
    finally:
        with output.open("x") as handle:
            handle.write(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
