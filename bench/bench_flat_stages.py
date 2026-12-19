"""Profile flat calls on identical CPU/MPS inputs, then instrument MPS separately.

Run from a clean checkout with PYTORCH_ENABLE_MPS_FALLBACK=0 and an explicit
PYTORCH_MPS_FAST_MATH=0 or 1. See docs/flat-stage-timings.md for boundaries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from mps_pointops import _flat_fps_mps, _flat_search_mps, flat


LAYOUTS = ("uniform", "ragged", "ragged_empty")
OPS = ("fps", "knn", "radius")
RATIO, K, RADIUS = 1 / 64, 16, 2.0


def _snapshot() -> dict:
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if git("status", "--porcelain", "--untracked-files=all"):
        raise RuntimeError("benchmark requires a clean Git checkout")
    paths = [
        Path(__file__).resolve(),
        *sorted((ROOT / "mps_pointops").rglob("*.py")),
        *sorted((ROOT / "mps_pointops/kernels").glob("*.metal")),
    ]
    return {
        "source_commit": git("rev-parse", "HEAD"),
        "source_tree": git("rev-parse", "HEAD^{tree}"),
        "source_dirty": False,
        "source_sha256": {
            path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths
        },
    }


def _fixture(n: int, layout: str):
    if n < 128 or n % 128:
        raise ValueError("N must be a positive multiple of 128")
    if layout not in LAYOUTS:
        raise ValueError(f"unknown layout {layout}")
    # Same point and query coordinates for all layouts, including the
    # original flat benchmark's 3:1 partition with an empty middle segment.
    generator = torch.Generator().manual_seed(7102 + n)
    x = torch.randint(-128, 129, (n, 3), generator=generator).float() / 16
    batch = torch.zeros(n, dtype=torch.long)
    split = n // 2 if layout == "uniform" else 3 * n // 4
    batch[split:] = 2 if layout == "ragged_empty" else 1
    return x, x[::32].contiguous(), batch, batch[::32].contiguous()


def _calls(inputs, batch_size):
    x, y, bx, by = inputs
    return {
        "fps": lambda: flat.fps(x, bx, ratio=RATIO, random_start=False, batch_size=batch_size),
        "knn": lambda: flat.knn(x, y, K, bx, by, batch_size=batch_size),
        "radius": lambda: flat.radius(
            x, y, RADIUS, bx, by, max_num_neighbors=K, batch_size=batch_size
        ),
    }


def _summary(samples):
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def _check(result, reference, device):
    if result.device.type != device:
        raise AssertionError(f"expected a {device} output, got {result.device}")
    torch.testing.assert_close(result.cpu(), reference, rtol=0, atol=0)


def _total(call, device, reference, warmups, repeats):
    sync = torch.mps.synchronize if device == "mps" else None
    samples = []
    for step in range(warmups + repeats):
        if sync:
            sync()
        start = time.perf_counter_ns()
        result = call()
        if sync:
            sync()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        _check(result, reference, device)
        del result
        if step >= warmups:
            samples.append(elapsed)
    return _summary(samples)


@contextmanager
def _instrument(operation, mark):
    """Insert boundaries around the real helpers in a single-threaded run."""
    fps = operation == "fps"
    backend = _flat_fps_mps if fps else _flat_search_mps
    getter = "_shader_library" if fps else "_library"
    kernel_name = {
        "fps": "fps_flat",
        "knn": "flat_knn_indices",
        "radius": "flat_radius_indices_f32",
    }[operation]
    shader = getattr(getattr(backend, getter)(), kernel_name)
    make_ptr = flat._ptr_from_batch
    ptr_helper = "_fps_ptr" if fps else "_pair_ptrs"
    make_ptrs = getattr(flat, ptr_helper)
    launch_fps = _flat_fps_mps.fps_flat
    validate_ptrs = _flat_search_mps._check_inputs
    first_ptr = True

    def ptr(*args, **kwargs):
        nonlocal first_ptr
        if first_ptr:
            mark("validation")
            first_ptr = False
        return make_ptr(*args, **kwargs)

    def ptrs(*args, **kwargs):
        nonlocal first_ptr
        first_ptr = True
        result = make_ptrs(*args, **kwargs)
        mark("batch_to_ptr")
        return result

    def fps_flat(*args, **kwargs):
        mark("fps_counts_and_starts")
        return launch_fps(*args, **kwargs)

    def check_inputs(*args, **kwargs):
        result = validate_ptrs(*args, **kwargs)
        mark("ptr_validation")
        return result

    def dispatch(*args, **kwargs):
        mark("backend_setup")
        result = shader(*args, **kwargs)
        mark("dispatch")
        return result

    proxy = SimpleNamespace(**{kernel_name: dispatch})
    with ExitStack() as stack:
        stack.enter_context(patch.object(flat, "_ptr_from_batch", ptr))
        stack.enter_context(patch.object(flat, ptr_helper, ptrs))
        if fps:
            stack.enter_context(patch.object(backend, "fps_flat", fps_flat))
        else:
            stack.enter_context(patch.object(backend, "_check_inputs", check_inputs))
        stack.enter_context(patch.object(backend, getter, lambda: proxy))
        yield


def _diagnose(call, op, reference, warmups, repeats):
    stages = ["validation", "batch_to_ptr"]
    stages.append("fps_counts_and_starts" if op == "fps" else "ptr_validation")
    stages += ["backend_setup", "dispatch", "return" if op == "fps" else "edge_compaction"]
    samples = {stage: [] for stage in stages}
    total = []

    def mark(name):
        torch.mps.synchronize()
        now = time.perf_counter_ns()
        if len(row) >= len(stages) or name != stages[len(row)]:
            raise RuntimeError(f"unexpected {op} stage {name}, review profiling boundaries")
        row.append((now - ticks[-1]) / 1e6)
        ticks.append(now)

    with _instrument(op, mark):
        for step in range(warmups + repeats):
            row = []
            torch.mps.synchronize()
            ticks = [time.perf_counter_ns()]
            result = call()
            mark(stages[-1])
            _check(result, reference, "mps")
            del result
            if step >= warmups:
                for stage, elapsed in zip(stages, row):
                    samples[stage].append(elapsed)
                total.append((ticks[-1] - ticks[0]) / 1e6)
    return {
        "instrumented_total": _summary(total),
        "stages": {name: _summary(values) for name, values in samples.items()},
    }


def _case(n, layout, warmups, repeats):
    cpu = _fixture(n, layout)
    batch_size = int(cpu[2][-1]) + 1
    cpu_calls = _calls(cpu, batch_size)
    mps_calls = _calls(tuple(t.to("mps") for t in cpu), batch_size)
    timings = {}
    for op in OPS:
        reference = cpu_calls[op]()
        _check(mps_calls[op](), reference, "mps")  # compile outside all timing
        timings[op] = {
            "exact_cpu_mps_parity": True,
            "output_shape": list(reference.shape),
            "cpu_public": _total(cpu_calls[op], "cpu", reference, warmups, repeats),
            "mps_public": _total(mps_calls[op], "mps", reference, warmups, repeats),
            "mps_diagnostic": _diagnose(mps_calls[op], op, reference, warmups, repeats),
        }
    return {
        "n": n, "queries": len(cpu[1]), "layout": layout, "seed": 7102 + n,
        "reference_lengths": torch.bincount(cpu[2]).tolist(),
        "query_lengths": torch.bincount(cpu[3]).tolist(),
        "input_sha256": {
            name: hashlib.sha256(t.numpy().tobytes()).hexdigest()
            for name, t in zip(("x", "y", "batch_x", "batch_y"), cpu)
        },
        "timings": timings,
    }


def _save(path, source, report):
    if _snapshot() != source:
        raise RuntimeError("source changed during profiling")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump({**source, **report}, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[1024, 4096])
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    if args.warmups < 0 or args.repeats < 1:
        parser.error("warmups must be nonnegative and repeats positive")
    if any(n < 128 or n % 128 for n in args.sizes):
        parser.error("sizes must be positive multiples of 128")
    if os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0" or os.getenv("PYTORCH_MPS_FAST_MATH") not in ("0", "1"):
        parser.error("set PYTORCH_ENABLE_MPS_FALLBACK=0 and PYTORCH_MPS_FAST_MATH=0 or 1")
    if not torch.backends.mps.is_available():
        parser.error("MPS required")
    source = _snapshot()
    report = {
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "memory_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])),
        "macos": platform.mac_ver()[0], "python": platform.python_version(),
        "torch": torch.__version__, "cpu_threads": torch.get_num_threads(),
        "mps_fallback": os.environ["PYTORCH_ENABLE_MPS_FALLBACK"],
        "mps_fast_math": os.environ["PYTORCH_MPS_FAST_MATH"],
        "warmups": args.warmups, "repeats": args.repeats,
        "fps_ratio": RATIO, "random_start": False, "knn_k": K,
        "radius": RADIUS, "max_num_neighbors": K,
        "timing_scope": "Resident inputs, host wall ms. Diagnostic calls add syncs between stages.",
        "cases": [_case(n, layout, args.warmups, args.repeats) for n in args.sizes for layout in LAYOUTS],
    }
    _save(args.output, source, report)
    print(f"Wrote {len(report['cases'])} cases to {args.output}")


if __name__ == "__main__":
    main()
