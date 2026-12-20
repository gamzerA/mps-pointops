"""Compare resident CPU cdist/topk and opt-in MPS tiled XYZ kNN on macOS."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from mps_pointops import knn, knn_tiled
from mps_pointops._tiled_knn import _plan


def _source():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if git("status", "--porcelain", "--untracked-files=all"):
        raise RuntimeError("benchmark requires a clean checkout")
    paths = [Path(__file__).resolve()] + sorted(
        p for p in (ROOT / "mps_pointops").rglob("*") if p.suffix in {".py", ".metal"}
    )
    return {
        "source_commit": git("rev-parse", "HEAD"),
        "source_tree": git("rev-parse", "HEAD^{tree}"),
        "source_dirty": False,
        "source_sha256": {
            p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
        },
    }


def _fixture(args):
    gen = torch.Generator().manual_seed(args.seed)
    # Small dyadic coordinates keep the squared-distance and GEMM intermediates
    # exactly representable. Equal distances are still common.
    return tuple(torch.randint(-64, 65, (args.batch, size, 3), generator=gen).float() / 16
                 for size in (args.queries, args.references))


def _verify(query, ref, result, k, *, strict_indices):
    distances, indices = (v.cpu() for v in result)
    if indices.dtype != torch.int64 or distances.dtype != torch.float32:
        raise AssertionError("unexpected result dtype")
    if indices.shape != (*query.shape[:2], k) or distances.shape != indices.shape:
        raise AssertionError("unexpected result shape")
    mismatches = 0
    max_error = 0.0
    # One row at a time bounds independent oracle storage by O(N).
    for batch in range(len(query)):
        for row, q in enumerate(query[batch]):
            delta = ref[batch] - q
            d2 = delta[:, 0].square() + delta[:, 1].square() + delta[:, 2].square()
            order = d2.argsort(stable=True)[:k]
            actual = indices[batch, row]
            if actual.min() < 0 or actual.max() >= len(d2) or actual.unique().numel() != k:
                raise AssertionError("invalid reference indices")
            if not torch.equal(d2[actual], d2[order]):
                raise AssertionError("wrong nearest squared distances or ordering")
            mismatches += int((order != actual).sum())
            want = d2[order].sqrt()
            torch.testing.assert_close(distances[batch, row], want, atol=0, rtol=1e-6)
            max_error = max(max_error, float((distances[batch, row] - want).abs().max()))
    if strict_indices and mismatches:
        raise AssertionError(f"{mismatches} incorrect indices under exact tie ordering")
    return {"tie_slot_differences": mismatches, "max_abs_distance_error": max_error}


def _worker(args):
    k, = args.k
    query, refs = _fixture(args)
    hashes = [hashlib.sha256(t.numpy().tobytes()).hexdigest() for t in (query, refs)]
    mps = args.worker == "mps"
    fn = knn_tiled if mps else knn
    q, x = query.to(args.worker), refs.to(args.worker)
    sync = torch.mps.synchronize if mps else lambda: None
    sync()
    memory = {"process_peak_bytes_before_warmup": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    for _ in range(args.warmups):
        fn(q, x, k)
        sync()
    samples = []
    for _ in range(args.repeats):
        sync()
        start = time.perf_counter_ns()
        output = fn(q, x, k)
        sync()
        samples.append((time.perf_counter_ns() - start) / 1e6)
        del output

    # Separate memory and correctness run. Record RSS before the CPU oracle.
    sync()
    if mps:
        memory["tensor_bytes_before"] = torch.mps.current_allocated_memory()
        torch.accelerator.reset_peak_memory_stats()
    output = fn(q, x, k)
    sync()
    memory["process_peak_bytes_before_oracle"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if mps:
        memory["tensor_peak_bytes"] = torch.accelerator.max_memory_allocated()
        memory["driver_bytes_after"] = torch.mps.driver_allocated_memory()
    if any(t.device.type != args.worker for t in output):
        raise AssertionError("wrong output device")
    return {
        "input_sha256": hashes,
        "cpu_threads": torch.get_num_threads(),
        "median_ms": statistics.median(samples),
        "samples_ms": samples,
        "memory": memory,
        "verification": _verify(query, refs, output, k, strict_indices=mps),
    }


def _case(args, k):
    case = {
        "k": k,
        "logical_cpu_distance_matrix_bytes": args.batch * args.queries * args.references * 4,
        "tiled_plan": _plan(args.batch, args.queries, args.references, k, 0),
    }
    for device in ("cpu", "mps"):
        cmd = [
            sys.executable, str(Path(__file__).resolve()), "--worker", device, "--k", str(k),
            "--queries", str(args.queries), "--references", str(args.references),
            "--batch", str(args.batch), "--warmups", str(args.warmups),
            "--repeats", str(args.repeats), "--seed", str(args.seed),
        ]
        case[device] = json.loads(subprocess.check_output(cmd, text=True))
    if case["cpu"]["input_sha256"] != case["mps"]["input_sha256"]:
        raise AssertionError("CPU and MPS workers generated different inputs")
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--queries", type=int, default=128)
    parser.add_argument("--references", type=int, default=4096)
    parser.add_argument("--k", type=int, nargs="+", default=[257, 512, 1024])
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=714)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", choices=("cpu", "mps"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.batch, args.queries, args.references, args.warmups, args.repeats) < 1:
        parser.error("sizes, warmups and repeats must be positive")
    for k in args.k:
        _plan(args.batch, args.queries, args.references, k, 0)
    if platform.system() != "Darwin":
        parser.error("the memory counters require macOS")
    if os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0" or os.getenv("PYTORCH_MPS_FAST_MATH") not in ("0", "1"):
        parser.error("set PYTORCH_ENABLE_MPS_FALLBACK=0 and PYTORCH_MPS_FAST_MATH=0 or 1")
    if args.worker:
        print(json.dumps(_worker(args), allow_nan=False))
        return
    if not args.output or args.output.exists():
        parser.error("choose a new --output path")
    if not torch.backends.mps.is_available() or not hasattr(getattr(torch, "accelerator", None), "max_memory_allocated"):
        parser.error("MPS and accelerator memory counters required (tested on torch 2.14.1)")
    source = _source()
    report = {
        **source,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": torch.backends.mps.get_name(),
        "physical_ram_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])),
        "python": platform.python_version(), "torch": torch.__version__, "macos": platform.mac_ver()[0],
        "mps_fallback": os.environ["PYTORCH_ENABLE_MPS_FALLBACK"],
        "mps_fast_math": os.environ["PYTORCH_MPS_FAST_MATH"],
        "parameters": {k: v for k, v in vars(args).items() if k not in ("output", "worker")},
        "method": "Resident inputs, CPU cdist/topk versus MPS tiled. Synchronized wall ms. "
                  "Fresh process peak RSS per case and separate MPS tensor peak. "
                  "Direct float32 oracle, exact MPS indices and rtol=1e-6 for distances.",
        "cases": [_case(args, k) for k in args.k],
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    if _source() != source:
        raise RuntimeError("source changed during profiling")
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(payload)
    print(f"Wrote {len(report['cases'])} cases to {args.output}")


if __name__ == "__main__":
    main()
