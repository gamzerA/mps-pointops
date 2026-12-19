"""Compare dense direct, tiled and cdist+topk with resident MPS inputs."""

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mps_pointops import knn
from mps_pointops.feature_knn import tiled_knn


def snapshot():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if git("status", "--porcelain", "--untracked-files=all"):
        raise RuntimeError("use a clean Git checkout and write output outside it")
    files = [Path(__file__).resolve(), *sorted((ROOT / "mps_pointops").rglob("*.py")),
             *sorted((ROOT / "mps_pointops/kernels").glob("*.metal"))]
    return {
        "commit": git("rev-parse", "HEAD"), "tree": git("rev-parse", "HEAD^{tree}"),
        "dirty": False,
        "sha256": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in files},
    }


def measure(n, dim, k, args):
    gen = torch.Generator().manual_seed(args.seed + dim)
    ref = torch.randn(1, n, dim, generator=gen)
    query = torch.randn(1, n, dim, generator=gen)
    q, x = query.to("mps"), ref.to("mps")
    calls = {
        "direct": lambda: knn(q, x, k),
        "tiled": lambda: tiled_knn(q, x, k),
        "cdist_topk": lambda: torch.cdist(q, x).topk(k, largest=False, sorted=True),
    }
    expected = calls["direct"]()
    actual = calls["tiled"]()
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a.cpu(), e.cpu(), rtol=0, atol=0)
    control = calls["cdist_topk"]()
    result = {
        "N": n, "Q": n, "D": dim, "k": k, "B": 1,
        "input_sha256": hashlib.sha256(query.numpy().tobytes() + ref.numpy().tobytes()).hexdigest(),
        "direct_tiled_exact": True,
        "cdist_index_differences": int((control[1].cpu() != expected[1].cpu()).sum()),
        "cdist_max_abs_distance_error": float((control[0].cpu() - expected[0].cpu()).abs().max()),
    }
    del expected, actual, control
    samples = {name: [] for name in calls}
    names = list(calls)
    for iteration in range(-args.warmups, args.repeats):
        offset = iteration % len(calls)
        for name in names[offset:] + names[:offset]:
            torch.mps.synchronize()
            start = time.perf_counter_ns()
            out = calls[name]()
            torch.mps.synchronize()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            del out
            if iteration >= 0:
                samples[name].append(elapsed)
    result["samples_ms"] = samples
    result["median_ms"] = {name: statistics.median(values) for name, values in samples.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[64, 1024, 2048])
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1601)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(ROOT):
        parser.error("choose a new output path outside the checkout")
    if not 1 <= args.k <= min(256, min(args.sizes)) or min(args.warmups, args.repeats) < 1:
        parser.error("invalid k, sizes, warmups or repeat count")
    if max(args.sizes) > 4096:
        parser.error("limited to 4096 points for the quadratic cdist control")
    fast = os.getenv("PYTORCH_MPS_FAST_MATH")
    if fast not in ("0", "1") or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        parser.error("set PYTORCH_MPS_FAST_MATH=0 or 1 and PYTORCH_ENABLE_MPS_FALLBACK=0")
    if not torch.backends.mps.is_available():
        parser.error("MPS unavailable")
    source = snapshot()
    report = {
        "source": source, "started_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
            "macos": platform.mac_ver()[0], "python": platform.python_version(),
            "torch": str(torch.__version__), "mps_fast_math": fast, "mps_fallback": "0",
        },
        "parameters": {k: v for k, v in vars(args).items() if k != "output"},
        "method": "Rotate synchronized resident calls. Includes allocation and reference packing.",
        "cases": [],
    }
    for n in args.sizes:
        for dim in (64, 128):
            case = measure(n, dim, args.k, args)
            report["cases"].append(case)
            print(n, dim, case["median_ms"], flush=True)
    if snapshot() != source:
        raise RuntimeError("source changed during measurement")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as output:
        output.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
