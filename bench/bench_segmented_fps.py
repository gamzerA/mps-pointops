"""Compare single-group and segmented FPS with all dispatches inside the timer."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import itertools
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mps_pointops import flat, furthest_point_sample  # noqa: E402

# Ratios are exact powers of two. The largest cloud sets the number of steps.
FIXTURES = [
    ("flat", [4096, 4096], 1 / 64),
    ("flat", [1000, 80000], 1 / 512),
    ("flat", [0, 500000, 1024, 0, 8192], 1 / 1024),
    ("flat", [250000, 250000], 1 / 1024),
    ("dense", [4096, 4096], 64),
    ("dense", [250000, 250000], 256),
]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def source():
    files = [Path(__file__).resolve(), *sorted((ROOT / "mps_pointops").rglob("*.py")),
             *sorted((ROOT / "mps_pointops").rglob("*.metal"))]
    return {
        "commit": git("rev-parse", "HEAD"),
        "tree": git("rev-parse", "HEAD^{tree}"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=all")),
        "sha256": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in files},
    }


def measure(kind, lengths, parameter, args):
    generator = torch.Generator().manual_seed(args.seed)
    points = torch.randint(-256, 257, (sum(lengths), 3), generator=generator).float()
    ptr = torch.tensor(list(itertools.accumulate(lengths, initial=0)), dtype=torch.long)
    device_ptr = ptr.to("mps")
    x = points.to("mps")
    if kind == "flat":
        def run(strategy):
            return flat.fps(x, ratio=parameter, random_start=False, ptr=device_ptr, strategy=strategy)
    else:
        x = x.view(len(lengths), lengths[0], 3)

        def run(strategy):
            return furthest_point_sample(x, parameter, strategy=strategy)

    pair = ("single", "multigroup")
    timings = {k: [] for k in pair}
    expected = run("single").cpu()
    if not torch.equal(expected, run("multigroup").cpu()):
        raise AssertionError(f"initial parity failure for {kind} {lengths}")
    for iteration in range(-args.warmup, args.repeat):
        for strategy in (pair if iteration % 2 == 0 else pair[::-1]):
            torch.mps.synchronize()
            start = time.perf_counter_ns()
            result = run(strategy)
            torch.mps.synchronize()
            ms = (time.perf_counter_ns() - start) / 1e6
            if not torch.equal(result.cpu(), expected):
                raise AssertionError(f"index mismatch at {iteration} for {strategy} {kind} {lengths}")
            if iteration >= 0:
                timings[strategy].append(ms)
    medians = {k: statistics.median(v) for k, v in timings.items()}
    return {
        "api": kind, "lengths": lengths, "ratio" if kind == "flat" else "npoint": parameter,
        "input_sha256": hashlib.sha256(points.numpy().tobytes()).hexdigest(),
        "output_sha256": hashlib.sha256(expected.numpy().tobytes()).hexdigest(),
        "output_count": expected.numel(), "index_mismatches": 0, "samples_ms": timings,
        "median_ms": medians, "speedup": medians["single"] / medians["multigroup"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.repeat < 1 or args.warmup < 0:
        parser.error("choose a new output, positive repeats, and nonnegative warmups")
    if not torch.backends.mps.is_available():
        parser.error("a physical MPS device is required")
    flags = {k: os.getenv(k) for k in ("PYTORCH_MPS_FAST_MATH", "PYTORCH_ENABLE_MPS_FALLBACK")}
    if flags["PYTORCH_ENABLE_MPS_FALLBACK"] != "0" or flags["PYTORCH_MPS_FAST_MATH"] not in ("0", "1"):
        parser.error("set fallback to 0 and choose Safe (0) or Fast (1) Math")
    snapshot = source()
    if snapshot["dirty"]:
        parser.error("run from a clean checkout")
    report = {
        "date_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source": snapshot,
        "environment": {
            "chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
            "memory_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])),
            "python": platform.python_version(), "torch": str(torch.__version__),
            "macos": platform.mac_ver()[0], **flags,
        },
        "method": {
            "seed": args.seed, "warmup": args.warmup, "repeat": args.repeat,
            "points": "uniform integer coordinates in [-256, 256] as float32, starting at local index 0",
            "timing": "synchronized public MPS calls, resident inputs, alternating single/multigroup order",
            "parity": "every output compared to the original single-group path outside timing",
        },
        "cases": [],
    }
    for fixture in FIXTURES:
        case = measure(*fixture, args)
        print(case["api"], case["lengths"], case["median_ms"], flush=True)
        report["cases"].append(case)
    if snapshot != source():
        raise RuntimeError("source changed during the benchmark")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        out.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
