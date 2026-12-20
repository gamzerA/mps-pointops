"""Run from the checkout root on an idle Mac, once for each math mode."""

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
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path.cwd()))
from mps_pointops import _flat_tiled_knn as engine, flat, pyg  # noqa: E402

K = 512
SEED = 120
WARMUP = 4
REPEATS = 16
CASES = {
    "single": [(1025, 8)],
    "repeated8": [(1025, 8)] * 8,
    "repeated32": [(1025, 8)] * 32,
    "mixed": [(761, 5), (1025, 8), (2049, 12), (180, 3)] * 8,
    "distinct": [(1025 + i, 8) for i in range(32)],
    "ragged": [(0, 3), (4, 2), (257, 1), (3, 0), (1, 1), (18, 4), (513, 2), (4097, 0)] * 4,
}
schedule = engine._schedule


class Singletons(dict):
    """Keep the production checks and split each bucket before packing."""

    def items(self):
        return ((shape, [i]) for shape, ids in super().items() for i in ids)


def separate(px, py, k):
    return Singletons(schedule(px, py, k))


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def fixture(shapes):
    gen = torch.Generator().manual_seed(SEED)

    def points(counts):
        counts = torch.tensor(counts)
        ptr = torch.cat((torch.zeros(1, dtype=torch.long), counts.cumsum(0)))
        ids = torch.repeat_interleave(torch.arange(len(counts)), counts)
        xyz = torch.randint(-128, 129, (len(ids), 3), generator=gen).float() / 16
        return xyz, ids.to("mps"), ptr

    ns, ms = zip(*shapes)
    x, bx, px = points(ns)
    y, by, py = points(ms)
    edges = []
    for i, (n, m) in enumerate(shapes):
        if not n or not m:
            continue
        q = y[py[i]:py[i + 1]]
        r = x[px[i]:px[i + 1]]
        d = (q[:, None] - r[None]).square().sum(-1)
        ids = torch.argsort(d, dim=-1, stable=True)[:, :K] + px[i]
        rows = torch.arange(py[i], py[i + 1])[:, None].expand_as(ids)
        edges.append(torch.stack((rows.flatten(), ids.flatten())))
    expected = torch.cat(edges, dim=1)
    x, y = x.to("mps"), y.to("mps")
    csr = pyg.knn_tiled(x, y, px.to("mps"), py.to("mps"), K)
    if not torch.equal(csr.cpu(), expected):
        raise RuntimeError("CSR mismatch")
    return (x, y, K, bx, by), expected


def benchmark(shapes):
    args, expected = fixture(shapes)
    methods = [("grouped", schedule), ("per_cloud", separate)]
    results = {name: {"samples_ms": []} for name, _ in methods}
    for rep in range(-WARMUP, REPEATS + 1):
        for name, plan in (methods if rep % 2 == 0 else reversed(methods)):
            stats = results[name]
            with patch.object(engine, "_schedule", plan):
                torch.mps.synchronize()
                if rep == REPEATS:
                    baseline = torch.mps.current_allocated_memory()
                    torch.accelerator.reset_peak_memory_stats()
                start = time.perf_counter_ns()
                out = flat.knn_tiled(*args, batch_size=len(shapes))
                torch.mps.synchronize()
                ms = (time.perf_counter_ns() - start) / 1e6
                if rep == REPEATS:
                    stats["baseline_bytes"] = baseline
                    stats["peak_extra_bytes"] = torch.accelerator.max_memory_allocated() - baseline
                    stats["driver_after_bytes"] = torch.mps.driver_allocated_memory()
                elif rep >= 0:
                    stats["samples_ms"].append(ms)
                if not torch.equal(out.cpu(), expected):
                    raise RuntimeError(f"{name} mismatch at repeat {rep}")
                del out
            if rep == REPEATS:
                torch.mps.synchronize()
                stats["after_bytes"] = torch.mps.current_allocated_memory()
                stats["median_ms"] = statistics.median(stats["samples_ms"])
    return {
        "shapes_nq": shapes,
        "edges": expected.shape[1],
        "edge_sha256": hashlib.sha256(expected.numpy().tobytes()).hexdigest(),
        "edge_mismatches": 0,
        **results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fast = os.environ.get("PYTORCH_MPS_FAST_MATH")
    if fast not in ("0", "1") or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        parser.error("Set PYTORCH_MPS_FAST_MATH to 0 or 1 and PYTORCH_ENABLE_MPS_FALLBACK to 0")
    if git("status", "--porcelain"):
        parser.error("Use a clean checkout")
    torch.set_num_threads(1)
    report = {
        "source_commit": git("rev-parse", "HEAD"),
        "dirty": False,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "utc": datetime.now(timezone.utc).isoformat(),
        "macos": platform.mac_ver()[0],
        "gpu": torch.backends.mps.get_name(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "fast_math": fast == "1",
        "fallback": False,
        "k": K,
        "seed": SEED,
        "warmup": WARMUP,
        "repeats": REPEATS,
        "cases": {name: benchmark(shapes) for name, shapes in CASES.items()},
    }
    if git("status", "--porcelain") or git("rev-parse", "HEAD") != report["source_commit"]:
        raise RuntimeError("Checkout changed during timing")
    with args.output.open("x") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")


if __name__ == "__main__":
    main()
