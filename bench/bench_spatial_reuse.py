"""Time one fresh index plus R public kNN calls, then a separate warm call.

Run one distribution per process, MPS Safe Math only. See docs/spatial-reuse.md.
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
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from mps_pointops import SpatialIndex


METHODS = ("scan", "bvh", "ckdtree_1", "ckdtree_all")
EXTENT = 1024.0


def _bound(n, q, k, reuse, repeats):
    if not 32 <= n <= 1_000_000 or not 1 <= q <= 4096 or not 1 <= k <= 32:
        raise ValueError("require 32 <= N <= 1M, 1 <= Q <= 4096 and 1 <= k <= 32")
    if not 1 <= repeats <= 5:
        raise ValueError("repeats must be 1..5")
    if not reuse or len(set(reuse)) != len(reuse) or min(reuse) < 1 or max(reuse) > 8:
        raise ValueError("reuse counts must be unique integers in [1, 8]")
    if sum(reuse) > 20:
        raise ValueError("sum of reuse counts must be <= 20")


def _fixture(n, q, distribution, seed, batches):
    """Reproduce the first sampled-reference batch of bench_spatial_bvh."""
    rng = np.random.default_rng(seed)
    if distribution == "uniform":
        points = rng.uniform(0, EXTENT, size=(n, 3)).astype(np.float32)
        split = [(0, n, q)]
    elif distribution == "mixed":
        clustered = int(n * 0.9)
        cluster = (EXTENT / 2 + rng.uniform(0, 1, (clustered, 3))).astype(np.float32)
        background = rng.uniform(0, EXTENT, (n - clustered, 3)).astype(np.float32)
        points = np.concatenate((cluster, background))
        split = [(0, clustered, q // 2), (clustered, n - clustered, q - q // 2)]
    else:
        raise ValueError("choose uniform or mixed")
    queries = []
    for _ in range(batches):
        rows = np.concatenate([
            start + rng.choice(length, size=count, replace=count > length)
            for start, length, count in split
        ])
        queries.append(points[rows])
    return points, queries


def _sample(build, search, queries, warm_query, sync):
    # Hold all R output pairs live. Check them after both timers have stopped.
    sync()
    start = time.perf_counter_ns()
    index = build()
    output = [search(index, query) for query in queries]
    sync()
    total_ms = (time.perf_counter_ns() - start) / 1e6
    sync()
    start = time.perf_counter_ns()
    warm = search(index, warm_query)
    sync()
    warm_ms = (time.perf_counter_ns() - start) / 1e6
    return total_ms, warm_ms, [*output, warm]


def _compare(actual, expected, *, metal, points, query):
    distances, indices = actual
    if metal:
        distances, indices = distances.cpu().numpy(), indices.cpu().numpy()
    ref_d, ref_i = expected
    # SciPy squeezes the neighbor dimension at k=1.
    if not metal and ref_i.shape[1] == 1:
        distances, indices = distances[:, None], indices[:, None]
    if indices.shape != ref_i.shape or distances.shape != ref_d.shape:
        raise AssertionError("unexpected kNN output shape")
    if indices.min() < 0 or indices.max() >= len(points):
        raise AssertionError("out-of-bounds candidate")
    if np.any(np.diff(np.sort(indices, axis=1), axis=1) == 0):
        raise AssertionError("repeated candidate")
    different = int(np.count_nonzero(indices != ref_i))
    if metal and different:
        raise AssertionError(f"{different} MPS slots differ from the reference scan")
    if not metal:
        delta = points[indices].astype(np.float64) - query[:, None]
        np.testing.assert_allclose(np.linalg.norm(delta, axis=2), distances, rtol=1e-12, atol=0)
    np.testing.assert_allclose(distances, ref_d, rtol=2e-6, atol=0, equal_nan=False)
    return different, float(np.max(np.abs(distances - ref_d)))


def _source():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if git("status", "--porcelain", "--untracked-files=all"):
        raise RuntimeError("benchmark requires clean source")
    sources = [Path(__file__).resolve(), ROOT / "bench" / "bench_spatial_1m.py"]
    sources.extend(sorted(p for p in (ROOT / "mps_pointops").rglob("*")
                          if p.suffix in {".py", ".metal"}))
    return {
        "source_commit": git("rev-parse", "HEAD"),
        "source_tree": git("rev-parse", "HEAD^{tree}"),
        "source_dirty": False,
        "source_sha256": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sources},
    }


def _reference(points, queries, mps_points, mps_queries, k):
    from bench.bench_spatial_1m import brute_knn, verification_rows

    scan = SpatialIndex(mps_points, backend="scan")
    expected = []
    for batch in mps_queries:
        d, i = scan.knn(batch, k)
        expected.append((d.cpu().numpy(), i.cpu().numpy()))
    # Bound the independent direct float32 oracle to <=16M pairs.
    rows = verification_rows(len(queries) * len(queries[0]), len(points), 16)
    for row in rows:
        batch, qi = divmod(int(row), len(queries[0]))
        indices, distances = brute_knn(queries[batch][qi], points, k)
        ref_d, ref_i = expected[batch]
        np.testing.assert_array_equal(indices, ref_i[qi])
        np.testing.assert_allclose(distances, ref_d[qi], rtol=2e-6, atol=0)
    return expected, rows.tolist()


def _run(args):
    from scipy.spatial import cKDTree

    n, q, k = args.points, args.queries, args.k
    points, queries = _fixture(n, q, args.distribution, args.seed, max(args.reuse) + 1)
    mps_points = torch.from_numpy(points).to("mps")
    mps_queries = [torch.from_numpy(query).to("mps") for query in queries]
    origin = torch.zeros(3, device="mps")
    cell_size = 16.0 if args.distribution == "uniform" else 1 / 64
    reference, rows = _reference(points, queries, mps_points, mps_queries, k)

    def sample(method, r):
        metal = method in ("scan", "bvh")
        if metal:
            def build():
                return SpatialIndex(mps_points, backend=method, origin=origin, cell_size=cell_size)

            def search(index, batch):
                return index.knn(batch, k)

            batches, sync = mps_queries, torch.mps.synchronize
        else:
            workers = 1 if method == "ckdtree_1" else -1

            def build():
                return cKDTree(points)

            def search(index, batch):
                return index.query(batch, k=k, eps=0, workers=workers)

            batches, sync = queries, lambda: None
        # The same held-out batch is used for the warm measurement at each R.
        total, warm, outputs = _sample(build, search, batches[:r], batches[-1], sync)
        checks = [
            _compare(actual, expected, metal=metal, points=points, query=query)
            for actual, expected, query in zip(
                outputs, [*reference[:r], reference[-1]], [*queries[:r], queries[-1]], strict=True
            )
        ]
        return {
            "build_plus_r_ms": total, "warm_batch_ms": warm,
            "slots_checked": (r + 1) * q * k,
            "index_differences_vs_scan": sum(count for count, _ in checks),
            "max_abs_distance_error_vs_scan": max(error for _, error in checks),
        }

    for method in METHODS:
        sample(method, 1)
    cases = []
    for offset, r in enumerate(args.reuse):
        timings = {method: [] for method in METHODS}
        orders = []
        for trial in range(args.repeats):
            start = (offset + trial) % len(METHODS)
            order = METHODS[start:] + METHODS[:start]
            orders.append(order)
            for method in order:
                timings[method].append(sample(method, r))
        medians = {
            method: {key: statistics.median(s[key] for s in samples)
                     for key in ("build_plus_r_ms", "warm_batch_ms")}
            for method, samples in timings.items()
        }
        cases.append({"reuse": r, "orders": orders, "samples": timings, "medians": medians})
        print(f"R={r}", {m: round(medians[m]["build_plus_r_ms"], 3) for m in METHODS}, flush=True)
    return {
        "origin": [0, 0, 0], "cell_size": cell_size, "extent": EXTENT,
        "input_sha256": {
            "points": hashlib.sha256(points.tobytes()).hexdigest(),
            "query_batches": [hashlib.sha256(batch.tobytes()).hexdigest() for batch in queries],
        },
        "direct_float32_oracle_flat_rows": rows, "cases": cases,
    }


def main():
    import scipy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=int, default=1_000_000)
    parser.add_argument("--queries", type=int, default=4096)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--reuse", type=int, nargs="+", default=[1, 3, 6, 7])
    parser.add_argument("--distribution", choices=("uniform", "mixed"), required=True)
    parser.add_argument("--seed", type=int, default=20261002)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _bound(args.points, args.queries, args.k, args.reuse, args.repeats)
    if args.output.exists():
        parser.error("choose an unused output path")
    if os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0" or os.getenv("PYTORCH_MPS_FAST_MATH") != "0":
        parser.error("set PYTORCH_ENABLE_MPS_FALLBACK=0 and PYTORCH_MPS_FAST_MATH=0")
    if not torch.backends.mps.is_available():
        parser.error("MPS required")
    source = _source()
    report = {
        **source,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "memory_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])),
        "macos": platform.mac_ver()[0], "python": platform.python_version(),
        "torch": torch.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
        "cpu_count": os.cpu_count(), "mps_fallback": "0", "mps_fast_math": "0",
        "parameters": {k: v for k, v in vars(args).items() if k != "output"},
        "timing_scope": "Resident float32 inputs, fresh index and R query batches in one wall interval. "
                        "Warm held-out batch timed separately. GPU synchronized at interval boundaries.",
        "verification": "MPS indices exact vs scan. CPU slot differences recorded separately. "
                        "All Euclidean distances checked at rtol=2e-6, atol=0.",
        **_run(args),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    if _source() != source:
        raise RuntimeError("source changed during profiling")
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(payload)


if __name__ == "__main__":
    main()
