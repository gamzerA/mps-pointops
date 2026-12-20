"""Replay CPU/scan disagreements for the fixed mixed-cloud reuse benchmark."""

import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
import torch
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.bench_spatial_1m import brute_knn, direct_sqdist_f32
from bench.bench_spatial_reuse import _fixture, _source
from mps_pointops import SpatialIndex


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output filename")
    if os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0" or os.getenv("PYTORCH_MPS_FAST_MATH") != "0":
        parser.error("use Safe Math with fallback disabled")
    source = _source()
    script = _hash(Path(__file__))
    raw = args.record.read_bytes()
    record = json.loads(raw)
    spec = record["parameters"]
    expected = {"points": 1_000_000, "queries": 4096, "k": 16,
                "reuse": [1, 3, 6, 7], "distribution": "mixed", "seed": 20261002}
    if any(spec[key] != value for key, value in expected.items()):
        parser.error("expected the default 1M mixed reuse parameters")
    points, batches = _fixture(1_000_000, 4096, "mixed", 20261002, 8)
    hashes = [hashlib.sha256(a.tobytes()).hexdigest() for a in [points, *batches]]
    inputs = record["input_sha256"]
    if hashes != [inputs["points"], *inputs["query_batches"]]:
        raise AssertionError("input hashes changed")
    scan = SpatialIndex(torch.from_numpy(points).to("mps"), backend="scan")
    tree = cKDTree(points)
    differences = []
    counts = []
    checked = 0
    for b, batch in enumerate(batches):
        _, metal = scan.knn(torch.from_numpy(batch).to("mps"), 16)
        mps = metal.cpu().numpy()
        _, indices = tree.query(batch, k=16, workers=1)
        np.testing.assert_array_equal(indices, tree.query(batch, k=16, workers=-1)[1])
        counts.append(int(np.count_nonzero(mps != indices)))
        # Keep accidental replay costs bounded if the fixture or runtime changes.
        for row in np.flatnonzero((mps != indices).any(axis=1)):
            checked += 1
            if checked > 64:
                raise RuntimeError("more than 64 discrepant rows, investigate separately")
            oracle, _ = brute_knn(batch[row], points, 16)
            np.testing.assert_array_equal(mps[row], oracle)
            for slot in np.flatnonzero(mps[row] != indices[row]):
                pair = [int(mps[row, slot]), int(indices[row, slot])]
                d32 = direct_sqdist_f32(batch[row], points[pair])
                d64 = np.square(points[pair].astype(np.float64) - batch[row]).sum(axis=1)
                differences.append({
                    "batch": b, "row": int(row), "slot": int(slot),
                    "scan_index": pair[0], "ckdtree_index": pair[1],
                    "squared_float32": d32.tolist(), "squared_float64": d64.tolist(),
                    "same_distance_in_both": bool(d32[0] == d32[1] and d64[0] == d64[1]),
                })

    for case in record["cases"]:
        slots = sum(counts[:case["reuse"]]) + counts[-1]
        for key in ("ckdtree_1", "ckdtree_all"):
            if any(t["index_differences_vs_scan"] != slots for t in case["samples"][key]):
                raise AssertionError("slot counts differ from the original measurement")
    if source != _source() or script != _hash(Path(__file__)):
        raise AssertionError("source changed while replaying")
    source["source_sha256"]["bench/probe_spatial_reuse_ties.py"] = script
    result = {
        **source, "record_sha256": hashlib.sha256(raw).hexdigest(),
        "hardware": torch.backends.mps.get_name(), "macos": platform.mac_ver()[0],
        "python": platform.python_version(), "torch": torch.__version__, "scipy": scipy.__version__,
        "numpy": np.__version__, "mps_fast_math": "0", "mps_fallback": "0",
        "replay_slots_by_batch": counts, "rows_verified_by_direct_float32": checked,
        "exact_ties": sum(d["same_distance_in_both"] for d in differences),
        "differences": differences,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{checked} rows, {len(differences)} different slots, {result['exact_ties']} exact ties")


if __name__ == "__main__":
    main()
