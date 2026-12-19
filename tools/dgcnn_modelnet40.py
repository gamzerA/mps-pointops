"""Evaluate the pinned 1024-point DGCNN classifier on external ModelNet40 test files."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

if __package__:
    from . import dgcnn_upstream_parity as pinned
else:
    import dgcnn_upstream_parity as pinned


CHECKPOINT = "f366f60ca9dacf42cff5b747ba86020f10a6480ab31bb8122a8a609152ce4baa"
SHARDS = {
    "ply_data_test0.h5": (2048, "fb1631826ff4102aac03ee8a59ed309f8ce839a210b6da1a40a2e4d45bba9d56"),
    "ply_data_test1.h5": (420, "dc002c8e9e168cedd22afbdfa8f1fae19d0f2fafb6efa993e4c88fbcaee8f353"),
}
POINTS = 1024
K = 20
CLASSES = 40
TOTAL = sum(rows for rows, _ in SHARDS.values())


def check_digest(path: Path, expected: str):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")


def load_weights(model, path: Path, digest: str):
    check_digest(path, digest)
    state = torch.load(path, weights_only=True, map_location="cpu")
    if not isinstance(state, dict) or not state or not all(
        isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()
    ):
        raise ValueError("expected a nonempty tensor state_dict")
    if all(k.startswith("module.") for k in state):
        state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)


def class_ids(values, rows: int) -> np.ndarray:
    values = np.asarray(values)
    if values.shape not in ((rows,), (rows, 1)) or values.dtype.kind not in "iu":
        raise ValueError("expected one integer class per example")
    if not rows or values.min() < 0 or values.max() >= CLASSES:
        raise ValueError("class IDs must be in [0, 39] and nonempty")
    return values.reshape(-1).astype(np.int64)


def read_test(directory, limit):
    import h5py

    if not 1 <= limit <= TOTAL:
        raise ValueError(f"limit must be in [1, {TOTAL}]")
    inputs, labels = [], []
    remaining = limit
    for name, (rows, digest) in SHARDS.items():
        path = directory / name
        check_digest(path, digest)
        with h5py.File(path, "r") as shard:
            data = shard["data"]
            if data.shape != (rows, 2048, 3) or data.dtype != np.float32:
                raise ValueError(f"unexpected point data in {name}")
            ids = class_ids(shard["label"][:], rows)
            count = min(remaining, rows)
            if count:
                # The author's test transform takes the prefix without augmentation.
                inputs.append(data[:count, :POINTS])
                labels.append(ids[:count])
                remaining -= count
    points = np.concatenate(inputs)
    if remaining or not np.isfinite(points).all():
        raise ValueError("incomplete test split or nonfinite coordinates")
    return torch.from_numpy(points), np.concatenate(labels)


def metrics(labels, predictions):
    ids = class_ids(labels, len(labels))
    predictions = class_ids(predictions, len(ids))
    support = np.bincount(ids, minlength=CLASSES)
    correct = np.bincount(ids[ids == predictions], minlength=CLASSES)
    covered = support > 0
    return {
        "samples": len(ids), "correct": int(correct.sum()),
        "accuracy": float(correct.sum() / len(ids)),
        "mean_recall_observed_classes": float((correct[covered] / support[covered]).mean()),
        "classes_observed": int(covered.sum()),
        "per_class_support": support.tolist(), "per_class_correct": correct.tolist(),
        "predictions_sha256": hashlib.sha256(predictions.astype("<i8").tobytes()).hexdigest(),
    }


def metal_search(features, k):
    rows = features.transpose(1, 2)
    return pinned.mps_knn(rows, rows, k)[1]


def replay_batch(upstream, model, device_model, points, row, batch_size):
    """Replay one batch with CPU neighbor indices supplied at all four MPS layers."""
    first = row // batch_size * batch_size
    batch = points[first:first + batch_size].permute(0, 2, 1)
    local = row - first
    original = upstream.knn
    cpu_ids, mps_ids = [], []

    def trace(fn, saved):
        def search(features, k):
            ids = fn(features, k)
            saved.append(ids)
            return ids
        return search

    try:
        upstream.knn = trace(original, cpu_ids)
        cpu = model(batch)[local]
        upstream.knn = trace(metal_search, mps_ids)
        mps = device_model(batch.to("mps"))[local].cpu()
        if len(cpu_ids) != 4 or len(mps_ids) != 4:
            raise RuntimeError("expected four graph rebuilds")
        replay = iter(cpu_ids)
        upstream.knn = lambda features, k: next(replay).to(features.device)
        forced = device_model(batch.to("mps"))[local].cpu()
    finally:
        upstream.knn = original
    stages = []
    for a, b in zip(cpu_ids, mps_ids):
        a, b = a[local], b[local].cpu()
        changed = (a.sort().values != b.sort().values).any(dim=-1)
        stages.append({
            "ordered_slot_differences": int((a != b).sum()),
            "queries_with_changed_neighbor_set": int(changed.sum()),
        })
    return {
        "row_zero_based": row, "batch_start": first, "stages": stages,
        "cpu_prediction": int(cpu.argmax()), "mps_prediction": int(mps.argmax()),
        "mps_replay_prediction": int(forced.argmax()),
        "max_abs_logit_difference": float((cpu - mps).abs().max()),
        "max_abs_with_cpu_neighbors": float((cpu - forced).abs().max()),
    }


@torch.inference_mode()
def evaluate(upstream, model, points, labels, batch_size):
    model.eval()
    device_model = copy.deepcopy(model).to("mps")
    original = upstream.knn
    cpu_pred, mps_pred = [], []
    row_errors = []
    try:
        for start in range(0, len(labels), batch_size):
            batch = points[start:start + batch_size].permute(0, 2, 1)
            upstream.knn = original
            cpu = model(batch)
            upstream.knn = metal_search
            mps = device_model(batch.to("mps")).cpu()
            for logits in (cpu, mps):
                if logits.shape != (len(batch), CLASSES) or not torch.isfinite(logits).all():
                    raise RuntimeError("invalid classifier logits")
            row_errors.extend((cpu - mps).abs().amax(dim=1).tolist())
            cpu_pred.extend(cpu.argmax(1).tolist())
            mps_pred.extend(mps.argmax(1).tolist())
            if (start // batch_size) % 25 == 0:
                print(f"evaluated {len(cpu_pred)}/{len(labels)} shapes", flush=True)
    finally:
        upstream.knn = original
    disagree = np.flatnonzero(np.asarray(cpu_pred) != np.asarray(mps_pred))
    worst = int(np.argmax(row_errors))
    return {
        "cpu": metrics(labels, cpu_pred), "mps": metrics(labels, mps_pred),
        "prediction_disagreements": int(len(disagree)),
        "disagreement_rows": disagree.tolist(),
        "predictions_equal": not len(disagree), "max_abs_logit_difference": row_errors[worst],
        "median_row_max_abs": float(np.median(row_errors)),
        "p99_row_max_abs": float(np.quantile(row_errors, 0.99)),
        "worst_row_replay": replay_batch(upstream, model, device_model, points, worst, batch_size),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=TOTAL)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output path")
    if not 1 <= args.batch_size <= 32 or not 1 <= args.limit <= TOTAL:
        parser.error(f"batch size must be 1..32 and limit 1..{TOTAL}")
    fast = os.getenv("PYTORCH_MPS_FAST_MATH")
    if fast not in ("0", "1") or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        parser.error("set PYTORCH_MPS_FAST_MATH=0 or 1 and PYTORCH_ENABLE_MPS_FALLBACK=0")
    if not torch.backends.mps.is_available():
        parser.error("MPS unavailable")
    import h5py

    source = pinned._git(pinned.ROOT, "rev-parse", "HEAD")
    if pinned._git(pinned.ROOT, "status", "--porcelain"):
        parser.error("use a clean checkout")
    upstream = pinned._upstream(args.upstream)
    model = upstream.DGCNN(SimpleNamespace(k=K, emb_dims=1024, dropout=0.5), output_channels=CLASSES)
    path = args.checkpoint or (args.upstream / "pytorch/pretrained/model.1024.t7")
    load_weights(model, path, CHECKPOINT)
    points, labels = read_test(args.data, args.limit)
    record = {
        "source": {
            "commit": source, "tree": pinned._git(pinned.ROOT, "rev-parse", "HEAD^{tree}"),
            "dirty": False,
            "sha256": {name: hashlib.sha256((pinned.ROOT / name).read_bytes()).hexdigest()
                       for name in ("tools/dgcnn_modelnet40.py", "tools/dgcnn_upstream_parity.py",
                                    "mps_pointops/ops.py", "mps_pointops/kernels/knn.metal",
                                    "mps_pointops/kernels/feature_knn.metal")},
        },
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "upstream": {
            "commit": pinned.UPSTREAM_COMMIT, "model_sha256": pinned.UPSTREAM_MODEL_SHA256,
            "checkpoint_sha256": CHECKPOINT, "license_sha256": pinned.UPSTREAM_LICENSE_SHA256,
            "adaptation": "Use x.device in memory. CPU uses upstream kNN. MPS uses mps_pointops.knn.",
        },
        "dataset": {
            "name": "ModelNet40 HDF5", "split": "test" if args.limit == TOTAL else "test prefix",
            "samples": args.limit, "shard_sha256": {name: sha for name, (_, sha) in SHARDS.items()},
            "points_per_shape": POINTS, "ordering": "shard number, file row, first 1024 points",
        },
        "settings": {"mode": "eval", "batch_size": args.batch_size, "k": K, "emb_dims": 1024},
        "environment": {
            "torch": str(torch.__version__), "python": platform.python_version(),
            "macOS": platform.mac_ver()[0],
            "chip": getattr(torch.backends.mps, "get_name", platform.machine)(),
            "h5py": h5py.__version__, "numpy": np.__version__, "mps_fast_math": fast,
            "mps_fallback": "0", "cpu_threads": torch.get_num_threads(),
        },
    }
    record["results"] = evaluate(upstream, model, points, labels, args.batch_size)
    if pinned._git(pinned.ROOT, "rev-parse", "HEAD") != source or pinned._git(pinned.ROOT, "status", "--porcelain"):
        raise RuntimeError("checkout changed while evaluating")
    record["finished_utc"] = datetime.now(timezone.utc).isoformat()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        out.write(json.dumps(record, allow_nan=False, indent=2) + "\n")
    print(json.dumps(record["results"]))


if __name__ == "__main__":
    main()
