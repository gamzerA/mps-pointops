"""Check archived DGCNN comparisons without model weights, test data, or a GPU."""

import hashlib
import json
import math
from pathlib import Path

import pytest


PARITY = Path(__file__).resolve().parents[1] / "docs" / "parity"
BUNDLE = PARITY / "dgcnn-tiled"


def test_dgcnn_tiled_archive():
    hashes = {}
    for line in (BUNDLE / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        hashes[name] = digest
    assert set(hashes) == {"compare.py", "compare_fast.py", "safe.json", "fast.json", "smoke.json"}
    for name, digest in hashes.items():
        assert hashlib.sha256((BUNDLE / name).read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("run,fast,samples", [("smoke", 0, 9), ("safe", 0, 2468), ("fast", 1, 2468)])
def test_dgcnn_tiled_counts_and_provenance(run, fast, samples):
    report = json.loads((BUNDLE / f"{run}.json").read_text())
    driver = BUNDLE / ("compare_fast.py" if fast else "compare.py")
    source = report["source"]
    assert source["dirty"] is False
    assert source["harness_sha256"] == hashlib.sha256(driver.read_bytes()).hexdigest()
    assert source["tree"] == "0d9159bc4fb9605ec7ac52cbf0dcd4f2d725e39b"
    assert source["parents"] == [
        "386c1f9208c97d96623626eb4fe8d6f3f3b7a0fa",
        "0567fee6f21d3accd903c548862b40010cace91e",
    ]
    assert len(source["files"]) == 50
    assert report["device"]["mps_fast_math"] == fast
    assert report["device"]["mps_fallback"] == 0
    assert report["data"]["samples"] == samples
    assert report["settings"]["k"] == 20
    assert report["settings"]["batch"] == 8

    stages = report["stages"]
    assert [s["dimension"] for s in stages] == [3, 64, 64, 128]
    assert [s["path"] for s in stages] == ["direct", "tiled", "tiled", "tiled"]
    for stage in stages:
        assert stage["batches"] == math.ceil(samples / 8)
        assert stage["slots"] == samples * 1024 * 20
        assert stage["mismatched_ids"] == stage["mismatched_distances"] == 0
        assert stage["max_abs_distance_difference"] == 0
    assert report["logits"] == samples * 40
    assert report["logit_mismatches"] == report["max_abs_logit_difference"] == 0
    assert report["prediction_disagreements"] == 0
    scores = report["direct"]
    assert scores == report["tiled"]
    support = scores["per_class_support"]
    correct = scores["per_class_correct"]
    assert len(support) == len(correct) == 40
    assert all(0 <= c <= n for c, n in zip(correct, support))
    assert sum(support) == scores["samples"] == samples
    assert sum(correct) == scores["correct"]
    assert scores["accuracy"] == sum(correct) / samples
    recall = [c / n for c, n in zip(correct, support) if n]
    assert len(recall) == scores["classes_observed"]
    assert math.isclose(sum(recall) / len(recall), scores["mean_recall_observed_classes"])

    if run != "smoke":
        baseline = json.loads((PARITY / f"dgcnn-modelnet40-m5-pro-{run}.json").read_text())
        assert len(recall) == 40 and sum(correct) == 2295
        assert scores == baseline["results"]["cpu"] == baseline["results"]["mps"]
        for key, value in report["upstream"].items():
            assert value == baseline["upstream"][key]
        shards = report["data"]["shards"]
        assert {name: pair[1] for name, pair in shards.items()} == baseline["dataset"]["shard_sha256"]
