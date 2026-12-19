"""Local validation of the evaluation harness without downloading models or datasets."""

import hashlib
import importlib
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture(scope="module")
def probe():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
        return importlib.import_module("dgcnn_modelnet40")


@pytest.mark.parametrize("bad", [[-1], [40], [1.5], [True], [[1, 2]], []])
def test_reject_bad_labels(probe, bad):
    with pytest.raises(ValueError, match="class"):
        probe.class_ids(bad, len(bad))


def test_metrics_use_true_class_denominator_and_skip_missing_classes(probe):
    labels = np.array([[0], [0], [0], [39]], np.uint8)
    score = probe.metrics(labels, [0, 1, 0, 39])
    assert score["accuracy"] == 0.75
    assert score["mean_recall_observed_classes"] == pytest.approx((2/3 + 1) / 2)
    assert score["classes_observed"] == 2
    assert score["per_class_support"] == [3] + [0] * 38 + [1]
    assert score["per_class_correct"] == [2] + [0] * 38 + [1]
    with pytest.raises(ValueError):
        probe.metrics(labels, [0])


@pytest.mark.parametrize("prefix", ["", "module."])
def test_checkpoint_loads_only_pinned_tensor_state_dict(probe, tmp_path, prefix, monkeypatch):
    source = torch.nn.Linear(3, 40)
    model = torch.nn.Linear(3, 40)
    path = tmp_path / "test.pt"
    torch.save({prefix + k: v for k, v in source.state_dict().items()}, path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    calls = []
    load = torch.load

    def inspect_load(*args, **kwargs):
        calls.append(kwargs)
        return load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", inspect_load)
    with pytest.raises(ValueError, match="SHA-256"):
        probe.load_weights(model, path, "0" * 64)
    assert not calls
    probe.load_weights(model, path, sha)
    assert calls == [dict(weights_only=True, map_location="cpu")]
    torch.testing.assert_close(source.state_dict(), model.state_dict(), rtol=0, atol=0)
    torch.save({"weight": source.weight.detach()}, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        probe.load_weights(model, path, hashlib.sha256(path.read_bytes()).hexdigest())


def test_test_shards_keep_order_and_point_prefix(probe, tmp_path, monkeypatch):
    h5py = pytest.importorskip("h5py")
    manifest = {}
    for i, rows in enumerate((2, 3)):
        path = tmp_path / f"ply_data_test{i}.h5"
        data = np.arange(rows * 2048 * 3, dtype=np.float32).reshape(rows, 2048, 3)
        with h5py.File(path, "w") as f:
            f["data"] = data + 100 * i
            f["label"] = np.arange(rows, dtype=np.uint8)[:, None] + 10 * i
        manifest[path.name] = rows, hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(probe, "SHARDS", manifest)
    monkeypatch.setattr(probe, "TOTAL", 5)
    points, labels = probe.read_test(tmp_path, 3)
    assert points.shape == (3, 1024, 3)
    assert points[:, 0, 0].tolist() == [0, 6144, 100]
    assert points[0, -1, -1] == 3071
    assert labels.tolist() == [0, 1, 10]
    for limit in (0, 6):
        with pytest.raises(ValueError, match="limit"):
            probe.read_test(tmp_path, limit)
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA-256"):
        probe.read_test(tmp_path, 3)
