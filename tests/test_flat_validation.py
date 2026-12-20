"""Batch metadata readback and direct-pointer validation on flat and PyG routes."""

import pytest
import torch

from mps_pointops import _flat_search_mps, flat, pyg

mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=mps)])
@pytest.mark.parametrize("ids", [[-1, 0, 2], [0, 2, 1], [0, 2**32, 0]])
def test_malformed_batch_vectors(device, ids):
    points = torch.zeros(3, 3, device=device)
    good = torch.tensor([0, 0, 2], dtype=torch.int32, device=device)
    bad = torch.tensor(ids, dtype=torch.int64, device=device)
    for op in (flat.knn, flat.radius):
        with pytest.raises(ValueError, match="batch_x must be sorted"):
            op(points, points, 1, bad, good)
        with pytest.raises(ValueError, match="batch_y must be sorted"):
            op(points, points, 1, good, bad)
    with pytest.raises(ValueError, match="batch must be sorted"):
        flat.fps(points, bad)


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=mps)])
def test_fps_supplied_ptr_checked_even_without_output(device):
    x = torch.zeros(4, 3, device=device)
    for ptr in ([1, 4], [0, 3], [0, 5, 4], [0, -1, 4], [0, 2**32, 4]):
        with pytest.raises(ValueError, match="ptr must"):
            flat.fps(x, ptr=torch.tensor(ptr, device=device), ratio=0)
    # Explicit ptr takes precedence over the batch vector, even when strided.
    ptr = torch.tensor([7, 0, 7, 2, 7, 2, 7, 4], device=device)[1::2]
    idx = flat.fps(x, batch=x, ptr=ptr, random_start=False)
    assert idx.cpu().tolist() == [0, 2]


@mps
def test_combined_readback_and_noncontiguous_mixed_batch_ids(monkeypatch):
    x = torch.zeros(4, 3, device="mps")
    y = x[:2]
    batch_x = torch.tensor([9, 0, 9, 0, 9, 2, 9, 2], dtype=torch.int32, device="mps")[1::2]
    batch_y = torch.tensor([0, 2], dtype=torch.long, device="mps")
    original = torch.Tensor.cpu
    reads = []

    def count_read(tensor, *args, **kwargs):
        if tensor.device.type == "mps":
            reads.append(tensor.numel())
        return original(tensor, *args, **kwargs)

    def reject_item(tensor, *args, **kwargs):
        raise AssertionError("validation should batch scalar reads")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", count_read)
        patch.setattr(torch.Tensor, "item", reject_item)
        px, py = flat._pair_ptrs(x, y, batch_x, batch_y, 4)
        assert reads == [6]
        assert _flat_search_mps._check_inputs(x, y, px, py) == (4, 2)
        assert reads == [6, 6]
    assert px.cpu().tolist() == [0, 2, 2, 4, 4]
    assert py.cpu().tolist() == [0, 1, 1, 2, 2]
    for op in (flat.knn, flat.radius):
        assert op(x, y, 1, batch_x, batch_y, batch_size=4)[1].cpu().tolist() == (
            [0, 2] if op is flat.knn else [0, 1, 2, 3]
        )
        with pytest.raises(ValueError, match="batch_size is smaller"):
            op(x, y, 1, batch_x, batch_y, batch_size=2)


@mps
@pytest.mark.parametrize("limit", [0, 2])
@pytest.mark.parametrize("bad", [[1, 2, 4], [0, 2, 3], [0, -1, 4], [0, 2**32, 4]])
def test_pyg_direct_bad_pointers_on_either_side(limit, bad):
    x = torch.zeros(4, 3, device="mps")
    ptr = torch.tensor([0, 2, 4], device="mps")
    invalid = torch.tensor(bad, device="mps")
    for px, py, name in [(ptr, invalid, "ptr_y"), (invalid, ptr, "ptr_x")]:
        with pytest.raises(ValueError, match=name):
            pyg._knn_mps(x, x, px, py, k=limit)
        with pytest.raises(ValueError, match=name):
            pyg._radius_mps(x, x, px, py, max_num_neighbors=limit)


@mps
def test_pyg_direct_strided_ptr_checked_once(monkeypatch):
    x = torch.zeros(4, 3, device="mps")
    ptr = torch.tensor([7, 0, 7, 2, 7, 2, 7, 4], device="mps")[1::2]
    checks = []
    original = _flat_search_mps._check_inputs

    def trace(*args, **kwargs):
        checks.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(_flat_search_mps, "_check_inputs", trace)
    assert pyg._knn_mps(x, x, ptr, ptr, k=1)[1].cpu().tolist() == [0, 0, 2, 2]
    assert len(checks) == 1
    assert pyg._radius_mps(x, x, ptr, ptr, max_num_neighbors=1)[1].cpu().tolist() == [0, 0, 2, 2]
    assert len(checks) == 2
    with pytest.raises(ValueError, match="int64"):
        pyg._knn_mps(x, x, ptr, ptr.int())
    with pytest.raises(ValueError, match="same nonempty"):
        pyg._radius_mps(x, x, ptr[:0], ptr[:0])
    with pytest.raises(ValueError, match="ptr_y is required"):
        pyg._knn_mps(x, x, ptr, None)


@mps
@pytest.mark.parametrize("strided", [False, True])
def test_mps_lazy_negative_search_operands_rejected_before_conversion(strided):
    x = torch.arange(24, device="mps", dtype=torch.float32).reshape(8, 3)
    if strided:
        x = x[1::2]
    neg = torch._neg_view(x)
    assert neg.is_neg()
    for refs, queries in ((neg, x), (x, neg)):
        for op in (flat.knn, flat.radius):
            with pytest.raises(TypeError, match="lazy negative"):
                op(refs, queries, 1)
        for op in (pyg._knn_mps, pyg._radius_mps):
            with pytest.raises(TypeError, match="lazy negative"):
                op(refs, queries)
    with pytest.raises(TypeError, match="lazy negative"):
        flat.fps(neg, random_start=False, strategy="multigroup")


@mps
def test_mps_lazy_negative_metadata_rejected_before_dispatch(monkeypatch):
    from mps_pointops import _flat_fps_mps, _segmented_fps, furthest_point_sample

    def no_shader(*args):
        pytest.fail("lazy negative tensor reached a raw Metal dispatch")

    monkeypatch.setattr(_flat_fps_mps, "_shader_library", no_shader)
    monkeypatch.setattr(_flat_search_mps, "_library", no_shader)
    monkeypatch.setattr(_segmented_fps.ops, "_library", no_shader)
    x = torch.zeros((4, 3), device="mps")
    ptr = torch.tensor([0, 2, 4], device="mps")
    neg_ptr = torch._neg_view(-ptr)
    neg_batch = torch._neg_view(torch.tensor([0, 0, -1, -1], device="mps"))
    for op in (pyg._knn_mps, pyg._radius_mps):
        for pair in ((neg_ptr, ptr), (ptr, neg_ptr)):
            with pytest.raises(TypeError, match="lazy negative"):
                op(x, x, *pair)
    for strategy in ("single", "multigroup"):
        for dtype in (torch.int32, torch.int64):
            with pytest.raises(TypeError, match="lazy negative"):
                flat.fps(x, ptr=torch._neg_view(-ptr.to(dtype)), strategy=strategy)
        with pytest.raises(TypeError, match="lazy negative"):
            flat.fps(x, batch=neg_batch, strategy=strategy)
    with pytest.raises(TypeError, match="lazy negative"):
        furthest_point_sample(torch._neg_view(x.view(2, 2, 3)), 2, strategy="multigroup")
    starts = torch.tensor([0, 1], device="mps")
    with pytest.raises(TypeError, match="lazy negative"):
        _flat_fps_mps.fps_flat(x, ptr, neg_ptr, starts)
    with pytest.raises(TypeError, match="lazy negative"):
        _segmented_fps.segmented_fps(
            x, [0, 2, 4], [0, 2, 4], torch._neg_view(-starts),
            global_indices=True, skip_near_origin=False,
        )


def test_cpu_lazy_negative_keeps_reference_behavior():
    x = torch.tensor([[1.0, 0, 0], [-1.0, 0, 0]])
    ptr = torch._neg_view(torch.tensor([0, -2]))
    neg = torch._neg_view(x)
    assert torch.equal(flat.knn(neg, x, 1), flat.knn(-x, x, 1))
    assert torch.equal(flat.fps(neg, ptr=ptr, random_start=False), torch.tensor([0]))
