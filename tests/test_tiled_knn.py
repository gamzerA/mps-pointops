"""Bounded, opt-in dense large-k search. The default k<=256 path is unchanged."""

import pytest
import torch

from mps_pointops import knn, knn_tiled
from mps_pointops._tiled_knn import _plan


MPS = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")


def oracle(q, x, k):
    # Direct FP32 accumulation, then stable sort in original reference order.
    delta = q.cpu().detach()[:, :, None, :] - x.cpu().detach()[:, None, :, :]
    d2 = delta[..., 0].square() + delta[..., 1].square() + delta[..., 2].square()
    indices = d2.argsort(stable=True)[..., :k]
    return d2.gather(-1, indices).sqrt(), indices


def check(q, x, k):
    dist, idx = knn_tiled(q, x, k)
    assert dist.device.type == idx.device.type == "mps"
    assert not dist.requires_grad and not idx.requires_grad
    expected_dist, expected_idx = oracle(q, x, k)
    torch.testing.assert_close(idx.cpu(), expected_idx, rtol=0, atol=0)
    torch.testing.assert_close(dist.cpu(), expected_dist, rtol=1e-6, atol=0)


@pytest.mark.parametrize("k", [0, -1, 256, 1025, 257.0, True])
def test_width_limits(k):
    with pytest.raises(ValueError, match="257"):
        _plan(1, 1, 4096, k, 0)


def test_budget_checks_before_allocation():
    assert _plan(1, 1, 1_000_000, 1024, 0) == {
        "output_bytes": 12288, "tensor_workspace_bytes": 4, "threadgroup_bytes": 16384,
    }
    assert _plan(2, 1, 4096, 512, 2048)["tensor_workspace_bytes"] == 2052
    with pytest.raises(ValueError, match="min"):
        _plan(1, 1, 256, 257, 0)
    with pytest.raises(ValueError, match="128 MiB"):
        _plan(1, 16384, 1024, 1024, 0)
    with pytest.raises(ValueError, match="128 MiB"):
        _plan(1, 1, 1024, 257, 128 << 20)
    with pytest.raises(ValueError, match="1,000,000"):
        _plan(1, 1, 1_000_001, 257, 0)
    with pytest.raises(ValueError, match="pairs|B.M.N"):
        _plan(2, 9, 1_000_000, 257, 0)


def test_public_tiled_export():
    import mps_pointops

    assert "knn_tiled" in mps_pointops.__all__
    assert mps_pointops.knn_tiled is knn_tiled


def test_invalid_inputs_and_no_implicit_cpu():
    x = torch.zeros(1, 257, 3)
    with pytest.raises(ValueError, match="MPS"):
        knn_tiled(x, x, 257)
    with pytest.raises(ValueError, match="batch"):
        knn_tiled(x.expand(2, -1, -1), x, 257)
    with pytest.raises(TypeError, match="float32"):
        knn_tiled(x, x.half(), 257)
    with pytest.raises(ValueError, match="shape"):
        knn_tiled(x, x[..., :2], 257)


@MPS
@pytest.mark.parametrize("n,k", [
    (257, 257), (513, 512), (1024, 1024), (1025, 257),
    (2048, 512), (2069, 1024), (8193, 777),
])
def test_exact_ranks_across_tiles_and_batches(n, k):
    generator = torch.Generator().manual_seed(702 + n)
    q = (torch.randint(-128, 129, (2, 7, 3), generator=generator).float() / 16).to("mps")
    x = (torch.randint(-128, 129, (2, n, 3), generator=generator).float() / 16).to("mps")
    check(q.requires_grad_(), x.requires_grad_(), k)


@MPS
def test_ties_across_tiles_keep_lowest_indices():
    q = torch.zeros(1, 1, 3, device="mps")
    x = torch.ones(1, 3073, 3)
    x[:, ::3] = 0
    x = x.to("mps")
    for _ in range(3):
        check(q, x, 1024)


@MPS
@pytest.mark.parametrize("tile", [0, 1, 2])
def test_all_winners_in_one_tile(tile):
    x = torch.ones(1, 3072, 3)
    x[:, tile * 1024 : (tile + 1) * 1024] = 0
    check(torch.zeros(1, 2, 3, device="mps"), x.to("mps"), 1024)


@MPS
def test_views_and_empty_outputs():
    g = torch.Generator().manual_seed(603)
    x = torch.randn(2, 4100, 3, generator=g).to("mps")
    check(x[:, 1:5], x[:, 1::2], 512)
    check(x[:, :0], x, 257)
    check(x[:0], x[:0], 257)
    # Nonzero storage offsets without materializing a copy.
    check(x[1:, 1:3], x[1:, 3:], 257)


@MPS
@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf"), 2.0**61])
def test_input_domain_and_default_limit(invalid):
    q = torch.zeros(1, 1, 3, device="mps")
    x = torch.zeros(1, 257, 3, device="mps")
    with pytest.raises(ValueError, match="256"):
        knn(q, x, 257)
    with pytest.raises(ValueError, match="same MPS"):
        knn_tiled(q.cpu(), x, 257)
    x[0, -1, -1] = invalid
    with pytest.raises(ValueError, match="finite"):
        knn_tiled(q, x, 257)
    with pytest.raises(ValueError, match="finite"):
        knn_tiled(x, x.new_zeros(x.shape), 257)


@MPS
def test_extreme_valid_coordinates():
    q = torch.full((1, 1, 3), -(2.0**60), device="mps")
    x = torch.full((1, 1025, 3), 2.0**60, device="mps")
    check(q, x, 257)


@MPS
@pytest.mark.parametrize("k", [257, 512, 1024])
def test_public_prefix_and_tiled_order_with_cutoff_ties(k):
    # Every query sees >1024 equally good candidates across several tiles.
    # Put a better point in the final partial tile so it must displace a tie.
    q = torch.zeros(2, 2, 3, device="mps")
    x = torch.ones(2, 3073, 3)
    x[0, ::2, 0] = -1
    x[1, 1::2, 1] = -1
    x[:, -1] = 0
    x = x.to("mps")
    d, idx = knn_tiled(q, x, k)
    expected = torch.cat([torch.tensor([3072]), torch.arange(k - 1)])
    torch.testing.assert_close(idx.cpu(), expected.expand(2, 2, k), rtol=0, atol=0)
    prefix_d, prefix_idx = knn(q, x, 256)
    torch.testing.assert_close(idx[..., :256].cpu(), prefix_idx.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(d[..., :256].cpu(), prefix_d.cpu(), rtol=1e-6, atol=0)


@MPS
@pytest.mark.parametrize("k", [257, 512, 1024])
def test_tiled_pytorch3d_cpu_membership_and_equal_distance_order(k):
    # PyTorch3D may permute equal-distance entries in its final distance sort.
    # Use exactly representable squared distances, including ties at the cutoff.
    pytorch3d_ops = pytest.importorskip("pytorch3d.ops")
    generator = torch.Generator().manual_seed(120)
    q = torch.randint(-3, 4, (2, 3, 3), generator=generator).float()
    x = torch.randint(-4, 5, (2, 3073, 3), generator=generator).float()
    upstream = pytorch3d_ops.knn_points(q, x, K=k, return_sorted=True)
    dist, idx = knn_tiled(q.to("mps"), x.to("mps"), k)
    dist, idx = dist.cpu(), idx.cpu()
    expected_dist, expected_idx = oracle(q, x, k)
    torch.testing.assert_close(idx, expected_idx, rtol=0, atol=0)
    torch.testing.assert_close(dist, expected_dist, rtol=1e-6, atol=0)
    torch.testing.assert_close(idx.sort().values, upstream.idx.sort().values, rtol=0, atol=0)
    # Every ID at every rank must match the upstream squared distance exactly.
    selected = x[torch.arange(x.size(0))[:, None, None], idx]
    d2 = (selected - q[:, :, None, :]).square().sum(-1)
    torch.testing.assert_close(d2, upstream.dists, rtol=0, atol=0)
