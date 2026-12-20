"""Check the explicit register-tiled kernel independently of default dispatch."""

import os

import pytest
import torch

from mps_pointops import knn
from mps_pointops.feature_knn import tiled_knn


MPS = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")


def _direct_cpu(query, ref, k):
    """Independent float32 terms and stable index ties, for small finite fixtures."""
    delta = ref[:, None] - query[:, :, None]
    score = delta[..., 0].square()
    for t in range(1, query.shape[-1]):
        score = score + delta[..., t].square()
    ids = torch.argsort(score, dim=-1, stable=True)[..., :k]
    return score.gather(-1, ids).sqrt(), ids


def test_rejects_unsupported_inputs_before_dispatch():
    x = torch.empty(1, 300, 64)
    with pytest.raises(ValueError, match="MPS"):
        tiled_knn(x, x, 20)
    for k in (-1, True, 0.5, 257):
        with pytest.raises(ValueError, match="integer"):
            tiled_knn(x, x, k)
    with pytest.raises(ValueError, match="integer"):
        tiled_knn(x, x[:, :3], 4)
    with pytest.raises(ValueError, match="D=64"):
        tiled_knn(x[:, :, :3], x[:, :, :3], 1)
    for bad in (x[0], x[:, :, :32], x.repeat(2, 1, 1)):
        with pytest.raises(ValueError, match="ref"):
            tiled_knn(x, bad, 10)


@MPS
@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("k", [1, 20, 32, 33, 65, 97, 129, 161, 193, 225, 256])
def test_tiled_matches_direct_and_cpu_across_pages(dim, k):
    rand = torch.Generator().manual_seed(396 + dim)
    # Partial final reference tile and query group, with ties across pages.
    query = torch.randn((2, 11, dim), generator=rand)
    ref = torch.randn((2, 263, dim), generator=rand)
    ref[:, [31, 32, 256, 262]] = query[:, :1]
    # Slice *after* transfer so the device views have nonzero storage offsets
    # and stride two in the last dimension.
    q = query.repeat_interleave(2, -1).to("mps")[..., 1::2]
    x = ref.repeat_interleave(2, -1).to("mps")[..., 1::2]
    assert not q.is_contiguous() and not x.is_contiguous()
    d, i = tiled_knn(q.requires_grad_(), x.requires_grad_(), k)
    assert not d.requires_grad and d.device == i.device == x.device
    assert d.shape == i.shape == (2, 11, k)
    assert d.dtype == torch.float32 and i.dtype == torch.int64
    direct_d, direct_i = knn(q, x, k)
    cpu_d, cpu_i = _direct_cpu(query, ref, k)
    torch.testing.assert_close(i.cpu(), direct_i.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(d.cpu(), direct_d.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(i.cpu(), cpu_i, rtol=0, atol=0)
    torch.testing.assert_close(d.cpu(), cpu_d, rtol=3e-6, atol=2e-6)


@MPS
@pytest.mark.parametrize("dim", [64, 128])
def test_tiled_scalar_aligned_contiguous_views(dim):
    # Scalar storage offsets survive contiguous() and do not align to float4.
    q = torch.arange(1 + 5 * dim, dtype=torch.float32, device="mps")[1:].view(1, 5, dim)
    x = torch.arange(3 + 49 * dim, dtype=torch.float32, device="mps")[3:].view(1, 49, dim)
    assert q.is_contiguous() and x.is_contiguous()
    assert q.storage_offset() == 1 and x.storage_offset() == 3
    d, i = tiled_knn(q, x, 17)
    cpu_d, cpu_i = _direct_cpu(q.cpu(), x.cpu(), 17)
    torch.testing.assert_close(i.cpu(), cpu_i, rtol=0, atol=0)
    torch.testing.assert_close(d.cpu(), cpu_d, rtol=3e-6, atol=2e-6)


@MPS
@pytest.mark.parametrize("dim", [64, 128])
def test_tiled_rejects_lazy_negative_views(dim):
    q = torch.ones(1, 1, dim, device="mps")
    x = torch.cat((q, -q), dim=1)
    # Negating only one input changes the nearest index from 0 to 1.
    # A contiguous view still exposes the original bytes to a Metal kernel.
    for query, ref in ((q._neg_view(), x), (q, x._neg_view())):
        assert query.is_contiguous() and ref.is_contiguous()
        with pytest.raises(TypeError, match="lazy negative bit"):
            tiled_knn(query, ref, 2)
    _, index = tiled_knn(-q, x, 2)
    assert index.cpu().tolist() == [[[1, 0]]]


@MPS
def test_tiled_equal_keys_across_cutoff_and_late_replacements():
    q = torch.zeros(1, 3, 64, device="mps")
    x = torch.zeros(1, 299, 64, device="mps")
    x[..., 0] = 1
    x[:, -3:, 0] = 0
    for k in (1, 20, 32, 33, 256):
        d, i = tiled_knn(q, x, k)
        assert i.cpu().tolist() == [[([296, 297, 298] + list(range(296)))[:k]] * 3]
        assert d.cpu().tolist() == [[([0] * 3 + [1] * 296)[:k]] * 3]


@MPS
def test_tiled_empty_shapes_singleton_and_dtype():
    x = torch.randn(2, 7, 128, device="mps")
    for batch, m, n, k in [(0, 1, 5, 2), (1, 0, 5, 1), (1, 2, 0, 0), (2, 1, 1, 1)]:
        d, i = tiled_knn(x[:batch, :m], x[:batch, :n], k)
        assert d.shape == i.shape == (batch, m, k)
        assert torch.count_nonzero(d.cpu()) == 0 and torch.count_nonzero(i.cpu()) == 0
    with pytest.raises(TypeError, match="float32"):
        tiled_knn(x, x.half(), 1)
    with pytest.raises(ValueError, match="MPS"):
        tiled_knn(x, x.cpu(), 1)


@MPS
@pytest.mark.skipif(os.getenv("PYTORCH_MPS_FAST_MATH", "0") != "0", reason="Safe Math only")
def test_tiled_nonfinite_candidates_leave_padding():
    q = torch.zeros(1, 2, 128, device="mps")
    x = torch.zeros(1, 5, 128, device="mps")
    x[0, :, 1] = torch.tensor([1., 1e30, 2., float("inf"), float("nan")], device="mps")
    q[0, 1, 127] = float("nan")
    d, i = tiled_knn(q, x, 5)
    assert i.cpu().tolist() == [[[0, 2, -1, -1, -1], [-1] * 5]]
    assert d.cpu().tolist() == [[[1., 2.] + [float("inf")] * 3, [float("inf")] * 5]]
