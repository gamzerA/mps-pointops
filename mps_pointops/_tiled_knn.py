"""Opt-in dense XYZ kNN for 257..1024 neighbors on MPS."""

from __future__ import annotations

import torch
from torch import Tensor

from .ops import _library


_THREADS = 256
_MAX_K = 1024
_MAX_PAIRS = 1 << 24
_MAX_BYTES = 128 << 20


def _plan(b: int, m: int, n: int, k: int, copy_bytes: int) -> dict[str, int]:
    if isinstance(k, bool) or not isinstance(k, int) or not 257 <= k <= min(n, _MAX_K):
        raise ValueError("tiled kNN requires integer 257 <= k <= min(N, 1024)")
    if n > 1_000_000 or b * m * n > _MAX_PAIRS:
        raise ValueError("tiled kNN requires N <= 1,000,000 and B*M*N <= 2**24")
    # For nonempty outputs the pair limit also bounds every 32-bit shader
    # offset, including the combined scalar coordinate count in validation.
    output = b * m * k * 12
    scratch = copy_bytes + 4 if output else 0
    if output + scratch > _MAX_BYTES:
        raise ValueError("tiled kNN output and tensor workspace exceed 128 MiB")
    return {
        "output_bytes": output,
        "tensor_workspace_bytes": scratch,
        "threadgroup_bytes": 2 * _MAX_K * 8 if output else 0,
    }


@torch.no_grad()
def knn_tiled(query: Tensor, ref: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """Return Euclidean distances and batch-local indices sorted by (d², index).

    Experimental MPS-only float32 path for (B, M, 3) queries and (B, N, 3)
    references. Requires finite coordinates of magnitude <= 2**60. Selection
    is forward-only. See docs/knn-tiled.md for the work and allocation limits.
    """
    for name, tensor in (("query", query), ("ref", ref)):
        if not isinstance(tensor, Tensor) or tensor.ndim != 3 or tensor.shape[-1] != 3:
            raise ValueError(f"{name} must have shape (B, points, 3)")
        if tensor.dtype != torch.float32 or tensor.layout != torch.strided or tensor.is_neg():
            raise TypeError(f"{name} must be strided float32 without a lazy negative bit")
    if query.shape[0] != ref.shape[0]:
        raise ValueError("query and ref batch sizes must match")
    if query.device.type != "mps" or ref.device != query.device:
        raise ValueError("query and ref must be on the same MPS device")
    b, m, _ = query.shape
    n = ref.shape[1]
    copies = sum(t.numel() * t.element_size() for t in (query, ref) if not t.is_contiguous())
    _plan(b, m, n, k, copies)
    if b == 0 or m == 0:
        return (query.new_empty((b, m, k)), query.new_empty((b, m, k), dtype=torch.int64))
    query, ref = query.contiguous(), ref.contiguous()
    _check_coordinates(query, ref)
    return _search_checked(query, ref, k)


def _check_coordinates(query: Tensor, ref: Tensor) -> None:
    """Validate the contiguous XYZ buffers before any dense or ragged search."""
    lib = _library("knn_tiled")
    invalid = torch.zeros(1, dtype=torch.int32, device=query.device)
    lib.check_tiled_xyz(query, ref, invalid, query.numel(), threads=query.numel() + ref.numel())
    if invalid.item():
        raise ValueError("tiled kNN requires finite coordinates of magnitude <= 2**60")


def _search_checked(query: Tensor, ref: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """Launch a nonempty contiguous batch after shape, work and domain checks."""
    b, m, _ = query.shape
    n = ref.shape[1]
    dist = torch.empty((b, m, k), device=query.device, dtype=torch.float32)
    idx = torch.empty((b, m, k), device=query.device, dtype=torch.int64)
    _library("knn_tiled").knn_tiled(
        query, ref, dist, idx, m, n, k,
        threads=(_THREADS * m, b), group_size=(_THREADS, 1),
    )
    return dist, idx
