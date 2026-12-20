"""Opt-in dense feature search on Apple GPUs. Default kNN routing is unchanged."""

from functools import cache
from importlib.resources import files

import torch
from torch import Tensor

from ._ball_query_mps import _check_simd_width


@cache
def _library(rows: int, pages: int):
    _check_simd_width()
    source = files(__package__).joinpath("kernels", "feature_knn_tiled.metal").read_text()
    # Specialize the register tile to avoid holding eight pages for common k <= 32.
    return torch.mps.compile_shader(f"#define ROWS {rows}\n#define PAGES {pages}\n" + source)


def tiled_knn(query: Tensor, ref: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """Experimental dense MPS kNN for float32 features of dimension 64 or 128.

    Return Euclidean distances and local int64 indices of shape (B, M, k),
    ordered by float32 squared distance then reference index. This forward-only
    path reads four features at a time without forming a pairwise cost matrix.
    The public mps_pointops.knn keeps its existing CPU and Metal kernels.
    """
    if query.ndim != 3 or query.shape[-1] not in (64, 128):
        raise ValueError("query must have shape (B, M, D) with D=64 or 128")
    batch, m, dim = query.shape
    if ref.ndim != 3 or ref.shape[0] != batch or ref.shape[-1] != dim:
        raise ValueError("ref must match the query batch size and feature dimension")
    n = ref.shape[1]
    if not isinstance(k, int) or isinstance(k, bool) or not 0 <= k <= min(n, 256):
        raise ValueError("k must be an integer in [0, min(N, 256)]")
    if query.device != ref.device or query.device.type != "mps":
        raise ValueError("tiled_knn requires query and ref on the same MPS device")
    if query.dtype != torch.float32 or ref.dtype != torch.float32:
        raise TypeError("tiled_knn requires float32 inputs")
    # Contiguous negative views can retain a lazy sign bit that raw Metal
    # buffer reads cannot see. Older MPS releases can also lose it on copy.
    if query.is_neg() or ref.is_neg():
        raise TypeError("tiled_knn requires inputs without a lazy negative bit")
    rows = 2 if k <= 32 else 1
    pages = (k + 31) // 32
    groups = (m + rows - 1) // rows
    if max(batch, n, groups * 32) >= 2**32:
        raise ValueError("tiled_knn exceeds the 32-bit Metal grid or reference limit")
    distances = torch.empty((batch, m, k), dtype=torch.float32, device=query.device)
    indices = torch.empty_like(distances, dtype=torch.long)
    if batch and m and k:
        _library(rows, pages).feature_knn_tiled(
            query.contiguous(), ref.contiguous(),
            distances, indices, m, n, k, dim,
            threads=(groups * 32, batch), group_size=(32, 1),
        )
    return distances, indices
