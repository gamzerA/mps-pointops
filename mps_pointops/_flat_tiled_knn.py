"""Bounded, opt-in XYZ kNN on ragged MPS batches."""

from __future__ import annotations

from collections import defaultdict

import torch
from torch import Tensor

from . import _tiled_knn, flat, ops

MAX_BATCHES = 4096
_MAX_POINTS = 1_000_000


def check_arguments(x: Tensor, y: Tensor, k: int, cosine: bool, num_workers: int) -> None:
    flat._search_inputs(x, y)
    flat._nonnegative_int(k, "k")
    flat._nonnegative_int(num_workers, "num_workers")
    if cosine:
        raise NotImplementedError("cosine kNN is not supported")
    if x.device.type != "mps":
        raise ValueError("tiled flat kNN requires MPS inputs")
    if x.dtype != torch.float32 or any(t.layout != torch.strided or t.is_neg() for t in (x, y)):
        raise TypeError("x and y must be strided float32 without a lazy negative bit")
    if max(len(x), len(y)) > _MAX_POINTS:
        raise ValueError("tiled flat kNN requires at most 1,000,000 points per input")


def _schedule(
    px: list[int], py: list[int], k: int,
) -> dict[tuple[int, int, int], list[int]]:
    """Check aggregate costs before packing coordinates or launching a search."""
    buckets = defaultdict(list)
    pairs = edges = 0
    for i in range(len(px) - 1):
        n, m = px[i + 1] - px[i], py[i + 1] - py[i]
        if min(n, m) < 0:
            raise ValueError("CSR pointers must be nondecreasing")
        width = min(k, n)
        if not m or not width:
            continue
        if width > _tiled_knn._MAX_K:
            raise ValueError("effective k must be at most 1024 in each queried cloud")
        buckets[n, m, width].append(i)
        pairs += n * m
        edges += m * width

    if pairs > _tiled_knn._MAX_PAIRS:
        raise ValueError("tiled flat kNN requires at most 2**24 total query-reference pairs")
    # Allow 24 bytes/point for validation and 24 for contiguous and packed
    # XYZ. Include CSR metadata, local outputs (12/edge), query ranges and
    # expansion (16), rebasing (8), edge stacks (16) and concatenation (16).
    budget = 48 * (px[-1] + py[-1]) + 128 * len(px) + 1024 + 72 * edges
    if budget > _tiled_knn._MAX_BYTES:
        raise ValueError("tiled flat kNN output and tensor workspace exceed 128 MiB")
    return dict(buckets)


def _pack(points: Tensor, ptr: list[int], ids: list[int]) -> Tensor:
    """Keep singleton shapes and adjacent equal clouds as contiguous views."""
    first, last = ids[0], ids[-1]
    if last - first + 1 == len(ids):
        return points[ptr[first]:ptr[last + 1]].view(len(ids), -1, 3)
    return torch.stack([points[ptr[i]:ptr[i + 1]] for i in ids])


@torch.no_grad()
def search(x: Tensor, y: Tensor, ptr_x: Tensor, ptr_y: Tensor, k: int) -> Tensor:
    """Produce global edges for validated flat inputs and untrusted CSR offsets."""
    for ptr in (ptr_x, ptr_y):
        if not isinstance(ptr, Tensor) or ptr.layout != torch.strided or ptr.is_neg():
            raise TypeError("expected strided CSR pointers without a lazy negative bit")
        if ptr.device != x.device or ptr.dtype != torch.int64:
            raise ValueError("expected int64 CSR pointers on the same MPS device")
        if ptr.ndim != 1 or not ptr.numel() or ptr.shape != ptr_x.shape:
            raise ValueError("ptr_x and ptr_y must have the same nonempty 1-D shape")
        if ptr.numel() > MAX_BATCHES + 1:
            raise ValueError(f"tiled kNN supports at most {MAX_BATCHES} batch slots")

    px, py = torch.stack((ptr_x, ptr_y)).cpu().tolist()
    if px[0] or py[0] or px[-1] != len(x) or py[-1] != len(y):
        raise ValueError("CSR pointers must start at 0 and end at the input lengths")
    groups = _schedule(px, py, k)
    if not groups:
        return x.new_empty((2, 0), dtype=torch.long)

    x, y = x.contiguous(), y.contiguous()
    _tiled_knn._check_coordinates(y, x)
    # Bucket order can differ from input order. Reassemble by original cloud ID.
    edges: dict[int, Tensor] = {}
    for (_, _, width), ids in groups.items():
        refs, queries = _pack(x, px, ids), _pack(y, py, ids)
        fn = ops.knn if width <= flat._MPS_KNN_MAX_K else _tiled_knn._search_checked
        _, local = fn(queries, refs, width)
        for slot, i in enumerate(ids):
            rows = torch.arange(py[i], py[i + 1], dtype=torch.long, device=x.device)
            edges[i] = torch.stack((
                rows[:, None].expand(-1, width).reshape(-1),
                local[slot].reshape(-1) + px[i],
            ))
    return torch.cat([edges[i] for i in sorted(edges)], dim=1)
