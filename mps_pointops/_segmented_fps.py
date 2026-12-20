"""Opt-in segmented multi-threadgroup FPS for dense and flat MPS inputs."""

from __future__ import annotations

from typing import NamedTuple, Sequence

import torch
from torch import Tensor

from . import ops

_UINT_MAX = (1 << 32) - 1


class _Segment(NamedTuple):
    """The eight fields of Segment in fps_segmented.metal, all int64."""

    input_start: int
    length: int
    output_start: int
    count: int
    batch: int
    first_group: int
    end_group: int
    index_base: int


def _schedule(
    ptr: Sequence[int], out_ptr: Sequence[int], *, global_indices: bool,
) -> tuple[list[_Segment], list[int]]:
    """Pack nonempty clouds in decreasing sample count, retaining source offsets.

    Once a cloud finishes, its groups form a suffix that can be omitted from
    subsequent dispatches. A cloud requesting only the start needs one group.
    """
    batch = len(ptr) - 1
    if batch < 0 or len(out_ptr) != batch + 1 or ptr[0] != 0 or out_ptr[0] != 0:
        raise ValueError("expected matching zero-based ptr and out_ptr")
    rows = []
    owners = []
    counts = [out_ptr[b + 1] - out_ptr[b] for b in range(batch)]
    chunk = ops._FPS_MULTIGROUP_CHUNK
    group_limit = _UINT_MAX // ops._FPS_MULTIGROUP_GROUP_SIZE
    for b in sorted(range(batch), key=counts.__getitem__, reverse=True):
        length = ptr[b + 1] - ptr[b]
        count = counts[b]
        if not 0 <= length <= _UINT_MAX or count < 0 or (count and not length):
            raise ValueError("invalid cloud length or sample count for segmented FPS")
        if count == 0:
            continue
        groups = (length + chunk - 1) // chunk if count > 1 else 1
        first = len(owners)
        if first + groups > group_limit:
            raise ValueError("segmented FPS exceeds the Metal grid limit")
        owners.extend([len(rows)] * groups)
        rows.append(_Segment(
            ptr[b], length, out_ptr[b], count, b, first, first + groups,
            ptr[b] if global_indices else 0,
        ))
    return rows, owners


def segmented_fps(
    x: Tensor, ptr: Sequence[int], out_ptr: Sequence[int], starts: Tensor,
    *, global_indices: bool, skip_near_origin: bool,
) -> Tensor:
    """Both public callers provide validated, contiguous points and local starts.

    Reuse the host offsets already available to flat.fps or known from dense
    dimensions. Starts stay on the device, including randomly sampled starts.
    """
    if x.is_neg() or starts.is_neg():
        raise TypeError("segmented FPS tensors must not have the lazy negative bit set on MPS")
    rows, owners = _schedule(ptr, out_ptr, global_indices=global_indices)
    if ptr[-1] != len(x) or starts.shape != (len(ptr) - 1,):
        raise ValueError("segmented FPS inputs do not match ptr")
    out = torch.empty(out_ptr[-1], dtype=torch.long, device=x.device)
    if not rows:
        return out

    table = torch.tensor(rows, dtype=torch.long, device=x.device)
    owner = torch.tensor(owners, dtype=torch.int32, device=x.device)
    partial_d2 = x.new_empty(len(owners))
    partial_idx = torch.empty(len(owners), dtype=torch.int32, device=x.device)
    min_d2 = x.new_empty(len(x))
    group_size = ops._FPS_MULTIGROUP_GROUP_SIZE
    library = ops._library("fps_segmented")
    active = len(rows)
    # Step zero seeds the first output for every nonempty segment. Subsequent
    # steps use the index written by the preceding reduction on the same stream.
    for step in range(max(1, rows[0].count - 1)):
        groups = rows[active - 1].end_group
        library.fps_segment_update(
            x, table, owner, starts, min_d2, out, partial_d2, partial_idx,
            step, ops._FPS_MULTIGROUP_CHUNK, int(skip_near_origin),
            threads=groups * group_size, group_size=group_size,
        )
        # Single-sample segments need the initial write only.
        while active and rows[active - 1].count == 1:
            active -= 1
        if active:
            library.fps_segment_reduce(
                table, partial_d2, partial_idx, out, step,
                threads=active * group_size, group_size=group_size,
            )
        # Every remaining segment now has step + 2 outputs.
        while active and rows[active - 1].count == step + 2:
            active -= 1
    return out
