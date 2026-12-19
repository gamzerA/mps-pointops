#include <metal_stdlib>
using namespace metal;

// Rows are sorted by decreasing requested count. Offsets always address the
// original order. Local indices fit in uint, flat addresses use 64 bits.
struct Segment {
    long input_start;
    long length;
    long output_start;
    long count;
    long batch;
    long first_group;
    long end_group;
    long index_base;  // input_start for flat, zero for dense
};

struct Winner {
    float distance;
    uint index;
};

// Only thread zero consumes the result. All threads participate in the
// barrier, including those without valid candidates in a partial chunk.
inline Winner group_best(
    float best, uint index,
    threadgroup float* distances, threadgroup uint* indices,
    uint lane, uint sg, uint n_sg)
{
    float d = simd_max(best);
    uint i = simd_min(best == d ? index : UINT_MAX);
    if (lane == 0) {
        distances[sg] = d;
        indices[sg] = i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        d = lane < n_sg ? distances[lane] : -INFINITY;
        i = lane < n_sg ? indices[lane] : UINT_MAX;
        const float max_d = simd_max(d);
        i = simd_min(d == max_d ? i : UINT_MAX);
        d = max_d;
    }
    return Winner{d, i};
}

kernel void fps_segment_update(
    device const float* xyz       [[buffer(0)]],
    device const Segment* table   [[buffer(1)]],
    device const uint* owner      [[buffer(2)]],
    device const long* starts     [[buffer(3)]],
    device float* min_d2          [[buffer(4)]],
    device long* out              [[buffer(5)]],
    device float* partial_d2      [[buffer(6)]],
    device uint* partial_idx      [[buffer(7)]],
    constant long& step           [[buffer(8)]],
    constant long& chunk          [[buffer(9)]],
    constant long& skip_origin    [[buffer(10)]],
    uint gid [[threadgroup_position_in_grid]],
    uint T [[threads_per_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    #pragma clang fp contract(off)
    threadgroup float distances[32];
    threadgroup uint indices[32];
    const Segment s = table[owner[gid]];
    const uint part = gid - uint(s.first_group);
    const long center = step == 0 ? starts[s.batch] : out[s.output_start + step] - s.index_base;
    if (step == 0 && part == 0 && tid == 0) {
        out[s.output_start] = s.index_base + center;
    }
    if (s.count == 1) {
        return;
    }

    const uint first = part * uint(chunk);
    const uint length = min(uint(chunk), uint(s.length) - first);
    device const float* p = xyz + ulong(s.input_start) * 3;
    device float* md = min_d2 + s.input_start;
    const ulong offset = ulong(center) * 3;
    const float cx = p[offset];
    const float cy = p[offset + 1];
    const float cz = p[offset + 2];

    float best = -INFINITY;
    uint index = UINT_MAX;
    for (uint t = tid; t < length; t += T) {
        const uint j = first + t;
        const ulong k = ulong(j) * 3;
        const float x = p[k];
        const float y = p[k + 1];
        const float z = p[k + 2];
        if (skip_origin && ((x * x + y * y) + z * z) < 1e-3f) {
            continue;
        }
        const float dx = x - cx;
        const float dy = y - cy;
        const float dz = z - cz;
        const float d = (dx * dx + dy * dy) + dz * dz;
        const float m = step == 0 ? d : min(md[j], d);
        md[j] = m;
        if (m > best) {
            best = m;
            index = j;
        }
    }
    const Winner w = group_best(best, index, distances, indices, lane, sg, n_sg);
    if (tid == 0) {
        partial_d2[gid] = w.distance;
        partial_idx[gid] = w.index;
    }
}

// The previous dispatch completed on the same stream. Reduce only this
// segment's interval. No threadgroup barrier can synchronize distinct groups.
kernel void fps_segment_reduce(
    device const Segment* table    [[buffer(0)]],
    device const float* partial_d2 [[buffer(1)]],
    device const uint* partial_idx  [[buffer(2)]],
    device long* out               [[buffer(3)]],
    constant long& step            [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint T [[threads_per_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    threadgroup float distances[32];
    threadgroup uint indices[32];
    const Segment s = table[gid];
    float best = -INFINITY;
    uint index = UINT_MAX;
    for (uint p = uint(s.first_group) + tid; p < uint(s.end_group); p += T) {
        const float d = partial_d2[p];
        const uint j = partial_idx[p];
        if (d > best || (d == best && j < index)) {
            best = d;
            index = j;
        }
    }
    const Winner w = group_best(best, index, distances, indices, lane, sg, n_sg);
    if (tid == 0) {
        out[s.output_start + step + 1] = s.index_base + (w.index == UINT_MAX ? 0L : long(w.index));
    }
}
