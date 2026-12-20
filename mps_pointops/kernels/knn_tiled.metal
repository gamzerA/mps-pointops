#include <metal_stdlib>
using namespace metal;

// For nonnegative squared distances, unsigned float32 bit order is numeric
// order. Carry the reference index through every comparator, including ties.
constant constexpr uint TILE = 1024;
constant constexpr uint THREADS = 256;

static inline bool precedes(uint2 a, uint2 b) {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}

// Each thread owns disjoint pairs in one layer of a bitonic sorting network.
// A barrier between layers is required even for neighboring elements.
static inline void merge_runs(threadgroup uint2* keys, uint width, uint tid) {
    for (uint gap = width / 2; gap; gap >>= 1) {
        for (uint t = tid; t < TILE / 2; t += THREADS) {
            const uint i = 2 * t - (t & (gap - 1));
            const uint j = i + gap;
            const uint2 a = keys[i], b = keys[j];
            const bool descending = (i & width) != 0;
            const bool exchange = descending ? precedes(a, b) : precedes(b, a);
            keys[i] = exchange ? b : a;
            keys[j] = exchange ? a : b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Check the input domain once per coordinate, even when fast math is on.
// Magnitude bits above 2^60 also catch both infinities and every NaN.
kernel void check_tiled_xyz(
    device const float* query [[buffer(0)]],
    device const float* ref [[buffer(1)]],
    device atomic_uint* invalid [[buffer(2)]],
    constant long& query_count [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    const uint q = uint(query_count);
    const float x = i < q ? query[i] : ref[i - q];
    if ((as_type<uint>(x) & 0x7fffffffu) > 0x5d800000u) {
        atomic_store_explicit(invalid, 1u, memory_order_relaxed);
    }
}

kernel void knn_tiled(
    device const float* query [[buffer(0)]],
    device const float* ref [[buffer(1)]],
    device float* dist [[buffer(2)]],
    device long* idx [[buffer(3)]],
    constant long& M [[buffer(4)]],
    constant long& N [[buffer(5)]],
    constant long& K [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    #pragma clang fp contract(off)
    threadgroup uint2 best[TILE];
    threadgroup uint2 tile[TILE];
    const uint row = group.y * uint(M) + group.x;
    device const float* q = query + 3 * row;
    device const float* x = ref + 3 * group.y * uint(N);
    const float qx = q[0], qy = q[1], qz = q[2];
    for (uint base = 0; base < uint(N); base += TILE) {
        threadgroup uint2* keys = base == 0 ? best : tile;
        for (uint s = tid; s < TILE; s += THREADS) {
            const uint j = base + s;
            uint2 pair = uint2(UINT_MAX);
            if (j < uint(N)) {
                const float dx = x[3 * j] - qx;
                const float dy = x[3 * j + 1] - qy;
                const float dz = x[3 * j + 2] - qz;
                float d = dx * dx;
                d = d + dy * dy;
                d = d + dz * dz;
                pair = uint2(as_type<uint>(d), j);
            }
            keys[s] = pair;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint width = 2; width <= TILE; width <<= 1) {
            merge_runs(keys, width, tid);
        }
        if (base != 0) {
            // Ascending best and reversed tile form a bitonic sequence.
            // The lower half contains all 1024 best candidates after this
            // split, even if every winning candidate came from one tile.
            for (uint s = tid; s < TILE; s += THREADS) {
                const uint2 other = tile[TILE - 1 - s];
                if (precedes(other, best[s])) {
                    best[s] = other;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            merge_runs(best, TILE, tid);
        }
    }
    for (uint s = tid; s < uint(K); s += THREADS) {
        const uint offset = row * uint(K) + s;
        dist[offset] = sqrt(as_type<float>(best[s].x));
        idx[offset] = long(best[s].y);
    }
}
