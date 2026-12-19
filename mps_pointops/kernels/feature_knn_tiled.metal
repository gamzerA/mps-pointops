#include <metal_stdlib>
using namespace metal;

// One SIMD group computes ROWS queries against a 32-reference tile. Slot
// 32*p + lane lives in page p of that lane. Empty slots sort after finite keys.
struct Candidate {
    float d;
    uint i;
};

static inline bool earlier(Candidate a, Candidate b) {
    return a.d < b.d || (a.d == b.d && a.i < b.i);
}

static inline Candidate shuffle_key(Candidate a, ushort src) {
    return {simd_shuffle(a.d, src), simd_shuffle(a.i, src)};
}

// Merge a bitonic sequence in one 32-lane page (or a sub-page of size 2*step).
static inline Candidate merge_page(Candidate a, uint lane, uint step, bool ascending) {
    for (; step > 0; step >>= 1) {
        const Candidate peer = shuffle_key(a, ushort(lane ^ step));
        const bool keep_low = ((lane & step) == 0) == ascending;
        if (earlier(peer, a) == keep_low) a = peer;
    }
    return a;
}

static inline void insert_tile(thread Candidate* best, Candidate item, uint lane, uint k) {
    const Candidate limit = shuffle_key(best[PAGES - 1], ushort((k - 1) % 32));
    if (!simd_any(earlier(item, limit))) return;

    // Bitonic sort the incoming page in descending order.
    for (uint size = 2; size <= 32; size <<= 1) {
        item = merge_page(item, lane, size / 2, (lane & size) != 0);
    }
    // Each ascending page and the descending carry form a bitonic pair.
    // Keep the lower 32 keys and pass the upper 32 on to the next page.
    for (uint p = 0; p < PAGES; ++p) {
        const Candidate old = best[p];
        const bool take = earlier(item, old);
        best[p] = merge_page(take ? item : old, lane, 16, true);
        if (p + 1 < PAGES) item = merge_page(take ? old : item, lane, 16, false);
    }
}

kernel void feature_knn_tiled(
    device const packed_float4* query [[buffer(0)]],
    device const packed_float4* ref [[buffer(1)]],
    device float* out_dist [[buffer(2)]],
    device long* out_idx [[buffer(3)]],
    constant long& M [[buffer(4)]],
    constant long& N [[buffer(5)]],
    constant long& K [[buffer(6)]],
    constant long& D [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    #pragma clang fp contract(off)
    const uint q0 = group.x * ROWS;
    const ulong batch = group.y;
    const uint rows = min(uint(ROWS), uint(M) - q0);
    const uint vectors = uint(D) / 4;
    const uint n = uint(N);
    const uint k = uint(K);
    device const packed_float4* q = query + (batch * ulong(M) + q0) * vectors;
    device const packed_float4* x = ref + batch * vectors * n;
    const Candidate empty = {INFINITY, UINT_MAX};
    Candidate best[ROWS][PAGES];
    for (uint r = 0; r < ROWS; ++r) {
        for (uint p = 0; p < PAGES; ++p) best[r][p] = empty;
    }
    const uint tiles = (n - 1) / 32 + 1;
    for (uint tile = 0; tile < tiles; ++tile) {
        const uint j = tile * 32 + lane;
        float d[ROWS] = {};
        if (j < n) {
            // packed_float4 keeps scalar alignment for offset views. Each load
            // feeds all rows with the baseline's dimension order, no dot().
            device const packed_float4* point = x + ulong(j) * vectors;
            for (uint t = 0; t < vectors; ++t) {
                const float4 value = float4(point[t]);
                for (uint r = 0; r < ROWS; ++r) {
                    if (r < rows) {
                        const float4 delta = value - float4(q[r * vectors + t]);
                        const float4 term = delta * delta;
                        d[r] = d[r] + term.x;
                        d[r] = d[r] + term.y;
                        d[r] = d[r] + term.z;
                        d[r] = d[r] + term.w;
                    }
                }
            }
        }
        // All lanes participate, even when the last reference tile is short.
        for (uint r = 0; r < ROWS; ++r) {
            if (r < rows) {
                const Candidate item = {d[r], j};
                insert_tile(best[r], j < n && isfinite(d[r]) ? item : empty, lane, k);
            }
        }
    }
    for (uint r = 0; r < ROWS; ++r) {
        if (r >= rows) continue;
        const ulong row = (batch * ulong(M) + q0 + r) * k;
        for (uint p = 0; p < PAGES; ++p) {
            const uint slot = p * 32 + lane;
            if (slot >= k) break;
            const Candidate a = best[r][p];
            out_dist[row + slot] = sqrt(a.d);
            out_idx[row + slot] = a.i == UINT_MAX ? -1 : long(a.i);
        }
    }
}
