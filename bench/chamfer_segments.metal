#include <metal_stdlib>
using namespace metal;

// Fixed-map research probe. One SIMD group owns one destination's entire
// three-vector. Offsets and permutation entries are local to their batch.
kernel void chamfer_segment_sum(
    device const float *source [[buffer(0)]],
    device const long *order [[buffer(1)]],
    device const long *offsets [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant long& points [[buffer(4)]],
    constant long& batch [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    #pragma METAL fp math_mode(safe)
    const uint row = tid / 32;
    if (row >= uint(batch * points)) return;
    const uint cloud = row / uint(points);
    const uint start = cloud * uint(points);
    const uint begin = uint(offsets[row + cloud]);
    const uint end = uint(offsets[row + cloud + 1]);
    float3 sum = 0.0f;
    // No prefix subtraction. Large totals in earlier segments cannot
    // cancel contributions from this segment.
    for (uint i = begin + lane; i < end; i += 32) {
        const uint base = (start + uint(order[start + i])) * 3;
        sum += float3(source[base], source[base + 1], source[base + 2]);
    }
    const float x = simd_sum(sum.x);
    const float y = simd_sum(sum.y);
    const float z = simd_sum(sum.z);
    if (lane == 0) {
        output[3 * row] = x;
        output[3 * row + 1] = y;
        output[3 * row + 2] = z;
    }
}
