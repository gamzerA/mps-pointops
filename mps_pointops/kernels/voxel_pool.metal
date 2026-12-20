#include <metal_stdlib>
using namespace metal;

// The stable CSR point order gives each output scalar one writer. Position
// and feature channels share this dispatch, without float atomics or an
// intermediate (N, D + C) tensor.
kernel void voxel_pool_f32(
    device const float* pos [[buffer(0)]],
    device const float* features [[buffer(1)]],
    device const long* point_order [[buffer(2)]],
    device const long* ptr [[buffer(3)]],
    device float* out_pos [[buffer(4)]],
    device float* out_features [[buffer(5)]],
    constant long& voxel_count [[buffer(6)]],
    constant long& dimensions [[buffer(7)]],
    constant long& channels [[buffer(8)]],
    constant int& mean_features [[buffer(9)]],
    uint thread_id [[thread_position_in_grid]])
{
    #pragma METAL fp math_mode(safe)
    const ulong width = ulong(dimensions + channels);
    const ulong output = ulong(thread_id);
    if (output >= ulong(voxel_count) * width) return;
    const ulong row = output / width;
    const ulong column = output % width;
    const bool position = column < ulong(dimensions);
    const ulong source_stride = position ? ulong(dimensions) : ulong(channels);
    const ulong source_column = position ? column : column - ulong(dimensions);
    device const float* source = position ? pos : features;

    // Preserve four levels of lost low-order terms for this CSR scalar.
    // The last register collects the remaining residuals in float32.
    float partial[5] = {};
    const long begin = ptr[row];
    const long end = ptr[row + 1];
    for (long offset = begin; offset < end; ++offset) {
        const ulong point = ulong(point_order[offset]);
        float carry = source[point * source_stride + source_column];
        for (uint level = 0; level < 4; ++level) {
            const float a = partial[level];
            const float s = a + carry;
            partial[level] = s;
            carry = fabs(a) >= fabs(carry)
                ? (a - s) + carry : (carry - s) + a;
            if (carry == 0.0f) break;
        }
        partial[4] += carry;
    }
    // Fold the leading components first. Keep the roundoff from this
    // final fold so cancellation can expose the smaller trailing terms.
    float total = partial[0];
    float error = 0.0f;
    for (uint level = 1; level <= 4; ++level) {
        const float term = partial[level];
        const float next = total + term;
        error += fabs(total) >= fabs(term)
            ? (total - next) + term : (term - next) + total;
        total = next;
    }
    total += error;
    if (position || mean_features != 0) total /= float(end - begin);
    if (position) out_pos[row * ulong(dimensions) + column] = total;
    else out_features[row * ulong(channels) + source_column] = total;
}
