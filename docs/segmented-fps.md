# Experimental batched multi-threadgroup FPS

Use `strategy="multigroup"` to split large clouds into independent 4,096-point
chunks. The default `auto` keeps one group per cloud for every flat call and
every dense batch with more than one cloud. The established single-cloud
dense policy is unchanged. `strategy="single"` gives the baseline for both
APIs. CPU inputs use the PyTorch reference for all three strategies.

```python
import torch
from mps_pointops import flat, furthest_point_sample

x = torch.randn(81_000, 3, device="mps")
idx = flat.fps(x, ptr=[0, 1000, 1000, 81000], ratio=1/512,
               random_start=False, strategy="multigroup")
# Two global indices in [0, 1000), then 157 in [1000, 81000).
xyz = torch.randn(2, 80_000, 3, device="mps")
local = furthest_point_sample(xyz, 128, start_idx=17, strategy="multigroup")
```

## Execution and correctness

- Flat calls reuse the offsets read by the public wrapper. Dense calls
  derive offsets from the tensor shape. Counts, start selection and original
  input order follow the existing APIs. A cloud with zero requested samples
  receives no group. A cloud requesting just one gets its start on step zero.
- [The schedule](../mps_pointops/_segmented_fps.py) sorts metadata by
  decreasing sample count. Coordinates and output slices stay in place.
  Each cloud owns a disjoint interval of partial maxima. Completed clouds
  form a suffix of both grids, so shrinking the dispatch sizes removes them
  without device readback between sampling steps.
- In [the shader](../mps_pointops/kernels/fps_segmented.metal) a group of
  256 threads updates the running minimum squared distances for one chunk.
  The second dispatch uses one group per active cloud to select the largest
  partial distance. Both reductions prefer the smallest local index on ties.
  This also preserves repeated index zero after exhaustion, and the dense
  origin filter falls back to index zero if every point was skipped.
- Flat outputs add the input offset to each local winner. Dense outputs
  retain local indices. All outputs are int64. Cloud sizes must fit in
  uint32 and the update grid must fit in `2**32 - 1` threads. The Metal
  path requires float32 coordinates and a 32-lane SIMD group.
- For N total points, G update groups and A nonempty output segments, GPU
  scratch for minimum distances, group owners, partial pairs and segment
  metadata occupies `4*N + 12*G + 64*A` logical bytes. This excludes
  input conversion, output and start tensors, allocator overhead and host
  scheduling data. Group and segment lists are built once per public call.
  Each additional sample requires two dispatches. Small clouds can be
  sensitive to that cost. No automatic threshold is proposed.

## Reproduction

[Regression tests](../tests/test_segmented_fps.py) include a 1,000 / 80,000
pair, empty clouds, uneven counts, ties across chunks, a nonzero start,
random starts and shrinking dispatch grids. Run in separate processes with
fallback disabled.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
for mode in 0 1; do
    PYTORCH_MPS_FAST_MATH=$mode python -m pytest -q tests/test_segmented_fps.py tests/test_fps.py tests/test_flat.py tests/test_flat_ragged_mps.py tests/test_compat.py
    PYTORCH_MPS_FAST_MATH=$mode python bench/bench_segmented_fps.py --output "../segmented-fps-$mode.json"
done
```

The [benchmark](../bench/bench_segmented_fps.py) requires a clean source
checkout and a new output path. It alternates full synchronized public calls
with resident inputs, including schedule construction, both dispatches for
each new sample and output allocation. Setup, shader compilation, transfer
of input points and the exact result comparison are outside the timer.
It records raw timings, the measured commit, source tree and file digests,
input and output hashes, and environment. Compare workloads separately.
No device-wide performance policy follows from a single benchmark run.

## Physical M5 Pro study, December 19, 2026

[Safe](../bench/results/2026-12-19-fps-segmented-ee0114a/safe.json)
and [Fast](../bench/results/2026-12-19-fps-segmented-ee0114a/fast.json)
ran on torch 2.14.1 with fallback disabled, clean commit
`ee0114a6ad0ffb008c8f27d4adc11aed5b59884f`. The table gives synchronized
median times in ms for single / multigroup with resident inputs, alternating
call order, two warmups and eight timed pairs. Indices matched for every
pair. The fixtures use synthetic integer coordinates stored as float32.

| API | Cloud sizes | Total samples | Safe (ms) | Fast (ms) |
| --- | --- | ---: | ---: | ---: |
| flat | 4096, 4096 | 128 | 1.441 / 2.397 | 1.374 / 1.751 |
| flat | 1000, 80000 | 159 | 5.486 / 3.355 | 5.069 / 2.799 |
| flat | 0, 500000, 1024, 0, 8192 | 498 | 113.967 / 18.953 | 114.980 / 18.987 |
| flat | 250000, 250000 | 490 | 29.807 / 10.226 | 29.327 / 10.128 |
| dense | 4096, 4096 | 128 | 0.232 / 1.126 | 0.226 / 1.145 |
| dense | 250000, 250000 | 512 | 27.135 / 9.741 | 27.062 / 9.954 |

The two 4,096-point clouds favored single-group execution in both APIs.
Larger fixtures favored splitting. The measured change depends on both cloud
length and sample count. Keep automatic routing unchanged until more input
distributions and hardware are tested.
