# Matched build and reuse measurements for spatial kNN

[bench_spatial_reuse.py](../bench/bench_spatial_reuse.py) measures the elapsed
time for a fresh index and R complete batches of kNN queries. It compares
explicit public `SpatialIndex` scan and Morton BVH with SciPy cKDTree using
`workers=1` and `workers=-1`. Automatic routing is outside this experiment.

## Reproduction

Use a clean checkout on Apple Silicon with PyTorch MPS, NumPy and SciPy.
Run each distribution in a separate process with a new output filename.
For a small check, add `--points 32768 --queries 128 --reuse 1 3 --repeats 1`.

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 PYTORCH_MPS_FAST_MATH=0 \
  python bench/bench_spatial_reuse.py --distribution uniform --output ../reuse-uniform.json
PYTORCH_ENABLE_MPS_FALLBACK=0 PYTORCH_MPS_FAST_MATH=0 \
  python bench/bench_spatial_reuse.py --distribution mixed --output ../reuse-mixed.json
```

Defaults are N=1,000,000, Q=4,096, k=16, R in {1, 3, 6, 7}, three repetitions
and seed 20261002. Configurable `--reuse` values must be unique in [1, 8]
and sum to at most 20. Each run accepts N in [32, 1,000,000], Q in [1, 4096],
k in [1, 32] and up to five repetitions.

## Fixture and timing contract

- The uniform cloud fills a cube of side 1,024. The mixed cloud places 90%
  of the references inside a central unit cube and the rest across the
  full background. Morton cell sizes are 16 and 1/64 respectively, with
  origin zero. Queries sample references. Half of each mixed query batch
  comes from the cluster, rounded down.
- All methods use identical float32 inputs resident on their respective
  devices. The first R batches of a deterministic sequence are shared
  across R values. The last generated batch is reserved for warm timing.
  The public MPS calls perform their native checks. SciPy's internal
  conversion to float64 is included. Transfer, shader compilation and
  correctness checks are excluded.
- Each backend gets one untimed build, query and warm query. In each trial
  the four methods run sequentially in rotating order. A single timed
  interval starts before construction and ends after all R outputs are
  available. The first BVH call constructs the tree lazily. A second timed
  interval measures one held-out batch on that same warm index. All outputs
  stay alive until after both timers stop. MPS synchronization brackets each
  interval with no additional waits inserted between the R calls.
- Each timed output is checked against an untimed MPS full scan. Both Metal
  methods must match its indices exactly. All distances require rtol=2e-6
  and atol=0. SciPy candidate distances are also recomputed in float64, and
  any CPU index differences are counted separately because precision and
  tie order can differ. Up to 16 rows across the query sequence receive an
  independent [direct float32 brute-force check](../bench/bench_spatial_1m.py).
- A report contains raw build-plus-R and warm batch samples, medians, trial
  order, source and input hashes and runtime details. The script checks the
  source before and after timing. Each result describes only the recorded
  fixture, device and repetition count. Use repeated paired measurements
  before selecting a new automatic routing threshold.

## Physical M5 Pro observations, 2026-12-19

[Uniform](../bench/results/2026-12-19-apple-m5-pro-spatial-reuse-uniform.json)
and [mixed](../bench/results/2026-12-19-apple-m5-pro-spatial-reuse-mixed.json)
used the defaults above on one Apple M5 Pro with 48 GiB, macOS 26.5.2,
Python 3.12.13, PyTorch 2.14.1, NumPy 2.5.5 and SciPy 1.18.1. A separate
[32,768-point smoke run](../bench/results/2026-12-19-apple-m5-pro-spatial-reuse-smoke.json)
used Q=128 and a single trial. All three record clean source
`80aedfe40cc4430f040118ea2459faa3f4e7d82e`.

Each cell gives **build plus R batches / one additional warm batch**, in
milliseconds. Both numbers are independently measured three-trial medians.

| Cloud | R | MPS scan | MPS BVH | cKDTree, 1 worker | cKDTree, workers=-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform | 1 | 72.232 / 71.683 | 38.942 / 35.694 | 305.049 / 16.794 | 290.147 / 3.291 |
| Uniform | 3 | 214.423 / 72.633 | 108.663 / 35.022 | 332.563 / 16.097 | 291.029 / 3.428 |
| Uniform | 6 | 433.646 / 72.195 | 217.983 / 34.418 | 386.607 / 16.722 | 307.986 / 3.149 |
| Uniform | 7 | 508.577 / 72.386 | 251.701 / 35.168 | 411.862 / 17.055 | 328.279 / 2.987 |
| Mixed | 1 | 71.327 / 70.960 | 69.299 / 65.524 | 277.541 / 17.101 | 274.962 / 2.538 |
| Mixed | 3 | 213.070 / 71.976 | 194.273 / 65.444 | 289.120 / 15.466 | 268.162 / 2.813 |
| Mixed | 6 | 425.836 / 69.413 | 378.607 / 65.662 | 365.276 / 15.855 | 288.465 / 2.563 |
| Mixed | 7 | 501.371 / 73.197 | 445.468 / 66.568 | 366.723 / 15.467 | 269.276 / 2.587 |

BVH had the lowest total median on the uniform runs. With the mixed cloud
it had the lowest total at R=1 and 3. Both CPU configurations had a lower
total median at R=6 and 7. A second run below fills R=4 and 5. The
smallest warm median in every row came from cKDTree with all workers.
The 2.03 ms difference between scan and BVH at mixed R=1 deserves more
repetitions before drawing any conclusion. These resident-input results
do not cover transfers, arbitrary distributions or other devices.

### Five-trial follow-up on the mixed cloud

The [follow-up](../bench/results/2026-12-19-apple-m5-pro-spatial-reuse-mixed-followup.json)
used clean commit `7b873f6ec109ff316dedcea94a4aa934be7d1b3d`. All measured
source hashes, reference coordinates and the first seven query hashes match
the first run. Changing the maximum R moves the warm batch from the eighth to
the seventh batch. Keep these medians separate from the three-trial results.

| R | MPS scan | MPS BVH | cKDTree, 1 worker | cKDTree, workers=-1 |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 214.030 / 70.927 | 194.980 / 59.426 | 305.914 / 17.825 | 277.818 / 2.394 |
| 4 | 285.074 / 70.334 | 254.829 / 59.266 | 306.269 / 15.638 | 260.611 / 2.432 |
| 5 | 359.273 / 71.938 | 321.379 / 60.017 | 346.010 / 16.397 | 274.522 / 2.587 |
| 6 | 427.396 / 72.150 | 384.676 / 59.341 | 340.664 / 15.627 | 266.204 / 2.655 |

The lowest build-inclusive median shifted from BVH to all-worker cKDTree
between R=4 and R=5. At R=4, BVH was faster in four of five paired trials.
The median gap was 5.782 ms (2.2% of the CPU median). At R=5, cKDTree was
faster in all five. The R=4 ordering varied across trials, so these results
alone cannot justify an automatic dispatch threshold. All MPS indices and
distances agreed. The CPU slot differences including the warm call (8, 16,
20 and 31) match the per-batch counts from the tie replay below.

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 PYTORCH_MPS_FAST_MATH=0 \
  python bench/bench_spatial_reuse.py --distribution mixed --reuse 3 4 5 6 \
  --repeats 5 --output ../reuse-mixed-followup.json
```

### Exact ties on the mixed cloud

MPS BVH matched all timed scan indices and distances. The uniform CPU
indices also matched. In the mixed run, CPU indices differed in 4, 10, 33
and 33 slots per trial at R=1, 3, 6 and 7 respectively, including the
held-out batch. Every distance passed the relative tolerance.

The [replay](../bench/results/2026-12-19-apple-m5-pro-spatial-reuse-mixed-ties.json)
at clean commit `f0904d668f5861b8815860353e48af4232d242a9` regenerated all
eight query batches and matched their recorded input hashes. Both SciPy
worker choices returned identical indices. Across the eight batches, 17
rows contained 33 differing slots. Each pair tied exactly in both direct
float32 and float64 squared distance. A full float32 brute-force ranking
of each affected row matched Metal's ascending original-index tie order.

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 PYTORCH_MPS_FAST_MATH=0 \
  python bench/probe_spatial_reuse_ties.py \
  --record bench/results/2026-12-19-apple-m5-pro-spatial-reuse-mixed.json \
  --output ../reuse-mixed-ties.json
```
