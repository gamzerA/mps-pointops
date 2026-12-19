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
