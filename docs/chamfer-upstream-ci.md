# PyTorch3D Chamfer MPS parity gate

The [dedicated CI workflow](../.github/workflows/chamfer-upstream-parity.yml)
executes the official PyTorch3D 0.7.9 CPU implementation at commit
`88e182f989c80836f4bd744e0d9cb1852762ce01` as an oracle. It builds the
CPU extension in a temporary checkout. The only source change is replacing the
two `-std=c++17` build flags in `setup.py` with `-std=c++20`, required by the
pinned PyTorch 2.14.1 headers. No PyTorch3D algorithm or kernel is copied into
this package or changed in the temporary checkout.

The same required job separately verifies [dense tiled kNN](knn-tiled.md#upstream-comparison)
on MPS against this CPU build. Its two reports use a separate artifact.
The seven Chamfer reports below retain their original schema and counts.

## Required matrices

The `PyTorch3D Chamfer MPS parity` job runs on pull requests and pushes to
`main`, and supports manual runs. It requires MPS and sets
`PYTORCH_ENABLE_MPS_FALLBACK=0`. Each target runs in a separate process.
All three matrices compare finite float32 fixtures for both L1 and squared
L2. Counts below are per process and include structure checks.

| Matrix | Targets | Cases | Checks | Additional coverage |
| --- | --- | ---: | ---: | --- |
| [3D](../tests/verify_upstream_chamfer.py) | MPS Safe, MPS Fast | 480 | 3,240 | Unequal lengths, padding, weights, reductions, both directions, exact ties and coincident-point subgradients |
| [D = 1, 2, 4](../tests/verify_upstream_chamfer_nd.py) | CPU, MPS Safe, MPS Fast | 384 | 3,360 | Valid nearest indices for random and tied points |
| [3D normals and Pointclouds](../tests/verify_upstream_chamfer_extended.py) | MPS Safe, MPS Fast | 252 | 3,720 | Both cosine modes, one-sided normals, tensor/object mixtures, selected empty clouds and normal-only gradients |

Shapes, gradient connectivity and explicitly checked indices must match
exactly. The elementwise rule for losses and first derivatives is
`abs(actual-reference) <= 2e-5 + 2e-4*abs(reference)`. Second derivatives,
CUDA parity, rounding-sensitive near ties and nonfinite valid coordinates
remain outside this gate.

The job uploads available case-by-case JSON even on failure. The
[report validator](../tools/validate_chamfer_ci.py) requires seven reports
from the tested checkout and pinned oracle. It checks the target, math
mode, tolerances, unique case counts, check counts and individual results.
For a PR, the tested checkout can be GitHub's temporary merge commit. A
release should use the successful check on its exact `main` commit.

## Evidence by revision

At [`3e07a08`](https://github.com/gamzerA/mps-pointops/actions/runs/37089064877/job/111105310914),
the 3D and variable-dimension matrices passed on all five targets listed
for those rows. That hosted run predates the two extended checks.
The [physical M1 archive](evidence/chamfer-v090-m1-upstream/README.md)
records a separate direct comparison at clean development commit
`ef07a933`. MPS Safe and Fast each passed 480 base and 252 extended cases
with zero failed checks or elements. See also the [M5 Pro extended results](chamfer-normals-pointclouds-v0.9-prototype.md)
and the [variable-dimension study](chamfer-variable-dim-prototype.md).

### Historical squared-L2 baseline

The earlier squared-L2 workflow passed on [GitHub Actions run 36899829775](https://github.com/gamzerA/mps-pointops/actions/runs/36899829775)
for PR #52. The archived [Safe](results/2026-10-02-hosted-chamfer-upstream-safe.json)
and [Fast](results/2026-10-02-hosted-chamfer-upstream-fast.json) JSON each report
160 cases, 1,080 checked output or gradient tensors, zero failed elements,
zero failed tensors, and maximum absolute error `9.5367431640625e-7`.
Both used macOS 26.6.2, Python 3.12.10, PyTorch 2.14.1, an available MPS
device, and fallback disabled. The JSON's `port.commit` value
`a88a26fec7883d9e77e65d2f0958d7e8f9ca800e` is GitHub's temporary PR
merge commit for that run, while the source PR head was `a4091e8`; the files
also record hashes of the checked package kernel, wrapper, and verifier.
The artifact is `chamfer-upstream-parity-36899829775` (ID 11182240265).
SHA-256: Safe `b37c098ef7224ec2a5bd5e24bd5b376cd733ce56fe1e59dbf679ca8a461466a3`,
Fast `9ad69bd9aebad05fd13a24a5c8a25ef2af78474460cf0d70aa3959f2a4e3564b`.

The [initial M5 Pro comparison](chamfer-upstream-parity-0.5.0.md) documents
the corresponding local squared-L2 fixtures.
