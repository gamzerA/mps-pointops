"""Replay 200 one-voxel cancellations against the v1.1.0 and checkout shaders.

Use a clean Git checkout with the original commit available, one process
per math mode. This checks public API outputs and gradients without timing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mps_pointops import voxel  # noqa: E402

BASE = "b3660ebb422ec672e8105755cf69fb5fdf08d650"
SHADER = "mps_pointops/kernels/voxel_pool.metal"
BASE_SHA256 = "931aedc8cdf12fe17be82f60a005c9d6b8993661889d715154576e0ae73316e6"
REPEATS = (1, 31, 32, 33, 341, 342, 1024, 4096, 8192, 32768)
AMPLITUDES = (1e4, 1e6, 1e8, 1e10)
RTOL, ATOL = 1e-4, 1e-5


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source():
    paths = [Path(__file__).resolve(), ROOT / SHADER, ROOT / "mps_pointops/voxel.py"]
    if git("status", "--porcelain"):
        raise RuntimeError("use a clean checkout")
    return {
        "commit": git("rev-parse", "HEAD").decode().strip(),
        "tree": git("rev-parse", "HEAD^{tree}").decode().strip(),
        "sha256": {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in paths},
        "baseline_commit": BASE,
        "baseline_shader_sha256": BASE_SHA256,
    }


def permutations(n, amplitude):
    base = torch.tensor([amplitude, -amplitude, 0.1], dtype=torch.float32)
    perm = torch.randperm(3 * n, generator=torch.Generator().manual_seed(86 + n))
    yield "triplet", base.repeat(n)
    yield "interleaved", base[[0, 2, 1]].repeat(n)
    yield "blocks", base.repeat_interleave(n)
    yield "sandwich", base[[0, 2, 1]].repeat_interleave(n)
    yield "shuffled", base.repeat(n)[perm]


def run(values, reduction):
    features = values[:, None].to("mps").requires_grad_()
    pos = torch.full_like(features, 0.25, requires_grad=True)
    out = voxel.voxel_downsample(pos, 1.0, features=features,
                                 feature_reduce=reduction, pool_backend="fused_csr")
    if out.features is None or out.features.shape != (1, 1) or out.pos.item() != 0.25:
        raise AssertionError("invalid voxel output")
    gp, gf = torch.autograd.grad(out.pos.sum() + out.features.sum(), (pos, features))
    scale = values.numel() if reduction == "mean" else 1
    torch.testing.assert_close(gp.cpu().flatten(), torch.full_like(values, 1 / values.numel()),
                               rtol=1e-6, atol=0)
    torch.testing.assert_close(gf.cpu().flatten(), torch.full_like(values, 1 / scale),
                               rtol=1e-6, atol=0)
    return out.features.item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(ROOT):
        parser.error("choose a new output outside the checkout")
    mode = os.getenv("PYTORCH_MPS_FAST_MATH")
    if mode not in ("0", "1") or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        parser.error("set Fast Math to 0 or 1 and disable MPS fallback")
    if not torch.backends.mps.is_available():
        parser.error("MPS is required")
    torch.set_num_threads(1)
    stamp = source()
    old = git("show", f"{BASE}:{SHADER}")
    if digest(old) != BASE_SHA256:
        raise RuntimeError("unexpected v1.1.0 Metal source")
    original = torch.mps.compile_shader(old.decode())
    results = {}
    for reduction in ("sum", "mean"):
        inputs = hashlib.sha256()
        outputs = {"v1.1.0": [], "checkout": []}
        targets = []
        for n in REPEATS:
            for amplitude in AMPLITUDES:
                for _, values in permutations(n, amplitude):
                    inputs.update(values.numpy().tobytes())
                    scale = values.numel() if reduction == "mean" else 1
                    targets.append(math.fsum(values.tolist()) / scale)
                    with patch.object(voxel, "_metal_pool_library", return_value=original):
                        outputs["v1.1.0"].append(run(values, reduction))
                    outputs["checkout"].append(run(values, reduction))
        summary = {}
        for name, actual in outputs.items():
            errors = [abs(v - t) for v, t in zip(actual, targets, strict=True)]
            summary[name] = {
                "max_abs_error": max(errors),
                "failures": sum(e > ATOL + RTOL * abs(t) for e, t in zip(errors, targets, strict=True)),
                "output_sha256": digest(torch.tensor(actual, dtype=torch.float32).numpy().tobytes()),
            }
        results[reduction] = {"cases": len(targets), "inputs_sha256": inputs.hexdigest(), **summary}
    if source() != stamp:
        raise RuntimeError("checkout changed during probe")
    record = {
        "source": stamp, "torch": str(torch.__version__), "macos": platform.mac_ver()[0],
        "chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "python": platform.python_version(), "mps_fast_math": mode, "mps_fallback": "0",
        "rtol": RTOL, "atol": ATOL, "results": results,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(results, indent=2))
    if any(row["checkout"]["failures"] for row in results.values()):
        raise SystemExit("checkout exceeded feature tolerance")


if __name__ == "__main__":
    main()
