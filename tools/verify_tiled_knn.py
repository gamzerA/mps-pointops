"""Gate the installed MPS knn_tiled against the pinned PyTorch3D CPU operator."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

import torch

import mps_pointops

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = "88e182f989c80836f4bd744e0d9cb1852762ce01"
WIDTHS = (257, 511, 512, 513, 1023, 1024)


def head(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixtures(seed: int):
    gen = torch.Generator().manual_seed(seed)
    # Dyadic coordinates keep all squared distances exactly representable.
    # Near ties sensitive to contraction in CPU C++ are outside this gate.
    for kind, magnitude in (("ties", 4), ("grid", 256)):
        q = torch.randint(-magnitude, magnitude + 1, (2, 3, 3), generator=gen).float() / 16
        x = torch.randint(-magnitude, magnitude + 1, (2, 3073, 3), generator=gen).float() / 16
        x[:, [0, 1023, 1024, 2047, 2048, -1]] = q[:, :1]
        yield kind, q, x
    x = torch.zeros(2, 3073, 3)
    x[:, :, 0] = torch.randperm(3073, generator=gen)
    yield "unique", torch.zeros(2, 3, 3), x


def compare(knn_points, q, x, k):
    cpu = knn_points(q, x, K=k, norm=2, return_sorted=True)
    dist, idx = mps_pointops.knn_tiled(q.to("mps"), x.to("mps"), k)
    if dist.device.type != "mps" or idx.device.type != "mps":
        raise AssertionError("expected MPS outputs")
    dist, idx = dist.cpu(), idx.cpu()
    d2 = (q[:, :, None] - x[:, None]).square().sum(-1)
    ordered = d2.argsort(stable=True)[..., :k]
    # Our contract orders by (squared distance, input index). PyTorch3D sorts
    # on distance alone, so a different permutation within a tie is valid.
    torch.testing.assert_close(idx, ordered, rtol=0, atol=0)
    torch.testing.assert_close(idx.sort().values, cpu.idx.sort().values, rtol=0, atol=0)
    torch.testing.assert_close(d2.gather(-1, idx), cpu.dists, rtol=0, atol=0)
    torch.testing.assert_close(d2.gather(-1, cpu.idx), cpu.dists, rtol=0, atol=0)
    expected = cpu.dists.sqrt()
    torch.testing.assert_close(dist, expected, rtol=1e-6, atol=0)
    return {
        "slots": idx.numel(),
        "tied_order_differences": int((idx != cpu.idx).sum()),
        "max_abs_distance_error": float((dist - expected).abs().max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--mode", choices=("safe", "fast"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    upstream = args.upstream_root.resolve()
    if head(ROOT) != args.commit or head(upstream) != UPSTREAM:
        parser.error("wrong package or PyTorch3D source revision")
    if os.getenv("PYTORCH_MPS_FAST_MATH") != ("1" if args.mode == "fast" else "0"):
        parser.error("unexpected MPS math mode")
    if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        parser.error("MPS with fallback disabled is required")
    if torch.__version__ != "2.14.1":
        parser.error("expected PyTorch 2.14.1")

    from pytorch3d import _C, __version__ as upstream_version
    from pytorch3d.ops import knn_points

    extension = Path(_C.__file__).resolve()
    if not extension.is_relative_to(upstream):
        parser.error("the imported extension must come from the pinned checkout")
    installed = Path(mps_pointops.__file__).resolve().parent
    files = ("__init__.py", "_tiled_knn.py", "ops.py", "kernels/knn_tiled.metal")
    hashes = {name: sha256(installed / name) for name in files}
    if any(sha256(ROOT / "mps_pointops" / name) != value for name, value in hashes.items()):
        parser.error("installed package differs from the tested checkout")

    cases = []
    for seed in (120, 121, 122):
        for kind, q, x in fixtures(seed):
            for k in WIDTHS:
                cases.append({"seed": seed, "fixture": kind, "k": k, **compare(knn_points, q, x, k)})
    slots = sum(case["slots"] for case in cases)
    if len(cases) != 54 or slots != 207360:
        raise RuntimeError("incomplete tiled kNN matrix")
    report = {
        "port": {"commit": args.commit, "version": mps_pointops.__version__, "sha256": hashes,
                 "verifier_sha256": sha256(Path(__file__))},
        "upstream": {"commit": UPSTREAM, "version": upstream_version, "device": "cpu",
                     "extension_sha256": sha256(extension)},
        "environment": {"torch": torch.__version__, "macos": platform.mac_ver()[0],
                        "python": platform.python_version(), "mode": args.mode, "mps_fallback": "0"},
        "tolerance": {"rtol": 1e-6, "atol": 0},
        "cases": cases, "slots": slots,
    }
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{args.mode}: {len(cases)} tiled kNN cases, {slots} slots passed")


if __name__ == "__main__":
    main()
