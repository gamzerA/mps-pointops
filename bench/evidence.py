"""Source and input identity shared by the public benchmark scripts."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root).decode().strip()


def source_snapshot(script, root=ROOT):
    """Anchor Git at the source, even when launched from another repository."""
    script = Path(script).resolve().relative_to(root)
    files = [script, Path("bench/evidence.py")]
    if script.name == "bench_feature_knn.py":
        files.append(Path("tests/test_feature_knn.py"))
    files.extend(p.relative_to(root) for p in sorted((root / "mps_pointops").rglob("*"))
                 if p.suffix in {".py", ".metal"} and p.is_file())
    return {
        "commit": git(root, "rev-parse", "HEAD"),
        "tree": git(root, "rev-parse", "HEAD^{tree}"),
        "dirty": bool(git(root, "status", "--porcelain", "--untracked-files=all")),
        "script": script.as_posix(),
        "sha256": {p.as_posix(): hashlib.sha256((root / p).read_bytes()).hexdigest()
                   for p in files},
    }


def input_hash(*tensors):
    """Hash ordered, logical CPU tensors before any transfer or timing."""
    digest = hashlib.sha256()
    for tensor in tensors:
        a = tensor.detach().contiguous().numpy()
        digest.update(json.dumps([a.dtype.str, a.shape]).encode("ascii"))
        digest.update(a.tobytes())
    return digest.hexdigest()


class Capture:
    def __init__(self, script, args, torch, name):
        self.script = script
        self.output = args.output
        if self.output and self.output.exists():
            raise FileExistsError(f"Choose a new benchmark output path: {self.output}")
        self.source = source_snapshot(script)
        if args.require_clean and self.source["dirty"]:
            raise RuntimeError("Release evidence requires a clean source checkout")
        self.metadata = {
            "schema": "mps-pointops/benchmark-v2",
            "benchmark": name,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "source": self.source,
            "parameters": {k: v for k, v in vars(args).items() if k != "output"},
            "runtime": {
                "device": getattr(torch.backends.mps, "get_name", lambda: platform.machine())(),
                "macos": platform.mac_ver()[0],
                "python": platform.python_version(),
                "torch": str(torch.__version__),
                "cpu_threads": torch.get_num_threads(),
                "fallback": os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "unset"),
                "fast_math": os.getenv("PYTORCH_MPS_FAST_MATH", "unset"),
            },
        }
        if args.require_clean:
            env = self.metadata["runtime"]
            if env["fallback"] != "0" or env["fast_math"] not in ("0", "1"):
                raise RuntimeError("Set PYTORCH_ENABLE_MPS_FALLBACK=0 and PYTORCH_MPS_FAST_MATH=0 or 1")

    def finish(self, record):
        if self.source != source_snapshot(self.script):
            raise RuntimeError("Source changed while timing. Discarding this run.")
        self.metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
        record["provenance"] = self.metadata
        if self.output:
            payload = json.dumps(record, indent=2, allow_nan=False) + "\n"
            self.output.parent.mkdir(parents=True, exist_ok=True)
            with self.output.open("x", encoding="utf-8") as output:
                output.write(payload)
