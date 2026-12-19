"""Verify v2 timing records offline and render their measured medians."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import subprocess
from pathlib import Path

if __package__:
    from .evidence import ROOT, git
else:
    from evidence import ROOT, git


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_source(src, root):
    commit = src["commit"]
    require(src["dirty"] is False, "dirty checkout")
    require(re.fullmatch("[0-9a-f]{40}", commit), "invalid commit")
    require(git(root, "rev-parse", commit + "^{tree}") == src["tree"], "wrong tree")
    names = git(root, "ls-tree", "-r", "--name-only", commit, "mps_pointops").splitlines()
    files = {name for name in names if name.endswith((".py", ".metal"))}
    require(files, "missing package")
    if src["script"] == "bench/bench_feature_knn.py":
        files.add("tests/test_feature_knn.py")
    files.update([src["script"], "bench/evidence.py"])
    require(set(src["sha256"]) == files, "incomplete source manifest")
    for name in files:
        data = subprocess.check_output(["git", "show", f"{commit}:{name}"], cwd=root)
        require(hashlib.sha256(data).hexdigest() == src["sha256"][name], f"stale hash: {name}")


def median(samples, expected, repeats):
    require(len(samples) == repeats and all(type(x) in (float, int) and math.isfinite(x)
                                           and x > 0 for x in samples), "invalid timing samples")
    value = statistics.median(samples)
    # Legacy flat timings are rounded to six decimal places individually.
    require(math.isclose(value, expected, rel_tol=1e-12, abs_tol=1.01e-6), "wrong median")
    return value


def check_legacy_hashes(manifest, src):
    require(manifest and all(src["sha256"].get(k) == v for k, v in manifest.items()),
            "conflicting file hashes")


def check_runtime(kind, legacy, env):
    fields = {"python": "python", "torch": "torch"}
    if kind == "feature_knn":
        fields["device"] = "device"
    else:
        fields["macos"] = "macos"
        # On older PyTorch, get_name is absent and the capture uses the CPU ISA.
        if env["device"] != "arm64" and legacy["chip"] != "unavailable":
            fields["chip"] = "device"
    if kind == "fps_production":
        fields["pytorch_mps_fast_math"] = "fast_math"
    else:
        fields.update(mps_fast_math="fast_math", mps_fallback="fallback")
    for field, key in fields.items():
        require(legacy[field] == env[key], f"conflicting {kind} {field}")


def flat_label(case, op):
    n = case["n"]
    if op == "fps":
        require(case["fps_ratio"] == 1 / 64, "unexpected FPS ratio")
        return f"flat fps N={n}, ratio=1/64"
    q = case["queries"]
    require(q == (3 * n // 128) + (n // 128), "unexpected flat query count")
    return f"flat {op} N={n}, Q={q}"


def rows(report, root=ROOT):
    meta = report["provenance"]
    require(meta["schema"] == "mps-pointops/benchmark-v2", "unknown schema")
    kind, env, src, args = (meta[k] for k in ("benchmark", "runtime", "source", "parameters"))
    require(kind in ("fps_production", "flat_public", "feature_knn"), "unknown benchmark")
    require(src["script"] == f"bench/bench_{kind}.py", "wrong script")
    require(env["fallback"] == "0" and env["fast_math"] in ("0", "1"), "unknown MPS flags")
    require(env["device"] and env["macos"] and env["torch"] and env["python"]
            and env["cpu_threads"] > 0, "incomplete runtime")
    verify_source(src, root)
    check_runtime(kind, report if kind == "flat_public" else report["environment"], env)
    fps = kind == "fps_production"
    records = report["results" if fps else "cases"]
    repeats = args["repeat" if fps else "repeats"]
    require(type(repeats) is int and repeats > 0 and records, "empty benchmark")
    if fps:
        legacy = report["environment"]
        require((legacy["commit"], legacy["dirty"], legacy["pytorch_mps_fast_math"]) ==
                (src["commit"], False, env["fast_math"]), "conflicting FPS metadata")
        for field, name in (("script", src["script"]), ("ops", "mps_pointops/ops.py"),
                            ("single_shader", "mps_pointops/kernels/fps.metal"),
                            ("multigroup_shader", "mps_pointops/kernels/fps_multigroup.metal")):
            require(legacy[field + "_sha256"] == src["sha256"][name], "conflicting FPS source")
    elif kind == "flat_public":
        check_legacy_hashes(report["source_sha256"], src)
        require(all(report[key] == args[key] for key in ("warmups", "repeats")),
                "conflicting flat trial counts")
        require((report["source_commit"], report["source_dirty"], report["mps_fast_math"]) ==
                (src["commit"], False, env["fast_math"]), "conflicting flat metadata")
    else:
        check_legacy_hashes(report["method"]["source_sha256"], src)
        require(report["environment"]["git_head"] == src["commit"], "conflicting feature metadata")
    if kind == "feature_knn":
        require([(c["dimension"], c["kind"]) for c in records] ==
                [(d, k) for d in (64, 128) for k in ("dense", "flat")], "incomplete feature grid")
    else:
        require([c["N" if fps else "n"] for c in records] == args["sizes"], "wrong input sizes")

    for case in records:
        require(re.fullmatch("[a-f0-9]{64}", case["input_sha256"]), "missing input digest")
        if fps:
            require(case["B"] == 1 and case["npoint"] == args["samples"]
                    and case["index_mismatches"] == 0, "FPS shape or parity")
            a, b = [median(case[k+"_ms"], case[k+"_median_ms"], repeats)
                    for k in ("single", "multigroup")]
            require(math.isclose(a/b, case["speedup"], rel_tol=1e-12), "wrong speedup")
            yield f"FPS N={case['N']}, S={case['npoint']}", "single", a, "multigroup", b
        elif kind == "flat_public":
            require(case["batch_ids"] == [0, 2] and case["batch_size"] == 3
                    and case["seed"] == 7102 + case["n"] and case["knn_k"] == 16
                    and case["radius"] == 2.0 and case["max_num_neighbors"] == 16,
                    "unexpected flat configuration")
            for op in ("fps", "knn", "radius"):
                require(case["exact_cpu_mps_parity"][op] is True, f"flat {op} mismatch")
                a, b = [median(t["samples_ms"], t["median_ms"], repeats)
                        for t in (case["timings"]["cpu"][op], case["timings"]["mps"][op])]
                yield flat_label(case, op), "CPU", a, "MPS", b
        else:
            dense = case["kind"] == "dense"
            require(case["seed"] == args["seed"] + case["dimension"] and case["batch"] == 1
                    and case["queries"] == args["queries" if dense else "flat_queries"]
                    and case["references"] == args["references"] and case["k"] == args["k"],
                    "feature shape")
            label = (f"{case['kind']} D={case['dimension']}, Q={case['queries']}, "
                     f"N={case['references']}, k={case['k']}, "
                     f"CPU/MPS differing slots={case['cpu_mps_index_mismatches']}")
            b = median(case["mps"]["samples_ms"], case["mps"]["median_ms"], repeats)
            for key in (("cpu", "mps_cdist_topk") if dense else ("cpu",)):
                a = median(case[key]["samples_ms"], case[key]["median_ms"], repeats)
                yield label, key, a, "MPS", b


def render(paths):
    lines = ["| Workload | Device | Math | Source | Baseline | ms | Candidate | ms | Ratio |",
             "|---|---|---|---|---|---:|---|---:|---:|"]
    for path in paths:
        report = json.loads(path.read_bytes())
        meta = report["provenance"]
        mode = "Safe" if meta["runtime"]["fast_math"] == "0" else "Fast"
        for name, ref, a, test, b in rows(report):
            lines.append(f"| {name} | {meta['runtime']['device']} | {mode} | "
                         f"`{meta['source']['commit'][:12]}` | {ref} | {a:.3f} | {test} | "
                         f"{b:.3f} | {a/b:.2f}× |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, nargs="+")
    parser.add_argument("--check-table", type=Path, help="fail on stale generated Markdown")
    options = parser.parse_args()
    try:
        table = render(options.records)
        if options.check_table:
            require(options.check_table.read_text() == table, "stale table")
        else:
            print(table, end="")
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
