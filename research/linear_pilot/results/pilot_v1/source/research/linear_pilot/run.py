"""Run exactly the approved 48 primary + 12 supplementary runs, with resumability."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import platform
import resource
import shutil
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

# Set before importing numpy; each of the two workers uses one numerical thread.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from .core import ARMS, PRIMARY, VERSION, Config, Stream, digest, simulate, stability_check

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "research/linear_pilot/results/pilot_v1"


def atomic_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def sources():
    names = ["research/linear_pilot/core.py", "research/linear_pilot/run.py",
             "mechlab/engine.py", "mechlab/envs.py", "mechlab/learner.py", "mechlab/__init__.py"]
    return {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in names}


def work(job):
    out, src_hash, condition, env_seed, alg_seed, arm = job
    cfg = Config()
    identity = {"source_hash": src_hash, "version": VERSION, "config": asdict(cfg),
                "condition": condition, "env_seed": env_seed, "alg_seed": alg_seed, "arm": arm}
    run_id = digest(identity)[:20]
    path = Path(out) / "runs" / run_id
    path.mkdir(parents=True, exist_ok=True)
    done = path / "summary.json"
    if done.exists():
        summary = json.loads(done.read_text())
        assert summary["identity"] == identity
        # Detect missing/corrupted traces instead of treating them as completed runs.
        assert hashlib.sha256((path / "trace.npz").read_bytes()).hexdigest() == summary["trace_sha256"]
        assert hashlib.sha256((path / "events.json").read_bytes()).hexdigest() == summary["events_sha256"]
        return summary
    start, cpu_start = time.perf_counter(), time.process_time()
    stream = Stream(env_seed, condition == "changed", cfg)
    checkpoint_id = dict(identity, stream_hash=stream.hash)
    state, trace, events = simulate(stream, arm, alg_seed, checkpoint=path / "checkpoint.npz", identity=checkpoint_id)
    with (path / "trace.tmp").open("wb") as f:
        np.savez_compressed(f, **trace)
    (path / "trace.tmp").replace(path / "trace.npz")
    atomic_json(path / "events.json", events)
    final = next(e for e in events if e["block"] == 4 and e["updates"] == cfg.block_steps)
    returns = [e for e in events if e["block"] >= 2 and e["updates"] == 0]
    final_risks = np.asarray(final["all_risk"])[:, final["current_ids"]]
    # Functional metric, independent of affinity: best one-to-one specialist pair.
    pair_risk = min(final_risks[0, 0] + final_risks[1, 1], final_risks[1, 0] + final_risks[0, 1]) / 2
    summary = {"run_id": run_id, "identity": identity, "group": "primary" if arm in PRIMARY else "supplementary",
               "stream_hash": stream.hash, "mse": float(trace["loss"].mean()),
               "cumulative_error": float(trace["loss"].sum()),
               "zero_shot_return_mse": float(np.mean([e["served_mse"][e["regime"]] for e in returns])),
               "final_mean_task_mse": float(np.mean(final["served_mse"])),
               "final_mean_task_risk": float(np.mean(final["served_risk"])),
               "final_pair_risk": float(pair_risk), "update_counts": state["counts"].tolist(),
               "targets": stream.targets.tolist(),
               "resources": {"gradient_updates": stream.T, "gradient_examples": stream.T * cfg.batch,
                             "pre_prediction_examples": stream.T * cfg.batch * 2,
                             "post_quality_examples": stream.T * cfg.batch,
                             "evaluation_examples": len(events) * 3 * 2 * cfg.probe_size,
                             "training_parameters": int(state["weights"].size),
                             "parameter_bytes": state["weights"].nbytes,
                             "persistent_array_bytes": sum(v.nbytes for v in state.values() if isinstance(v, np.ndarray)),
                             "worker_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                             "cpu_seconds": time.process_time() - cpu_start,
                             "wall_seconds": time.perf_counter() - start},
               "trace_sha256": hashlib.sha256((path / "trace.npz").read_bytes()).hexdigest(),
               "events_sha256": hashlib.sha256((path / "events.json").read_bytes()).hexdigest()}
    atomic_json(done, summary)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--workers", type=int, default=2, choices=(1, 2))
    p.add_argument("--lock-only", action="store_true")
    a = p.parse_args(argv)
    out = a.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    hashes = sources(); src_hash = digest(hashes)
    lock = {"version": VERSION, "source_hash": src_hash, "source_files": hashes, "config": asdict(Config()),
            "conditions": ["unchanged", "changed"], "environment_seeds": [101, 102, 103],
            "algorithm_seeds": [201, 202], "primary_arms": list(PRIMARY),
            "supplementary_arms": ["monolith_indexed"], "n_primary": 48, "n_supplementary": 12,
            "lr_stability_check": stability_check()}
    assert lock["lr_stability_check"]["passed"], "Fixed learning rate failed its separate-development check"
    if (out / "protocol_lock.json").exists():
        assert json.loads((out / "protocol_lock.json").read_text()) == lock, "Source/config changed; use a new output directory"
    else:
        atomic_json(out / "protocol_lock.json", lock)
        for name in hashes:
            dst = out / "source" / name
            dst.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(ROOT / name, dst)
    if a.lock_only:
        print(json.dumps(lock["lr_stability_check"], indent=2)); return
    jobs = [(str(out), src_hash, cond, es, als, arm) for cond in lock["conditions"]
            for es in lock["environment_seeds"] for als in lock["algorithm_seeds"] for arm in ARMS]
    start = time.perf_counter()
    manifest = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "source_hash": src_hash,
                "bundle_base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform(),
                "workers": a.workers, "numerical_threads_per_worker": 1,
                "command": f".venv/bin/python -m research.linear_pilot.run --workers {a.workers} --out '{out}'",
                "rss_note": "macOS process lifetime peak, includes interpreter/stream/traces; not incremental model memory",
                "runtime_note": "includes stream generation, probes, checkpoint/trace serialization; excludes parent analysis; resumed segments exclude prior CPU time"}
    atomic_json(out / "active_invocation.json", manifest)
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
        summaries = list(pool.map(work, jobs))
    summaries.sort(key=lambda r: (r["identity"]["condition"], r["identity"]["env_seed"], r["identity"]["alg_seed"], r["identity"]["arm"]))
    temp = out / "runs.tmp"
    temp.write_text("".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in summaries))
    temp.replace(out / "runs.jsonl")
    manifest["invocation_wall_seconds"] = time.perf_counter() - start
    manifest["completed_runs"] = len(summaries)
    manifest["reported_run_cpu_seconds"] = sum(r["resources"]["cpu_seconds"] for r in summaries)
    # Each invocation retained; replaying completed runs does not overwrite original timing.
    dest = out / f"manifest_{time.time_ns()}.json"
    atomic_json(dest, manifest)
    print(json.dumps({"runs": len(summaries), "primary": sum(r["group"] == "primary" for r in summaries),
                      "wall_seconds": manifest["invocation_wall_seconds"], "out": str(out)}, indent=2))


if __name__ == "__main__":
    main()
