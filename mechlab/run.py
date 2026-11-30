"""Run a suite. Resumable, parallel, and every result is traceable.

    python -m mechlab.run --suite smoke --seeds 3
    python -m mechlab.run --suite pilot --seeds 20 --workers 2 --out mechlab/results/pilot

Outputs in ``--out``:

  runs.jsonl      one line per finished run: ids, seed, commit, metrics, budget, runtime
  configs.json    full environment and algorithm configurations, keyed by id
  manifest.json   one entry per invocation: command, commit, dirty flag, versions, hardware

Re-running the same command skips runs already present in ``runs.jsonl``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from . import PROTOCOL_VERSION
from .engine import AlgoConfig, run
from .envs import Env, EnvConfig
from .suites import build

ROOT = Path(__file__).resolve().parent.parent


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def cfg_id(cfg) -> str:
    return f"{cfg.name}:{hashlib.sha1(cfg.key().encode()).hexdigest()[:10]}"


def run_id(ecfg: EnvConfig, algo: AlgoConfig, seed: int) -> str:
    text = "|".join([PROTOCOL_VERSION, ecfg.key(), algo.key(), str(seed)])
    return hashlib.sha1(text.encode()).hexdigest()[:16]


_ENV_CACHE: dict = {}


def _work(job):
    ecfg, algo, seed = job
    key = (ecfg.key(), seed)
    env = _ENV_CACHE.get(key)
    if env is None:
        _ENV_CACHE.clear()          # jobs arrive grouped by (env, seed)
        env = _ENV_CACHE[key] = Env(ecfg, seed)
    t0 = time.perf_counter()
    metrics = run(env, algo, seed)
    return {
        "run_id": run_id(ecfg, algo, seed),
        "env": cfg_id(ecfg), "algo": cfg_id(algo),
        "env_name": ecfg.name, "algo_name": algo.name, "kind": algo.kind,
        "seed": seed, "runtime_s": round(time.perf_counter() - t0, 4),
        **{k: (float(f"{v:.6g}") if isinstance(v, float) else v) for k, v in metrics.items()},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--seeds", type=int, default=20, help="seeds 0..n-1 (same seeds for every algorithm: paired)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--only-env", default=None, help="substring filter on environment name")
    ap.add_argument("--only-algo", default=None, help="substring filter on algorithm name")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    out = Path(args.out or ROOT / "mechlab" / "results" / args.suite)
    out.mkdir(parents=True, exist_ok=True)
    grid = build(args.suite)
    if args.only_env:
        grid = [g for g in grid if args.only_env in g[0].name]
    if args.only_algo:
        grid = [g for g in grid if args.only_algo in g[1].name]

    runs_path = out / "runs.jsonl"
    done = set()
    if runs_path.exists():
        with open(runs_path) as f:
            done = {json.loads(line)["run_id"] for line in f if line.strip()}
    # group by (env, seed) so each worker builds a stream once and reuses it
    jobs = [(e, a, s) for s in range(args.seeds) for e, a in grid if run_id(e, a, s) not in done]
    jobs.sort(key=lambda j: (j[0].name, j[2]))
    print(f"suite={args.suite} grid={len(grid)} seeds={args.seeds} todo={len(jobs)} done={len(done)} out={out}")
    if args.dry_run or not jobs:
        return 0

    configs_path = out / "configs.json"
    configs = json.loads(configs_path.read_text()) if configs_path.exists() else {"env": {}, "algo": {}}
    for e, a in grid:
        configs["env"][cfg_id(e)] = asdict(e)
        configs["algo"][cfg_id(a)] = asdict(a)
    configs_path.write_text(json.dumps(configs, indent=1, sort_keys=True))

    commit = _git("rev-parse", "HEAD")
    dirty = bool(_git("status", "--porcelain", "--", "mechlab", ":!mechlab/results"))
    entry = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "command": "python -m mechlab.run " + " ".join(argv if argv is not None else sys.argv[1:]),
        "suite": args.suite, "seeds": args.seeds, "workers": args.workers, "n_jobs": len(jobs),
        "protocol_version": PROTOCOL_VERSION, "commit": commit, "code_dirty": dirty,
        "upstream_reference_commit": "68882617cebdcf480d1320eb6bc227961e9f2b9c",
        "python": platform.python_version(), "numpy": np.__version__,
        "platform": platform.platform(), "cpu_count": os.cpu_count(),
    }
    t0 = time.perf_counter()
    n = 0
    with open(runs_path, "a") as f:
        if args.workers > 1:
            chunk = max(1, len(grid) // 4)
            with Pool(args.workers) as pool:
                it = pool.imap(_work, jobs, chunksize=chunk)
                for rec in it:
                    rec["commit"] = commit
                    f.write(json.dumps(rec) + "\n")
                    n += 1
                    if n % 500 == 0:
                        f.flush()
                        print(f"  {n}/{len(jobs)}  {time.perf_counter() - t0:.0f}s", flush=True)
        else:
            for job in jobs:
                rec = _work(job)
                rec["commit"] = commit
                f.write(json.dumps(rec) + "\n")
                n += 1
    entry["wall_s"] = round(time.perf_counter() - t0, 1)
    entry["finished_runs"] = n
    man_path = out / "manifest.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else []
    manifest.append(entry)
    man_path.write_text(json.dumps(manifest, indent=1))
    print(f"finished {n} runs in {entry['wall_s']}s (commit {commit[:8]}, dirty={dirty})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
