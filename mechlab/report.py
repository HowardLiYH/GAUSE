"""Aggregate a results directory into tables with uncertainty.

    python -m mechlab.report --in mechlab/results/pilot --ref gause_ref

Writes ``summary.csv`` (mean and 95% bootstrap interval per environment x algorithm x
metric) and ``paired_vs_<ref>.csv`` (paired difference against the reference on the
same seeds: mean, 95% interval, standardized effect d_z, probability of improvement).
Lower is better for every regret and loss metric.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = ("regret_rate", "zero_shot_regret", "forgetting", "post_drift_regret", "stale_regret",
           "macro_regret", "worst_regime_regret", "coverage", "switch_rate", "redundancy",
           "si_mean", "updates", "evals", "evictions", "runtime_s")


def boot_ci(x: np.ndarray, n_boot: int = 4000, seed: int = 0):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    if x.size == 1:
        return float(x[0]), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(x.size, size=(n_boot, x.size))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def load(path: Path):
    rows = []
    with open(path / "runs.jsonl") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    table = defaultdict(dict)   # (env, algo) -> seed -> record
    for r in rows:
        table[(r["env_name"], r["algo_name"])][r["seed"]] = r
    return table


def paired(table, env: str, algo: str, ref: str, metric: str):
    a, b = table.get((env, algo), {}), table.get((env, ref), {})
    seeds = sorted(set(a) & set(b))
    d = np.array([a[s][metric] - b[s][metric] for s in seeds], float)
    d = d[~np.isnan(d)]
    if d.size < 2:
        return None
    mean, lo, hi = boot_ci(d)
    sd = d.std(ddof=1)
    return {"n": int(d.size), "diff": mean, "lo": lo, "hi": hi,
            "d_z": float(mean / sd) if sd > 0 else float("nan"),
            "p_better": float((d < 0).mean() + 0.5 * (d == 0).mean())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--ref", default="gause_ref")
    args = ap.parse_args(argv)
    path = Path(args.inp)
    table = load(path)
    envs = sorted({k[0] for k in table}, key=lambda s: (int("".join(c for c in s.split("_")[0] if c.isdigit()) or 0), s))
    algos = sorted({k[1] for k in table})

    with open(path / "summary.csv", "w") as f:
        f.write("env,algo,metric,n,mean,ci_lo,ci_hi\n")
        for e in envs:
            for a in algos:
                recs = table.get((e, a))
                if not recs:
                    continue
                for m in METRICS:
                    x = np.array([r.get(m, np.nan) for r in recs.values()], float)
                    mean, lo, hi = boot_ci(x)
                    f.write(f"{e},{a},{m},{int((~np.isnan(x)).sum())},{mean:.6g},{lo:.6g},{hi:.6g}\n")

    with open(path / f"paired_vs_{args.ref}.csv", "w") as f:
        f.write("env,algo,metric,n,diff,ci_lo,ci_hi,d_z,p_better\n")
        for e in envs:
            for a in algos:
                if a == args.ref:
                    continue
                for m in ("regret_rate", "zero_shot_regret", "forgetting", "post_drift_regret",
                          "macro_regret", "worst_regime_regret"):
                    p = paired(table, e, a, args.ref, m)
                    if p:
                        f.write(f"{e},{a},{m},{p['n']},{p['diff']:.6g},{p['lo']:.6g},{p['hi']:.6g},"
                                f"{p['d_z']:.4g},{p['p_better']:.3f}\n")
    print(f"wrote {path / 'summary.csv'} and {path / f'paired_vs_{args.ref}.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
