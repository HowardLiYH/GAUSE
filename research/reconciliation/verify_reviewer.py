"""Independent aggregation/null simulation + selective exact reruns of bundle results.

Uses the bundle's public environment/config constructors, but independently computes
claim tables and joint-population nulls. Writes ONLY to research/reconciliation.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from mechlab.engine import run
from mechlab.envs import Env
from mechlab.run import run_id, cfg_id
from mechlab.suites import build

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/reconciliation/results"


def interval(x):
    x = np.asarray(x)
    means = x[np.random.default_rng(711).integers(len(x), size=(20000, len(x)))].mean(axis=1)
    return [float(x.mean()), *map(float, np.quantile(means, [.025, .975]))]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = ROOT / "mechlab/results/pilot/runs.jsonl"
    rows = [json.loads(s) for s in raw.read_text().splitlines()]
    by = {(r["env_name"], r["algo_name"], r["seed"]): r for r in rows}
    assert len(by) == len(rows) == 14560
    assert len({r["run_id"] for r in rows}) == 14560
    grid = build("pilot")
    expected = {(e.name, a.name, s) for e, a in grid for s in range(20)}
    assert set(by) == expected
    config_map = {(e.name, a.name): (e, a) for e, a in grid}
    for r in rows:
        ec, ac = config_map[r["env_name"], r["algo_name"]]
        assert r["run_id"] == run_id(ec, ac, r["seed"])
        assert r["env"] == cfg_id(ec) and r["algo"] == cfg_id(ac)
        assert all(np.isfinite(r[k]) for k in ("regret_rate", "loss", "updates", "evals"))
    def vector(e, a):
        return np.array([by[e, a, s]["regret_rate"] for s in range(20)])
    plain = ["base_monolith", "base_first_fit", "base_router_anneal"]
    tables = []
    for e in sorted({e.name for e, _ in grid}):
        best = min(plain, key=lambda a: vector(e, a).mean())
        mean, lo, hi = interval(vector(e, "gause_ref") - vector(e, best))
        tables.append({"env": e, "best_plain": best, "reference": vector(e, "gause_ref").mean(),
                       "baseline": vector(e, best).mean(), "difference": mean, "lo": lo, "hi": hi,
                       "result": "better" if hi < 0 else "worse" if lo > 0 else "unresolved"})
    with (OUT / "independent_T1.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=tables[0]); w.writeheader(); w.writerows(tables)
    comparisons = {}
    for e, a, b in [("E6_heterogeneous", "m4_eta_decay", "base_first_fit"),
                    ("E6_heterogeneous", "gause_ref", "base_first_fit"),
                    ("E3_abrupt_drift", "m5_staleness", "base_first_fit_staleness"),
                    ("E4_gradual_drift", "m5_staleness", "base_first_fit_staleness"),
                    ("E11_recur_drift", "m5_staleness", "base_monolith_staleness")]:
        comparisons[f"{e}:{a}-vs-{b}"] = {"a": vector(e, a).mean(), "b": vector(e, b).mean(),
                                             "paired_mean_ci": interval(vector(e, a) - vector(e, b))}
    comparisons["E6_oracle_assignment"] = float(vector("E6_heterogeneous", "sky_oracle_assign").mean())
    # Selective reruns: not a new sweep. Two seeds x 3 environments x 4 arms = 24 runs.
    reruns = []
    for e in ("E2_recurring", "E6_heterogeneous", "E11_recur_drift"):
        for a in ("gause_ref", "base_monolith", "m4_eta_decay", "base_first_fit_staleness"):
            ec, ac = config_map[e, a]
            for seed in (0, 7):
                result = run(Env(ec, seed), ac, seed)
                old = by[e, a, seed]
                keys = [k for k in result if k in old]
                failures = [k for k in keys if not np.isclose(result[k], old[k], rtol=6e-6, atol=6e-7, equal_nan=True)]
                reruns.append({"env": e, "algo": a, "seed": seed, "metrics": len(keys), "failed": failures})
    assert all(not r["failed"] for r in reruns), reruns
    # Independent JOINT population null; multinomial categories (learner, regime).
    # Whole-population replication preserves negative dependence among winner counts.
    from experiments.exp_unified_pipeline import DOMAIN_CONFIG
    from experiments._affinity_update import eg_eta_for_regimes
    nulls, population_means = {}, []
    for index, (dom, c) in enumerate(DOMAIN_CONFIG.items()):
        p = np.array([c["probs"][r] for r in c["regimes"]], float); p /= p.sum()
        R, N, reps = len(p), 8, 20000
        counts = np.random.default_rng(809 + index).multinomial(500, np.tile(p / N, N), size=reps).reshape(reps, N, R)
        logits = eg_eta_for_regimes(R) * counts
        a = np.exp(logits - logits.max(axis=-1, keepdims=True)); a /= a.sum(axis=-1, keepdims=True)
        si = 1 + np.sum(a * np.log(a), axis=-1) / np.log(R)
        pop = si.mean(axis=1); population_means.append(pop)
        nulls[dom] = {"mean": float(pop.mean()), "mc_standard_error": float(pop.std(ddof=1) / np.sqrt(reps)),
                      "single_population_predictive_95": np.quantile(pop, [.025, .975]).tolist(), "R": R,
                      "eta": eg_eta_for_regimes(R), "probabilities": p.tolist()}
    overall = np.mean(population_means, axis=0)
    summary = {"bundle_runs": len(rows), "grid": len(grid), "seeds_per_cell": 20,
               "unique_runs": True, "complete_grid": True, "matched_config_ids": True,
               "raw_sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
               "commit_counts": dict(Counter(r["commit"] for r in rows)),
               "T1_counts": dict(Counter(t["result"] for t in tables)),
               "comparisons": comparisons, "selective_reruns": reruns,
               "random_winner_null": {"population_replicates_per_domain": 20000, "domains": nulls,
                                      "domain_averaged_mean": float(overall.mean()),
                                      "mc_standard_error": float(overall.std(ddof=1) / np.sqrt(reps)),
                                      "note": "Monte Carlo accuracy, not an uncertainty interval for GAUSE's reported dataset"},
               "mean_recorded_run_seconds": float(np.mean([r["runtime_s"] for r in rows]))}
    (OUT / "independent_verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("bundle_runs", "grid", "T1_counts", "comparisons")}, indent=2))
    print("24 selective reruns matched; independent null mean", overall.mean())


if __name__ == "__main__":
    main()
