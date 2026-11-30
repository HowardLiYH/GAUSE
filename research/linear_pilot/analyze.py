"""Verify every run and write raw/aggregate tables and exportable scientific figures."""
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "research/linear_pilot/results/matplotlib_cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .core import ARMS, PRIMARY

OUT = ROOT / "research/linear_pilot/results/pilot_v1"
LABELS = {"fixed": "Fixed assignment", "round_robin": "Round-robin", "competence": "Competence only",
          "v4_derived": "V4-derived", "monolith_indexed": "Indexed monolith"}
COLORS = {"fixed": "#0072B2", "round_robin": "#999999", "competence": "#D55E00", "v4_derived": "#009E73"}


def csv_write(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    runs = [json.loads(s) for s in (OUT / "runs.jsonl").read_text().splitlines()]
    assert len(runs) == 60 and len({r["run_id"] for r in runs}) == 60
    summaries, events, groups, traces, lookup = [], [], defaultdict(list), {}, {}
    for r in runs:
        i = r["identity"]
        condition, arm, es, als = i["condition"], i["arm"], i["env_seed"], i["alg_seed"]
        common = {"run_id": r["run_id"], "group": r["group"], "condition": condition, "arm": arm,
                  "env_seed": es, "alg_seed": als}
        summaries.append(dict(common, **{k: r[k] for k in ("mse", "cumulative_error", "zero_shot_return_mse",
                                                         "final_mean_task_mse", "final_mean_task_risk", "final_pair_risk")},
                              **r["resources"]))
        path = OUT / "runs" / r["run_id"]
        with np.load(path / "trace.npz", allow_pickle=False) as z:
            tr = {k: z[k].copy() for k in z.files}
        assert all(np.isfinite(v).all() for v in tr.values())
        assert np.allclose(tr["loss"], tr["all_loss"][np.arange(1000), tr["server"]], rtol=0, atol=0)
        assert tr["loss"].mean() == r["mse"]
        assert r["resources"]["gradient_updates"] == 1000
        assert sum(sum(row) for row in r["update_counts"]) == 1000
        np.testing.assert_allclose(np.exp(tr["loga"]).sum(axis=2), 1, atol=1e-13)
        traces[condition, es, als, arm] = tr
        lookup[condition, es, als, arm] = r
        groups[condition, arm].append(r)
        for e in json.loads((path / "events.json").read_text()):
            row = dict(common, block=e["block"], updates=e["updates"], t=e["t"], current_regime=e["regime"],
                       return_event=int(e["block"] >= 2), return_mse=e["served_mse"][e["regime"]],
                       return_risk=e["served_risk"][e["regime"]], A_mse=e["served_mse"][0], B_mse=e["served_mse"][1],
                       A_risk=e["served_risk"][0], B_risk=e["served_risk"][1])
            for learner in range(2):
                for target, name in enumerate(("old_A", "B", "new_A")):
                    row[f"learner{learner}_{name}_mse"] = e["all_mse"][learner][target]
                    row[f"learner{learner}_{name}_risk"] = e["all_risk"][learner][target]
            events.append(row)
    for cond in ("unchanged", "changed"):
        for es in (101, 102, 103):
            for als in (201, 202):
                assert len({lookup[cond, es, als, a]["stream_hash"] for a in ARMS}) == 1
                for k in traces[cond, es, als, "fixed"]:
                    np.testing.assert_array_equal(traces[cond, es, als, "fixed"][k], traces[cond, es, als, "monolith_indexed"][k])
    csv_write(OUT / "run_metrics.csv", summaries)
    csv_write(OUT / "event_metrics.csv", events)
    aggregate = []
    for (cond, arm), rs in sorted(groups.items()):
        for metric in ("mse", "cumulative_error", "zero_shot_return_mse", "final_mean_task_mse", "final_pair_risk"):
            vals = [r[metric] for r in rs]
            env_means = [np.mean([r[metric] for r in rs if r["identity"]["env_seed"] == es]) for es in (101, 102, 103)]
            aggregate.append({"condition": cond, "arm": arm, "metric": metric, "mean": np.mean(vals),
                              "min_run": min(vals), "max_run": max(vals), "env101": env_means[0],
                              "env102": env_means[1], "env103": env_means[2], "n_env": 3, "n_runs": 6})
    csv_write(OUT / "aggregate.csv", aggregate)
    paired = []
    for cond in ("unchanged", "changed"):
        for arm in ARMS:
            if arm == "fixed": continue
            for metric in ("mse", "zero_shot_return_mse", "final_mean_task_mse", "final_pair_risk"):
                ds = [lookup[cond, es, als, arm][metric] - lookup[cond, es, als, "fixed"][metric]
                      for es in (101, 102, 103) for als in (201, 202)]
                env = np.asarray(ds).reshape(3, 2).mean(axis=1)
                # Show every environment instead of fragile 'significance' with n=3 clusters.
                paired.append({"condition": cond, "arm": arm, "reference": "fixed", "metric": metric,
                               "difference": env.mean(), "env101": env[0], "env102": env[1], "env103": env[2],
                               "runs_better_of_6": sum(d < 0 for d in ds), "envs_better_of_3": int((env < 0).sum())})
    csv_write(OUT / "paired_vs_fixed.csv", paired)
    diagnostics, block_allocations = [], []
    for cond in ("unchanged", "changed"):
        for es in (101, 102, 103):
            for als in (201, 202):
                f, g = traces[cond, es, als, "fixed"], traces[cond, es, als, "v4_derived"]
                perm = [0, 1] if g["winner"][0] == 0 else [1, 0]
                rounds = np.flatnonzero(np.abs(f["loss"] - g["loss"]) > 1e-12)
                diagnostics.append({"condition": cond, "env_seed": es, "alg_seed": als,
                                    "v4_first_owner": int(g["winner"][0]),
                                    "weights_equal_after_permutation": bool(np.array_equal(f["weights"], g["weights"][:, perm, :])),
                                    "loss_difference_rounds_zero_based": rounds.tolist(),
                                    "difference_cumulative": float((g["loss"] - f["loss"]).sum())})
                for arm in PRIMARY:
                    tr = traces[cond, es, als, arm]
                    for block in range(5):
                        block_allocations.append({"condition": cond, "env_seed": es, "alg_seed": als, "arm": arm, "block": block,
                                                  "learner0_updates": int((tr["winner"][block*200:(block+1)*200] == 0).sum()),
                                                  "learner1_updates": int((tr["winner"][block*200:(block+1)*200] == 1).sum())})
    (OUT / "allocation_diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    csv_write(OUT / "block_allocations.csv", block_allocations)
    recovery = []
    for cond in ("unchanged", "changed"):
        for arm in ARMS:
            for block in (2, 3, 4):
                for k in (0, 1, 5, 20, 50, 200):
                    cells = [e for e in events if (e["condition"], e["arm"], e["block"], e["updates"]) == (cond, arm, block, k)]
                    recovery.append({"condition": cond, "arm": arm, "block": block, "updates": k,
                                     **{m: np.mean([e[m] for e in cells]) for m in ("return_mse", "return_risk", "A_mse", "B_mse")}})
    csv_write(OUT / "recovery.csv", recovery)
    figdir = ROOT / "research/linear_pilot/figures"; figdir.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 180})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, cond in zip(axes, ("unchanged", "changed")):
        for arm in PRIMARY:
            curves = np.array([traces[cond, es, als, arm]["loss"] for es in (101, 102, 103) for als in (201, 202)])
            ax.plot(np.arange(1, 1001), curves.mean(axis=0).cumsum(), color=COLORS[arm], label=LABELS[arm])
        for t in (200, 400, 600, 800): ax.axvline(t, color="0.85", lw=.8)
        ax.set_title("A returns " + cond); ax.set_xlabel("Training round (one update per round)")
        ax.text(.01, .98, "A → B → A → B → A", va="top", transform=ax.transAxes)
    axes[0].set_ylabel("Cumulative pre-update squared error")
    axes[1].legend(loc="center right", fontsize=9)
    fig.suptitle("48-run verification pilot · means over 3 environments × 2 algorithm seeds")
    fig.tight_layout(); fig.savefig(figdir / "prequential.png"); fig.savefig(figdir / "prequential.pdf"); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, cond in zip(axes, ("unchanged", "changed")):
        for arm in PRIMARY:
            vals = [next(e["return_mse"] for e in recovery if (e["condition"], e["arm"], e["block"], e["updates"]) == (cond, arm, 2, k))
                    for k in (0, 1, 5, 20, 50)]
            ax.plot(range(5), vals, "o-", label=LABELS[arm], color=COLORS[arm])
        ax.set_xticks(range(5), [0, 1, 5, 20, 50]); ax.set_xlabel("Updates since A's first return")
        ax.set_title("A returns " + cond); ax.set_ylabel("Independent-probe MSE (log scale)")
        ax.set_yscale("log"); ax.axhline(.01, ls=":", color="black", lw=1)
    axes[1].legend(fontsize=9); fig.suptitle("First return: frozen zero-shot probe at 0, then recovery")
    fig.tight_layout(); fig.savefig(figdir / "recovery.png"); fig.savefig(figdir / "recovery.pdf"); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, cond in zip(axes, ("unchanged", "changed")):
        for index, arm in enumerate(PRIMARY):
            vals = [lookup[cond, es, als, arm]["mse"] for es in (101, 102, 103) for als in (201, 202)]
            ax.scatter(index + np.linspace(-.12, .12, 6), vals, s=27, color=COLORS[arm], alpha=.7)
            ax.plot([index-.2, index+.2], [np.mean(vals)]*2, color="black", lw=2)
        ax.set_xticks(range(4), ["Fixed", "Round-robin", "Competence", "V4-derived"], rotation=15)
        ax.set_title("A returns " + cond)
    axes[0].set_ylabel("Mean pre-update MSE")
    fig.suptitle("All six runs shown per arm; only three independent environments")
    fig.tight_layout(); fig.savefig(figdir / "individual_runs.png"); fig.savefig(figdir / "individual_runs.pdf"); plt.close(fig)
    lines = ["| Condition | Allocation | Mean pre-update MSE | Cumulative error | Mean zero-shot return MSE | Final two-task MSE |",
             "|---|---|---:|---:|---:|---:|"]
    for (cond, arm), rs in sorted(groups.items()):
        lines.append(f"| {cond} | {LABELS[arm]} | " + " | ".join(f"{np.mean([r[m] for r in rs]):.5f}" for m in
                         ("mse", "cumulative_error", "zero_shot_return_mse", "final_mean_task_mse")) + " |")
    (OUT / "summary_table.md").write_text("\n".join(lines) + "\n")
    validation = {"runs": 60, "primary": 48, "supplementary": 12, "finite_traces": True,
                  "identical_exogenous_hashes": True, "fixed_monolith_all_traces_bitwise_equal": True,
                  "causal_logged_loss_matches_preupdate_predictions": True, "all_update_budgets_exact": True,
                  "event_rows": len(events), "zero_shot_event_rows": sum(e["return_event"] and e["updates"] == 0 for e in events)}
    (OUT / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    print("\n".join(lines)); print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
