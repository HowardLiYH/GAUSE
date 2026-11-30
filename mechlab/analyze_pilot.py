"""Pilot analysis: the tables quoted in the review document.

    python -m mechlab.analyze_pilot --in mechlab/results/pilot

Writes ``pilot_tables.md`` next to the results. Every comparison is paired on seeds.
"Best baseline" and "best variant" are chosen after seeing the results, so those two
columns are optimistic for whichever side is being picked; they generate hypotheses
for the tuned sweeps and are not selection decisions.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .report import boot_ci, load, paired

PLAIN = ["base_monolith", "base_first_fit", "base_router_anneal"]
# baselines that use the reference method-selection rule (threshold TS), with the
# learner-level adaptation options a GAUSE variant may also use
MATCHED = PLAIN + ["base_monolith_dts0.98", "base_first_fit_dts0.98", "base_monolith_staleness", "base_first_fit_staleness"]
GAUSS = ["base_monolith_gauss", "base_first_fit_gauss"]
FAMILIES = {
    "M1": "m1_", "M2": "m2_", "M3": "m3_", "M4": "m4_", "M5": "m5_", "MS/M0": ("ms_", "m0_"),
}
HARM_ONLY = ["E1_stationary", "E1b_high_rewards", "E2_recurring", "E2b_recurring_K2", "E5_imbalanced",
             "E9_noisy", "E10_label_noise"]
BENEFIT = ["E6_heterogeneous", "E8_few_learners", "E11_recur_drift", "E12_scarce_transfer", "E7_transfer",
           "E3_abrupt_drift", "E4_gradual_drift"]


def env_key(s: str):
    head = s.split("_")[0]
    return (int("".join(c for c in head if c.isdigit())), head)


def mean_ci(table, env, algo, metric="regret_rate"):
    recs = table.get((env, algo), {})
    return boot_ci(np.array([r[metric] for r in recs.values()], float))


def fmt(m, lo, hi, d=3):
    return f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def verdict(p, margin=0.0):
    if p is None:
        return "n/a"
    if p["hi"] < -margin:
        return "better"
    if p["lo"] > margin:
        return "worse"
    return "tie"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    args = ap.parse_args(argv)
    path = Path(args.inp)
    table = load(path)
    envs = sorted({k[0] for k in table}, key=env_key)
    algos = sorted({k[1] for k in table})
    variants = [a for a in algos if a.startswith(("gause_", "m1_", "m2_", "m3_", "m4_", "m5_", "ms_", "m0_"))
                and a not in ("m1_oracle", "m1_random")]
    # variants that keep the reference method-selection rule, so a difference to the
    # MATCHED baselines is not a difference in the reward model
    same_m1 = [a for a in variants if not a.startswith("m1_") or a == "m1_dts0.98"]
    out = []

    # ---------------------------------------------------------------- Table 1
    out.append("## T1. Reference algorithm against matched baselines (regret per step, lower is better)\n")
    out.append("| Env | Monolith | First-fit | Router (annealed) | Oracle assignment | gause_ref | gause_ref minus best plain baseline | Result |")
    out.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for e in envs:
        cells = [f"{mean_ci(table, e, a)[0]:.3f}" for a in PLAIN + ["sky_oracle_assign", "gause_ref"]]
        best = min(PLAIN, key=lambda a: mean_ci(table, e, a)[0])
        p = paired(table, e, "gause_ref", best, "regret_rate")
        out.append(f"| {e} | " + " | ".join(cells) + f" | {p['diff']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}] vs {best} | {verdict(p)} |")

    # ---------------------------------------------------------------- Table 2
    out.append("\n## T2. Best single-factor variant against the best matched baseline (same method-selection rule)\n")
    out.append("Both picked after the fact per environment; the difference is paired on seeds.\n")
    out.append("| Env | Best baseline | Regret | Best variant | Regret | Variant minus baseline | Result |")
    out.append("| --- | --- | --- | --- | --- | --- | --- |")
    for e in envs:
        bb = min(MATCHED, key=lambda a: mean_ci(table, e, a)[0])
        bv = min(same_m1, key=lambda a: mean_ci(table, e, a)[0])
        p = paired(table, e, bv, bb, "regret_rate")
        out.append(f"| {e} | {bb} | {mean_ci(table, e, bb)[0]:.3f} | {bv} | {mean_ci(table, e, bv)[0]:.3f} | "
                   f"{p['diff']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}] | {verdict(p)} |")

    out.append("\n## T2b. Gaussian Thompson Sampling: GAUSE against baselines with the same rule\n")
    out.append("| Env | Monolith (gauss) | First-fit (gauss) | Oracle assignment (gauss) | GAUSE ref + gauss | GAUSE minus best baseline | Result |")
    out.append("| --- | --- | --- | --- | --- | --- | --- |")
    for e in envs:
        bb = min(GAUSS, key=lambda a: mean_ci(table, e, a)[0])
        p = paired(table, e, "m1_ts_gauss", bb, "regret_rate")
        cells = [f"{mean_ci(table, e, a)[0]:.3f}" for a in GAUSS + ["sky_oracle_assign_gauss", "m1_ts_gauss"]]
        out.append(f"| {e} | " + " | ".join(cells) + f" | {p['diff']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}] | {verdict(p)} |")

    # ---------------------------------------------------------------- Table 3
    out.append("\n## T3. Each candidate against gause_ref: paired regret difference per environment\n")
    out.append("Cells: mean difference (negative = candidate better). `*` marks a 95% interval excluding zero.\n")
    short = [e.split("_")[0] for e in envs]
    out.append("| Candidate | " + " | ".join(short) + " | better / worse |")
    out.append("| --- | " + " | ".join("---" for _ in envs) + " | --- |")
    cands = [a for a in algos if a != "gause_ref"]
    order = (["base_monolith", "base_first_fit", "base_router_eps0.1", "base_router_anneal", "base_random_alloc",
              "sky_oracle_assign", "ref_independent_Nx", "gause_lam0.5", "gause_paper"]
             + [a for a in cands if a.startswith("m1_")] + [a for a in cands if a.startswith("m1fi_")]
             + [a for a in cands if a.startswith("m2_")] + [a for a in cands if a.startswith("m3_")]
             + [a for a in cands if a.startswith("m4_")] + [a for a in cands if a.startswith("m5_")]
             + [a for a in cands if a.startswith(("ms_", "m0_"))]
             + [a for a in cands if a.startswith("base_") and ("dts" in a or "gauss" in a or "staleness" in a)]
             + ["sky_oracle_assign_gauss"])
    for a in order:
        cells, nb, nw = [], 0, 0
        for e in envs:
            p = paired(table, e, a, "gause_ref", "regret_rate")
            v = verdict(p)
            nb += v == "better"
            nw += v == "worse"
            cells.append(f"{p['diff']:+.3f}{'*' if v != 'tie' else ''}")
        out.append(f"| {a} | " + " | ".join(cells) + f" | {nb} / {nw} |")

    # ---------------------------------------------------------------- Table 4
    out.append("\n## T4. Retention and adaptation metrics\n")
    rows = [("E2_recurring", "zero_shot_regret"), ("E2_recurring", "forgetting"),
            ("E11_recur_drift", "forgetting"), ("E11_recur_drift", "stale_regret"),
            ("E11_recur_drift", "post_drift_regret"), ("E3_abrupt_drift", "post_drift_regret"),
            ("E4_gradual_drift", "post_drift_regret")]
    show = ["base_monolith", "base_monolith_dts0.98", "base_monolith_staleness", "base_first_fit",
            "base_first_fit_dts0.98", "base_first_fit_staleness", "gause_ref",
            "m1_dts0.98", "m4_fixed_share0.01", "m4_fixed_share0.05", "m5_staleness", "m5_detector",
            "m5_clock_affinity", "m5_clock_belief", "m5_reopen0.05"]
    out.append("| Algorithm | " + " | ".join(f"{e.split('_')[0]} {m}" for e, m in rows) + " |")
    out.append("| --- | " + " | ".join("---" for _ in rows) + " |")
    for a in show:
        out.append(f"| {a} | " + " | ".join(f"{mean_ci(table, e, a, m)[0]:.3f}" for e, m in rows) + " |")

    # ---------------------------------------------------------------- Table 5
    out.append("\n## T5. Specialization Index against regret\n")
    out.append("| Env | Algorithm | SI | Regret per step | Redundancy | Switch rate |")
    out.append("| --- | --- | --- | --- | --- | --- |")
    for e in ("E2_recurring", "E6_heterogeneous", "E8_few_learners", "E12_scarce_transfer"):
        for a in ("gause_ref", "gause_paper", "m2_B_competence", "m2_utility", "m4_fixed_share0.05", "m4_none"):
            out.append(f"| {e} | {a} | {mean_ci(table, e, a, 'si_mean')[0]:.2f} | {mean_ci(table, e, a)[0]:.3f} | "
                       f"{mean_ci(table, e, a, 'redundancy')[0]:.2f} | {mean_ci(table, e, a, 'switch_rate')[0]:.3f} |")
    # rank correlation between SI and regret across GAUSE variants, per environment
    out.append("\nSpearman correlation between SI and regret across GAUSE variants (negative would mean higher SI goes with lower regret):\n")
    from scipy.stats import spearmanr
    vs = [a for a in variants if not a.startswith("m4_none")]
    cors = []
    for e in envs:
        si = [mean_ci(table, e, a, "si_mean")[0] for a in vs]
        rg = [mean_ci(table, e, a)[0] for a in vs]
        rho = spearmanr(si, rg)[0]
        cors.append(f"{e.split('_')[0]} {rho:+.2f}")
    out.append(", ".join(cors))

    # ---------------------------------------------------------------- Table 6
    out.append("\n## T6. Resource use per step (mean)\n")
    out.append("| Algorithm | Updates | Learner evaluations | Evictions per 1,000 steps (E2) | Runtime per run (s) |")
    out.append("| --- | --- | --- | --- | --- |")
    for a in ("base_monolith", "base_first_fit", "base_router_anneal", "gause_ref", "m2_utility", "m3_top2_sample", "ref_independent_Nx"):
        e = "E2_recurring"
        T = mean_ci(table, e, a, "T")[0]
        out.append(f"| {a} | {mean_ci(table, e, a, 'updates')[0] / T:.2f} | {mean_ci(table, e, a, 'evals')[0] / T:.2f} | "
                   f"{1000 * mean_ci(table, e, a, 'evictions')[0] / T:.1f} | {mean_ci(table, e, a, 'runtime_s')[0]:.2f} |")

    text = "\n".join(out) + "\n"
    (path / "pilot_tables.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
