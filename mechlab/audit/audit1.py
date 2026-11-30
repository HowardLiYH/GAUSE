"""Audit checks against the upstream repo at a pinned commit. Run: python audit1.py <repo>"""
import sys, math, json
import numpy as np
repo = sys.argv[1]
sys.path.insert(0, repo)
out = {}

# ---- A1. NichePopulation: seed handling, belief updates, affinity closed form
from src.agents.niche_population import NichePopulation
def run_np(seed, T=400):
    pop = NichePopulation(n_agents=4, regimes=["a","b","c","d"], methods=["m0","m1","m2"], seed=seed)
    rng = np.random.default_rng(123)
    means = {"m0":0.3,"m1":0.5,"m2":0.7}
    def reward_fn(ms, prices):
        return float(np.clip(means[ms[0]] + 0.1*rng.standard_normal(), 0, 1))
    for t in range(T):
        pop.run_iteration(None, ["a","b","c","d"][t % 4], reward_fn)
    return pop
p1, p2 = run_np(0), run_np(0)
out["A1_seed0_reproducible"] = [h["winner"] for h in p1.history] == [h["winner"] for h in p2.history]
p3, p4 = run_np(7), run_np(7)
out["A1_seed7_reproducible"] = [h["winner"] for h in p3.history] == [h["winner"] for h in p4.history]
# failures never incremented?
fails = [b.failures for a in p3.agents.values() for r in a.beliefs.values() for b in r.values()]
out["A1_max_failures_pseudocount"] = max(fails); out["A1_min_failures_pseudocount"] = min(fails)
# closed form: alpha = softmax(eta * wincount)
eta = 0.1; ok = True
for aid, a in p3.agents.items():
    W = np.array([sum(1 for h in p3.history if h["winner"]==aid and h["regime"]==r) for r in a.regimes], float)
    sm = np.exp(eta*W); sm /= sm.sum()
    ok &= np.allclose(sm, [a.niche_affinity[r] for r in a.regimes], atol=1e-12)
out["A1_affinity_equals_softmax_of_wincounts"] = bool(ok)

# ---- A2. Underflow / positivity in float64 (dict implementation, as in repo)
from experiments._affinity_update import apply_affinity_update, eg_eta_for_regimes
for R in (4, 6):
    eta = eg_eta_for_regimes(R)
    regimes = [f"r{i}" for i in range(R)]
    aff = {r: 1.0/R for r in regimes}
    first_zero = None; first_si1 = None
    for n in range(1, 5001):
        aff = apply_affinity_update(aff, "r0", regimes, eta, "eg")
        if first_zero is None and min(aff.values()) == 0.0: first_zero = n
        if first_si1 is None and aff["r0"] == 1.0: first_si1 = n
    out[f"A2_R{R}_eta"] = eta
    out[f"A2_R{R}_first_n_alpha_r0_equals_1.0"] = first_si1
    out[f"A2_R{R}_first_n_other_alpha_exact_zero"] = first_zero
    # recovery from the boundary: how many wins in r1 to get alpha_r1 back above 0.5?
    aff2 = dict(aff); k = 0
    while aff2["r1"] < 0.5 and k < 100000:
        aff2 = apply_affinity_update(aff2, "r1", regimes, eta, "eg"); k += 1
    out[f"A2_R{R}_wins_to_recover_after_5000"] = k if k < 100000 else "never (absorbed at 0)"

# ---- A3. Headline SI pipeline uses pure-noise scores
import importlib
up = importlib.import_module("experiments.exp_unified_pipeline")
import inspect
src = inspect.getsource(up.run_niche_population)
out["A3_unified_pipeline_score_is_noise"] = "rng.normal(0.5, 0.15)" in src
regimes = ["r0","r1","r2","r3"]
sis = []
for s in range(30):
    res = up.run_niche_population(regimes, {r:0.25 for r in regimes}, n_agents=8, n_iterations=500,
                                  niche_bonus=0.3, seed=s, lr=up.lr_for_domain(4) if hasattr(up,"lr_for_domain") else 0.1)
    sis.append(res["mean_si"])
out["A3_SI_from_noise_only_mean"] = float(np.mean(sis)); out["A3_SI_from_noise_only_sd"] = float(np.std(sis, ddof=1))
out["A3_task_perf_is_simulated_from_SI"] = "si_bonus = (si - 0.25) * 0.4" in inspect.getsource(up.compute_task_performance)
print(json.dumps(out, indent=1, default=str))
