"""Audit of the headline retention experiment. Run: python audit2.py <repo>"""
import sys, json
import numpy as np
repo = sys.argv[1]; sys.path.insert(0, repo)
from experiments import exp_nonstationary_capacity as E
from experiments._affinity_update import apply_affinity_update, eg_eta_for_regimes
out = {}
R, W = 6, 3
steps, regimes, methods, react = E.make_nonstationary_stream(R=R, W=W, seed=0)
E._REACT_CACHE[id(steps)] = react
def ms(a): 
    a = np.asarray(a, float); return [round(float(np.nanmean(a)),3), round(float(np.nanstd(a, ddof=1)/np.sqrt(len(a))),3)]
def T(K, mode, **kw):
    o, r = E.trials(steps, regimes, methods, K, mode, n_trials=20, **kw); return {"overall": ms(o), "post_react": ms(r)}
# (a) reproduce headline at K=1
for mode in ["monolith", "moe", "random", "diversity", "specialized"]:
    out[f"a_K1_{mode}"] = T(1, mode)
# (b) matched TOTAL capacity: population at K=1 holds N*K = 6 slots; give the monolith 6 slots
out["b_monolith_K6_total_slots_matched"] = T(6, "monolith")
out["b_monolith_K3"] = T(3, "monolith"); out["b_specialized_K3_(18 slots)"] = T(3, "specialized")
# (d) router exploration rate
for eps in [0.1, 0.02, 0.0]:
    out[f"d_K1_moe_eps{eps}"] = T(1, "moe", eps_route=eps)
    out[f"d_K3_moe_eps{eps}"] = T(3, "moe", eps_route=eps)
# (e) lambda sensitivity of the specialized arm (default lam=1.5; paper canonical 0.3)
for lam in [1.5, 0.5, 0.3, 0.0]:
    out[f"e_K1_specialized_lam{lam}"] = T(1, "specialized", lam=lam)
# (f) float64 absorption at R>=7 with the repo's eta rescale
for Rr in (7, 8, 12):
    eta = eg_eta_for_regimes(Rr); regs = [f"r{i}" for i in range(Rr)]
    aff = {r: 1.0/Rr for r in regs}; first_zero = None
    for n in range(1, 4001):
        aff = apply_affinity_update(aff, "r0", regs, eta, "eg")
        if first_zero is None and min(aff.values()) == 0.0: first_zero = n; break
    k = 0; aff2 = dict(aff)
    while aff2["r1"] < 0.5 and k < 20000:
        aff2 = apply_affinity_update(aff2, "r1", regs, eta, "eg"); k += 1
    out[f"f_R{Rr}"] = {"eta": round(eta,3), "first_exact_zero_after_n_wins": first_zero, "recoverable": k < 20000}
print(json.dumps(out, indent=1))
