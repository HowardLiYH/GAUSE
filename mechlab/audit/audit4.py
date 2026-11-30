"""Random-winner null with each domain's own regime frequencies. Run: python audit4.py <repo>"""
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
from experiments import exp_unified_pipeline as up
from experiments._affinity_update import eg_eta_for_regimes
def si(a):
    a = a / a.sum(); h = -(a * np.log(a + 1e-300)).sum(); return 1 - h / np.log(len(a))
readme_lambda0 = {"crypto":0.613,"commodities":0.588,"weather":0.614,"solar":0.499,"traffic":0.739,"air_quality":0.844}
vals = []
for dom, cfg in up.DOMAIN_CONFIG.items():
    regs = cfg["regimes"]; p = np.array([cfg["probs"][r] for r in regs], float); p /= p.sum()
    R = len(regs); eta = eg_eta_for_regimes(R); rng = np.random.default_rng(0); out = []
    for _ in range(3000):
        n = rng.binomial(500, 1/8); W = rng.multinomial(n, p); out.append(si(np.exp(eta * (W - W.max()))))
    vals.append(np.mean(out))
    print(f"{dom:12s} R={R} probs={np.round(p,2)}  null SI={np.mean(out):.3f}   README lambda=0 SI={readme_lambda0.get(dom)}")
print("mean null SI", round(float(np.mean(vals)),3), " README mean", 0.650)
