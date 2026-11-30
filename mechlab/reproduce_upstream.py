"""Reproduction check: does the mechlab port of the reference algorithm match upstream?

Runs the upstream script's own arms and the mechlab ports on the *identical* stream
(the one upstream generates with seed 0) and prints both. Random number streams
differ, so agreement is statistical, not bitwise.

    python -m mechlab.reproduce_upstream            # from the repository root
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mechlab.engine import AlgoConfig, run  # noqa: E402
from mechlab.envs import Env  # noqa: E402


def main(n_trials: int = 20) -> dict:
    from experiments import exp_nonstationary_capacity as up  # upstream, read-only

    R, W = 6, 3
    steps, regimes, methods, react = up.make_nonstationary_stream(R=R, W=W, seed=0)
    up._REACT_CACHE[id(steps)] = react
    env = Env.from_legacy_stream(steps, react, R)
    out = {}
    arms = {
        "gause_K1": ("specialized", 1, AlgoConfig(name="gause_ref", K=1)),
        "gause_K3": ("specialized", 3, AlgoConfig(name="gause_ref", K=3)),
        "monolith_K1": ("monolith", 1, AlgoConfig(name="mono", kind="monolith", mono_K=1)),
        "monolith_K3": ("monolith", 3, AlgoConfig(name="mono", kind="monolith", mono_K=3)),
        "router_K1": ("moe", 1, AlgoConfig(name="router", kind="router", K=1)),
        "router_K3": ("moe", 3, AlgoConfig(name="router", kind="router", K=3)),
    }
    print(f"{'arm':14s}{'upstream overall':>20s}{'mechlab overall':>20s}{'upstream react':>20s}{'mechlab react':>20s}")
    for name, (mode, K, algo) in arms.items():
        uo, ur = up.trials(steps, regimes, methods, K, mode, n_trials=n_trials)
        res = [run(env, algo, s) for s in range(n_trials)]
        mo = np.array([r["loss_2nd"] for r in res])
        mr = np.array([r["post_react_loss"] for r in res])

        def f(x):
            return f"{x.mean():.3f} ± {x.std(ddof=1) / np.sqrt(len(x)):.3f}"

        print(f"{name:14s}{f(uo):>20s}{f(mo):>20s}{f(ur):>20s}{f(mr):>20s}")
        out[name] = {"upstream_overall": float(uo.mean()), "mechlab_overall": float(mo.mean()),
                     "upstream_react": float(ur.mean()), "mechlab_react": float(mr.mean()),
                     "upstream_react_sem": float(ur.std(ddof=1) / np.sqrt(len(ur))),
                     "mechlab_react_sem": float(mr.std(ddof=1) / np.sqrt(len(mr)))}
    return out


if __name__ == "__main__":
    res = main()
    path = Path(__file__).parent / "results" / "reproduce_upstream.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    print("saved", path)
