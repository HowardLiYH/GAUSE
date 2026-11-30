"""Read-only diagnostics of the pinned GAUSE reference; NOT a mechanism sweep.

Run with Python + NumPy + pandas. No downloads, training datasets or GPU needed.
Every check describes what it actually establishes, including known defects.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import shlex
import subprocess
import sys
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference"
sys.path.insert(0, str(REF))
import numpy as np
from experiments._affinity_update import apply_affinity_update
from src.agents.method_selector import MethodBelief
from src.agents.niche_population import NicheAgent, NichePopulation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Refusing to overwrite an existing diagnostic result")
    checks = []

    def record(name, status, evidence):
        checks.append(dict(name=name, status=status, evidence=evidence))

    regimes = ["r0", "r1", "r2", "r3"]
    a = NicheAgent("probe", regimes, seed=42, methods=["m0"], learning_rate=.1)
    max_error = 0.
    for n in range(1, 101):
        a._update_niche_affinity_eg("r0")
        expected = 1 / (1 + 3 * math.exp(-n * .1))
        max_error = max(max_error, abs(a.niche_affinity["r0"] - expected))
    assert max_error < 1e-12
    record("EG matches the uniform-start closed form for 100 unit wins", "verified", max_error)

    seq = ["r0", "r1", "r0", "r3", "r2"] * 10
    def eg_sequence(sequence):
        x = dict.fromkeys(regimes, .25)
        for r in sequence:
            x = apply_affinity_update(x, r, regimes, eta=.1)
        return np.array(list(x.values()))
    err = float(np.max(abs(eg_sequence(seq) - eg_sequence(reversed(seq)))))
    assert err < 1e-12
    record("EG order invariance for a FIXED per-agent event multiset", "verified", err)

    a = NicheAgent("long", regimes, seed=42, methods=["m0"], learning_rate=1.)
    first_zero = None
    for n in range(1, 2001):
        a._update_niche_affinity_eg("r0")
        if min(a.niche_affinity.values()) == 0:
            first_zero = n
            break
    assert first_zero is not None
    record("Strict positivity fails in floating point", "defect reproduced",
           dict(eta=1., first_zero_win=first_zero, affinity=a.niche_affinity))

    overflow = None
    try:
        apply_affinity_update(dict.fromkeys(regimes, .25), "r0", regimes, eta=1000.)
    except OverflowError as exc:
        overflow = type(exc).__name__
    assert overflow
    record("Unvalidated large eta overflows exp", "defect reproduced", overflow)

    belief = MethodBelief()
    assert belief.alpha == 2 and belief.beta == 2
    record("Core default prior is Beta(2,2), paper initializes Beta(1,1)",
           "mismatch reproduced", [belief.alpha, belief.beta])

    pop = NichePopulation(n_agents=1, regimes=regimes, methods=["m0"], seed=42)
    for _ in range(100):
        pop.run_iteration(None, "r0", lambda methods, prices: 0.)
    belief = pop.agents["agent_0"].beliefs["r0"]["m0"]
    assert belief.beta == 2 and belief.alpha == 102
    record("Zero-quality winner receives only success evidence", "behavior reproduced",
           dict(raw_reward=0., steps=100, alpha=belief.alpha, beta=belief.beta,
                posterior_mean=belief.mean))

    def agent_rng_states(seed):
        p = NichePopulation(n_agents=2, regimes=regimes, methods=["m0"], seed=seed)
        return [x.rng.bit_generator.state for x in p.agents.values()]
    zero_equal = agent_rng_states(0) == agent_rng_states(0)
    positive_equal = agent_rng_states(42) == agent_rng_states(42)
    assert not zero_equal and positive_equal
    record("Seed 0 falls through to entropy-seeded agents", "defect reproduced",
           dict(seed_0_repeats=zero_equal, seed_42_repeats=positive_equal))

    affinity = np.array([[.6, .4], [.3, .7]])
    q = np.array([.5, .7])
    lam = .3
    paper = q + lam * (affinity[:, 0] - .5)
    core = q + np.where(affinity.argmax(1) == 0,
                        lam * affinity[:, 0], -lam * .3 * (1-affinity[:, 0]))
    neural = q + lam*affinity[:, 0] - lam*(affinity.max(1)-affinity[:, 0])
    assert int(paper.argmax()) != int(core.argmax())
    record("Paper/core/neural competition rules disagree on a concrete state", "mismatch reproduced",
           dict(q=q.tolist(), affinity=affinity.tolist(), lam=lam,
                paper_scores=paper.tolist(), core_scores=core.tolist(),
                neural_scores=neural.tolist()))

    # The page-10 example does not specify future demand or the serving rule.
    best_before = max(.95, .70)
    system_gain_a = max(.96, .70) - best_before
    system_gain_b = max(.95, .85) - best_before
    assert system_gain_a > system_gain_b
    record("Individual learning progress can disagree with population utility", "counterexample",
           dict(serving_rule="best current accuracy on this one task",
                individual_gains=[.01, .15], population_gains=[system_gain_a, system_gain_b]))

    # Equal concentrated identities can still leave three of four regimes uncovered.
    record("High SI does not imply functional coverage", "counterexample",
           dict(affinities=[[1., 0., 0., 0.]]*4, mean_affinity_SI=1.,
                stipulated_competent_regimes_per_learner=[[0]]*4, coverage=.25))

    # Reward dependence alone does not force destructive foreign updates.
    # Route each active task to its higher-quality expert. Dormant r0's holder idles.
    quality = np.array([[.9, .1], [.1, .9]])
    stores = [OrderedDict(r0=7.), OrderedDict(r1=3.)]
    before = stores[0]["r0"]
    for _ in range(1000):
        w = int(quality[:, 1].argmax())
        stores[w]["r1"] += 1.
    assert stores[0]["r0"] == before
    record("Reward-based routing can retain by avoiding foreign updates", "counterexample",
           dict(capacity_each=1, active_regime="r1", dormant_regime="r0",
                quality=quality.tolist(), dormant_state_before=before,
                dormant_state_after=stores[0]["r0"]))

    # Tiny throughput probe of the unmodified core, not a task-performance experiment.
    bench = []
    for rep in range(3):
        environment_seed, algorithm_seed = 1000 + rep, 2000 + rep
        rng = np.random.default_rng(environment_seed)
        stream = rng.integers(0, 4, 2000)
        rewards = rng.random((2000, 4))
        p = NichePopulation(n_agents=8, regimes=regimes,
                            methods=[f"m{i}" for i in range(4)], seed=algorithm_seed)
        start = time.perf_counter()
        for t, r in enumerate(stream):
            row = rewards[t]
            p.run_iteration(None, regimes[r], lambda methods, prices: float(row[int(methods[0][1:])]))
        seconds = time.perf_counter()-start
        bench.append(dict(environment_seed=environment_seed, algorithm_seed=algorithm_seed,
                          steps=2000, N=8, R=4, M=4, seconds=seconds,
                          reward_table_sha256=hashlib.sha256(rewards.tobytes()).hexdigest(),
                          stream_sha256=hashlib.sha256(stream.tobytes()).hexdigest(),
                          quality_evaluations=2000*8, belief_updates=2000))

    manifest = json.loads((ROOT / "audit/reference_manifest.json").read_text())
    changed = [x["path"] for x in manifest["tracked_files"]
               if hashlib.sha256((REF/x["path"]).read_bytes()).hexdigest() != x["sha256"]]
    assert not changed
    median = float(np.median([b["seconds"] for b in bench]))
    hardware = {}
    for key in ["machdep.cpu.brand_string", "hw.memsize", "hw.logicalcpu"]:
        probe = subprocess.run(["sysctl", "-n", key], text=True, capture_output=True)
        hardware[key] = probe.stdout.strip() if probe.returncode == 0 else "unavailable in sandbox"
    result = dict(kind="preliminary audit diagnostics, not M1-M6 results",
                  timestamp_utc=datetime.now(timezone.utc).isoformat(),
                  reference_commit=manifest["commit"],
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  command=shlex.join([sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:]]),
                  python=sys.version, numpy=np.__version__, platform=platform.platform(),
                  hardware=hardware,
                  checks=checks, throughput=bench, median_seconds_per_2000_steps=median,
                  illustrative_serial_hours_32x12x20x3x10000=median*5*32*12*20*3/3600,
                  timing_caveat="Core throughput only; new learners, probes, statistics, I/O and tuning need separate pilots.",
                  reference_tracked_files_changed=changed)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(dict(checks_completed=len(checks),checks=checks,
                          median_seconds_per_2000_steps=median,
                          illustrative_serial_hours=result["illustrative_serial_hours_32x12x20x3x10000"],
                          reference_changed=changed,output=str(args.output)),indent=2))


if __name__ == "__main__":
    main()
