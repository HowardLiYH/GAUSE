"""Tests for the mechanism-testing framework.

    python -m pytest mechlab/tests -q
"""
from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mechlab.engine import AlgoConfig, run, upstream_eta  # noqa: E402
from mechlab.envs import Env, EnvConfig  # noqa: E402
from mechlab.learner import LearnerConfig, SlotLearner  # noqa: E402
from mechlab.suites import build, dev_envs, heldout_envs, pilot_algos  # noqa: E402

SHORT = EnvConfig(name="short", n_epochs=8)


# ----------------------------------------------------------------- affinity mathematics
def _eg_run(R, eta, n, rho=0.0):
    """Apply n consecutive wins in regime 0 with the engine's log-domain update."""
    loga = np.log(np.full(R, 1.0 / R))
    for _ in range(n):
        loga[0] += eta
        m = loga.max()
        loga -= m + math.log(np.exp(loga - m).sum())
        if rho > 0:
            loga = np.log((1 - rho) * np.exp(loga) + rho / R)
    return loga


@pytest.mark.parametrize("R", [4, 6, 8, 12])
def test_eg_closed_form_matches_pdf_formula(R):
    eta = upstream_eta(R)
    for n in (1, 5, 20):
        a = math.exp(_eg_run(R, eta, n)[0])
        assert a == pytest.approx(math.exp(n * eta) / (math.exp(n * eta) + R - 1), rel=1e-12)


@pytest.mark.parametrize("R", [4, 8, 12])
def test_eg_log_domain_never_absorbs(R):
    """Upstream float64 code reaches exactly 0 for R >= 7 and can never recover."""
    eta = upstream_eta(R)
    loga = _eg_run(R, eta, 5000)
    assert np.all(np.isfinite(loga))
    assert math.exp(loga[0]) == pytest.approx(1.0)
    # exact log-ratio: eta per win, no saturation
    assert loga[0] - loga[1] == pytest.approx(5000 * eta, rel=1e-9)


def test_fixed_share_bounds_and_bounded_recovery():
    R, eta, rho = 6, upstream_eta(6), 0.02
    loga = _eg_run(R, eta, 5000, rho=rho)
    a = np.exp(loga)
    assert a.sum() == pytest.approx(1.0)
    assert a.min() >= rho / R - 1e-12
    assert a.max() <= 1 - rho * (R - 1) / R + 1e-12
    # recovery of another regime takes a tenure-independent number of wins
    def wins_to_recover(tenure):
        la = _eg_run(R, eta, tenure, rho=rho)
        k = 0
        while math.exp(la[1]) < 0.5:
            la[1] += eta
            m = la.max()
            la -= m + math.log(np.exp(la - m).sum())
            la = np.log((1 - rho) * np.exp(la) + rho / R)
            k += 1
        return k
    assert wins_to_recover(50) == wins_to_recover(5000) <= 20


# ----------------------------------------------------------------- learner and memory
def test_lru_eviction_and_capacity():
    rng = np.random.default_rng(0)
    L = SlotLearner(0, LearnerConfig(K=2), M=4, rng=rng)
    for lab in (0, 1):
        L.update(lab, 0, 1.0)
    L.update(0, 0, 1.0)            # touch 0 -> label 1 is now least recently used
    assert L.eviction_victim(2) == 1
    L.update(2, 0, 1.0)
    assert set(L.slots) == {0, 2} and L.evictions == 1
    assert not L.competent(1) and L.greedy(1) is None


def test_transfer_fallback_uses_same_family_slot():
    rng = np.random.default_rng(0)
    fam = np.array([0, 1, 0, 1])
    L = SlotLearner(0, LearnerConfig(K=1, transfer=True), M=3, rng=rng, family=fam)
    for _ in range(20):
        L.update(0, 2, 1.0)
    assert L.competent(2) and L.greedy(2) == 2     # same family as label 0
    assert not L.competent(1)                       # other family


@pytest.mark.parametrize("policy", ["ts_threshold", "ts_bernoulli", "ts_fractional", "ts_gauss",
                                    "ucb1", "swucb", "eps_greedy", "greedy", "exp3"])
def test_every_bandit_policy_finds_a_clearly_best_method(policy):
    rng = np.random.default_rng(1)
    L = SlotLearner(0, LearnerConfig(K=1, policy=policy), M=4, rng=rng)
    means = np.array([0.2, 0.2, 0.9, 0.2])
    picks = []
    for t in range(600):
        m = L.select(0) if t else 0
        L.update(0, m, float(np.clip(means[m] + 0.05 * rng.standard_normal(), 0, 1)))
        picks.append(m)
    # sliding-window UCB keeps exploring by design (window 50, four methods)
    assert np.mean(np.array(picks[300:]) == 2) > (0.5 if policy == "swucb" else 0.7)


def test_full_information_updates_all_methods():
    rng = np.random.default_rng(0)
    L = SlotLearner(0, LearnerConfig(K=1, policy="hedge"), M=3, rng=rng)
    for _ in range(30):
        L.update(0, 0, 0.0, full_rewards=np.array([0.1, 0.9, 0.1]))
    assert L.greedy(0) == 1 and L.slots[0].n.min() == 30


# ----------------------------------------------------------------- environment
def test_stream_depends_only_on_env_seed():
    e1, e2 = Env(SHORT, 5), Env(SHORT, 5)
    assert np.array_equal(e1.regime, e2.regime) and np.array_equal(e1.z, e2.z)
    assert not np.array_equal(Env(SHORT, 6).regime, e1.regime)


def test_rewards_bounded_and_champion_is_best():
    env = Env(replace(SHORT, hetero=0.5, mu_spread=0.05), 0)
    for t in range(0, env.T, 37):
        r, label, reward, loss, mloss = env.step(t)
        assert reward.min() >= 0 and reward.max() <= 1
        assert np.all(mloss.argmin(axis=1) == env.champ[t, r])


def test_reactivation_and_drift_flags():
    env = Env(replace(SHORT, n_epochs=12, drift="on_reactivation"), 0)
    assert env.react_first.sum() > 0 and env.drift_first.sum() > 0
    # every drift-on-reactivation event is observed at the regime's first return
    assert np.all(env.changed_since_seen[env.react_first])
    plain = Env(replace(SHORT, n_epochs=12), 0)
    assert not plain.changed_since_seen.any() and not plain.drift_win.any()


def test_label_noise_rate():
    env = Env(replace(SHORT, n_epochs=40, label_noise=0.2), 0)
    assert (env.label != env.regime).mean() == pytest.approx(0.2, abs=0.03)


# ----------------------------------------------------------------- engine
def test_runs_are_deterministic_including_seed_zero():
    """Regression for the upstream bug where seed=0 left agents unseeded."""
    env = Env(SHORT, 0)
    algo = AlgoConfig(name="g")
    a, b, c = run(env, algo, 0), run(env, algo, 0), run(env, algo, 1)
    assert a.keys() == b.keys()
    assert all(a[k] == b[k] or (math.isnan(a[k]) and math.isnan(b[k])) for k in a)
    assert a["regret"] != c["regret"]


def test_algorithm_seed_does_not_change_the_stream():
    env = Env(SHORT, 3)
    before = env.regime.copy(), env.z.copy()
    run(env, AlgoConfig(name="g"), 0)
    run(env, AlgoConfig(name="g"), 9)
    assert np.array_equal(before[0], env.regime) and np.array_equal(before[1], env.z)


@pytest.mark.parametrize("m3", ["wta", "topk_sample", "soft_sample", "topk_split", "soft_split"])
def test_update_budget_is_matched_across_allocations(m3):
    env = Env(SHORT, 0)
    out = run(env, AlgoConfig(name="x", m3=m3), 0)
    assert out["updates"] == pytest.approx(env.T)        # exactly one update per step
    assert out["evals"] == env.T * env.N


@pytest.mark.parametrize("kind,evals_per_step", [("monolith", 1), ("first_fit", 1), ("random_alloc", 1),
                                                 ("router", 1), ("oracle_assign", 1)])
def test_baselines_use_one_update_per_step(kind, evals_per_step):
    env = Env(SHORT, 0)
    out = run(env, AlgoConfig(name="b", kind=kind), 0)
    assert out["updates"] == env.T and out["evals"] == env.T * evals_per_step
    assert out["slots"] == 6


def test_independent_baseline_is_flagged_by_its_budget():
    env = Env(SHORT, 0)
    out = run(env, AlgoConfig(name="i", kind="independent"), 0)
    assert out["updates"] == env.T * env.N


def test_centered_paper_score_equals_bonus_only_score():
    """R + lam*(a - 1/R) and R + lam*a pick the same winner: the constant cancels.

    The engine implements the bonus-only form, so the paper's centered form is not a
    separate experimental factor.
    """
    rng = np.random.default_rng(0)
    for _ in range(200):
        q, a = rng.random(6), rng.dirichlet(np.ones(4), size=6)[:, 2]
        assert np.argmax(q + 0.3 * (a - 0.25)) == np.argmax(q + 0.3 * a)


def test_matched_memory_monolith_does_not_forget_when_slots_cover_regimes():
    env = Env(replace(SHORT, n_epochs=18), 0)
    out = run(env, AlgoConfig(name="m", kind="monolith"), 0)       # 6 slots, 6 regimes
    assert out["evictions"] == 0 and out["forgetting"] == pytest.approx(0.0, abs=1e-9)
    small = run(env, AlgoConfig(name="m1", kind="monolith", mono_K=1), 0)
    assert small["evictions"] > 0 and small["zero_shot_regret"] > out["zero_shot_regret"]


def test_oracle_method_policy_has_zero_regret_when_learners_are_identical():
    env = Env(SHORT, 0)
    algo = AlgoConfig(name="o", kind="first_fit", learner=LearnerConfig(policy="oracle"))
    assert run(env, algo, 0)["regret"] == pytest.approx(0.0, abs=1e-9)


def test_lock_in_condition_at_lambda_1_5():
    """With q in [0, 1] and lam = 1.5 a concentrated incumbent cannot be displaced."""
    R, lam = 6, 1.5
    inc = np.zeros(R); inc[0] = 1.0
    uncommitted = np.full(R, 1.0 / R)
    committed = np.zeros(R); committed[1] = 1.0
    def score(q, a, r=0):
        return q + lam * a[r] - lam * (a.max() - a[r])
    assert score(0.0, inc) > score(1.0, uncommitted)
    assert score(0.0, inc) > score(1.0, committed)
    lam = 0.3
    assert score(0.0, inc) < score(1.0, uncommitted)     # at the paper's value competition stays open


def test_suites_are_well_formed():
    for suite in ("smoke", "pilot"):
        grid = build(suite)
        assert grid
        for ecfg, algo in grid:
            assert algo.kind == "monolith" or algo.N == ecfg.N
    names = [a.name for a in pilot_algos(6, 1, False)]
    assert len(names) == len(set(names))
    assert not set(dev_envs()) & set(heldout_envs())


def test_smoke_suite_end_to_end(tmp_path):
    from mechlab import report
    from mechlab import run as runner
    out = tmp_path / "smoke"
    assert runner.main(["--suite", "smoke", "--seeds", "2", "--workers", "1", "--out", str(out)]) == 0
    n1 = sum(1 for _ in open(out / "runs.jsonl"))
    assert runner.main(["--suite", "smoke", "--seeds", "2", "--workers", "1", "--out", str(out)]) == 0
    assert sum(1 for _ in open(out / "runs.jsonl")) == n1          # resumable: nothing re-run
    assert report.main(["--in", str(out)]) == 0
    assert (out / "summary.csv").exists() and (out / "manifest.json").exists()


@pytest.mark.slow
def test_reference_port_reproduces_upstream_numbers():
    """The mechlab port of the reference algorithm matches the upstream script."""
    from mechlab.reproduce_upstream import main
    res = main(n_trials=12)
    for arm, r in res.items():
        tol = 4 * math.hypot(r["upstream_react_sem"], r["mechlab_react_sem"]) + 0.01
        assert abs(r["upstream_react"] - r["mechlab_react"]) < tol, arm
        assert abs(r["upstream_overall"] - r["mechlab_overall"]) < 0.03, arm
