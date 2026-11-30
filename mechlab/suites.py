"""Experiment suites: named grids of (environment, algorithm) pairs.

``pilot``  one-factor-at-a-time screen around the reference algorithm on the
           development environments, with the matched baselines. Small enough to
           run on two CPU cores in well under an hour.
``smoke``  a few runs, for CI and for checking an installation.

Environment ids follow the PDF plan (E1..E12). Development environments only; the
held-out configurations of M6.3 are defined in ``heldout`` and are not used here.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Tuple

from .engine import AlgoConfig
from .envs import EnvConfig
from .learner import LearnerConfig

ZIPF6 = (0.40, 0.25, 0.15, 0.10, 0.06, 0.04)


def dev_envs() -> Dict[str, Tuple[EnvConfig, int, bool]]:
    """name -> (config, K per learner, transfer-capable learners)."""
    e = {}
    e["E1_stationary"] = (EnvConfig(name="E1_stationary", schedule="iid"), 1, False)
    # M1 check: every method clears the 0.5 success threshold, so a binary
    # transform cannot tell them apart (the PDF's 0.95-vs-0.51 example)
    e["E1b_high_rewards"] = (EnvConfig(name="E1b_high_rewards", schedule="iid", mu_best=0.9, mu_other=0.7), 1, False)
    e["E2_recurring"] = (EnvConfig(name="E2_recurring"), 1, False)
    # capacity axis: same stream, two slots per learner (memory is slack: N*K = 2R)
    e["E2b_recurring_K2"] = (EnvConfig(name="E2b_recurring_K2"), 2, False)
    e["E3_abrupt_drift"] = (EnvConfig(name="E3_abrupt_drift", schedule="iid", drift="abrupt",
                                      drift_every=150), 1, False)
    e["E4_gradual_drift"] = (EnvConfig(name="E4_gradual_drift", schedule="iid", drift="gradual",
                                       drift_every=150, drift_len=100), 1, False)
    e["E5_imbalanced"] = (EnvConfig(name="E5_imbalanced", schedule="iid", regime_probs=ZIPF6), 1, False)
    e["E6_heterogeneous"] = (EnvConfig(name="E6_heterogeneous", hetero=0.5), 1, False)
    e["E7_transfer"] = (EnvConfig(name="E7_transfer", champion_mode="family", n_families=2), 1, True)
    e["E8_few_learners"] = (EnvConfig(name="E8_few_learners", N=3), 2, False)
    e["E9_noisy"] = (EnvConfig(name="E9_noisy", noise=0.3), 1, False)
    e["E10_label_noise"] = (EnvConfig(name="E10_label_noise", label_noise=0.1), 1, False)
    e["E11_recur_drift"] = (EnvConfig(name="E11_recur_drift", drift="on_reactivation", drift_prob=0.5), 1, False)
    e["E12_scarce_transfer"] = (EnvConfig(name="E12_scarce_transfer", N=3, champion_mode="family",
                                          n_families=3), 1, True)
    return e


def heldout_envs() -> Dict[str, Tuple[EnvConfig, int, bool]]:
    """M6.3 held-out configurations. Defined now so they cannot drift later. NOT run in the pilot."""
    h = {}
    zipf12 = tuple(1.0 / (i + 1) for i in range(12))
    h["H1_R12_long_dormancy"] = (EnvConfig(name="H1_R12_long_dormancy", R=12, M=12, N=12, W=4,
                                           n_epochs=36, steps_per_epoch=125), 1, False)
    h["H2_R12_imbalanced"] = (EnvConfig(name="H2_R12_imbalanced", R=12, M=12, N=12, schedule="iid",
                                        n_epochs=36, steps_per_epoch=125, regime_probs=zipf12), 1, False)
    h["H3_gradual_recurring"] = (EnvConfig(name="H3_gradual_recurring", drift="gradual", drift_every=200,
                                           drift_len=150, steps_per_epoch=84), 1, False)
    h["H4_hetero_drift"] = (EnvConfig(name="H4_hetero_drift", hetero=0.5, drift="on_reactivation",
                                      drift_prob=0.3, steps_per_epoch=84), 1, False)
    h["H5_scarce_partial_transfer"] = (EnvConfig(name="H5_scarce_partial_transfer", R=12, M=12, N=4,
                                                 champion_mode="family", n_families=4, family_share=0.7,
                                                 n_epochs=36, steps_per_epoch=84, W=4), 2, True)
    return h


def _ref(N: int, K: int, transfer: bool, **kw) -> AlgoConfig:
    learner = kw.pop("learner", LearnerConfig(transfer=transfer))
    return AlgoConfig(name=kw.pop("name"), N=N, K=K, learner=learner, **kw)


def pilot_algos(N: int, K: int, transfer: bool) -> List[AlgoConfig]:
    L = LearnerConfig(transfer=transfer)
    A: List[AlgoConfig] = []
    # ---------------- matched baselines (N*K slots, 1 update per step)
    A.append(_ref(N, K, transfer, name="base_monolith", kind="monolith"))
    A.append(_ref(N, K, transfer, name="base_first_fit", kind="first_fit"))
    A.append(_ref(N, K, transfer, name="base_random_alloc", kind="random_alloc"))
    A.append(_ref(N, K, transfer, name="base_router_eps0.1", kind="router"))
    A.append(_ref(N, K, transfer, name="base_router_anneal", kind="router", eps_anneal=0.01))
    A.append(_ref(N, K, transfer, name="sky_oracle_assign", kind="oracle_assign"))
    # the same baselines with the M1 options that the GAUSE variants get, so that an
    # adaptation or reward-model gain is not credited to competition
    A.append(_ref(N, K, transfer, name="base_monolith_dts0.98", kind="monolith", learner=replace(L, discount=0.98)))
    A.append(_ref(N, K, transfer, name="base_first_fit_dts0.98", kind="first_fit", learner=replace(L, discount=0.98)))
    A.append(_ref(N, K, transfer, name="base_monolith_staleness", kind="monolith", m5="staleness"))
    A.append(_ref(N, K, transfer, name="base_first_fit_staleness", kind="first_fit", m5="staleness"))
    A.append(_ref(N, K, transfer, name="base_monolith_gauss", kind="monolith", learner=replace(L, policy="ts_gauss")))
    A.append(_ref(N, K, transfer, name="base_first_fit_gauss", kind="first_fit", learner=replace(L, policy="ts_gauss")))
    A.append(_ref(N, K, transfer, name="sky_oracle_assign_gauss", kind="oracle_assign", learner=replace(L, policy="ts_gauss")))
    # unmatched reference: every learner updates every step (N updates per step)
    A.append(_ref(N, K, transfer, name="ref_independent_Nx", kind="independent"))
    # ---------------- reference algorithm and its published variants
    A.append(_ref(N, K, transfer, name="gause_ref"))                         # lam=1.5, commit penalty, EG quality
    A.append(_ref(N, K, transfer, name="gause_lam0.5", lam1=0.5, lam2=0.5))
    A.append(_ref(N, K, transfer, name="gause_paper", lam1=0.3, lam2=0.0, m4="eg_binary", init_noise=0.0))
    # ---------------- M1 method selection (bandit feedback)
    for pol in ("ts_bernoulli", "ts_fractional", "ts_gauss", "ucb1", "swucb", "eps_greedy", "greedy", "exp3", "random", "oracle"):
        A.append(_ref(N, K, transfer, name=f"m1_{pol}", learner=replace(L, policy=pol)))
    A.append(_ref(N, K, transfer, name="m1_dts0.98", learner=replace(L, discount=0.98)))
    # M1 under full information (compared only with each other)
    A.append(_ref(N, K, transfer, name="m1fi_ts_threshold", feedback="full"))
    A.append(_ref(N, K, transfer, name="m1fi_hedge", feedback="full", learner=replace(L, policy="hedge")))
    # ---------------- M2 who learns (PDF versions A..F plus learning utility)
    A.append(_ref(N, K, transfer, name="m2_A_random", m2="random"))
    A.append(_ref(N, K, transfer, name="m2_B_competence", lam1=0.0, lam2=0.0))
    A.append(_ref(N, K, transfer, name="m2_C_bonus_only", lam1=1.5, lam2=0.0))
    A.append(_ref(N, K, transfer, name="m2_D_penalty_only", lam1=0.0, lam2=1.5))
    A.append(_ref(N, K, transfer, name="m2_F_split_coeff", lam1=0.5, lam2=1.5))
    A.append(_ref(N, K, transfer, name="m2_utility", lam1=0.5, lam2=0.0, beta=0.5, gamma=1.0))
    # ---------------- M3 how learning is allocated (all at 1 update per step)
    A.append(_ref(N, K, transfer, name="m3_top2_sample", m3="topk_sample", m3_k=2))
    A.append(_ref(N, K, transfer, name="m3_soft_sample", m3="soft_sample", m3_tau=0.1))
    A.append(_ref(N, K, transfer, name="m3_soft_anneal", m3="soft_sample", m3_tau=0.5, m3_tau_final=0.02))
    A.append(_ref(N, K, transfer, name="m3_top2_split", m3="topk_split", m3_k=2))
    # ---------------- M4 affinity update
    A.append(_ref(N, K, transfer, name="m4_eg_binary", m4="eg_binary"))
    A.append(_ref(N, K, transfer, name="m4_fixed_share0.01", rho=0.01))
    A.append(_ref(N, K, transfer, name="m4_fixed_share0.05", rho=0.05))
    A.append(_ref(N, K, transfer, name="m4_eta_decay", eta_decay=True))
    A.append(_ref(N, K, transfer, name="m4_none", m4="none"))
    # ---------------- M5 when to adapt
    A.append(_ref(N, K, transfer, name="m5_staleness", m5="staleness"))
    A.append(_ref(N, K, transfer, name="m5_detector", m5="detector"))
    A.append(_ref(N, K, transfer, name="m5_clock_affinity", m5="clock", m5_rho_aff=0.002))
    A.append(_ref(N, K, transfer, name="m5_clock_belief", m5="clock", m5_rho_belief=0.995))
    A.append(_ref(N, K, transfer, name="m5_reopen0.05", m5="reopen", reopen_p=0.05))
    # ---------------- serving and memory
    A.append(_ref(N, K, transfer, name="ms_serve_estimate", serve="estimate"))
    A.append(_ref(N, K, transfer, name="m0_evict_affinity", learner=replace(L, evict="affinity")))
    return A


def build(suite: str):
    """Returns list of (EnvConfig, AlgoConfig)."""
    grid = []
    if suite == "pilot":
        for name, (ecfg, K, transfer) in dev_envs().items():
            for algo in pilot_algos(ecfg.N, K, transfer):
                grid.append((ecfg, algo))
    elif suite == "smoke":
        for name in ("E2_recurring", "E6_heterogeneous"):
            ecfg, K, transfer = dev_envs()[name]
            ecfg = replace(ecfg, n_epochs=6)
            for algo in pilot_algos(ecfg.N, K, transfer)[:9]:
                grid.append((ecfg, algo))
    else:
        raise ValueError(f"unknown suite {suite!r}")
    return grid
