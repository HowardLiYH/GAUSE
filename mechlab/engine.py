"""Population engine: the GAUSE reference algorithm with swappable mechanisms, plus
the reference baselines. One function, :func:`run`, executes one (env, algo, seed).

Mechanisms (see docs/mechanism_investigation/PROTOCOL.md)

  M0  memory        per-learner slots, eviction rule            LearnerConfig.K / .evict
  M1  method choice selection policy inside a slot             LearnerConfig.policy
  M2  who learns    S = q + lam1*a - lam2*(max a - a) + beta*G - gamma*D
  M3  how much      map from scores to a split of the per-step update budget
  M4  affinity      what an update does to the learner's affinity row
  M5  adaptation    when beliefs / affinities are discounted, reset or re-opened
  MS  who acts      which learner serves the task

Resource accounting is explicit: every run reports the number of learner updates,
the number of learner evaluations, the number of memory slots and evictions.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .envs import Env, stable_hash
from .learner import LearnerConfig, SlotLearner

KINDS = ("gause", "monolith", "first_fit", "random_alloc", "independent", "router", "oracle_assign")


@dataclass(frozen=True)
class AlgoConfig:
    name: str
    kind: str = "gause"
    N: int = 6
    K: int = 1
    learner: LearnerConfig = field(default_factory=LearnerConfig)
    feedback: str = "bandit"        # "bandit" | "full"
    # ---- M2
    m2: str = "score"               # "score" | "random"
    lam1: float = 1.5               # affinity bonus
    lam2: float = 1.5               # commitment penalty
    beta: float = 0.0               # learning potential G
    gamma: float = 0.0              # interference cost D
    # ---- M3
    m3: str = "wta"                 # wta | topk_sample | soft_sample | topk_split | soft_split
    m3_k: int = 2
    m3_tau: float = 0.1
    m3_tau_final: float = 0.0       # > 0: anneal tau geometrically from m3_tau to this
    budget: int = 1                 # learner updates per step
    # ---- M4
    m4: str = "eg_quality"          # eg_quality | eg_binary | none
    eta: float = -1.0               # < 0: upstream rescale 0.1 * (R^2 - R + 1) / (R - 1)
    eta_decay: bool = False         # eta_t = eta / sqrt(1 + own updates)
    rho: float = 0.0                # fixed share, applied on the learner's own updates
    init_noise: float = 0.05
    # ---- M5
    m5: str = "none"                # none | clock | staleness | detector | reopen
    m5_rho_aff: float = 0.0         # clock: per-step pull of every affinity row toward uniform
    m5_rho_belief: float = 1.0      # clock: per-step discount of every held slot (1 = off)
    stale_q: float = 0.45
    stale_min: float = 6.0
    stale_ema: float = 0.3
    ph_delta: float = 0.05          # detector: Page-Hinkley tolerance
    ph_h: float = 2.0               # detector: Page-Hinkley threshold
    reopen_p: float = 0.0           # reopen: per-step probability of an open (affinity-free) round
    reopen_len: int = 30            # detector: open rounds for the label after an alarm
    # ---- serving
    serve: str = "affinity"         # affinity | estimate
    # ---- baselines
    eps_route: float = 0.1
    gate_lr: float = 0.2
    eps_anneal: float = 0.0         # eps_t = eps_route / (1 + eps_anneal * t)
    mono_K: int = 0                 # monolith slots; 0 -> N * K (matched total memory)

    def key(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @property
    def total_slots(self) -> int:
        if self.kind == "monolith":
            return self.mono_K or self.N * self.K
        return self.N * self.K


def upstream_eta(R: int) -> float:
    """The rescale used by every upstream EG experiment (experiments/_affinity_update.py)."""
    return 0.1 * (R * R - R + 1) / (R - 1) if R > 1 else 0.1


def _logsumexp(x: np.ndarray) -> float:
    m = float(x.max())
    return m + math.log(float(np.exp(x - m).sum()))


class _Recorder:
    """Collects the task-level metrics and the mechanistic diagnostics for one run."""

    def __init__(self, env: Env, probe_every: int):
        self.env, self.probe_every = env, probe_every
        T, R = env.T, env.R
        self.loss = np.zeros(T)
        self.regret = np.zeros(T)
        self.half = T // 2
        self.probe_sum = np.zeros(R)
        self.probe_cnt = 0
        self.cover_sum = 0.0
        self.last_probe = np.full(R, np.nan)
        self.zero_shot: List[float] = []
        self.forgetting: List[float] = []
        self.stale: List[float] = []
        self.last_served: Dict[int, int] = {}
        self.switches = 0
        self.seen = 0
        self.redund_sum = 0.0
        self.si_sum = 0.0
        self.amax_sum = 0.0
        self.diag_cnt = 0

    def summary(self) -> Dict[str, float]:
        env, h = self.env, self.half

        def _m(mask):
            return float(self.regret[mask].mean()) if mask.any() else float("nan")

        def _ml(mask):
            return float(self.loss[mask].mean()) if mask.any() else float("nan")

        def _avg(xs):
            return float(np.mean(xs)) if len(xs) else float("nan")

        idx = np.arange(env.T)
        per_regime = self.probe_sum / max(self.probe_cnt, 1)
        return {
            "regret": float(self.regret.sum()),
            "regret_rate": float(self.regret.mean()),
            "regret_rate_2nd": float(self.regret[h:].mean()),
            "loss": float(self.loss.mean()),
            "loss_2nd": float(self.loss[h:].mean()),
            "post_react_loss": _ml(env.react),
            "post_react_regret": _m(env.react),
            "post_drift_regret": _m(env.drift_win),
            "zero_shot_regret": _avg(self.zero_shot),
            "forgetting": _avg(self.forgetting),
            "stale_regret": _avg(self.stale),
            "macro_regret": float(per_regime.mean()) if self.probe_cnt else float("nan"),
            "worst_regime_regret": float(per_regime.max()) if self.probe_cnt else float("nan"),
            "coverage": self.cover_sum / max(self.probe_cnt, 1),
            "switch_rate": self.switches / max(self.seen, 1),
            "redundancy": self.redund_sum / max(self.diag_cnt, 1),
            "si_mean": self.si_sum / max(self.diag_cnt, 1),
            "aff_max_mean": self.amax_sum / max(self.diag_cnt, 1),
        }


def run(env: Env, algo: AlgoConfig, seed: int, probe_every: int = 20) -> Dict[str, float]:
    """Execute one run and return its metrics. Deterministic in (env, algo, seed)."""
    if algo.kind not in KINDS:
        raise ValueError(f"unknown kind {algo.kind!r}")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0xA1, stable_hash(algo.key())]))
    R, M, T = env.R, env.M, env.T
    single = algo.kind == "monolith"
    N = 1 if single else algo.N
    if not single and N != env.N:
        raise ValueError(f"algo.N={N} must equal env.N={env.N}")
    K = (algo.mono_K or algo.N * algo.K) if single else algo.K
    lcfg = LearnerConfig(**{**asdict(algo.learner), "K": K})
    full = algo.feedback == "full"
    if lcfg.policy in ("hedge",) and not full:
        raise ValueError("hedge needs feedback='full'")
    learners = [SlotLearner(i, lcfg, M, rng, env.family) for i in range(N)]
    rec = _Recorder(env, probe_every)

    eta0 = algo.eta if algo.eta >= 0 else upstream_eta(R)
    alpha = 1.0 / R + algo.init_noise * rng.random((N, R))
    alpha /= alpha.sum(axis=1, keepdims=True)
    loga = np.log(alpha)
    nupd = np.zeros(N)
    gate = np.zeros((R, N))
    owner: Dict[int, int] = {}
    owned = np.zeros(N, int)
    ph_mean = np.zeros(R); ph_n = np.zeros(R); ph_c = np.zeros(R); ph_min = np.zeros(R)
    open_left = np.zeros(R, int)
    updates = 0.0
    evals = 0
    alarms = 0
    resets = 0

    def view(arr: np.ndarray) -> np.ndarray:
        """Per-learner rows; a monolith is one learner of average skill."""
        return arr.mean(axis=0, keepdims=True) if single else arr

    if algo.kind == "oracle_assign":
        from scipy.optimize import linear_sum_assignment
        probs = np.asarray(env.cfg.regime_probs, float) if env.cfg.regime_probs else np.ones(R)
        value = np.stack([env.mean_reward(0, r).max(axis=1) for r in range(R)], axis=1)  # [N, R]
        cost = -np.repeat(value * probs[None, :], algo.K, axis=0)                      # [N*K, R]
        rows, cols = linear_sum_assignment(cost)
        for row, col in zip(rows, cols):
            owner[int(col)] = int(row // algo.K)
        for r in range(R):
            if r not in owner:
                owner[r] = int(np.argmax(value[:, r]))

    def alpha_now() -> np.ndarray:
        return np.exp(loga)

    def server(label: int, a: np.ndarray) -> int:
        """MS: which learner acts on this label."""
        if single:
            return 0
        if algo.kind in ("first_fit", "oracle_assign"):
            return owner.get(label, 0)
        if algo.kind == "router":
            return int(np.argmax(gate[label]))
        comp = [i for i in range(N) if learners[i].competent(label)]
        if algo.kind in ("random_alloc", "independent"):
            if not comp:
                return 0
            return max(comp, key=lambda i: learners[i].evidence(label))
        if not comp:
            return int(np.argmax(a[:, label]))
        if algo.serve == "estimate":
            return max(comp, key=lambda i: learners[i].best_estimate(label))
        return max(comp, key=lambda i: a[i, label])

    def probe(regime: int, t: int, a: np.ndarray):
        """Greedy population regret on a regime, and whether it counts as covered."""
        ml_all = env.mean_loss(t, regime)
        ml = view(ml_all)
        j = server(regime, a)
        g = learners[j].greedy(regime)
        best = float(ml_all.min())      # population oracle: best learner, best method
        guess = float(ml_all.mean())
        val = (float(ml[j].mean()) if g is None else float(ml[j, g])) - best
        return val, val <= 0.1 * (guess - best) + 1e-12

    def affinity_step(i: int, label: int, gain: float) -> None:
        eta = eta0 / math.sqrt(1.0 + nupd[i]) if algo.eta_decay else eta0
        loga[i, label] += eta * gain
        loga[i] -= _logsumexp(loga[i])
        if algo.rho > 0:
            loga[i] = np.log((1.0 - algo.rho) * np.exp(loga[i]) + algo.rho / R)

    def soften(i: int, label: int) -> None:
        a = np.exp(loga[i])
        a[label] = 0.5 * a[label] + 0.5 / R
        loga[i] = np.log(a / a.sum())

    for t in range(T):
        regime, label, reward, loss, mloss = env.step(t)
        best_loss = float(mloss.min())  # population oracle: best learner, best method
        reward, loss, mloss = view(reward), view(loss), view(mloss)
        a = alpha_now()

        # ---- zero-shot measurements, before anyone acts or learns on this visit
        if env.react_first[t] or env.drift_first[t]:
            val, _ = probe(regime, t, a)
            if env.react_first[t]:
                rec.zero_shot.append(val)
                if env.changed_since_seen[t]:
                    rec.stale.append(val)
                elif not math.isnan(rec.last_probe[regime]):
                    rec.forgetting.append(val - rec.last_probe[regime])
            elif env.drift_first[t]:
                rec.stale.append(val)

        # ---- M5 clock triggers (global time)
        if algo.kind == "gause" and algo.m5 == "clock":
            if algo.m5_rho_aff > 0:
                loga = np.log((1.0 - algo.m5_rho_aff) * a + algo.m5_rho_aff / R)
                a = alpha_now()
            if algo.m5_rho_belief < 1.0:
                for L in learners:
                    L.discount_all(algo.m5_rho_belief)

        true_mean = 1.0 - mloss if lcfg.policy == "oracle" else None

        # ---- learning allocation
        if algo.kind == "gause":
            sel = [L.select(label, None if true_mean is None else true_mean[i]) for i, L in enumerate(learners)]
            evals += N
            q = reward[np.arange(N), sel]
            is_open = open_left[label] > 0 or (algo.m5 == "reopen" and rng.random() < algo.reopen_p)
            if open_left[label] > 0:
                open_left[label] -= 1
            if algo.m2 == "random":
                S = rng.random(N)
            else:
                S = q.copy()
                if not is_open:
                    a_r = a[:, label]
                    S += algo.lam1 * a_r - algo.lam2 * (a.max(axis=1) - a_r)
                if algo.beta:
                    S += algo.beta * np.array([1.0 / math.sqrt(1.0 + L.evidence(label)) for L in learners])
                if algo.gamma:
                    D = np.zeros(N)
                    for i, L in enumerate(learners):
                        victim = L.eviction_victim(label, a[i])
                        if victim is not None:
                            e = L.evidence(victim)
                            D[i] = e / (1.0 + e)
                    S -= algo.gamma * D
            B = min(algo.budget, N)
            if algo.m3 == "wta":
                order = np.argsort(-S, kind="stable")[:B]
                alloc = [(int(i), 1.0) for i in order]
            elif algo.m3 == "topk_sample":
                top = np.argsort(-S, kind="stable")[:max(algo.m3_k, B)]
                alloc = [(int(i), 1.0) for i in rng.choice(top, size=B, replace=False)]
            elif algo.m3 in ("soft_sample", "soft_split"):
                tau = algo.m3_tau
                if algo.m3_tau_final > 0:
                    tau = algo.m3_tau * (algo.m3_tau_final / algo.m3_tau) ** (t / max(T - 1, 1))
                p = np.exp((S - S.max()) / tau)
                p /= p.sum()
                if algo.m3 == "soft_sample":
                    alloc = [(int(i), 1.0) for i in rng.choice(N, size=B, replace=False, p=p)]
                else:
                    p = np.where(p >= 0.05, p, 0.0)
                    p /= p.sum()
                    alloc = [(int(i), float(B * p[i])) for i in np.flatnonzero(p)]
            elif algo.m3 == "topk_split":
                top = np.argsort(-S, kind="stable")[:max(algo.m3_k, B)]
                alloc = [(int(i), B / len(top)) for i in top]
            else:
                raise ValueError(algo.m3)
            for i, w in alloc:
                L = learners[i]
                L.update(label, sel[i], float(q[i]), w, reward[i] if full else None, a[i])
                updates += w
                if algo.m4 != "none":
                    affinity_step(i, label, w * (float(q[i]) if algo.m4 == "eg_quality" else 1.0))
                nupd[i] += w
                if algo.m5 == "staleness":
                    slot = L.slots[label]
                    slot.q_ema = (1 - algo.stale_ema) * slot.q_ema + algo.stale_ema * float(q[i])
                    row = np.exp(loga[i])
                    if (slot.q_ema < algo.stale_q and slot.evidence() > algo.stale_min
                            and row[label] >= row.max() - 1e-9):
                        slot.reset()
                        soften(i, label)
                        resets += 1
        elif algo.kind in ("monolith", "first_fit", "oracle_assign"):
            if algo.kind == "first_fit" and label not in owner:
                free = lcfg.K - owned
                i = int(np.argmax(free)) if free.max() > 0 else int(np.argmin(owned))
                owner[label] = i
                owned[i] += 1
            i = 0 if single else owner[label]
            L = learners[i]
            m = L.select(label, None if true_mean is None else true_mean[i])
            evals += 1
            L.update(label, m, float(reward[i, m]), 1.0, reward[i] if full else None)
            updates += 1
            if algo.m5 == "staleness":
                # the same performance-triggered reset the GAUSE variant gets, minus affinity
                slot = L.slots[label]
                slot.q_ema = (1 - algo.stale_ema) * slot.q_ema + algo.stale_ema * float(reward[i, m])
                if slot.q_ema < algo.stale_q and slot.evidence() > algo.stale_min:
                    slot.reset()
                    resets += 1
        elif algo.kind == "random_alloc":
            i = int(rng.integers(N))
            m = learners[i].select(label)
            evals += 1
            learners[i].update(label, m, float(reward[i, m]), 1.0, reward[i] if full else None)
            updates += 1
        elif algo.kind == "independent":
            for i, L in enumerate(learners):
                m = L.select(label)
                L.update(label, m, float(reward[i, m]), 1.0, reward[i] if full else None)
            evals += N
            updates += N
        elif algo.kind == "router":
            eps = algo.eps_route / (1.0 + algo.eps_anneal * t)
            i = int(rng.integers(N)) if rng.random() < eps else int(np.argmax(gate[label]))
            m = learners[i].select(label)
            evals += 1
            qi = float(reward[i, m])
            learners[i].update(label, m, qi, 1.0, reward[i] if full else None)
            gate[label, i] += algo.gate_lr * (qi - 0.5)
            updates += 1

        # ---- serving: one learner acts on the task; this is what the metrics score
        a = alpha_now()
        j = server(label, a)
        m_j = learners[j].select(label, None if true_mean is None else true_mean[j])
        rec.loss[t] = loss[j, m_j]
        rec.regret[t] = mloss[j, m_j] - best_loss
        if label in rec.last_served:
            rec.seen += 1
            rec.switches += int(rec.last_served[label] != j)
        rec.last_served[label] = j

        # ---- M5 detector: Page-Hinkley on the served reward of this label
        if algo.kind == "gause" and algo.m5 == "detector":
            x = float(reward[j, m_j])
            ph_n[label] += 1
            ph_mean[label] += (x - ph_mean[label]) / ph_n[label]
            ph_c[label] += ph_mean[label] - x - algo.ph_delta
            ph_min[label] = min(ph_min[label], ph_c[label])
            if ph_n[label] > 10 and ph_c[label] - ph_min[label] > algo.ph_h:
                alarms += 1
                ph_mean[label] = ph_n[label] = ph_c[label] = ph_min[label] = 0.0
                for i, L in enumerate(learners):
                    if L.held(label):
                        L.slots[label].reset()
                        soften(i, label)
                        resets += 1
                open_left[label] = algo.reopen_len

        # ---- probes
        val, _ = probe(regime, t, a)
        rec.last_probe[regime] = val
        if t % probe_every == 0:
            if t >= rec.half:
                cov = 0
                for r in range(R):
                    v, ok = probe(r, t, a)
                    rec.probe_sum[r] += v
                    cov += ok
                rec.cover_sum += cov / R
                rec.probe_cnt += 1
            if not single:
                holders = np.zeros(R)
                for L in learners:
                    for lab in L.slots:
                        holders[lab] += 1
                rec.redund_sum += float(np.maximum(holders - 1, 0).sum()) / (N * K)
            ent = -(a * np.log(np.maximum(a, 1e-300))).sum(axis=1)
            rec.si_sum += float((1.0 - ent / math.log(R)).mean())
            rec.amax_sum += float(a.max(axis=1).mean())
            rec.diag_cnt += 1

    out = rec.summary()
    out.update({
        "updates": float(updates),
        "evals": float(evals),
        "slots": float(N * K),
        "evictions": float(sum(L.evictions for L in learners)),
        "alarms": float(alarms),
        "resets": float(resets),
        "T": float(T),
    })
    return out
