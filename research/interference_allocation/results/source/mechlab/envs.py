"""Synthetic regime-switching environments for mechanism-level experiments.

Design rules (see docs/mechanism_investigation/PROTOCOL.md):

* The whole stream (regimes, labels, noise, drift events) is generated up front from
  the *environment* seed only, so every algorithm sees the identical stream for a
  given (config, seed) and comparisons are paired.
* Rewards are bounded in [0, 1]. Each step the environment exposes, for every
  learner i and method m, a realized reward, an expected reward and a task loss.
  The engine decides how much of that a learner may observe (bandit vs full).
* Nothing here knows about GAUSE. Environments must not be tuned to an algorithm.

``legacy=True`` reproduces the reward and loss definitions of the upstream script
``experiments/exp_nonstationary_capacity.py`` so that the reference algorithm can be
checked against published numbers.
"""
from __future__ import annotations

import json
import math
import zlib
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class EnvConfig:
    name: str
    R: int = 6                      # regimes
    M: int = 6                      # methods
    N: int = 6                      # learners (only used for the skill matrix)
    schedule: str = "window"        # "window" (recurring dormancy) | "iid"
    W: int = 3                      # active regimes per epoch ("window")
    n_epochs: int = 24
    steps_per_epoch: int = 80
    regime_probs: tuple = ()        # () -> uniform; used by both schedules
    champion_mode: str = "distinct"  # "distinct" | "shared" | "family"
    n_families: int = 0
    family_share: float = 1.0       # P(regime champion == its family's champion)
    mu_best: float = 0.8
    mu_other: float = 0.3
    mu_spread: float = 0.0          # non-champion means ~ U(mu_other +- spread)
    noise: float = 0.1
    drift: str = "none"             # "none" | "on_reactivation" | "abrupt" | "gradual"
    drift_prob: float = 1.0         # on_reactivation: P(returning regime has changed)
    drift_every: int = 0            # abrupt/gradual: steps between drift events
    drift_len: int = 0              # gradual: interpolation length in steps
    hetero: float = 0.0             # learner skill multipliers in [1 - hetero, 1]
    label_noise: float = 0.0        # P(observed label != true regime)
    probe: int = 15                 # length of post-event windows (steps)
    legacy: bool = False
    legacy_sep: float = 1.0
    legacy_noise: float = 0.3

    @property
    def T(self) -> int:
        return self.n_epochs * self.steps_per_epoch

    def key(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


def stable_hash(text: str) -> int:
    return zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF


class Env:
    """A fully materialised stream. Attributes are read-only after construction."""

    _explicit_errs: Optional[np.ndarray] = None

    def __init__(self, cfg: EnvConfig, seed: int):
        self.cfg = cfg
        self.seed = seed
        ss = np.random.SeedSequence([int(seed), 0xE1, stable_hash(cfg.key())])
        rng = np.random.default_rng(ss)
        R, M, N, T = cfg.R, cfg.M, cfg.N, cfg.T
        self.R, self.M, self.N, self.T = R, M, N, T

        probs = np.asarray(cfg.regime_probs, float) if cfg.regime_probs else np.ones(R)
        if probs.shape != (R,):
            raise ValueError("regime_probs must have length R")
        probs = probs / probs.sum()

        # ---- families and initial champions
        if cfg.n_families > 0:
            self.family = np.arange(R) % cfg.n_families
        else:
            self.family = np.arange(R)
        if cfg.champion_mode == "distinct":
            champ0 = np.arange(R) % M
        elif cfg.champion_mode == "shared":
            champ0 = np.zeros(R, int)
        elif cfg.champion_mode == "family":
            fam_champ = np.arange(max(cfg.n_families, 1)) % M
            champ0 = fam_champ[self.family].copy()
            for r in range(R):
                if rng.random() > cfg.family_share:
                    champ0[r] = (cfg.n_families + r) % M
        else:
            raise ValueError(cfg.champion_mode)

        base = np.full((R, M), cfg.mu_other)
        if cfg.mu_spread > 0:
            base = base + cfg.mu_spread * (2 * rng.random((R, M)) - 1)
        self.base = np.clip(base, 0.0, 1.0)
        self.skill = 1.0 - cfg.hetero * rng.random((N, M)) if cfg.hetero > 0 else np.ones((N, M))

        # ---- regime sequence, reactivation flags, drift events
        regime = np.zeros(T, int)
        react = np.zeros(T, bool)         # inside a post-reactivation window
        react_first = np.zeros(T, bool)   # first step of a regime after true reactivation
        drift_win = np.zeros(T, bool)     # inside a post-drift window (per regime occurrence)
        drift_first = np.zeros(T, bool)   # first occurrence of a regime after it drifted
        changed_since_seen = np.zeros(T, bool)  # regime drifted while dormant (at react_first)
        champ = np.zeros((T, R), int)
        prev_champ = np.zeros((T, R), int)
        blend = np.ones((T, R))

        cur = champ0.copy()
        prv = champ0.copy()
        blend_start = np.full(R, -10**9)
        pending_drift = np.zeros(R, bool)   # drifted, not yet seen again
        drift_left = np.zeros(R, int)       # remaining post-drift flagged occurrences
        prev_active: set = set()
        ever_active: set = set()
        fresh_pending: set = set()
        react_left = np.zeros(R, int)
        t = 0
        for e in range(cfg.n_epochs):
            if cfg.schedule == "window":
                active = sorted({(e + j) % R for j in range(cfg.W)})
            elif cfg.schedule == "iid":
                active = list(range(R))
            else:
                raise ValueError(cfg.schedule)
            fresh = set(active) - prev_active
            true_react = fresh & ever_active
            if cfg.schedule == "window":
                for r in sorted(true_react):
                    fresh_pending.add(r)
                    if cfg.drift == "on_reactivation" and rng.random() < cfg.drift_prob:
                        prv[r] = cur[r]
                        cur[r] = (cur[r] + 1) % M
                        blend_start[r] = -10**9
                        pending_drift[r] = True
            p_act = probs[active] / probs[active].sum()
            for s in range(cfg.steps_per_epoch):
                if cfg.drift in ("abrupt", "gradual") and cfg.drift_every > 0 and t > 0 \
                        and t % cfg.drift_every == 0:
                    r_d = int(active[rng.integers(len(active))])
                    new = int(rng.integers(M - 1))
                    new = new if new < cur[r_d] else new + 1
                    prv[r_d] = cur[r_d]
                    cur[r_d] = new
                    blend_start[r_d] = t if cfg.drift == "gradual" else -10**9
                    pending_drift[r_d] = True
                r_t = int(active[rng.choice(len(active), p=p_act)])
                regime[t] = r_t
                if cfg.schedule == "window" and r_t in true_react and s < cfg.probe:
                    react[t] = True
                if r_t in fresh_pending:
                    react_first[t] = True
                    changed_since_seen[t] = bool(pending_drift[r_t])
                    fresh_pending.discard(r_t)
                if pending_drift[r_t]:
                    drift_first[t] = True
                    drift_left[r_t] = cfg.probe
                    pending_drift[r_t] = False
                if drift_left[r_t] > 0:
                    drift_win[t] = True
                    drift_left[r_t] -= 1
                champ[t] = cur
                prev_champ[t] = prv
                if cfg.drift == "gradual" and cfg.drift_len > 0:
                    blend[t] = np.clip((t - blend_start) / cfg.drift_len, 0.0, 1.0)
                t += 1
            ever_active |= set(active)
            prev_active = set(active)

        self.regime, self.react, self.react_first = regime, react, react_first
        self.drift_win, self.drift_first = drift_win, drift_first
        self.changed_since_seen = changed_since_seen
        self.champ, self.prev_champ, self.blend = champ, prev_champ, blend

        # ---- observed labels
        label = regime.copy()
        if cfg.label_noise > 0:
            flip = rng.random(T) < cfg.label_noise
            other = rng.integers(R - 1, size=T)
            other = np.where(other >= regime, other + 1, other)
            label = np.where(flip, other, regime)
        self.label = label

        # ---- noise, shared across learners for the same method (two learners that
        # run the same prediction method on the same data get the same outcome)
        self.z = rng.standard_normal((T, M))
        self._legacy_errs: Optional[np.ndarray] = None
        if cfg.legacy:
            self._legacy_errs = np.abs(cfg.legacy_noise * self.z)

    # ------------------------------------------------------------------ rewards
    def mean_reward(self, t: int, r: int) -> np.ndarray:
        """Expected reward [N, M] for regime r at time t."""
        cfg = self.cfg
        row = self.base[r].copy()
        b = self.blend[t, r]
        c_new, c_old = self.champ[t, r], self.prev_champ[t, r]
        if b >= 1.0:
            row[c_new] = cfg.mu_best
        else:
            row[c_old] = (1 - b) * cfg.mu_best + b * row[c_old]
            row[c_new] = b * cfg.mu_best + (1 - b) * row[c_new]
        return np.clip(self.skill * row[None, :], 0.0, 1.0)

    def mean_loss(self, t: int, r: int) -> np.ndarray:
        """Expected task loss [N, M] for regime r at time t."""
        if self._explicit_errs is not None:
            row = np.full(self.M, self.cfg.legacy_sep)
            row[self.champ[t, r]] = 0.0
            return np.repeat(row[None, :], self.N, axis=0)
        if self.cfg.legacy:
            row = np.full(self.M, self.cfg.legacy_sep + self.cfg.legacy_noise * math.sqrt(2 / math.pi))
            row[self.champ[t, r]] -= self.cfg.legacy_sep
            return np.repeat(row[None, :], self.N, axis=0)
        return 1.0 - self.mean_reward(t, r)

    def step(self, t: int):
        """Returns (regime, label, reward[N, M], loss[N, M], mean_loss[N, M])."""
        r = int(self.regime[t])
        if self.cfg.legacy or self._explicit_errs is not None:
            if self._explicit_errs is not None:
                errs = self._explicit_errs[t]
            else:
                errs = self._legacy_errs[t].copy()
                errs += self.cfg.legacy_sep
                errs[self.champ[t, r]] -= self.cfg.legacy_sep
            span = (errs.max() - errs.min()) or 1.0
            q = (errs.max() - errs) / span
            reward = np.repeat(q[None, :], self.N, axis=0)
            loss = np.repeat(errs[None, :], self.N, axis=0)
            return r, int(self.label[t]), reward, loss, self.mean_loss(t, r)
        mean = self.mean_reward(t, r)
        reward = np.clip(mean + self.cfg.noise * self.z[t][None, :], 0.0, 1.0)
        return r, int(self.label[t]), reward, 1.0 - reward, 1.0 - mean

    @classmethod
    def from_legacy_stream(cls, steps, react, R: int, name: str = "legacy_stream") -> "Env":
        """Wrap a stream produced by the upstream generator (list of (regime, errs)).

        Used only for the reproduction check, so the reference port is compared on the
        exact stream the published numbers used.
        """
        T = len(steps)
        cfg = EnvConfig(name=name, R=R, M=R, N=R, n_epochs=1, steps_per_epoch=T, legacy=True)
        env = cls.__new__(cls)
        env.cfg, env.seed = cfg, -1
        env.R = env.M = env.N = R
        env.T = T
        env.family = np.arange(R)
        env.base = np.zeros((R, R))
        env.skill = np.ones((R, R))
        env.regime = np.array([int(s[0][1:]) for s in steps])
        env.label = env.regime.copy()
        env.react = np.asarray(react, bool)
        env.react_first = np.zeros(T, bool)
        env.drift_win = np.zeros(T, bool)
        env.drift_first = np.zeros(T, bool)
        env.changed_since_seen = np.zeros(T, bool)
        errs = np.array([[s[1][f"M{m}"] for m in range(R)] for s in steps])
        cur = np.arange(R)
        env.champ = np.zeros((T, R), int)
        for t in range(T):
            cur[env.regime[t]] = int(errs[t].argmin())
            env.champ[t] = cur
        env.prev_champ = env.champ.copy()
        env.blend = np.ones((T, R))
        env.z = np.zeros((T, R))
        env._legacy_errs = None
        env._explicit_errs = errs
        return env
