"""Capacity-bounded tabular learner and the method-selection policies (mechanism M1).

A learner owns at most K *slots*. A slot holds the statistics for one context label.
Learning a label the learner does not hold allocates a slot and, if the store is
full, evicts one (mechanism M0: LRU by default). Outside its slots a learner has no
knowledge and guesses uniformly.

All selection policies read and write the same slot statistics, so they can be
swapped without touching anything else.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

BANDIT_POLICIES = (
    "ts_threshold", "ts_bernoulli", "ts_fractional", "ts_gauss",
    "greedy", "eps_greedy", "ucb1", "swucb", "exp3", "random", "oracle",
)
FULL_INFO_POLICIES = ("hedge",)
POLICIES = BANDIT_POLICIES + FULL_INFO_POLICIES


@dataclass(frozen=True)
class LearnerConfig:
    K: int = 1
    policy: str = "ts_threshold"
    threshold: float = 0.5        # ts_threshold: success iff reward >= threshold
    discount: float = 1.0         # rho; applied on the slot's own updates (regime-local clock)
    eps: float = 0.1              # eps_greedy
    window: int = 50              # swucb
    hedge_eta: float = 2.0        # hedge / exp3 learning rate
    exp3_gamma: float = 0.1
    gauss_sigma: float = 0.2      # ts_gauss observation scale
    evict: str = "lru"            # "lru" | "affinity" (engine supplies affinities)
    transfer: bool = False        # act on an unheld label with a same-family slot
    transfer_w: float = 0.5       # warm-start weight when allocating next to a same-family slot


class Slot:
    __slots__ = ("a", "b", "n", "s", "logw", "buf_m", "buf_r", "buf_len", "buf_pos", "q_ema")

    def __init__(self, M: int, window: int):
        self.a = np.ones(M)
        self.b = np.ones(M)
        self.n = np.zeros(M)
        self.s = np.zeros(M)
        self.logw = np.zeros(M)
        self.buf_m = np.zeros(window, int)
        self.buf_r = np.zeros(window)
        self.buf_len = 0
        self.buf_pos = 0
        self.q_ema = 0.5

    def reset(self) -> None:
        self.a[:] = 1.0
        self.b[:] = 1.0
        self.n[:] = 0.0
        self.s[:] = 0.0
        self.logw[:] = 0.0
        self.buf_len = 0
        self.buf_pos = 0
        self.q_ema = 0.5

    def evidence(self) -> float:
        """Pseudo-observations accumulated beyond the uninformed prior."""
        return float(self.n.sum())


class SlotLearner:
    def __init__(self, idx: int, cfg: LearnerConfig, M: int, rng: np.random.Generator,
                 family: Optional[np.ndarray] = None):
        if cfg.policy not in POLICIES:
            raise ValueError(f"unknown policy {cfg.policy!r}")
        self.idx, self.cfg, self.M, self.rng = idx, cfg, M, rng
        self.family = family
        self.slots: "OrderedDict[int, Slot]" = OrderedDict()   # insertion order = LRU order
        self.evictions = 0

    # ------------------------------------------------------------------ memory
    def held(self, label: int) -> bool:
        return label in self.slots

    def usable(self, label: int) -> Optional[Slot]:
        """Slot the learner can act from: its own, else (with transfer) a same-family one."""
        slot = self.slots.get(label)
        if slot is not None or not self.cfg.transfer or self.family is None:
            return slot
        fam = self.family[label]
        for other in reversed(self.slots):
            if self.family[other] == fam:
                return self.slots[other]
        return None

    def competent(self, label: int) -> bool:
        return self.usable(label) is not None

    def eviction_victim(self, label: int, affinity: Optional[np.ndarray] = None) -> Optional[int]:
        """Label that learning ``label`` would evict (None if no eviction is needed)."""
        if label in self.slots or len(self.slots) < self.cfg.K:
            return None
        if self.cfg.evict == "affinity" and affinity is not None:
            return min(self.slots, key=lambda l: affinity[l])
        return next(iter(self.slots))

    def ensure(self, label: int, affinity: Optional[np.ndarray] = None) -> Slot:
        slot = self.slots.get(label)
        if slot is not None:
            self.slots.move_to_end(label)
            return slot
        donor = self.usable(label)
        victim = self.eviction_victim(label, affinity)
        if victim is not None:
            del self.slots[victim]
            self.evictions += 1
        slot = Slot(self.M, self.cfg.window)
        if donor is not None and self.cfg.transfer_w > 0:
            w = self.cfg.transfer_w
            slot.a = 1.0 + w * (donor.a - 1.0)
            slot.b = 1.0 + w * (donor.b - 1.0)
            slot.n = w * donor.n
            slot.s = w * donor.s
            slot.logw = w * donor.logw
        self.slots[label] = slot
        return slot

    def evidence(self, label: int) -> float:
        slot = self.slots.get(label)
        return slot.evidence() if slot is not None else 0.0

    # --------------------------------------------------------------- selection
    def _means(self, slot: Slot) -> np.ndarray:
        p = self.cfg.policy
        if p in ("ts_threshold", "ts_bernoulli", "ts_fractional"):
            return slot.a / (slot.a + slot.b)
        if p in ("hedge", "exp3"):
            return slot.logw
        return np.where(slot.n > 0, slot.s / np.maximum(slot.n, 1e-12), 0.5)

    def greedy(self, label: int) -> Optional[int]:
        """Deterministic choice used by probes; None means 'no knowledge'."""
        slot = self.usable(label)
        if slot is None or self.cfg.policy == "random":
            return None
        return int(np.argmax(self._means(slot)))

    def best_estimate(self, label: int) -> float:
        slot = self.usable(label)
        if slot is None:
            return -math.inf
        if self.cfg.policy in ("hedge", "exp3"):
            return float(np.max(np.where(slot.n > 0, slot.s / np.maximum(slot.n, 1e-12), 0.0)))
        return float(np.max(self._means(slot)))

    def select(self, label: int, true_mean: Optional[np.ndarray] = None) -> int:
        cfg, rng, M = self.cfg, self.rng, self.M
        slot = self.usable(label)
        p = cfg.policy
        if p == "oracle" and true_mean is not None:
            return int(np.argmax(true_mean))
        if slot is None or p == "random":
            return int(rng.integers(M))
        if p in ("ts_threshold", "ts_bernoulli", "ts_fractional"):
            return int(np.argmax(rng.beta(slot.a, slot.b)))
        if p == "ts_gauss":
            mean = np.where(slot.n > 0, slot.s / np.maximum(slot.n, 1e-12), 0.5)
            return int(np.argmax(mean + cfg.gauss_sigma / np.sqrt(slot.n + 1.0) * rng.standard_normal(M)))
        if p == "greedy" or p == "eps_greedy":
            if p == "eps_greedy" and rng.random() < cfg.eps:
                return int(rng.integers(M))
            untried = np.flatnonzero(slot.n == 0)
            if untried.size:
                return int(untried[rng.integers(untried.size)])
            return int(np.argmax(slot.s / slot.n))
        if p == "ucb1":
            untried = np.flatnonzero(slot.n < 1e-9)
            if untried.size:
                return int(untried[rng.integers(untried.size)])
            total = slot.n.sum()
            return int(np.argmax(slot.s / slot.n + np.sqrt(2.0 * math.log(max(total, 2.0)) / slot.n)))
        if p == "swucb":
            L = slot.buf_len
            n = np.bincount(slot.buf_m[:L], minlength=M).astype(float)
            s = np.bincount(slot.buf_m[:L], weights=slot.buf_r[:L], minlength=M)
            untried = np.flatnonzero(n == 0)
            if untried.size:
                return int(untried[rng.integers(untried.size)])
            return int(np.argmax(s / n + np.sqrt(2.0 * math.log(max(L, 2)) / n)))
        if p == "hedge":
            w = np.exp(slot.logw - slot.logw.max())
            return int(rng.choice(M, p=w / w.sum()))
        if p == "exp3":
            return int(rng.choice(M, p=self._exp3_probs(slot)))
        raise ValueError(p)

    def _exp3_probs(self, slot: Slot) -> np.ndarray:
        w = np.exp(slot.logw - slot.logw.max())
        g = self.cfg.exp3_gamma
        return (1 - g) * w / w.sum() + g / self.M

    # ------------------------------------------------------------------ update
    def update(self, label: int, method: int, reward: float, weight: float = 1.0,
               full_rewards: Optional[np.ndarray] = None,
               affinity: Optional[np.ndarray] = None) -> None:
        """Record one learning event of size ``weight`` (1.0 = one full update).

        ``full_rewards`` (length M) is supplied only under full-information feedback;
        every policy then updates all methods, so feedback access is equal across
        policies within a feedback setting.
        """
        cfg = self.cfg
        slot = self.ensure(label, affinity)
        if cfg.discount < 1.0:
            rho = cfg.discount
            slot.a = 1.0 + rho * (slot.a - 1.0)
            slot.b = 1.0 + rho * (slot.b - 1.0)
            slot.n *= rho
            slot.s *= rho
            slot.logw *= rho
        if full_rewards is not None:
            methods = np.arange(self.M)
            rewards = np.asarray(full_rewards, float)
        else:
            methods = np.array([method])
            rewards = np.array([reward], float)
        p = cfg.policy
        if p == "exp3" and full_rewards is None:
            probs = self._exp3_probs(slot)
            slot.logw[method] += cfg.exp3_gamma * weight * reward / (probs[method] * self.M)
        elif p in ("hedge", "exp3"):
            slot.logw[methods] += cfg.hedge_eta * weight * rewards
        if p == "ts_bernoulli":
            succ = self.rng.random(rewards.shape) < rewards
            slot.a[methods] += weight * succ
            slot.b[methods] += weight * (~succ)
        elif p == "ts_fractional":
            slot.a[methods] += weight * rewards
            slot.b[methods] += weight * (1.0 - rewards)
        else:
            succ = rewards >= cfg.threshold
            slot.a[methods] += weight * succ
            slot.b[methods] += weight * (~succ)
        slot.n[methods] += weight
        slot.s[methods] += weight * rewards
        if p == "swucb":
            for m, r in zip(methods, rewards):
                slot.buf_m[slot.buf_pos] = m
                slot.buf_r[slot.buf_pos] = r
                slot.buf_pos = (slot.buf_pos + 1) % cfg.window
                slot.buf_len = min(slot.buf_len + 1, cfg.window)

    def discount_all(self, rho: float) -> None:
        """Global-clock forgetting: shrink every held slot toward the prior."""
        for slot in self.slots.values():
            slot.a = 1.0 + rho * (slot.a - 1.0)
            slot.b = 1.0 + rho * (slot.b - 1.0)
            slot.n *= rho
            slot.s *= rho
            slot.logw *= rho
