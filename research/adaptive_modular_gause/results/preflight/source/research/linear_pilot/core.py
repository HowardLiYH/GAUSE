"""Frozen linear_allocation_v1 pilot. See SPECIFICATION.md for the information contract.

Reuses Reviewer 2's audited log-sum-exp and historical eta helper; deliberately
does not reuse its post-update-serving engine. No neural/network/cloud dependency.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from mechlab.engine import _logsumexp, upstream_eta

VERSION = "linear_allocation_v1"
PRIMARY = ("fixed", "round_robin", "competence", "v4_derived")
ARMS = PRIMARY + ("monolith_indexed",)
CHECKPOINTS = (0, 1, 5, 20, 50, 200)


@dataclass(frozen=True)
class Config:
    d: int = 8
    block_steps: int = 200
    batch: int = 8
    probe_size: int = 256
    noise: float = 0.1
    lr: float = 0.1
    ema_rate: float = 0.2
    loss_scale: float = 1.01
    lam: float = 0.5
    eta: float = upstream_eta(2)
    affinity_noise: float = 0.05


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def rng(seed: int, component: int):
    return np.random.default_rng(np.random.SeedSequence([seed, component]))


class Stream:
    """Immutable exogenous arrays. Condition changes targets, never input/noise RNG."""
    def __init__(self, seed: int, changed: bool, cfg=Config()):
        self.cfg, self.seed, self.changed = cfg, seed, changed
        self.T = 5 * cfg.block_steps
        self.regimes = np.repeat([0, 1, 0, 1, 0], cfg.block_steps)
        w = rng(seed, 10).normal(size=(3, cfg.d))
        w[0] *= np.sqrt(cfg.d) / np.linalg.norm(w[0])
        w[1] *= np.sqrt(cfg.d) / np.linalg.norm(w[1])
        w[2] -= w[0] * (w[2] @ w[0]) / cfg.d
        w[2] *= np.sqrt(cfg.d) / np.linalg.norm(w[2])
        self.targets = w  # A original, B, A changed (orthogonal to A original)
        self.x = rng(seed, 11).normal(size=(self.T, cfg.batch, cfg.d)) / np.sqrt(cfg.d)
        self.eps = cfg.noise * rng(seed, 12).normal(size=(self.T, cfg.batch))
        self.qx = rng(seed, 13).normal(size=self.x.shape) / np.sqrt(cfg.d)
        self.qeps = cfg.noise * rng(seed, 14).normal(size=self.eps.shape)
        self.eval_x = rng(seed, 15).normal(size=(3, cfg.probe_size, cfg.d)) / np.sqrt(cfg.d)
        self.eval_eps = cfg.noise * rng(seed, 16).normal(size=(3, cfg.probe_size))
        ids = self.regimes.copy()
        if changed:
            ids[(np.arange(self.T) >= 2 * cfg.block_steps) & (ids == 0)] = 2
        self.y = np.einsum("tbd,td->tb", self.x, w[ids]) + self.eps
        self.qy = np.einsum("tbd,td->tb", self.qx, w[ids]) + self.qeps
        self.eval_y = np.einsum("rbd,rd->rb", self.eval_x, w) + self.eval_eps
        h = hashlib.sha256()
        for name in ("regimes", "targets", "x", "eps", "qx", "qeps", "eval_x", "eval_eps", "y", "qy"):
            a = getattr(self, name)
            h.update(name.encode()); h.update(a.tobytes())
        self.hash = h.hexdigest()
        for a in vars(self).values():
            if isinstance(a, np.ndarray):
                a.flags.writeable = False


def choose(values, uniform, maximize=False):
    """Exact ties only; one pre-drawn uniform per round, regardless of ties."""
    best = values.max() if maximize else values.min()
    ties = np.flatnonzero(values == best)
    return int(ties[min(int(uniform * len(ties)), len(ties) - 1)])


def quality(loss, cfg=Config()):
    return 1.0 / (1.0 + np.asarray(loss) / cfg.loss_scale)


def affinity_step(loga, winner, regime, gain, cfg=Config()):
    loga[winner, regime] += cfg.eta * gain
    loga[winner] -= _logsumexp(loga[winner])


def new_state(seed, cfg=Config()):
    a = 0.5 + cfg.affinity_noise * rng(seed, 20).random((2, 2))
    a /= a.sum(axis=1, keepdims=True)
    return {"t": 0, "weights": np.zeros((2, cfg.d)),
            "ema": np.full((2, 2), cfg.loss_scale), "loga": np.log(a),
            "counts": np.zeros((2, 2), dtype=np.int64)}


def new_trace(stream):
    T, d = stream.T, stream.cfg.d
    return {"loss": np.zeros(T), "all_loss": np.zeros((T, 2)),
            "server": np.zeros(T, dtype=np.int64), "winner": np.zeros(T, dtype=np.int64),
            "scores": np.zeros((T, 2)), "q_post": np.zeros(T),
            "weights": np.zeros((T + 1, 2, d)), "ema": np.zeros((T + 1, 2, 2)),
            "loga": np.zeros((T + 1, 2, 2))}


def serving_predictions(state, regime, x, uniform):
    """Does not accept y. Only prior EMA can choose the public prediction."""
    server = choose(state["ema"][:, regime], uniform)
    predictions = x @ state["weights"].T
    return server, predictions


def allocation(arm, state, regime, losses, uniform, cfg):
    q = quality(losses, cfg)
    if arm in ("fixed", "monolith_indexed"):
        return regime, q
    if arm == "round_robin":
        return state["t"] % 2, q
    if arm == "competence":
        return choose(q, uniform, maximize=True), q
    if arm == "v4_derived":
        a = np.exp(state["loga"])
        s = q + cfg.lam * a[:, regime] - cfg.lam * (a.max(axis=1) - a[:, regime])
        return choose(s, uniform, maximize=True), s
    raise ValueError(arm)


def step(state, stream, arm, serve_uniform, alloc_uniform):
    """Serve -> reveal -> allocate -> one gradient -> independent quality -> affinity."""
    t, c = state["t"], stream.cfg
    r, x = int(stream.regimes[t]), stream.x[t]
    server, pred = serving_predictions(state, r, x, serve_uniform)
    # Target becomes visible here, AFTER the serving choice and predictions.
    error = pred - stream.y[t, :, None]
    losses = np.mean(error**2, axis=0)
    served_loss = float(losses[server])
    winner, scores = allocation(arm, state, r, losses, alloc_uniform, c)
    grad = 2 * (x.T @ error[:, winner]) / c.batch
    state["weights"][winner] -= c.lr * grad
    q_loss = float(np.mean((stream.qx[t] @ state["weights"][winner] - stream.qy[t])**2))
    q_post = float(quality(q_loss, c))
    if arm == "v4_derived":
        affinity_step(state["loga"], winner, r, q_post, c)
    # All arms receive both pre-update losses, even those ignoring them for allocation.
    state["ema"][:, r] = (1 - c.ema_rate) * state["ema"][:, r] + c.ema_rate * losses
    state["counts"][winner, r] += 1
    state["t"] += 1
    return served_loss, losses, server, winner, scores, q_post


def evaluate(state, stream, alg_seed, block, updates):
    """Read-only, separate probes; evaluator knowledge cannot affect training/serving."""
    c, w = stream.cfg, state["weights"]
    all_mse = np.stack([np.mean((stream.eval_x[r] @ w.T - stream.eval_y[r, :, None])**2, axis=0)
                        for r in range(3)], axis=1)  # learner x [old A, B, new A]
    risks = c.noise**2 + np.mean((w[:, None, :] - stream.targets[None, :, :])**2, axis=2)
    # Counter-based evaluation ties do not consume training randomness.
    u = np.random.default_rng(np.random.SeedSequence([alg_seed, 23, block, updates])).random(2)
    servers = [choose(state["ema"][:, r], u[r]) for r in range(2)]
    current_a = 2 if stream.changed and block >= 2 else 0
    current_ids = [current_a, 1]
    return {"block": block, "updates": updates, "t": int(state["t"]),
            "regime": int(block % 2), "servers": servers, "current_ids": current_ids,
            "all_mse": all_mse.tolist(), "all_risk": risks.tolist(),
            "served_mse": [float(all_mse[servers[r], current_ids[r]]) for r in range(2)],
            "served_risk": [float(risks[servers[r], current_ids[r]]) for r in range(2)],
            "counts": state["counts"].tolist()}


def save_checkpoint(path, state, trace, events, identity):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    meta = {"identity": identity, "t": state["t"], "events": events}
    with temp.open("wb") as f:
        np.savez_compressed(f, metadata=json.dumps(meta),
                            **{f"state_{k}": v for k, v in state.items() if k != "t"},
                            **{f"trace_{k}": v for k, v in trace.items()})
    temp.replace(path)


def load_checkpoint(path, identity):
    with np.load(path, allow_pickle=False) as z:
        m = json.loads(str(z["metadata"]))
        if m["identity"] != identity:
            raise ValueError("Checkpoint source/config/stream identity mismatch")
        state = {k[6:]: z[k].copy() for k in z.files if k.startswith("state_")}
        state["t"] = m["t"]
        trace = {k[6:]: z[k].copy() for k in z.files if k.startswith("trace_")}
    return state, trace, m["events"]


def simulate(stream, arm, seed, *, checkpoint=None, identity=None, stop_at=None, probes=True):
    if arm not in ARMS:
        raise ValueError(arm)
    c = stream.cfg
    identity = identity or {"version": VERSION, "config": asdict(c), "stream": stream.hash,
                            "arm": arm, "alg_seed": seed}
    if checkpoint and Path(checkpoint).exists():
        state, trace, events = load_checkpoint(checkpoint, identity)
    else:
        state, trace, events = new_state(seed, c), new_trace(stream), []
        for k in ("weights", "ema", "loga"):
            trace[k][0] = state[k]
    us = rng(seed, 21).random(stream.T)
    ua = rng(seed, 22).random(stream.T)
    end = stream.T if stop_at is None else min(stop_at, stream.T)
    recorded = {(e["block"], e["updates"]) for e in events}
    while state["t"] < end:
        t = state["t"]
        block, within = divmod(t, c.block_steps)
        if probes and within == 0 and (block, 0) not in recorded:
            events.append(evaluate(state, stream, seed, block, 0))
            recorded.add((block, 0))
        values = step(state, stream, arm, us[t], ua[t])
        for k, v in zip(("loss", "all_loss", "server", "winner", "scores", "q_post"), values):
            trace[k][t] = v
        for k in ("weights", "ema", "loga"):
            trace[k][t + 1] = state[k]
        k = within + 1
        if probes and (k in CHECKPOINTS or k == c.block_steps):
            events.append(evaluate(state, stream, seed, block, k))
        if checkpoint and (k == c.block_steps or state["t"] == end):
            save_checkpoint(checkpoint, state, trace, events, identity)
    return state, trace, events


def stability_check():
    """Fixed candidate lr=.1, separate development seed. No inter-arm selection."""
    c = Config()
    s = Stream(9001, False, c)
    w = np.zeros(c.d)
    risks = [1.01]
    for t in range(200):
        err = s.x[t] @ w - s.y[t]
        w -= c.lr * 2 * s.x[t].T @ err / c.batch
        risks.append(c.noise**2 + float(np.mean((w - s.targets[0])**2)))
    out = {"development_seed": 9001, "lr": c.lr, "criterion": "finite, max risk < 2.02, final risk < .05",
           "initial_risk": risks[0], "max_risk": max(risks), "final_risk": risks[-1]}
    out["passed"] = bool(np.isfinite(risks).all() and max(risks) < 2.02 and risks[-1] < .05)
    return out
