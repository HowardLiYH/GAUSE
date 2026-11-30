"""Causal Stage 2 runner with separable allocation, protection and observation."""
import copy
from pathlib import Path
import numpy as np
from research.neural_pilot import core as n
from research.assignment_followup.core import load_checkpoint
from . import memory, protection_sets, resources, diagnostics
from .allocation import allocate, SYSTEMS, CFG, DELTA
from .serving import choose_server
from .update_rules import direction, clip, RULES

VERSION = 'adaptive_modular_gause_stage2_v1'


def tapes(seed, total):
    return dict(serving=n.rng(seed, 250).random(total), allocation=n.rng(seed, 251).random(total),
                replay_priority=n.rng(seed, 6001).random((total, 4, 32)),
                replay_task_order=n.rng(seed, 6002).random((total, 4)))


def new_state(seed, system, permute=False):
    state = n.new_state(seed, 'homogeneous', 'monolith' if system == 'monolith' else 'v4_derived', CFG, permute)
    memory.initialize(state)
    protection_sets.initialize(state)
    resources.initialize(state)
    state['last_server'] = np.full(4, -1, dtype=int)
    return state


def new_trace(total, learners):
    floats = ('loss', 'tie_expected_loss', 'q_post', 'grad_norm', 'direction_norm',
              'memory_norm', 'gradient_dot', 'gradient_cosine', 'constraint', 'energy',
              'alignment', 'current_loss_before', 'current_loss_after', 'current_progress',
              'unrestricted_current_after', 'quality_shortfall')
    ints = ('winner_id', 'server_id', 'clipped', 'recipient_switch', 'map_switches',
            'tie_count', 'observer_valid', 'gradient_pair_valid', 'conflict', 'projected',
            'memory_zero', 'memory_near_zero', 'energy_valid', 'protected_count',
            'history_used', 'sample_size', 'within_visit_switch', 'across_visit_switch',
            'serving_switch', 'protection_changes', 'phase')
    trace = {key: np.zeros(total) for key in floats}
    trace.update({key: np.zeros(total, dtype=int) for key in ints})
    for key in ('all_loss', 'quality'):
        trace[key] = np.zeros((total, learners))
    for key in ('assignment', 'declared_map', 'protection_map', 'memory_sizes'):
        trace[key] = np.zeros((total, 4), dtype=int)
    for key in ('ema', 'loga'):
        trace[key] = np.zeros((total, 2, 4))
    for key in ('diagnostic_before', 'diagnostic_after', 'unrestricted_after'):
        trace[key] = np.zeros((total, learners, 5))
    for key in ('dormant_delta', 'served_delta', 'capability_delta', 'recipient_delta', 'redundancy_gap'):
        trace[key] = np.zeros((total, 4))
    trace['sample_ids'] = np.full((total, 16), -1, dtype=int)
    trace['sample_tasks'] = np.full((total, 16), -1, dtype=int)
    trace['counts'] = np.zeros((total, len(resources.KEYS)), dtype=np.int64)
    return trace


def step(state, task, z, y, qz, qy, system, rule, us, ua, priorities, task_order,
         *, force_prefix=False, observe_gradient=False):
    """No stream, family, drift, diagnostic or evaluation data is accepted here."""
    t = state['t']
    previous_task = int(state['visit_task'])
    changed_protection = protection_sets.observe_task(state, task)
    masks = n.masks(state, 'homogeneous', 'monolith' if system == 'monolith' else 'v4_derived')
    server = choose_server(state, task, us)  # choose before observing current targets
    pred, caches = n.predictions(state, z, masks)
    losses = np.mean((pred - y[:, None]) ** 2, axis=0)
    ties = state['ema'][:len(state['ids']), task] == state['ema'][:len(state['ids']), task].min()
    winner, new_ema, quality, map_switches = allocate(state, task, losses, system, ua, force_prefix)
    identity = int(state['ids'][winner])
    eligible = protection_sets.eligible(state, identity, task)
    grad = n.gradient(state['theta'][winner], z, y, masks[winner], caches[winner])
    resources.count(state, current_gradient_calls=1, current_gradient_examples=len(y),
                    learning_forward_learner_examples=len(y)*len(state['ids']), learning_backward_examples=len(y))
    mz, my, sample_ids, sample_tasks = (np.empty((0, 12)), np.empty(0), np.empty(0, dtype=int), np.empty(0, dtype=int))
    historical = None
    if rule != 'sgd' or observe_gradient:
        mz, my, sample_ids, sample_tasks = memory.sample(state, eligible, priorities, task_order)
        if len(my):
            assert np.all(sample_ids < t * len(y)) and task not in sample_tasks
            historical = n.gradient(state['theta'][winner], mz, my, masks[winner])
            if rule == 'sgd':
                resources.count(state, observer_memory_reads=len(my), observer_gradient_calls=1,
                                observer_gradient_examples=len(my), observer_forward_learner_examples=len(my))
            else:
                resources.count(state, history_gradient_calls=1, history_gradient_examples=len(my),
                                history_examples_read=len(my), learning_forward_learner_examples=len(my),
                                learning_backward_examples=len(my))
    raw, info = direction(grad, historical, rule)
    update, raw_norm, clipped = clip(raw, CFG.clip_norm)
    norm = float(np.linalg.norm(grad))
    before = state['theta'][winner].copy()
    state['theta'][winner] -= CFG.lr * update  # the only committed parameter change
    resources.count(state, commits=1)
    qloss = float(np.mean((n.forward(state['theta'][winner], qz, masks[winner]) - qy) ** 2))
    qpost = 1 / (1 + qloss / CFG.loss_scale)
    resources.count(state, learning_forward_learner_examples=len(qy))
    if system in ('original', 'gated') or (force_prefix and system != 'monolith'):
        state['loga'][winner, task] += CFG.eta * qpost
        state['loga'][winner] -= n._logsumexp(state['loga'][winner])
    prior = int(state['last'][task])
    server_id = int(state['ids'][server])
    prior_server = int(state['last_server'][task])
    state['last'][task] = identity
    state['last_server'][task] = server_id
    state['counts'][winner, task] += 1
    state['seen'][task] += 1
    state['ema'] = new_ema
    protection_sets.record_recipient(state, identity)
    memory.insert(state, task, z, y, t)  # strictly after sampling and commit
    state['t'] += 1
    after_loss = float(np.mean((n.forward(state['theta'][winner], z, masks[winner]) - y) ** 2))
    resources.count(state, observer_forward_learner_examples=len(y))
    result = dict(loss=float(losses[server]), all_loss=losses, quality=quality,
            tie_expected_loss=float(losses[ties].mean()), tie_count=int(ties.sum()),
            winner_id=identity, server_id=server_id, q_post=qpost, grad_norm=norm,
            direction_norm=raw_norm, clipped=int(clipped), quality_shortfall=float(quality.max()-quality[winner]),
            recipient_switch=int(prior >= 0 and prior != identity), map_switches=map_switches,
            within_visit_switch=int(previous_task == task and prior >= 0 and prior != identity),
            across_visit_switch=int(previous_task != task and prior >= 0 and prior != identity),
            serving_switch=int(prior_server >= 0 and prior_server != server_id), protection_changes=changed_protection,
            protected_count=len(eligible), history_used=int(rule != 'sgd' and historical is not None),
            sample_size=len(my), gradient_pair_valid=int(historical is not None),
            conflict=int(info['conflict']), projected=int(info['projected']),
            memory_zero=int(info['memory_zero']), memory_near_zero=int(info['memory_near_zero']),
            memory_norm=info['memory_norm'], gradient_dot=info['dot'], gradient_cosine=info['cosine'],
            constraint=info['constraint'], energy=raw_norm**2/norm**2 if norm else 0., energy_valid=int(norm>0),
            alignment=float(grad@raw), current_loss_before=float(losses[winner]),
            current_loss_after=after_loss, current_progress=float(losses[winner])-after_loss)
    return result, dict(winner=winner, before=before, gradient=grad, sample_ids=sample_ids,
                        sample_tasks=sample_tasks, masks=masks)


def simulate(stream, system, rule, seed, *, start=None, tape=None, diagnostics_enabled=True,
             checkpoint=None, identity=None, stop_at=None, permute=False):
    if system not in SYSTEMS or rule not in RULES:
        raise ValueError((system, rule))
    identity = identity or dict(version=VERSION, stream=stream.hash, system=system, rule=rule,
                                seed=seed, diagnostics=diagnostics_enabled, permute=permute)
    if checkpoint and Path(checkpoint).exists():
        state, trace, events, saved = load_checkpoint(checkpoint)
        if saved != identity:
            raise ValueError('Checkpoint identity mismatch')
    elif start is not None:
        state, trace, events = copy.deepcopy(start)
    else:
        state = new_state(seed, system, permute)
        trace, events = new_trace(stream.T, len(state['ids'])), []
    tape = tape or tapes(seed, stream.T)
    end = stream.T if stop_at is None else min(stop_at, stream.T)
    recorded = {(e['block'], e['updates']) for e in events}
    while state['t'] < end:
        t = state['t']; block, k = divmod(t, CFG.block); task = int(stream.regimes[t])
        us = tape['serving'][t]
        if diagnostics_enabled and k == 0 and (block, 0) not in recorded:
            events.append(diagnostics.evaluate(state, stream, seed, system, block, 0))
            recorded.add((block, 0))
        observed = diagnostics_enabled and diagnostics.scheduled(t, CFG.block)
        if observed:
            before = diagnostics.matrix(state, stream.dz, stream.dy, system)
            servers = [choose_server(state, r, us) for r in range(4)]
        values, context = step(state, task, stream.z[t], stream.y[t], stream.qz[t], stream.qy[t], system, rule,
                               us, tape['allocation'][t], tape['replay_priority'][t], tape['replay_task_order'][t],
                               force_prefix=t<CFG.block, observe_gradient=observed)
        for key, value in values.items():
            trace[key][t] = value
        size = len(context['sample_ids'])
        trace['sample_ids'][t, :size] = context['sample_ids']
        trace['sample_tasks'][t, :size] = context['sample_tasks']
        trace['phase'][t] = 0 if block == 0 else 1 if block < 4 else 3 if stream.changed and task == 0 else 2
        for dst, src in [('assignment','last'), ('declared_map','owner'), ('protection_map','protection'),
                         ('memory_sizes','memory_size'), ('ema','ema'), ('loga','loga')]:
            trace[dst][t] = state[src]
        if system == 'gated' and t >= CFG.block:
            assert values['quality_shortfall'] <= DELTA + 1e-12
        if observed:
            after = diagnostics.matrix(state, stream.dz, stream.dy, system)
            winner = context['winner']
            unrestricted = context['before'] - CFG.lr * clip(context['gradient'], CFG.clip_norm)[0]
            shadow = before.copy()
            shadow[winner] = [np.mean((n.forward(unrestricted, z, context['masks'][winner])-y)**2)
                              for z, y in zip(stream.dz, stream.dy)]
            targets = n.current_targets(block, stream.changed)
            trace['observer_valid'][t] = 1
            trace['diagnostic_before'][t] = before
            trace['diagnostic_after'][t] = after
            trace['unrestricted_after'][t] = shadow
            trace['served_delta'][t] = [after[servers[r], targets[r]]-before[servers[r], targets[r]] for r in range(4)]
            trace['dormant_delta'][t] = trace['served_delta'][t]
            trace['capability_delta'][t] = after[:, targets].min(axis=0)-before[:, targets].min(axis=0)
            trace['recipient_delta'][t] = after[winner, targets]-before[winner, targets]
            # Continuous excess loss of the other expert: no arbitrary redundancy threshold.
            trace['redundancy_gap'][t] = np.ptp(after[:, targets], axis=0)
            trace['unrestricted_current_after'][t] = np.mean((n.forward(unrestricted, stream.z[t], context['masks'][winner])-stream.y[t])**2)
            resources.count(state, observer_forward_learner_examples=(2*len(state['ids'])+1)*5*CFG.diag_size+CFG.batch,
                            observer_candidate_updates=1)
        if diagnostics_enabled and k+1 in n.CHECKPOINTS:
            events.append(diagnostics.evaluate(state, stream, seed, system, block, k+1))
        trace['counts'][t] = state['resource_counts']
        if checkpoint and (k+1 == CFG.block or state['t'] == end):
            n.checkpoint_save(checkpoint, state, trace, events, identity)
    return state, trace, events
