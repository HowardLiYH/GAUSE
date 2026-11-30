"""Assignment-only interventions on the frozen neural-pilot implementation."""
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
from research.neural_pilot import core as neural

ARMS = ('selected_fixed', 'matching', 'gause', 'gause_frozen', 'matching_frozen')
PARENTS = {'gause': 'v4_derived', 'matching': 'matching'}
CFG = replace(neural.Config(), lr=.1, lam=1.5, switch_cost=.03, fixed_map=(1, 0, 0, 1))
VERSION = 'assignment_followup_v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temp.replace(path)


def family_metadata(seed):
    """Only generator metadata, never outcomes, determines seed stratification."""
    random = neural.rng(seed, 200)
    random.normal(size=(2, 8))
    family = random.permutation([0, 0, 1, 1])
    group = ''.join(str(int(v != family[0])) for v in family)
    return family.tolist(), group


def select_environments():
    groups = {'0011': [], '0101': [], '0110': []}
    inspected = []
    for seed in range(12001, 12101):
        family, group = family_metadata(seed)
        chosen = len(groups[group]) < 2
        record = {'seed': seed, 'family': family, 'group': group, 'selected': chosen}
        inspected.append(record)
        if chosen:
            groups[group].append(record)
        if all(len(v) == 2 for v in groups.values()):
            break
    if not all(len(v) == 2 for v in groups.values()):
        raise RuntimeError('Predetermined seed range did not fill all strata')
    return {'procedure': 'ascending seeds 12001..12100; first two per unlabeled family partition; no model fits',
            'inspected': inspected, 'environments': sorted(sum(groups.values(), []), key=lambda x: x['seed'])}


def tapes(seed, total):
    return {'serving': neural.rng(seed, 250).random(total),
            'allocation': neural.rng(seed, 251).random(total)}


def extract_map(parent, state, trace, block=100, window=50):
    if parent == 'matching':
        result = state['owner'].copy()
        assert sorted(result.tolist()) == [0, 0, 1, 1]
        return result
    if parent != 'gause' or not 1 <= window <= block:
        raise ValueError('Invalid parent or acquisition window')
    if state['t'] != 4 * block:
        raise ValueError('Freeze map must be extracted at the first-cycle boundary')
    result = []
    for task in range(4):
        recent = trace['winner_id'][(task + 1) * block - window:(task + 1) * block]
        counts = {int(i): int((recent == i).sum()) for i in state['ids']}
        top = max(counts.values())
        tied = {i for i, count in counts.items() if count == top}
        # Deterministic persistent-identity tie: most recent tied recipient.
        result.append(next(int(i) for i in recent[::-1] if int(i) in tied))
    return np.array(result, dtype=int)  # Unbalanced maps are retained without repair.


def advance(state, stream, t, arm, cfg, tape, frozen_map=None):
    parent = arm.removesuffix('_frozen')
    kwargs = (int(stream.regimes[t]), stream.z[t], stream.y[t], stream.qz[t], stream.qy[t])
    if not arm.endswith('_frozen'):
        source_arm = PARENTS.get(arm, arm)
        return neural.step(state, *kwargs, 'homogeneous', source_arm, cfg,
                           tape['serving'][t], tape['allocation'][t])
    if parent not in PARENTS or frozen_map is None:
        raise ValueError('Frozen arm requires a parent and map')
    before_affinity = np.exp(state['loga']).copy()
    v = neural.step(state, *kwargs, 'homogeneous', 'selected_fixed',
                    replace(cfg, fixed_map=tuple(frozen_map)), tape['serving'][t], tape['allocation'][t])
    if parent == 'gause':
        # Preserve quality assessment and EG; only its influence on assignment is removed.
        task = int(stream.regimes[t]); winner = v['winner']
        q = 1 / (1 + v['all_loss'] / cfg.loss_scale)
        v['scores'] = q + cfg.lam * before_affinity[:, task] - cfg.lam * (before_affinity.max(axis=1) - before_affinity[:, task])
        state['loga'][winner, task] += cfg.eta * v['q_post']
        state['loga'][winner] -= neural._logsumexp(state['loga'][winner])
    return v


def load_checkpoint(path):
    with np.load(path, allow_pickle=False) as z:
        metadata = json.loads(str(z['metadata']))
        state = {key[2:]: z[key].copy() for key in z.files if key.startswith('s_')}
        state['t'] = metadata['t']
        trace = {key[3:]: z[key].copy() for key in z.files if key.startswith('tr_')}
    return state, trace, metadata['events'], metadata['identity']


def continue_run(stream, arm, seed, prefix, tape, cfg=CFG, frozen_map=None,
                 checkpoint=None, identity=None, stop_at=None, diagnostics=True):
    identity = json.loads(json.dumps(identity or {'arm': arm, 'seed': seed, 'stream': stream.hash,
                                                 'map': None if frozen_map is None else list(map(int, frozen_map))}, sort_keys=True))
    if checkpoint and Path(checkpoint).exists():
        state, trace, events, saved = load_checkpoint(checkpoint)
        if saved != identity:
            raise ValueError('checkpoint identity mismatch')
    else:
        state, trace, events = copy.deepcopy(prefix)
    source_arm = PARENTS[arm.removesuffix('_frozen')]
    recorded = {(e['block'], e['updates']) for e in events}
    end = stream.T if stop_at is None else min(stop_at, stream.T)
    while state['t'] < end:
        t = state['t']; block, k = divmod(t, cfg.block)
        if diagnostics and k == 0 and (block, 0) not in recorded:
            events.append(neural.evaluate(state, stream, seed, 'homogeneous', source_arm, block, 0))
            recorded.add((block, 0))
        if diagnostics:
            before = neural.competence_matrix(state, stream.dz, stream.dy, 'homogeneous', source_arm)
            servers = [neural.choose_server(state, r, tape['serving'][t]) for r in range(4)]
        v = advance(state, stream, t, arm, cfg, tape, frozen_map)
        for name in ('loss', 'tie_expected_loss', 'q_post', 'grad_norm', 'clipped', 'recipient_switch',
                     'map_switches', 'tie_count', 'winner_id', 'server_id'):
            trace[name][t] = v[name]
        for name in ('all_loss', 'scores'):
            trace[name][t] = v[name]
        trace['assignment'][t] = state['last']; trace['declared_map'][t] = state['owner']
        trace['ema'][t] = state['ema']; trace['loga'][t] = state['loga']
        if diagnostics:
            after = neural.competence_matrix(state, stream.dz, stream.dy, 'homogeneous', source_arm)
            trace['diagnostic_before'][t] = before; trace['diagnostic_after'][t] = after
            targets = neural.current_targets(block, stream.changed)
            trace['dormant_delta'][t] = [after[servers[r], targets[r]] - before[servers[r], targets[r]] for r in range(4)]
            if k + 1 in neural.CHECKPOINTS or k + 1 == cfg.block:
                events.append(neural.evaluate(state, stream, seed, 'homogeneous', source_arm, block, k + 1))
        if checkpoint and (k + 1 == cfg.block or state['t'] == end):
            neural.checkpoint_save(checkpoint, state, trace, events, identity)
    return state, trace, events


def event_losses(event):
    matrix = np.asarray(event['matrix'])[:, event['targets']]
    served = np.asarray(event['served'])
    best = matrix.min(axis=0)
    return served, best, served - best


def metrics(stream, trace, events):
    cut = 4 * stream.cfg.block
    returns = [e for e in events if e['block'] >= 4 and e['updates'] == 0
               and not (stream.changed and e['regime'] == 0)]
    served = []; best = []
    for event in returns:
        s, b, _ = event_losses(event)
        served.append(s[event['regime']]); best.append(b[event['regime']])
    result = {'mse_total': float(trace['loss'].mean()), 'mse_post': float(trace['loss'][cut:].mean()),
              'cumulative_total': float(trace['loss'].sum()), 'cumulative_post': float(trace['loss'][cut:].sum()),
              'mse_post_best_minibatch': float(trace['all_loss'][cut:].min(axis=1).mean()),
              'zero_shot_unchanged': float(np.mean(served)), 'zero_shot_unchanged_best': float(np.mean(best)),
              'zero_shot_serving_gap': float(np.mean(served) - np.mean(best)),
              'post_recipient_switches': int(trace['recipient_switch'][cut:].sum()),
              'post_map_switches': int(trace['map_switches'][cut:].sum()),
              'post_tie_expected_mse': float(trace['tie_expected_loss'][cut:].mean()),
              'clipped_updates': int(trace['clipped'].sum())}
    for label, event in [('dormant_after_A', next(e for e in events if e['block'] == 4 and e['updates'] == stream.cfg.block)),
                         ('final_macro', events[-1]),
                         ('discovery_macro', next(e for e in events if e['block'] == 3 and e['updates'] == stream.cfg.block))]:
        s, b, gap = event_losses(event)
        selected = slice(1, 4) if label == 'dormant_after_A' else slice(0, 4)
        result[label] = float(s[selected].mean())
        result[label + '_best'] = float(b[selected].mean())
        result[label + '_serving_gap'] = float(gap[selected].mean())
    mask = neural.dormant_mask(stream.regimes); mask[:cut] = False
    delta = trace['dormant_delta'][mask]
    result.update(post_damage=float(np.maximum(delta, 0).sum()), post_transfer=float(np.maximum(-delta, 0).sum()),
                  post_net_dormant_change=float(delta.sum()))
    return result
