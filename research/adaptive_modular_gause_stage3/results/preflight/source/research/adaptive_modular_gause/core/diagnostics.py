"""Read-only observers. Their probes and counterfactuals never enter decisions."""
import numpy as np
from research.neural_pilot import core as n
from .resources import count


def scheduled(round_index, block_size):
    return round_index % 10 == 0 or round_index % block_size + 1 in n.CHECKPOINTS


def matrix(state, zs, ys, system):
    return n.competence_matrix(state, zs, ys, 'homogeneous', 'monolith' if system == 'monolith' else 'v4_derived')


def evaluate(state, stream, seed, system, block, updates):
    arm = 'monolith' if system == 'monolith' else 'v4_derived'
    event = n.evaluate(state, stream, seed, 'homogeneous', arm, block, updates)
    event.update(protection=state['protection'].tolist(), memory_size=state['memory_size'].tolist())
    count(state, observer_forward_learner_examples=len(state['ids']) *
          (5 * stream.cfg.eval_size + 4 * stream.cfg.diag_size),
          observer_gradient_calls=4 * len(state['ids']),
          observer_gradient_examples=4 * len(state['ids']) * stream.cfg.diag_size)
    return event


def summarize(stream, trace, events):
    from research.assignment_followup.core import metrics
    result = metrics(stream, trace, events)
    b = stream.cfg.block
    result.update(mse_primary=float(trace['loss'][b:].mean()),
                  cumulative_primary=float(trace['loss'][b:].sum()),
                  mse_acquisition=float(trace['loss'][b:4*b].mean()),
                  cumulative_all=float(trace['loss'].sum()))
    after_b = next(e for e in events if e['block'] == 1 and e['updates'] == b)
    result['A_after_B'] = float(after_b['served'][0])
    result['A_after_B_best'] = float(np.min(np.asarray(after_b['matrix'])[:, 0]))
    for r in range(4):
        selected = (stream.regimes == r) & (np.arange(stream.T) >= b)
        result[f'task_{r}_primary'] = float(trace['loss'][selected].mean())
    returned = np.arange(stream.T) >= 4*b
    changed_a = returned & (stream.regimes == 0) & stream.changed
    result['mse_unchanged_returns'] = float(trace['loss'][returned & ~changed_a].mean())
    result['mse_changed_A'] = float(trace['loss'][changed_a].mean()) if changed_a.any() else None
    for block_index, label in [(3, 'acquisition'), (8, 'final')]:
        event = next(e for e in events if e['block'] == block_index and e['updates'] == b)
        winner = np.array(event['last_assignment'])
        history = []
        for r in range(4):
            indices = np.flatnonzero(stream.regimes[:event['t']] == r)[-50:]
            ids = trace['winner_id'][indices]
            u, c = np.unique(ids, return_counts=True)
            tied = set(u[c == c.max()])
            history.append(next(int(i) for i in ids[::-1] if i in tied))
        family = stream.family
        result[f'{label}_grouping_correct'] = bool(len(set(history)) == 2 and
             all((history[i] == history[j]) == (family[i] == family[j]) for i in range(4) for j in range(4)))
    # Fixed observation schedule: never extrapolate sampled damage to all steps.
    observed = trace['observer_valid'].astype(bool)
    dormant = n.dormant_mask(stream.regimes)
    mask = observed[:, None] & dormant
    for label in ('served', 'capability', 'recipient'):
        delta = trace[f'{label}_delta'][mask]
        result[f'observed_{label}_damage'] = float(np.maximum(delta, 0).sum())
        result[f'observed_{label}_transfer'] = float(np.maximum(-delta, 0).sum())
    valid = trace['gradient_pair_valid'].astype(bool)
    result.update(conflict_rate=float(trace['conflict'][valid].mean()) if valid.any() else None,
                  protection_activation_rate=float(trace['projected'][b:].mean()),
                  eligible_step_rate=float((trace['protected_count'][b:] > 0).mean()),
                  history_gradient_steps=int(trace['history_used'].sum()),
                  mean_energy_retained=float(trace['energy'][trace['energy_valid'].astype(bool)].mean()),
                  within_visit_switches=int(trace['within_visit_switch'].sum()),
                  across_visit_switches=int(trace['across_visit_switch'].sum()),
                  serving_switches=int(trace['serving_switch'].sum()),
                  protection_map_changes=int(trace['protection_changes'].sum()))
    return result
