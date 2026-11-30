"""Frozen historical choices, reused without modifying historical source."""
import numpy as np
from research.neural_pilot import core as n
from research.quality_gate.core import choices, CFG, DELTA

SYSTEMS = ('original', 'gated', 'matching', 'monolith')


def allocate(state, task, losses, system, uniform, force_prefix=False):
    count = len(state['ids'])
    quality = 1 / (1 + losses / CFG.loss_scale)
    ema = state['ema'].copy()
    ema[:count, task] = (1 - CFG.ema_rate) * ema[:count, task] + CFG.ema_rate * losses
    switches = 0
    decision = None
    if system != 'monolith':
        decision = choices(quality, state['loga'], task, state['ids'], uniform, CFG.lam)
    if system == 'monolith':
        winner = 0
    elif force_prefix:
        winner = int(np.flatnonzero(state['ids'] == 0)[0])
    elif system == 'matching':
        owner, _ = n.matching_assignment(ema, state['owner'], state['ids'], CFG.switch_cost)
        switches = int(np.sum(owner != state['owner']))
        state['owner'] = owner
        winner = int(np.flatnonzero(state['ids'] == owner[task])[0])
    else:
        winner = decision[system]
    return winner, ema, quality, switches
