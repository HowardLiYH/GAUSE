"""Historical recipients, finalized only when an actual transition is observed."""
import numpy as np

WINDOW = 50


def initialize(state):
    state.update(protection=np.full(4, -1, dtype=int), visit_task=np.array(-1),
                 visit_history=np.full(WINDOW, -1, dtype=int), visit_count=np.array(0))


def observe_task(state, task):
    previous = int(state['visit_task'])
    changed = 0
    if task != previous:
        if previous >= 0:
            history = state['visit_history'][:min(int(state['visit_count']), WINDOW)]
            ids, counts = np.unique(history, return_counts=True)
            tied = set(ids[counts == counts.max()])
            recipient = next(int(i) for i in history[::-1] if i in tied)
            changed = int(state['protection'][previous] != recipient)
            state['protection'][previous] = recipient
        state['visit_task'][...] = task
        state['visit_count'][...] = 0
        state['visit_history'].fill(-1)
    return changed


def record_recipient(state, identity):
    count = int(state['visit_count'])
    if count < WINDOW:
        state['visit_history'][count] = identity
    else:
        state['visit_history'][:-1] = state['visit_history'][1:]
        state['visit_history'][-1] = identity
    state['visit_count'][...] += 1


def eligible(state, identity, active):
    return [r for r in range(4) if r != active and
            state['protection'][r] == identity and state['memory_size'][r] > 0]
