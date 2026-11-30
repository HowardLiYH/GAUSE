"""Training-only FIFO; replay choices are exogenous and task balanced."""
import numpy as np

CAPACITY = 32
SAMPLE = 16


def initialize(state):
    state.update(memory_z=np.zeros((4, CAPACITY, 12)), memory_y=np.zeros((4, CAPACITY)),
                 memory_id=np.full((4, CAPACITY), -1, dtype=int), memory_size=np.zeros(4, dtype=int))


def insert(state, task, z, y, round_index):
    size = int(state['memory_size'][task])
    ids = round_index * len(y) + np.arange(len(y))
    for key, value in [('memory_z', z), ('memory_y', y), ('memory_id', ids)]:
        merged = np.concatenate([state[key][task, :size], value], axis=0)[-CAPACITY:]
        state[key][task, :len(merged)] = merged
    state['memory_size'][task] = min(CAPACITY, size + len(y))


def sample(state, tasks, priorities, task_order, limit=SAMPLE):
    tasks = sorted(tasks, key=lambda r: (task_order[r], r))
    available = {r: list(np.argsort(priorities[r, :state['memory_size'][r]], kind='stable')) for r in tasks}
    selected = []
    # Round-robin gives task counts differing by at most one when all buffers
    # have capacity. Exhausted tasks are skipped without replacement.
    while len(selected) < limit:
        before = len(selected)
        for r in tasks:
            if available[r] and len(selected) < limit:
                selected.append((r, available[r].pop(0)))
        if len(selected) == before:
            break
    if not selected:
        return np.empty((0, 12)), np.empty(0), np.empty(0, dtype=int), np.empty(0, dtype=int)
    rr, jj = np.array(selected).T
    return state['memory_z'][rr, jj].copy(), state['memory_y'][rr, jj].copy(), state['memory_id'][rr, jj].copy(), rr
