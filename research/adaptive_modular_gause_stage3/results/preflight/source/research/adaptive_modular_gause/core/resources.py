"""Instrumented operation counts; no claim that equal updates equal FLOPs."""
import numpy as np

KEYS = ('commits', 'current_gradient_calls', 'current_gradient_examples',
        'history_gradient_calls', 'history_gradient_examples',
        'learning_forward_learner_examples', 'learning_backward_examples',
        'history_examples_read', 'observer_forward_learner_examples',
        'observer_gradient_calls', 'observer_gradient_examples',
        'observer_candidate_updates', 'observer_memory_reads')
INDEX = {key: i for i, key in enumerate(KEYS)}


def initialize(state):
    state['resource_counts'] = np.zeros(len(KEYS), dtype=np.int64)


def count(state, **values):
    for key, value in values.items():
        state['resource_counts'][INDEX[key]] += value


def summary(state):
    result = {key: int(value) for key, value in zip(KEYS, state['resource_counts'])}
    result.update(model_parameters=state['theta'].size, model_parameter_bytes=state['theta'].nbytes,
                  persistent_numeric_bytes=sum(v.nbytes for v in state.values() if isinstance(v, np.ndarray)),
                  replay_capacity_examples=128, replay_stored_examples=int(state['memory_size'].sum()),
                  replay_allocated_numeric_bytes=sum(state[k].nbytes for k in
                        ('memory_z', 'memory_y', 'memory_id', 'memory_size')),
                  temporary_gradient_vectors_max=5,
                  temporary_gradient_vector_bytes_upper=5 * state['theta'].shape[1] * 8,
                  temporary_numeric_upper_bound_bytes=65536,
                  memory_allowance_equal=True, compute_matched=False)
    return result
