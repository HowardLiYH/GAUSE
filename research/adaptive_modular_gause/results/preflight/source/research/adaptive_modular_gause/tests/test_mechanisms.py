import copy
import numpy as np
import pytest
from research.neural_pilot import core as n
from research.quality_gate import core as q
from research.adaptive_modular_gause.core import engine as e
from research.adaptive_modular_gause.core import memory, protection_sets as p, resources
from research.adaptive_modular_gause.core.update_rules import direction, clip


@pytest.fixture(scope='module')
def stream():
    return n.Stream(14001, False, e.CFG)


@pytest.mark.parametrize('system', e.SYSTEMS)
def test_exact_sgd_baseline(stream, system):
    state, trace, _ = e.simulate(stream, system, 'sgd', 0, stop_at=240, diagnostics_enabled=False)
    if system == 'monolith':
        ref, rt, _ = n.simulate(stream, 'homogeneous', 'monolith', 0, e.CFG, stop_at=240, diagnostics=False)
    else:
        ref, rt, _ = q.simulate(stream, system, 0, e.CFG, stop_at=240, diagnostics=False)
    for key in ('theta', 'ids', 'ema', 'loga', 'owner', 'counts', 'last', 'seen'):
        np.testing.assert_array_equal(state[key], ref[key])
    for key in ('loss', 'winner_id', 'server_id', 'q_post', 'map_switches'):
        np.testing.assert_array_equal(trace[key][:240], rt[key][:240])
    assert state['theta'].size == 448
    assert resources.summary(state)['history_gradient_calls'] == 0


@pytest.mark.parametrize('system', e.SYSTEMS)
def test_common_prefix(stream, system):
    baseline = e.simulate(stream, 'monolith' if system == 'monolith' else 'original', 'sgd', 0, stop_at=100)
    for rule in e.RULES:
        actual = e.simulate(stream, system, rule, 0, stop_at=100)
        for key in baseline[0]:
            np.testing.assert_array_equal(actual[0][key], baseline[0][key])
        for key in baseline[1]:
            np.testing.assert_array_equal(actual[1][key], baseline[1][key])
        assert actual[2] == baseline[2]


def test_projection_properties():
    r = np.random.default_rng(0)
    for _ in range(100):
        g, m = r.normal(size=(2, 224))
        v, info = direction(g, m, 'agem')
        assert v @ m >= -1e-10
        assert np.linalg.norm(v) <= np.linalg.norm(g) + 1e-10
        assert clip(v, .1)[0] @ m >= -1e-10
        if g @ m >= 0:
            np.testing.assert_array_equal(v, g)
        else:
            assert info['projected']
            assert abs(v @ m) < 1e-10
            assert abs(v @ (g-v)) < 1e-10
    for scale in (1., 1e-20, 1e-200):
        v, info = direction(np.array([-1., 2.]), np.array([scale, 0.]), 'agem')
        np.testing.assert_allclose(v, [0., 2.], atol=1e-15)
        assert info['projected']


@pytest.mark.parametrize('rule', e.RULES)
def test_empty_memory_exact(rule):
    g = np.array([1., -3.])
    np.testing.assert_array_equal(direction(g, None, rule)[0], g)


def test_zero_memory_replay_and_weight():
    g = np.array([2., 4.]); m = np.array([6., -2.])
    np.testing.assert_array_equal(direction(g, m, 'replay')[0], [4., 1.])
    np.testing.assert_array_equal(direction(g, np.zeros(2), 'agem')[0], g)
    np.testing.assert_array_equal(direction(g, np.zeros(2), 'replay')[0], .5*g)
    np.testing.assert_array_equal(direction(g, m, 'sgd')[0], g)


def test_fifo_only_training_and_balanced_sampling(stream):
    state = e.new_state(0, 'original')
    for t in range(4):
        memory.insert(state, 0, stream.z[t], stream.y[t], t)
    np.testing.assert_array_equal(state['memory_id'][0], np.arange(32, 64))
    np.testing.assert_array_equal(state['memory_z'][0], stream.z[2:4].reshape(32, 12))
    np.testing.assert_array_equal(state['memory_y'][0], stream.y[2:4].reshape(32))
    for task, size in [(1, 3), (2, 32)]:
        state['memory_size'][task] = size
        state['memory_id'][task, :size] = np.arange(size) + 100*task
    tape = e.tapes(0, 1)
    a = memory.sample(state, [0, 1, 2], tape['replay_priority'][0], tape['replay_task_order'][0])
    b = memory.sample(state, [2, 1, 0], tape['replay_priority'][0], tape['replay_task_order'][0])
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    counts = np.bincount(a[3], minlength=4)
    assert counts[1] == 3 and abs(counts[0]-counts[2]) == 1
    assert len(set(a[2])) == 16


def test_protection_transition_and_recency_tie():
    state = e.new_state(0, 'original')
    p.observe_task(state, 0)
    for winner in [1]*20 + [0]*25 + [1]*25:
        p.record_recipient(state, winner)
    assert state['protection'].tolist() == [-1]*4
    p.observe_task(state, 1)
    assert state['protection'].tolist() == [1, -1, -1, -1]
    state['memory_size'][0] = 32
    assert p.eligible(state, 1, 1) == [0]
    assert p.eligible(state, 1, 0) == []
    assert p.eligible(state, 0, 1) == []


@pytest.mark.parametrize('rule', e.RULES)
def test_one_commit_resource_and_no_future_memory(stream, rule):
    state, trace, _ = e.simulate(stream, 'monolith', rule, 0, stop_at=220, diagnostics_enabled=False)
    cost = resources.summary(state)
    assert cost['commits'] == 220 and cost['current_gradient_calls'] == 220
    assert cost['current_gradient_examples'] == 220*16
    assert cost['history_gradient_calls'] == (0 if rule == 'sgd' else 120)
    assert cost['history_gradient_examples'] == 16*cost['history_gradient_calls']
    assert cost['replay_stored_examples'] == 96
    for t in range(220):
        valid = trace['sample_ids'][t] >= 0
        assert np.all(trace['sample_ids'][t, valid] < t*16)
        assert int(stream.regimes[t]) not in trace['sample_tasks'][t, valid]
    assert state['counts'].sum() == 220


def test_serving_cannot_see_target(stream):
    state, _, _ = e.simulate(stream, 'matching', 'sgd', 0, stop_at=100, diagnostics_enabled=False)
    tape = e.tapes(0, 101)
    base = (1, stream.z[100], stream.y[100], stream.qz[100], stream.qy[100], 'matching', 'agem',
            tape['serving'][100], tape['allocation'][100], tape['replay_priority'][100], tape['replay_task_order'][100])
    a = e.step(copy.deepcopy(state), *base)[0]
    altered = list(base); altered[2] = np.full(16, 12345.)
    b = e.step(copy.deepcopy(state), *altered)[0]
    assert a['server_id'] == b['server_id']


def test_observer_noninterference_and_probe_mutation(stream):
    a = e.simulate(stream, 'gated', 'agem', 0, stop_at=210, diagnostics_enabled=True)
    other = copy.copy(stream)
    other.dz = stream.dz*1.5; other.dy = stream.dy+100
    other.ez = stream.ez*1.2; other.ey = stream.ey-10
    for enabled in (False, True):
        b = e.simulate(other, 'gated', 'agem', 0, stop_at=210, diagnostics_enabled=enabled)
        for key in a[0]:
            if key != 'resource_counts':
                np.testing.assert_array_equal(a[0][key], b[0][key])
        for key in ('loss', 'winner_id', 'server_id', 'sample_ids'):
            np.testing.assert_array_equal(a[1][key], b[1][key])


def test_resume_exact(stream, tmp_path):
    path = tmp_path/'checkpoint.npz'
    a = e.simulate(stream, 'matching', 'agem', 0, stop_at=240)
    e.simulate(stream, 'matching', 'agem', 0, checkpoint=path, stop_at=137)
    b = e.simulate(stream, 'matching', 'agem', 0, checkpoint=path, stop_at=240)
    for i in (0, 1):
        for key in a[i]:
            np.testing.assert_array_equal(a[i][key], b[i][key])
    assert a[2] == b[2]


@pytest.mark.parametrize('system', ('original', 'gated', 'matching'))
def test_identity_permutation(stream, system):
    a = e.simulate(stream, system, 'agem', 0, stop_at=240)
    b = e.simulate(stream, system, 'agem', 0, stop_at=240, permute=True)
    np.testing.assert_array_equal(a[0]['theta'], b[0]['theta'][::-1])
    np.testing.assert_array_equal(a[1]['loss'], b[1]['loss'])
    np.testing.assert_array_equal(a[1]['winner_id'], b[1]['winner_id'])


def test_changed_stream_pairing_and_no_oracle_reset(stream):
    changed = n.Stream(14001, True, e.CFG)
    np.testing.assert_array_equal(stream.z, changed.z)
    np.testing.assert_array_equal(stream.qz, changed.qz)
    unchanged = (np.arange(stream.T) < 400) | (stream.regimes != 0)
    np.testing.assert_array_equal(stream.y[unchanged], changed.y[unchanged])
    a = e.simulate(stream, 'monolith', 'agem', 0, stop_at=400, diagnostics_enabled=False)
    b = e.simulate(changed, 'monolith', 'agem', 0, stop_at=400, diagnostics_enabled=False)
    for key in a[0]:
        np.testing.assert_array_equal(a[0][key], b[0][key])
    tape = e.tapes(0, 900)
    state = b[0]
    # A's old FIFO survives until observed A examples are inserted, then only
    # its oldest 16 entries are evicted; there is no evaluator-triggered reset.
    old = state['memory_id'][0].copy()
    e.step(state, 0, changed.z[400], changed.y[400], changed.qz[400], changed.qy[400],
           'monolith', 'agem', tape['serving'][400], tape['allocation'][400],
           tape['replay_priority'][400], tape['replay_task_order'][400])
    np.testing.assert_array_equal(state['memory_id'][0, :16], old[16:])


def test_matching_stable_ties_and_shared_monolith():
    state = e.new_state(0, 'monolith')
    assert state['theta'].shape == (1, 448)
    owner, _ = n.matching_assignment(np.ones((2, 4)), np.array(n.FIRST_FIT), [0, 1], .03)
    np.testing.assert_array_equal(owner, n.FIRST_FIT)
    W, bias, output = n.unpack(state['theta'][0])
    assert W.shape == (32, 12) and bias.shape == output.shape == (32,)
