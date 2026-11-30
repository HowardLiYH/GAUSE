from dataclasses import replace
import copy
import numpy as np
import pytest
from research.assignment_followup.core import *

SHORT = replace(CFG, block=4, batch=4, eval_size=8, diag_size=4)


def prefix_for(parent, changed=True, permute=False):
    stream = neural.Stream(0, changed, SHORT)
    prefix = neural.simulate(stream, 'homogeneous', PARENTS[parent], 0, SHORT,
                             stop_at=4*SHORT.block, permute=permute)
    return stream, prefix


def assert_same(a, b):
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])


def test_seed_selection_is_balanced_metadata_only():
    selection = select_environments()
    assert len(selection['environments']) == 6
    assert {g: sum(e['group'] == g for e in selection['environments']) for g in ('0011','0101','0110')} == dict.fromkeys(('0011','0101','0110'), 2)
    for item in selection['environments']:
        np.testing.assert_array_equal(item['family'], neural.Stream(item['seed'], False, SHORT).family)
    assert selection == select_environments()


def test_dominant_map_tie_recent_and_unbalanced_not_repaired():
    state = {'t': 16, 'ids': np.array([0, 1])}
    tr = {'winner_id': np.array([0,0,0,1, 1,1,1,0, 0,0,0,0, 1,1,0,0])}
    np.testing.assert_array_equal(extract_map('gause', state, tr, 4, 2), [1,0,0,0])
    state['ids'] = state['ids'][::-1]
    np.testing.assert_array_equal(extract_map('gause', state, tr, 4, 2), [1,0,0,0])


@pytest.mark.parametrize('parent', PARENTS)
def test_continuation_equals_untouched_pilot(parent):
    stream, prefix = prefix_for(parent)
    original = copy.deepcopy(prefix)
    got = continue_run(stream, parent, 0, prefix, tapes(0, stream.T), SHORT)
    expected = neural.simulate(stream, 'homogeneous', PARENTS[parent], 0, SHORT)
    assert_same(got[0], expected[0]); assert_same(got[1], expected[1]); assert got[2] == expected[2]
    assert_same(prefix[0], original[0]); assert_same(prefix[1], original[1]); assert prefix[2] == original[2]


@pytest.mark.parametrize('parent', PARENTS)
def test_frozen_prefix_identical_weights_and_serving_keep_learning(parent):
    stream, prefix = prefix_for(parent)
    frozen_map = extract_map(parent, prefix[0], prefix[1], SHORT.block, 2)
    state, trace, events = continue_run(stream, parent+'_frozen', 0, prefix, tapes(0, stream.T), SHORT, frozen_map)
    cut = 4*SHORT.block
    for key in trace:
        np.testing.assert_array_equal(trace[key][:cut], prefix[1][key][:cut])
    np.testing.assert_array_equal(trace['winner_id'][cut:], frozen_map[stream.regimes[cut:]])
    assert not np.array_equal(state['theta'], prefix[0]['theta'])
    assert not np.array_equal(state['ema'], prefix[0]['ema'])
    assert state['counts'].sum() == stream.T
    if parent == 'gause': assert not np.array_equal(state['loga'], prefix[0]['loga'])
    else: np.testing.assert_array_equal(state['loga'], prefix[0]['loga'])


@pytest.mark.parametrize('parent', PARENTS)
@pytest.mark.parametrize('frozen', [False, True])
def test_tail_resume_exact(tmp_path, parent, frozen):
    stream, prefix = prefix_for(parent)
    mapping = extract_map(parent, prefix[0], prefix[1], SHORT.block, 2)
    arm = parent + ('_frozen' if frozen else '')
    tape = tapes(0, stream.T); ck = tmp_path/'checkpoint.npz'
    expected = continue_run(stream, arm, 0, prefix, tape, SHORT, mapping)
    continue_run(stream, arm, 0, prefix, tape, SHORT, mapping, ck, stop_at=19)
    got = continue_run(stream, arm, 0, prefix, tape, SHORT, mapping, ck)
    assert_same(got[0], expected[0]); assert_same(got[1], expected[1]); assert got[2] == expected[2]
    with pytest.raises(ValueError, match='identity mismatch'):
        continue_run(stream, arm, 2, prefix, tape, SHORT, mapping, ck)


@pytest.mark.parametrize('parent', PARENTS)
def test_frozen_permutation_and_diagnostic_invariance(parent):
    stream, prefix = prefix_for(parent)
    _, permuted = prefix_for(parent, permute=True)
    mapping = extract_map(parent, prefix[0], prefix[1], SHORT.block, 2)
    np.testing.assert_array_equal(mapping, extract_map(parent, permuted[0], permuted[1], SHORT.block, 2))
    arm = parent+'_frozen'; tape = tapes(0, stream.T)
    a = continue_run(stream, arm, 0, prefix, tape, SHORT, mapping)
    b = continue_run(stream, arm, 0, permuted, tape, SHORT, mapping)
    np.testing.assert_array_equal(a[0]['theta'], b[0]['theta'][::-1])
    for key in ('loss','winner_id','server_id','assignment'): np.testing.assert_array_equal(a[1][key], b[1][key])
    stream.family = np.array([99]*4)
    stream.ey = stream.ey*0 + 1e8; stream.dy = stream.dy*0 - 1e8
    c = continue_run(stream, arm, 0, prefix, tape, SHORT, mapping, diagnostics=False)
    np.testing.assert_array_equal(a[0]['theta'], c[0]['theta'])
    np.testing.assert_array_equal(a[1]['loss'], c[1]['loss'])


def test_served_vs_best_decomposition():
    e = {'matrix': [[2,4,3,1,9],[1,5,2,7,8]], 'targets': [4,1,2,3], 'served': [9,4,2,7]}
    served, best, gap = event_losses(e)
    np.testing.assert_array_equal(best, [8,4,2,1])
    np.testing.assert_array_equal(gap, [1,0,0,6])
    np.testing.assert_array_equal(served, best+gap)
