from dataclasses import replace
import json

import numpy as np
import pytest

from research.linear_pilot.core import (ARMS, Config, Stream, affinity_step, allocation,
    evaluate, new_state, quality, serving_predictions, simulate, stability_check, step)


SHORT = replace(Config(), block_steps=12, probe_size=16)


def test_stream_and_condition_pairing():
    a, b = Stream(101, False), Stream(101, True)
    for k in ("x", "eps", "qx", "qeps", "eval_x", "eval_eps", "targets"):
        assert np.array_equal(getattr(a, k), getattr(b, k))
    assert np.array_equal(a.y[:400], b.y[:400])
    assert np.array_equal(a.y[600:800], b.y[600:800])
    assert not np.array_equal(a.y[400:600], b.y[400:600])
    assert np.linalg.norm(a.targets, axis=1) == pytest.approx(np.full(3, np.sqrt(8)))
    assert a.targets[0] @ a.targets[2] == pytest.approx(0, abs=1e-12)
    with pytest.raises(ValueError):
        a.x[0, 0, 0] = 4


def test_serving_happens_before_learning():
    stream = Stream(101, False, SHORT)
    state = new_state(201, SHORT)
    state["ema"][:, 0] = [0.0, 100.0]
    state["weights"][0] = -stream.targets[0]
    state["weights"][1] = stream.targets[0]
    server, pred = serving_predictions(state, 0, stream.x[0], 0.5)
    expected = np.mean((pred[:, 0] - stream.y[0])**2)
    loss, all_loss, j, winner, _, _ = step(state, stream, "competence", .5, .5)
    assert server == j == 0  # history, not current labels, chooses the server
    assert winner == 1      # labels may legitimately choose who learns afterwards
    assert loss == pytest.approx(expected)
    assert loss == all_loss[0]


def test_one_step_gradient_matches_derivative():
    stream = Stream(101, False, SHORT)
    state = new_state(201, SHORT)
    expected = SHORT.lr * 2 * stream.x[0].T @ stream.y[0] / SHORT.batch
    step(state, stream, "fixed", .5, .5)
    np.testing.assert_allclose(state["weights"][0], expected)
    assert np.array_equal(state["weights"][1], np.zeros(8))


@pytest.mark.parametrize("arm", ARMS)
def test_exact_budget_and_determinism_including_seed_zero(arm):
    stream = Stream(0, False, SHORT)
    a, ta, ea = simulate(stream, arm, 0)
    b, tb, eb = simulate(stream, arm, 0)
    assert a["counts"].sum() == stream.T
    assert a["weights"].size == 16
    for k in ta:
        np.testing.assert_array_equal(ta[k], tb[k])
    assert ea == eb


@pytest.mark.parametrize("arm", ARMS)
def test_evaluation_does_not_change_training(arm):
    stream = Stream(101, True, SHORT)
    a, ta, _ = simulate(stream, arm, 201, probes=True)
    b, tb, _ = simulate(stream, arm, 201, probes=False)
    for k in ta:
        np.testing.assert_array_equal(ta[k], tb[k])


@pytest.mark.parametrize("arm", ARMS)
def test_resume_exact_at_nonboundary_and_boundary(tmp_path, arm):
    s = Stream(101, True, SHORT)
    _, expected, ee = simulate(s, arm, 202)
    for pause in (7, SHORT.block_steps):
        ck = tmp_path / f"{pause}.npz"
        simulate(s, arm, 202, checkpoint=ck, stop_at=pause)
        _, actual, ae = simulate(s, arm, 202, checkpoint=ck)
        for k in expected:
            np.testing.assert_array_equal(actual[k], expected[k])
        assert ae == ee
    with pytest.raises(ValueError, match="identity mismatch"):
        simulate(s, arm, 201, checkpoint=ck)


def test_no_updates_during_dormancy_for_fixed():
    s = Stream(101, False, SHORT)
    state, trace, events = simulate(s, "fixed", 201)
    B = SHORT.block_steps
    np.testing.assert_array_equal(trace["weights"][B, 0], trace["weights"][2 * B, 0])
    assert state["counts"].tolist() == [[3 * B, 0], [0, 2 * B]]
    returns = [e for e in events if e["updates"] == 0]
    assert [(e["block"], e["t"]) for e in returns] == [(b, b * B) for b in range(5)]


def test_indexed_monolith_is_fixed_equivalence_control():
    s = Stream(102, True, SHORT)
    _, a, ea = simulate(s, "fixed", 202)
    _, b, eb = simulate(s, "monolith_indexed", 202)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    assert ea == eb


def test_log_affinity_recovers_after_exponential_underflow():
    c = Config()
    la = np.log(np.full((2, 2), .5))
    for _ in range(5000):
        affinity_step(la, 0, 0, 1.0, c)
    assert np.isfinite(la).all()
    assert np.exp(la[0, 1]) == 0  # projection can underflow, stored logarithm cannot
    for _ in range(5001):
        affinity_step(la, 0, 1, 1.0, c)
    assert np.exp(la[0, 1]) > .5


def test_eg_log_ratio_and_nonwinner_unchanged():
    state = new_state(201)
    before = state["loga"].copy()
    affinity_step(state["loga"], 1, 0, .7)
    assert state["loga"][1, 0] - state["loga"][1, 1] == pytest.approx(before[1, 0] - before[1, 1] + .3 * .7)
    np.testing.assert_array_equal(state["loga"][0], before[0])
    np.testing.assert_allclose(np.exp(state["loga"]).sum(axis=1), 1)


def test_quality_uses_fixed_scale_and_bounded_continuous_loss():
    q = quality(np.array([0, 1.01, 10000]))
    assert q[0] == 1 and q[1] == .5 and 0 < q[2] < q[1]


def test_separate_development_stability():
    result = stability_check()
    assert result["development_seed"] not in (101, 102, 103)
    assert result["passed"]


def test_probe_risk_matches_analytic_mse_definition():
    s = Stream(101, True, SHORT)
    state = new_state(201, SHORT)
    state["weights"][0] = s.targets[0]
    state["weights"][1] = s.targets[1]
    event = evaluate(state, s, 201, 2, 0)
    assert event["all_risk"][0][0] == pytest.approx(.01)
    assert event["all_risk"][0][2] == pytest.approx(2.01)
    assert event["current_ids"] == [2, 1]
