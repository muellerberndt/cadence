"""The actor's reward step, centred and over its energy, the value of a usual moment, and the
choice an actor may keep between moments."""

from __future__ import annotations

import dataclasses
import json
import warnings

import numpy as np
import pytest

import cadence as cd
from cadence import ActorCriticConfig, fused, plasticity
from cadence.brain import _host_copy
from cadence.resident import SPREAD, critic_step


def _brain(seed: int = 0, **settings) -> cd.Brain:
    warnings.simplefilter("ignore")
    return cd.Brain.compose(5, 3, seed=seed, recall=False, **settings)


def _watched(brain: cd.Brain) -> dict:
    """What the actor hands the learner at each outcome, and the dopamine it used."""
    agent, seen = brain.basal_ganglia, {}
    apply, candidate = agent.learner.apply, agent._critic_candidate

    def applied(step_scale, step_bias, *args, **kwargs):
        seen["steps"] = (np.array(step_scale), np.array(step_bias))
        return apply(step_scale, step_bias, *args, **kwargs)

    def judged(delta, usual=None):
        seen["delta"] = np.array(delta, dtype=float)
        return candidate(delta, usual)

    agent.learner.apply, agent._critic_candidate = applied, judged
    return seen


def _contrast(brain: cd.Brain, plus: np.ndarray, minus: np.ndarray) -> np.ndarray:
    graph = brain.brain.connectome
    a_plus, a_minus = plus[:, graph.pre], minus[:, graph.pre]
    b_plus, b_minus = plus[:, graph.post], minus[:, graph.post]
    return a_plus * b_plus - a_minus * b_minus


@pytest.mark.parametrize("streams", [1, 3])
def test_the_reward_step_is_the_dopamine_on_the_centred_trace_over_one_plus_its_energy(streams):
    """Each activity joins the trace about the neuron's usual one, the mean of the acting states
    over the outcomes; the step is ``eta delta z / (1 + |z|^2)`` per stream, ``|z|^2`` the squares of
    its synapses' eligibility plus ``eta_bias / eta`` times those of its neurons'."""
    brain = _brain(backend="cpu")
    agent, seen = brain.basal_ganglia, _watched(brain)
    eta, eta_bias = agent.config.eta, agent.config.eta_bias
    span, decay = 2 * brain.learner.config.beta, agent.config.decay
    rng = np.random.default_rng(1)
    brain.step(rng.normal(size=(streams, 5)))
    z, acting = np.zeros((streams, agent.synapses)), []
    for _ in range(6):
        plus, minus = (state.activation for state in agent._pending[1:3])
        acting.append(agent.state.activation.mean(axis=0))
        usual = np.mean(acting, axis=0)
        brain.step(rng.normal(size=(streams, 5)), reward=rng.normal(size=streams))
        np.testing.assert_allclose(agent.usual, usual, rtol=1e-12)
        z = decay * z + _contrast(brain, plus - usual, minus - usual) / span
        np.testing.assert_allclose(agent.trace, z, rtol=1e-7, atol=1e-12)
        z_bias, delta = agent.trace_bias, seen["delta"]
        energy = (z * z).sum(axis=1) + eta_bias / eta * (z_bias * z_bias).sum(axis=1)
        share = delta / (1.0 + energy)
        np.testing.assert_allclose(
            seen["steps"][0], eta * (share[:, None] * z).mean(axis=0), rtol=1e-7, atol=1e-14
        )
        np.testing.assert_allclose(
            seen["steps"][1], eta_bias * (share[:, None] * z_bias).mean(axis=0), rtol=1e-7,
            atol=1e-14,
        )
    assert energy.max() > 0


@pytest.mark.parametrize("modules", [(8,), (8, 6)])
def test_every_region_steps_on_its_whole_credit(modules):
    """The compartments let a share of the teaching signal down to each region. The step and its
    energy take the eligibility at the size it had where the signal came from."""
    brain = _brain(backend="cpu", modules=modules, apical=0.1, episodic=False)
    agent, seen = brain.basal_ganglia, _watched(brain)
    graph = brain.brain.connectome
    level = np.zeros(graph.n, dtype=int)  # the compartments between a neuron and the motor region
    for steps, name in enumerate(("association", "module_0")[: len(modules)], start=1):
        level[np.asarray(graph.populations[name])] = steps
    arriving = brain.brain.apical.arriving(graph.pre, graph.post)
    np.testing.assert_allclose(arriving, 0.1 ** level.astype(float))
    whole = 1.0 / np.where(
        brain.brain.apical.synapses, arriving[graph.pre], arriving[graph.post]
    )
    ratio = agent.config.eta_bias / agent.config.eta
    rng = np.random.default_rng(12)
    brain.step(rng.normal(size=(1, 5)))
    for _ in range(5):
        brain.step(rng.normal(size=(1, 5)), reward=[1.0])
        z, z_bias = whole * agent.trace[0], agent.trace_bias[0] / arriving
        share = seen["delta"][0] / (1.0 + float(z @ z) + ratio * float(z_bias @ z_bias))
        np.testing.assert_allclose(seen["steps"][0], agent.config.eta * share * z, rtol=1e-9)
        np.testing.assert_allclose(
            seen["steps"][1], agent.config.eta_bias * share * z_bias, rtol=1e-9
        )
        moved = float(np.linalg.norm(seen["steps"][0]))
        assert 0 < moved <= 0.5 * agent.config.eta * abs(float(seen["delta"][0])) * (1 + 1e-12)


def test_the_critics_step_is_about_the_usual_activity_and_does_not_see_a_constant_input():
    """``x`` the eligibility about the usual activity in units of ``SPREAD`` beside the constant's:
    the step ``delta x / (1 + |x|^2)``, and at the usual activity the value moves by the constant's
    own step alone, however high the activities stand."""
    rng = np.random.default_rng(13)
    usual, count = rng.uniform(size=4), np.array([[1.0], [2.5]])
    about = rng.normal(size=(2, 4))
    delta = np.array([0.5, -1.0])
    trace = np.concatenate([about + count * usual, count], axis=1)
    step = critic_step(trace, delta, usual)
    x = np.concatenate([about / SPREAD, count], axis=1)
    expected = delta[:, None] * x / (1.0 + (x * x).sum(axis=1, keepdims=True))
    np.testing.assert_allclose(step[:, :-1], expected[:, :-1] / SPREAD)
    np.testing.assert_allclose(step[:, :-1] @ usual + step[:, -1], expected[:, -1])
    higher = usual + 3.0
    moved = critic_step(
        np.concatenate([about + count * higher, count], axis=1), delta, higher
    )
    np.testing.assert_allclose(moved[:, :-1], step[:, :-1])


def test_the_value_of_a_usual_moment_is_counted():
    """The constant carries ``r / (1 - k)`` of the mean reward and the mean discount, from one
    imagined outcome on that pays what the critic says and ends."""
    brain = _brain(backend="cpu", actor_eta_critic=1e-15, actor_gamma=0.99)
    agent, rng = brain.basal_ganglia, np.random.default_rng(14)
    brain.step(rng.normal(size=(1, 5)))
    rewards, goes = [0.0], [0.0]
    for moment in range(1, 60):
        done = moment % 20 == 0
        rewards.append(-10.0 if done else 0.1)
        goes.append(0.0 if done else 0.99)
        brain.step(rng.normal(size=(1, 5)), reward=[rewards[-1]], done=[done])
        np.testing.assert_allclose(agent.usual_outcome, [np.mean(rewards), np.mean(goes)])
        worth = np.mean(rewards) / (1.0 - np.mean(goes))
        np.testing.assert_allclose(agent.b_critic, worth)
        np.testing.assert_allclose(brain.value(rng.normal(size=(1, 5))), worth)


def test_an_outcome_beyond_the_dopamines_bound_joins_the_mean_at_the_bound():
    """One reward of a thousand in a life of tenths moves what a usual moment is worth as one of
    ten: the acts after it are not all measured against it."""
    worth = []
    for paid in (10.0, 1000.0):
        brain = _brain(backend="cpu")
        agent, rng = brain.basal_ganglia, np.random.default_rng(15)
        brain.step(rng.normal(size=(1, 5)))
        for moment in range(40):
            brain.step(rng.normal(size=(1, 5)), reward=[paid if moment == 5 else 0.1])
        np.testing.assert_allclose(agent.usual_outcome[0], (10.0 + 39 * 0.1) / 41)
        worth.append(agent.b_critic)
    assert worth[1] < 1.5 * worth[0]


def test_a_critic_at_rate_zero_is_frozen_with_its_constant():
    brain = _brain(backend="cpu")
    agent, x = brain.basal_ganglia, np.ones((1, 5))
    brain.step(x)
    for _ in range(5):
        brain.step(x, reward=[1.0])
    brain.retune(actor_eta=0.0, actor_eta_bias=0.0, actor_eta_critic=0.0)
    held = agent.b_critic, agent.w_critic.copy(), brain.brain.efficacy.copy(), brain.brain.bias.copy()
    for _ in range(20):
        brain.step(x, reward=[-1.0])
    assert agent.b_critic == held[0]
    for now, then in zip((agent.w_critic, brain.brain.efficacy, brain.brain.bias), held[1:], strict=True):
        np.testing.assert_array_equal(now, then)


def test_a_life_cut_by_the_clock_is_not_an_end_for_the_usual_outcome():
    brain = _brain(backend="cpu", actor_gamma=0.9)
    agent, x = brain.basal_ganglia, np.ones((1, 5))
    brain.step(x)
    brain.step(x, reward=[1.0], done=[True], bootstrap=brain.value(x) + 1.0)
    np.testing.assert_allclose(agent.usual_outcome, [0.5, 0.45])
    brain.step(x, reward=[1.0], done=[True])
    np.testing.assert_allclose(agent.usual_outcome, [2 / 3, 0.3])


def test_a_life_ended_with_learn_credits_no_act_drawn_on_its_last_view():
    """``step`` also acts on the view it is given. Handed the last view of a life, it issues an act
    that never runs, and the next call credits it; ``learn`` delivers the outcome alone."""
    first, last = np.eye(5)[[0]], np.eye(5)[[1]]
    counted = []
    for ended in ("learn", "step"):
        brain = _brain(backend="cpu")
        agent = brain.basal_ganglia
        for _ in range(3):
            brain.step(first)
            if ended == "learn":
                brain.learn(np.array([-10.0]), np.array([True]), last)
                assert not brain.pending_feedback
            else:
                brain.step(last, reward=[-10.0], done=[True])
                assert brain.pending_feedback
        counted.append(agent.usual_count)
    assert counted == [3, 5]


def test_at_the_usual_activity_an_outcome_moves_the_drive_by_the_bias_step_alone():
    """The biases take back what the new weights carry of the usual activity."""
    brain = _brain(backend="cpu", seed=8)
    agent, seen = brain.basal_ganglia, _watched(brain)
    graph, rng = brain.brain.connectome, np.random.default_rng(8)
    plastic = brain.learner._stepping_neurons()

    def drive() -> np.ndarray:
        carried = brain.brain.weights * agent.usual[graph.pre]
        return np.bincount(graph.post, weights=carried, minlength=graph.n) + brain.brain.bias

    brain.step(rng.normal(size=(1, 5)))
    for _ in range(5):
        weights, bias = np.array(brain.brain.weights), np.array(brain.brain.bias)
        brain.step(rng.normal(size=(1, 5)), reward=[1.0])
        carried = weights * agent.usual[graph.pre]
        before = np.bincount(graph.post, weights=carried, minlength=graph.n) + bias
        assert np.abs(brain.brain.weights - weights).max() > 0
        np.testing.assert_allclose(
            (drive() - before)[plastic], seen["steps"][1][plastic], rtol=0, atol=1e-13
        )


def test_an_activity_that_is_always_there_leaves_what_an_outcome_teaches():
    """A neuron whose activity stands a constant higher at every moment, as a channel that is
    always on: every other neuron's drive learns the same from the same outcomes."""
    one, other = _brain(backend="cpu", seed=9), _brain(backend="cpu", seed=9)
    graph = one.brain.connectome
    k = int(graph.populations["sensory"][2])
    shift = np.zeros(graph.n)
    shift[k] = 0.4
    rng = np.random.default_rng(9)
    states = rng.uniform(0.1, 0.5, size=(9, 3, 1, graph.n))
    weights, bias = np.array(one.brain.weights), np.array(one.brain.bias)
    for free, plus, minus in states[:-1]:
        for brain, c in ((one, 0.0), (other, shift)):
            agent = brain.basal_ganglia
            rest = np.zeros((1, graph.n))
            agent._free = cd.BrainState(rest, free + c, rest, 0)
            agent._pending = ("phases", plus + c, minus + c, np.array([0.1]))
            agent.learn(np.array([1.0]), np.array([True]), np.zeros((1, graph.n)))
    moved = []
    for brain, c in ((one, 0.0), (other, shift)):
        s = states[-1][0][0] + c
        gained = (brain.brain.weights - weights) * s[graph.pre]
        moved.append(np.bincount(graph.post, weights=gained, minlength=graph.n)
                     + brain.brain.bias - bias)
    others = np.arange(graph.n) != k
    assert np.abs(moved[0]).max() > 1e-4
    np.testing.assert_allclose(moved[1][others], moved[0][others], rtol=0, atol=1e-12)


def test_the_usual_activity_is_a_mean_of_the_latest_outcomes_and_outlives_the_stream(monkeypatch):
    monkeypatch.setattr(plasticity, "USUAL", 4)
    brain = _brain(backend="cpu")
    agent, rng = brain.basal_ganglia, np.random.default_rng(3)
    assert agent.usual is None
    brain.step(rng.normal(size=(1, 5)))
    expected = None
    for t in range(1, 8):
        now = agent.state.activation[0]
        expected = now if expected is None else expected + (now - expected) / min(t, 4)
        brain.step(rng.normal(size=(1, 5)), reward=[0.5])
        np.testing.assert_allclose(agent.usual, expected, rtol=1e-12)
    assert agent.usual_count == 4
    brain.reset()
    np.testing.assert_allclose(agent.usual, expected, rtol=1e-12)


def test_a_refused_outcome_leaves_the_usual_activity_as_it_was(monkeypatch):
    brain = _brain(backend="cpu")
    agent = brain.basal_ganglia
    brain.step(np.ones((1, 5)))
    brain.step(np.ones((1, 5)), reward=[1.0])
    held = agent.usual, agent.usual_count, agent.usual_outcome, agent.b_critic

    def refused(*args):
        raise ValueError("refused")

    monkeypatch.setattr(agent.learner, "apply", refused)
    with pytest.raises(ValueError, match="refused"):
        brain.step(np.ones((1, 5)), reward=[1.0])
    assert agent.usual is held[0] and agent.usual_outcome is held[2]
    assert (agent.usual_count, agent.b_critic) == (held[1], held[3])


def test_one_outcome_moves_the_synapses_by_at_most_half_its_dopamine():
    """However large the eligibility: ``|z| / (1 + |z|^2)`` is at most one half."""
    brain = _brain(backend="cpu")
    agent, seen = brain.basal_ganglia, _watched(brain)
    brain.step(np.ones((1, 5)))
    for size in (1e-3, 1.0, 1e3):
        agent.trace = np.full((1, agent.synapses), size)
        agent.trace_bias = np.zeros((1, agent.n))
        agent.trace_critic = np.zeros((1, len(agent.critic_index) + 1))
        brain.step(np.ones((1, 5)), reward=[1.0])
        moved = float(np.linalg.norm(seen["steps"][0]))
        assert moved <= 0.5 * agent.config.eta * abs(float(seen["delta"][0])) * (1 + 1e-12)


def test_the_compiled_step_and_the_wasm_fallback_take_the_numpy_step(monkeypatch):
    if not fused.available():
        pytest.skip("needs the compiled kernels")
    rng = np.random.default_rng(5)
    n, rows, edges, span, decay, energy = 7, 3, 12, 0.5, 0.8, (0.7, 0.1)
    pre, post = rng.integers(0, n, edges), rng.integers(0, n, edges)
    s_plus, s_minus = rng.uniform(size=(rows, n)), rng.uniform(size=(rows, n))
    trace, trace_bias = rng.normal(size=(rows, edges)), rng.normal(size=(rows, n))
    delta = rng.normal(size=rows)
    a_plus, a_minus = s_plus[:, pre], s_minus[:, pre]
    b_plus, b_minus = s_plus[:, post], s_minus[:, post]
    new = decay * trace + (a_plus * (b_plus - b_minus) + (a_plus - a_minus) * b_minus) / span
    new_bias = decay * trace_bias + (s_plus - s_minus) / span
    share = delta / (
        1 + energy[0] * (new**2).sum(axis=1) + energy[1] * (new_bias**2).sum(axis=1)
    )
    expected = (share[:, None] * new).mean(axis=0), (share[:, None] * new_bias).mean(axis=0)
    for compiled in (True, False):  # False: the module's trace pass, the weighted sum on the host
        if not compiled:
            monkeypatch.setattr(fused, "njit", None)
            monkeypatch.setattr(fused, "available", lambda: True)
        held, held_bias = trace.copy(), trace_bias.copy()
        steps = fused.trace_step(
            held, held_bias, decay, s_plus, s_minus, pre, post, span, delta, energy
        )
        np.testing.assert_allclose(held, new)
        np.testing.assert_allclose(held_bias, new_bias)
        np.testing.assert_allclose(steps[0], expected[0])
        np.testing.assert_allclose(steps[1], expected[1])


def test_a_frozen_actor_takes_no_step():
    brain = _brain(backend="cpu", actor_eta=0.0, actor_eta_bias=0.0)
    before = brain.learner.brain.efficacy.copy()
    rng = np.random.default_rng(2)
    brain.step(rng.normal(size=(1, 5)))
    for _ in range(4):
        brain.step(rng.normal(size=(1, 5)), reward=[1.0])
    np.testing.assert_array_equal(brain.learner.brain.efficacy, before)


def test_a_kept_choice_is_drawn_from_the_policy_and_outlasts_its_moment():
    agent = _brain(backend="cpu", actor_keep=0.8).basal_ganglia
    p = np.array([[0.6, 0.3, 0.1]])
    moments = 20000
    acts = np.array([
        int(agent._kept_choice(p, agent.rng.gumbel(size=p.shape))[0]) for _ in range(moments)
    ])
    np.testing.assert_allclose(np.bincount(acts, minlength=3) / moments, p[0], atol=0.03)
    kept = 0.8 + 0.2 * float((p[0] ** 2).sum())
    assert abs(float((acts[1:] == acts[:-1]).mean()) - kept) < 0.02


def test_the_choice_follows_a_policy_that_changes():
    """The noise is kept, never the act: a policy that moves away takes its choice with it."""
    agent = _brain(backend="cpu", actor_keep=0.8).basal_ganglia
    favoured = []
    for moment in range(4000):
        p = np.array([[0.98, 0.01, 0.01]] if moment % 2 else [[0.01, 0.01, 0.98]])
        act = int(agent._kept_choice(p, agent.rng.gumbel(size=p.shape))[0])
        favoured.append(act == (0 if moment % 2 else 2))
    assert abs(float(np.mean(favoured)) - 0.98) < 0.015


def test_every_choice_is_drawn_afresh_unless_the_actor_keeps_them():
    brain = _brain(backend="cpu")
    agent = brain.basal_ganglia
    assert agent.config.keep == 0.0
    brain.step(np.ones((1, 5)))
    brain.step(np.ones((1, 5)), reward=[0.0])
    assert agent._noise is None
    brain.retune(actor_keep=0.8)
    assert brain.describe()["genes"]["actor_keep"] == agent.config.keep == 0.8
    brain.step(np.ones((1, 5)), reward=[0.0])
    assert agent._noise is not None


def test_a_setting_of_the_step_outside_its_range_is_refused():
    for bad in (1.0, -0.1, True, "1", None):
        with pytest.raises(ValueError, match="keep must lie"):
            ActorCriticConfig(keep=bad)
    for bad in (1.0, None, "yes"):
        with pytest.raises(ValueError, match="centred must be"):
            ActorCriticConfig(centred=bad)


def test_the_end_of_a_life_frees_the_choice_and_slots_keep_to_their_menus():
    brain = cd.Brain.compose(
        4, 5, slots=(2, 3), seed=3, recall=False, backend="cpu", actor_keep=0.8
    )
    agent, x = brain.basal_ganglia, np.zeros((2, 4))
    acts = [brain.step(x)]
    acts += [brain.step(x, reward=[0.0, 0.0], done=[False, False]) for _ in range(60)]
    acts = np.array(acts)
    assert acts.shape == (61, 2, 2) and (acts >= 0).all()
    assert (acts[..., 0] < 2).all() and (acts[..., 1] < 3).all()
    assert np.isfinite(agent._noise).all()
    kept = agent._noise.copy()
    agent._forget_choice(np.array([True, False]))
    assert np.isneginf(agent._noise[0]).all()
    np.testing.assert_array_equal(agent._noise[1], kept[1])
    brain.reset()
    assert agent._noise is None


def test_a_loaded_brain_goes_on_with_its_usual_activity_and_the_choices_it_kept(tmp_path):
    brain = _brain(seed=4, backend="cpu", actor_keep=0.8)
    rng = np.random.default_rng(4)
    world = rng.normal(size=(60, 1, 5))
    brain.step(world[0])
    for x in world[1:30]:
        brain.step(x, reward=[0.1])
    brain.save(tmp_path / "brain.npz")
    other = cd.Brain.load(tmp_path / "brain.npz", backend="cpu")
    one, two = brain.basal_ganglia, other.basal_ganglia
    np.testing.assert_array_equal(one._noise, two._noise)
    np.testing.assert_array_equal(one.usual, two.usual)
    np.testing.assert_array_equal(one.usual_outcome, two.usual_outcome)
    assert one.usual_count == two.usual_count == 29
    for x in world[30:]:
        assert int(brain.step(x, reward=[0.1])[0]) == int(other.step(x, reward=[0.1])[0])
    np.testing.assert_array_equal(brain.learner.brain.efficacy, other.learner.brain.efficacy)


@pytest.mark.parametrize("wrong", [np.nan, np.inf])
def test_a_saved_choice_noise_that_is_no_number_is_refused(tmp_path, wrong):
    brain = _brain(backend="cpu", actor_keep=0.8)
    brain.step(np.ones((1, 5)))
    brain.step(np.ones((1, 5)), reward=[0.1])
    path = brain.save(tmp_path / "brain.npz")
    with np.load(path, allow_pickle=False) as held:
        saved = dict(held)
    saved["actor/_noise"] = saved["actor/_noise"].copy()
    saved["actor/_noise"][0, 1] = wrong
    np.savez(tmp_path / "damaged.npz", **saved)
    with pytest.raises(ValueError, match="actor/_noise"):
        cd.Brain.load(tmp_path / "damaged.npz", backend="cpu")


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_a_brain_reloaded_on_a_device_goes_on_to_the_bit(tmp_path, precision):
    pytest.importorskip("torch")
    place = {"backend": "torch", "device": "cpu", "precision": precision}
    brain = _brain(seed=3, modules=(8,), **place)
    rng = np.random.default_rng(3)
    world = rng.random(size=(24, 2, 5))
    brain.step(world[0])
    for x in world[1:12]:
        brain.step(x, reward=[0.5, -0.2])
    other = cd.Brain.load(brain.save(tmp_path / "brain.npz"), **place)
    for x in world[12:]:
        for one in (brain, other):
            one.step(x, reward=[0.5, -0.2])
    for name in ("efficacy", "bias"):
        np.testing.assert_array_equal(getattr(brain.brain, name), getattr(other.brain, name))
    np.testing.assert_array_equal(
        np.asarray(brain.basal_ganglia.usual), np.asarray(other.basal_ganglia.usual)
    )


def test_a_long_life_without_a_discount_is_saved_and_loaded(tmp_path, monkeypatch):
    """At ``actor_gamma=1`` with no end the mean discount comes to 1 itself."""
    monkeypatch.setattr(plasticity, "USUAL", 1)  # a mean that gets there in 60 outcomes
    brain = _brain(backend="cpu", actor_gamma=1.0)
    brain.step(np.ones((1, 5)))
    for _ in range(60):
        brain.step(np.ones((1, 5)), reward=[0.0])
    assert brain.basal_ganglia.usual_outcome[1] == 1.0
    resumed = cd.Brain.load(brain.save(tmp_path / "old.npz"), backend="cpu")
    np.testing.assert_array_equal(
        resumed.basal_ganglia.usual_outcome, brain.basal_ganglia.usual_outcome
    )


def test_the_device_takes_the_hosts_step():
    """Streams whose phases rest on a torch device: the same weights, the same step."""
    pytest.importorskip("torch")
    host, device = (_brain(seed=6, backend=name) for name in ("cpu", "torch"))
    rng = np.random.default_rng(6)
    world = rng.normal(size=(12, 2, 5))
    for brain in (host, device):
        brain.step(world[0])
    for x in world[1:]:
        reward = [0.5, -0.25]
        assert np.array_equal(host.step(x, reward=reward), device.step(x, reward=reward))
    for name in ("efficacy", "bias"):
        np.testing.assert_allclose(
            getattr(device.learner.brain, name), getattr(host.learner.brain, name),
            rtol=0, atol=1e-5,
        )
    np.testing.assert_allclose(
        _host_copy(device.basal_ganglia.usual), host.basal_ganglia.usual, rtol=0, atol=1e-5
    )


def test_a_grown_brain_counts_its_usual_activity_afresh_and_keeps_its_value():
    brain = _brain(backend="cpu", modules=(8,))
    rng = np.random.default_rng(15)
    brain.step(rng.normal(size=(1, 5)))
    for _ in range(20):
        brain.step(rng.normal(size=(1, 5)), reward=[0.5])
    x = rng.normal(size=(1, 5))
    brain.reset()
    before = brain.value(x)
    grown = brain.grow(efference_amplitude=1.0)
    agent = grown.basal_ganglia
    assert agent.usual is None and agent.usual_outcome is None and agent.usual_count == 0
    np.testing.assert_allclose(grown.value(x), before, atol=0.05 * abs(float(before[0])) + 0.05)
    grown.step(x)
    grown.step(x, reward=[0.5])
    assert agent.usual_count == 1 and np.isfinite(agent.b_critic)


def test_a_grafted_brain_counts_its_usual_activity_afresh_and_keeps_its_value():
    host, donor = (_brain(seed, backend="cpu", modules=(8,), episodic=False) for seed in (1, 2))
    rng = np.random.default_rng(16)
    for brain in (host, donor):
        brain.step(rng.normal(size=(1, 5)))
        for _ in range(20):
            brain.step(rng.normal(size=(1, 5)), reward=[0.5])
    grafted = host.graft(donor, ["sensory", "association"])
    agent = grafted.basal_ganglia
    assert agent.usual is None and agent.usual_outcome is None and agent.usual_count == 0
    assert agent.b_critic == host.basal_ganglia.b_critic
    grafted.step(rng.normal(size=(1, 5)))
    grafted.step(rng.normal(size=(1, 5)), reward=[0.5])
    assert agent.usual_count == 1 and np.isfinite(agent.b_critic)


def _plain(brain: cd.Brain) -> ActorCriticConfig:
    return dataclasses.replace(brain.basal_ganglia.config, centred=False)


def test_a_brain_saved_before_the_change_keeps_its_step(tmp_path):
    """Its rates were set for the plain step: a file without the field holds that actor, and that
    actor is saved without it, so the release that wrote the file reads it."""
    brain = _brain(seed=7, backend="cpu")
    brain.retune(reward=_plain(brain))
    world = np.random.default_rng(7).normal(size=(30, 1, 5))
    brain.step(world[0])
    for x in world[1:15]:
        brain.step(x, reward=[0.2])
    with np.load(brain.save(tmp_path / "plain.npz"), allow_pickle=False) as saved:
        record = json.loads(str(saved["brain"]))["actor"]
        assert "centred" not in record and "keep" not in record
        assert not {"actor/_noise", "actor/usual"} & set(saved.files)
    other = cd.Brain.load(tmp_path / "plain.npz", backend="cpu")
    config = other.basal_ganglia.config
    assert not config.centred and config == brain.basal_ganglia.config
    assert other.describe()["genes"]["actor_centred"] is False
    seen = _watched(other)
    for x in world[15:]:
        assert int(brain.step(x, reward=[0.2])[0]) == int(other.step(x, reward=[0.2])[0])
        agent = other.basal_ganglia
        np.testing.assert_allclose(
            seen["steps"][0], config.eta * float(seen["delta"][0]) * agent.trace[0], rtol=1e-9
        )
    np.testing.assert_array_equal(brain.learner.brain.efficacy, other.learner.brain.efficacy)
    # and takes the new rule when it is asked to
    other.retune(reward=dataclasses.replace(config, centred=True))
    assert "actor_centred" not in other.describe()["genes"]
    other.step(world[0], reward=[0.2])
    assert other.basal_ganglia.usual_count == 1


def test_the_step_is_a_constant_of_a_composed_brain():
    brain = _brain(backend="cpu")
    assert brain.basal_ganglia.config.centred
    assert "actor_centred" not in brain.describe()["genes"]
    with pytest.raises(ValueError, match="is a constant of a composed brain"):
        _brain(actor_centred=False)


def test_a_rare_outcome_counts_at_its_size_up_to_ten():
    """Dopamine saturates at 10: a death of -10 among rewards of a tenth teaches at its size, and
    an outcome of a thousand steps as one of ten."""
    for reward, dopamine in ((-10.0, -10.0), (1000.0, 10.0)):
        brain = _brain(backend="cpu", actor_eta_critic=0.0)
        seen = _watched(brain)
        brain.step(np.ones((1, 5)))
        brain.step(np.ones((1, 5)), reward=[0.0])
        brain.basal_ganglia.b_critic = 0.0
        brain.learn(np.array([reward]), np.array([True]), np.ones((1, 5)))
        np.testing.assert_allclose(seen["delta"], [dopamine], atol=0.01)
