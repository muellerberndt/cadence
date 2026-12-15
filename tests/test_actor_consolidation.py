"""``actor_consolidation`` (cadence#391): what lessons taught is kept from reward steps, opt-in."""

from __future__ import annotations

import numpy as np
import pytest

from cadence import ActorCriticConfig, Brain


def life(brain: Brain, moments: int = 24, seed: int = 0) -> list[int]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, (1, len(brain.connectome.populations["sensory"])))
    actions = [int(brain.step(x)[0])]
    for i in range(moments):
        x = rng.uniform(0.0, 1.0, x.shape)
        reward = [1.0 if actions[-1] == 0 else -0.1]
        actions.append(int(brain.step(x, reward=reward, done=[i % 9 == 8])[0]))
    return actions


def taught(consolidation: float = 0.0, lessons: int = 12, teaching: str = "deep") -> Brain:
    brain = Brain.compose(6, 3, seed=4, backend="cpu", episodic=False, recall=False,
                          teaching=teaching, actor_consolidation=consolidation)
    rng = np.random.default_rng(1)
    x = rng.uniform(0.0, 1.0, (4, 6))
    for _ in range(lessons):
        brain.lesson(x, np.array([0, 1, 2, 0]))
    brain.reset()
    return brain


def captured(brain: Brain, moments: int = 3) -> list[tuple[np.ndarray, np.ndarray]]:
    """The reward steps the actor hands the learner over a short life."""
    steps = []
    apply = brain.learner.apply

    def record(scale, bias, *usual):
        steps.append((np.array(scale, dtype=float), np.array(bias, dtype=float)))
        return apply(scale, bias, *usual)

    brain.learner.apply = record
    life(brain, moments)
    del brain.learner.apply
    return steps


def test_a_brain_without_consolidation_keeps_its_bits() -> None:
    plain = Brain.compose(5, 3, seed=2, backend="cpu")
    named = Brain.compose(5, 3, seed=2, backend="cpu", actor_consolidation=0.0)
    assert life(plain) == life(named)
    assert np.array_equal(plain.brain.efficacy, named.brain.efficacy)
    assert np.array_equal(plain.brain.bias, named.brain.bias)
    assert "consolidation" not in ActorCriticConfig().to_dict()
    assert "actor_consolidation" not in plain.describe()["genes"]


def test_a_reward_step_is_divided_by_what_the_lessons_moved() -> None:
    c = 2.0
    plain, kept = taught(), taught(c)
    learner = kept.learner
    rho, count = learner.config.normalize, learner.contrast_updates
    assert rho and count == 12
    moment = np.asarray(learner.second_moment) / (1.0 - rho**count)
    moment_bias = np.asarray(learner.second_moment_bias) / (1.0 - rho**count)
    plastic, neurons = np.asarray(learner.plastic_synapses), np.asarray(learner.plastic_neurons)
    share = 1.0 / (1.0 + c * moment / np.median(moment[plastic & (moment > 0)]))
    share_bias = 1.0 / (1.0 + c * moment_bias / np.median(moment_bias[neurons & (moment_bias > 0)]))
    first_plain, first_kept = captured(plain, 1)[0], captured(kept, 1)[0]
    # the same act, the same eligibility: the consolidated step is the plain one, shared out
    assert np.allclose(first_kept[0], first_plain[0] * share, rtol=1e-12, atol=0.0)
    assert np.allclose(first_kept[1], first_plain[1] * share_bias, rtol=1e-12, atol=0.0)
    # a synapse the lessons moved much takes a small share; one they left alone takes it whole
    assert share[plastic].min() < 0.5
    assert np.all(share[plastic & (moment == 0)] == 1.0)


def test_a_brain_no_lesson_taught_takes_its_reward_steps_whole() -> None:
    plain = Brain.compose(5, 3, seed=7, backend="cpu", episodic=False, recall=False)
    kept = Brain.compose(5, 3, seed=7, backend="cpu", episodic=False, recall=False,
                         actor_consolidation=3.0)
    assert life(plain) == life(kept)
    assert np.array_equal(plain.brain.efficacy, kept.brain.efficacy)
    assert np.array_equal(plain.brain.bias, kept.brain.bias)


def test_a_lesson_renews_the_shares() -> None:
    brain = taught(1.0)
    life(brain, 2)
    key = brain.basal_ganglia.__dict__["_consolidation"][0]
    brain.reset()
    x = np.random.default_rng(3).uniform(0.0, 1.0, (4, 6))
    brain.lesson(x, np.array([2, 1, 0, 2]))
    brain.reset()
    life(brain, 2)
    assert brain.basal_ganglia.__dict__["_consolidation"][0] != key


def test_the_setting_is_finite_and_nonnegative_retunes_and_saves(tmp_path) -> None:
    for bad in (-0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="consolidation"):
            Brain.compose(4, 2, seed=0, backend="cpu", actor_consolidation=bad)
    brain = Brain.compose(4, 2, seed=0, backend="cpu", actor_consolidation=1.5)
    assert brain.describe()["genes"]["actor_consolidation"] == 1.5
    brain.retune(actor_consolidation=0.25)
    assert brain.basal_ganglia.config.consolidation == 0.25
    brain.save(tmp_path / "kept")
    assert Brain.load(tmp_path / "kept.npz").basal_ganglia.config.consolidation == 0.25


def test_lessons_without_a_running_moment_warn_and_keep_every_step() -> None:
    plain, kept = taught(teaching="founder"), taught(1.0, teaching="founder")
    assert kept.learner.config.normalize == 0.0
    with pytest.warns(RuntimeWarning, match="keeps nothing"):
        first = captured(kept, 1)[0]
    assert np.array_equal(first[0], captured(plain, 1)[0][0])


def test_a_saved_consolidating_brain_continues_as_it_lived(tmp_path) -> None:
    brain = taught(1.0)
    life(brain, 6)  # its shares in use, an outcome pending
    path = brain.save(tmp_path / "kept")
    again = Brain.load(path)
    assert again.basal_ganglia.config.consolidation == 1.0
    assert life(brain, 12, seed=5) == life(again, 12, seed=5)
    assert np.array_equal(brain.brain.efficacy, again.brain.efficacy)
    assert np.array_equal(brain.brain.bias, again.brain.bias)


def test_many_lives_refuse_consolidation() -> None:
    from cadence import Lives

    with pytest.raises(ValueError, match="actor consolidation"):
        Lives(4, 2, lives=2, backend="cpu", actor_consolidation=1.0)
