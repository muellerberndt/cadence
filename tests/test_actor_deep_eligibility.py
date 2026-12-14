"""A sampled act's eligibility reaches the regions below the association.

The actor scores a sampled act with two nudged settles from the free state. Stopped at the movement
tolerance of the free settle, a phase ended after a few sweeps: the correction reaches a hidden
region a little each sweep, below that tolerance, and the regions below the association took
almost none of it (#420, the spider's module took none). The phases now run their whole budget."""

import dataclasses
import warnings

import numpy as np
import pytest

import cadence as cd
from cadence.brain import Brain


def _deep(seed: int) -> cd.Brain:
    return cd.Brain.compose(120, 108, slots=(27,) * 4, modules=(64, 32), lateral=0.0, recall=False,
                            temperature=0.3, seed=seed, backend="cpu")


def _off_settled(seed: int) -> tuple[float, int]:
    """How far the eligibility of a sampled act on the senses' synapses onto the module lies from
    the one fully settled phases give (relative norm), and the sweeps its phases ran."""
    brain = _deep(seed)
    action = brain.act(np.random.default_rng(seed).random((1, 120)))
    actor = brain.basal_ganglia
    _, plus, minus, _ = actor._pending
    learner, free = actor.learner, actor._free
    given = np.asarray(learner.contrast(free, plus, minus)[0]).reshape(-1)
    target = learner.targets(np.asarray(action).reshape(1, -1))
    config, actor_config = learner.config, actor.config
    object.__setattr__(learner, "config", dataclasses.replace(config, tolerance=1e-10))
    object.__setattr__(actor, "config", dataclasses.replace(actor_config, eligibility_steps=4096))
    try:
        settled = [actor._nudged_groups(actor._drive, free, target, s * config.beta, None) for s in (1, -1)]
    finally:
        object.__setattr__(learner, "config", config)
        object.__setattr__(actor, "config", actor_config)
    truth = np.asarray(learner.contrast(free, *settled)[0]).reshape(-1)
    c = brain.connectome
    onto = np.isin(c.pre, c.populations["sensory"]) & np.isin(c.post, c.populations["module_0"])
    return float(np.linalg.norm(given[onto] - truth[onto]) / np.linalg.norm(truth[onto])), int(plus.steps)


@pytest.mark.parametrize("seed", [0, 1])
def test_a_sampled_acts_eligibility_reaches_the_module_below_the_association(seed: int) -> None:
    warnings.simplefilter("ignore")
    off, steps = _off_settled(seed)
    assert steps == 12  # the composed eligibility budget, run whole
    assert off < 0.2  # 0.44 and 0.56 when the phases stopped at the movement tolerance (3 to 5 sweeps)


def test_the_phases_that_score_an_act_are_not_stopped_at_the_movement_tolerance(monkeypatch) -> None:
    warnings.simplefilter("ignore")
    seen: list[object] = []
    settle = Brain.settle_batch

    def spy(self, drive, *args, **kwargs):
        if kwargs.get("nudge") is not None:
            seen.append(kwargs.get("tolerance", "absent"))
        return settle(self, drive, *args, **kwargs)

    monkeypatch.setattr(Brain, "settle_batch", spy)
    brain = cd.Brain.compose(6, 3, modules=(8, 4), recall=False, seed=0, backend="cpu")
    brain.act(np.random.default_rng(0).random((1, 6)))
    lives = cd.Lives(5, 2, 2, backend="cpu", recall=False)
    lives.step(np.eye(5)[[0, 1]])
    lives.step(np.eye(5)[[2, 3]], reward=np.array([1.0, -1.0]), done=np.array([False, False]))
    assert seen and all(t is None for t in seen), seen
