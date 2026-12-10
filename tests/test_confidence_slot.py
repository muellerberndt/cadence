"""A second motor slot that reads whether the brain knows (#419): the recipe of the System 2
chamber (``benchmarks/system2/confidence.py``) on a small brain.

The brain is composed with two motor slots, its answers and a slot of two neurons. The teaching
leaves the second slot open (``cadence.learning.OPEN``). Then only the second slot's own synapses
and biases learn (``learner.synapse_rate``, ``learner.plastic_neurons``), from lessons that leave
the answer open: the second slot comes to tell two kinds of moments apart, and every synapse and
bias of the rest of the brain, and every answer, stays as taught."""

from __future__ import annotations

import numpy as np

import cadence as cd
from cadence.learning import OPEN

WIDTH, VALUES = 10, 4


def compose():
    return cd.Brain.compose(WIDTH, VALUES + 2, slots=(VALUES, 2), modules=(12,), seed=4,
                            backend="cpu", episodic=False, recall=False)


def moments(rng, count: int) -> list[tuple[np.ndarray, int, int]]:
    """Observations with their answer (set by the first four cells) and their kind: whether the
    answer is one of the first two, which the association holds once it holds the answer."""
    out = []
    for _ in range(count):
        x = np.zeros((1, WIDTH))
        answer = int(rng.integers(VALUES))
        x[0, answer] = 1.0
        x[0, 4 + int(rng.integers(6))] = 1.0
        out.append((x, answer, int(answer < 2)))
    return out


def second_slot(brain) -> tuple[np.ndarray, np.ndarray]:
    c = brain.connectome
    neurons = np.zeros(c.n, dtype=bool)
    neurons[np.asarray(c.populations["motor"])[VALUES:]] = True
    return neurons[c.pre] | neurons[c.post], neurons


def test_the_second_slot_learns_alone_and_the_rest_stays_as_taught():
    rng = np.random.default_rng(0)
    brain = compose()
    for x, answer, _ in moments(rng, 400):  # the answers, the second slot left open
        brain.lesson(x, np.array([[answer, OPEN]]))
    probes = moments(np.random.default_rng(1), 40)
    answers = [int(brain.predict(x)[0, 0]) for x, _, _ in probes]
    assert np.mean([a == answer for a, (_, answer, _) in zip(answers, probes, strict=True)]) > 0.9

    synapses, neurons = second_slot(brain)
    brain.retune(learning_surprise=False)
    brain.learner.synapse_rate = synapses.astype(float)
    brain.learner.plastic_neurons = brain.learner.plastic_neurons & neurons
    efficacy, bias = np.asarray(brain.brain.efficacy).copy(), np.asarray(brain.brain.bias).copy()

    for x, _, kind in moments(rng, 400):  # the second slot is told the moment's kind
        brain.lesson(x, np.array([[OPEN, kind]]))

    after, after_bias = np.asarray(brain.brain.efficacy), np.asarray(brain.brain.bias)
    assert np.array_equal(after[~synapses], efficacy[~synapses])  # the rest of the brain held
    assert np.array_equal(after_bias[~neurons], bias[~neurons])
    assert not np.array_equal(after[synapses], efficacy[synapses])  # the slot's own moved
    told = [brain.predict(x)[0] for x, _, _ in probes]
    assert [int(t[0]) for t in told] == answers  # every answer as taught
    assert np.mean([int(t[1]) == kind for t, (_, _, kind) in zip(told, probes, strict=True)]) > 0.9
