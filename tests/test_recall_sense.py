"""The read's match as a sense (#419): the recall memory reads how alike the moment is to what
its read found, and holds that on a region of its own.

``Brain.compose(recall_strength=True, recall_sense=n)``. Each read's match is the cosine of the
moment's key to each held slot's key, never below zero, weighed by the read's attention
(``Recall.matched``, one number per stream), held on the ``recall_sense`` region as a thermometer:
neuron ``j`` holds ``amplitude * clip(n * match - j, 0, 1)``. The observer regions read the region
where the brain has them, the association otherwise, through synapses that start at zero, so a
newborn with the sense settles as one without it."""

from __future__ import annotations

import numpy as np
import pytest

import cadence as cd

WIDTH, ACTIONS, SENSE = 12, 4, 8


def compose(sense: int = SENSE, observers: tuple[int, ...] = (), **options):
    return cd.Brain.compose(WIDTH, ACTIONS, modules=(16,), observers=observers, seed=3,
                            backend="cpu", episodic=False, recall_capacity=8,
                            recall_strength=True, recall_sense=sense, **options)


def cells(*on: int) -> np.ndarray:
    x = np.zeros((1, WIDTH))
    x[0, list(on)] = 1.0
    return x


def sensed(brain: cd.Brain, x: np.ndarray) -> np.ndarray:
    """What the sense region holds at the read of ``x``."""
    return brain.stimulus(x)[0, np.asarray(brain.connectome.populations["recall_sense"])]


def test_needs_strength_and_is_a_count():
    with pytest.raises(ValueError, match="it needs strength"):
        cd.Brain.compose(WIDTH, ACTIONS, modules=(16,), seed=3, backend="cpu", episodic=False,
                         recall_sense=SENSE)
    for wrong in (-1, 2.5, True):
        with pytest.raises(ValueError, match="sense must be a nonnegative integer"):
            compose(sense=wrong)


def test_it_shapes_the_brain_and_no_life_retunes_it():
    brain = compose()
    with pytest.raises(ValueError):
        brain.retune(recall_sense=4)
    assert brain.recall.sense == SENSE and brain.recall.to_dict()["sense"] == SENSE
    assert "sense" not in compose(sense=0).recall.to_dict()
    assert "recall_sense" not in compose(sense=0).connectome.populations


@pytest.mark.parametrize("heads", [1, 3])
def test_value_preserves_the_live_match_and_credit(heads):
    brain = compose(recall_heads=heads, recall_importance=True, recall_consolidation=0.25)
    brain.act(cells(0, 1, 2), greedy=True)
    sensed(brain, cells(0, 1, 2))
    recall = brain.recall
    matched, credit, attention = recall.matched, recall._read_credit, recall._read_attention
    brain.value(cells(5, 6, 7))
    np.testing.assert_array_equal(recall.matched, matched)
    assert recall._read_credit is credit and recall._read_attention is attention


def test_the_match_is_the_cosine_to_what_the_read_attends():
    brain = compose()
    assert np.array_equal(sensed(brain, cells(0, 1, 2)), np.zeros(SENSE))  # no moment held
    brain.act(cells(0, 1, 2, 8), greedy=True)
    brain.act(cells(3, 4, 5, 9), greedy=True)
    for cue in (cells(0, 1, 2), cells(0, 1, 6), cells(6, 7, 10), cells(3, 4, 5, 9)):
        held = sensed(brain, cue)
        recall = brain.recall
        attention = np.asarray(recall.attended_heads[0])
        keys = recall.keys[0]
        lengths = np.linalg.norm(keys, axis=1) * np.linalg.norm(cue)
        cosine = np.where(lengths > 0, keys @ cue[0] / np.where(lengths > 0, lengths, 1.0), 0.0)
        match = float(attention[0] @ np.maximum(cosine, 0.0))
        assert recall.matched == pytest.approx([match])
        assert np.allclose(
            held, recall.amplitude * np.clip(SENSE * match - np.arange(SENSE), 0.0, 1.0)
        )
    assert brain.recall.matched == pytest.approx([1.0], abs=1e-6)  # the moment itself, held
    sensed(brain, cells(6, 7, 10))  # like nothing held
    assert brain.recall.matched == pytest.approx([0.0], abs=1e-9)


def test_a_higher_match_lights_more_neurons():
    brain = compose()
    brain.act(cells(0, 1, 2, 8), greedy=True)
    whole, part = sensed(brain, cells(0, 1, 2)), sensed(brain, cells(0, 6, 7))
    assert (whole >= part).all() and whole.sum() > part.sum() > 0


def test_the_observers_read_it_where_the_brain_has_them_and_the_association_otherwise():
    for observers, reader in (((), "association"), ((6,), "observer_0")):
        brain = compose(observers=observers)
        c = brain.connectome
        sense = np.asarray(c.populations["recall_sense"])
        from_sense = np.isin(np.asarray(c.pre), sense)
        into = np.asarray(c.post)[from_sense]
        assert len(into) and np.isin(into, np.asarray(c.populations[reader])).all()
        assert not np.isin(np.asarray(c.post), sense).any()  # nothing writes the sense
        assert not np.asarray(brain.brain.efficacy)[from_sense].any()  # zero at birth


def test_a_newborn_with_the_sense_acts_and_reads_as_one_without():
    plain, with_sense = compose(sense=0), compose()
    ports = np.asarray(with_sense.recall.port_neurons)
    for x in (cells(0, 1, 2, 8), cells(3, 4, 5, 9), cells(0, 1, 2), cells(6, 7, 10)):
        assert np.array_equal(
            plain.stimulus(x)[0, np.asarray(plain.recall.port_neurons)],
            with_sense.stimulus(x)[0, ports],
        )
        assert np.array_equal(plain.act(x, greedy=True), with_sense.act(x, greedy=True))
    assert np.array_equal(plain.recall.keys, with_sense.recall.keys)
    assert np.array_equal(plain.recall.depth, with_sense.recall.depth)


def test_a_lesson_gives_the_sense_weight():
    brain = compose()
    c = brain.connectome
    from_sense = np.isin(np.asarray(c.pre), np.asarray(c.populations["recall_sense"]))
    brain.act(cells(0, 1, 2, 8), greedy=True)
    for _ in range(6):
        brain.lesson(cells(0, 1, 2), [2])
    assert np.asarray(brain.brain.efficacy)[from_sense].any()


def test_a_saved_brain_continues_with_the_sense(tmp_path):
    brain = compose(observers=(6,))
    for x in (cells(0, 1, 2, 8), cells(3, 4, 5, 9)):
        brain.act(x, greedy=True)
    brain.lesson(cells(0, 1, 2), [1])
    twin = cd.Brain.load(brain.save(tmp_path / "sense.npz"))
    assert twin.recall.sense == SENSE
    for x in (cells(0, 1, 2), cells(0, 1, 6), cells(6, 7, 10)):
        assert np.array_equal(sensed(brain, x), sensed(twin, x))
        assert np.array_equal(brain.act(x, greedy=True), twin.act(x, greedy=True))
        assert np.array_equal(brain.recall.matched, twin.recall.matched)


def test_every_stream_reads_its_own_match():
    brain = compose()
    brain.act(np.concatenate([cells(0, 1, 2, 8), cells(3, 4, 5, 9)]), greedy=True)
    brain.stimulus(np.concatenate([cells(0, 1, 2), cells(0, 1, 2)]))
    first, second = brain.recall.matched
    # the first stream's read finds its telling (a sliver of it rests on the boundary slot)
    assert first == pytest.approx(3 / np.sqrt(12), abs=1e-4)
    assert second == pytest.approx(0.0, abs=1e-9)
