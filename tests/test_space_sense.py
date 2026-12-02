"""The map read as a sense (#393): every unit's picture of the plane at a sense's length, and
through overlapping fields."""

import numpy as np
import pytest

from cadence import Brain
from cadence.space.map import Map

PLANE, CELLS = (0.0, 2.0, 0.0, 2.0), (12, 10)


def everywhere(points):
    return np.ones(len(points), dtype=bool)


def nowhere(points):
    return np.zeros(len(points), dtype=bool)


def test_the_settled_read_stays_the_default():
    held = Map(PLANE, CELLS, units=4)
    assert held.read == "settled" and held.reads() == {"where": 120, "what": 4}
    assert "read" not in held.settings and "overlap" not in held.settings
    held.moment(seen=[(1, [0.5, 0.5])], lit=everywhere)
    assert np.array_equal(held.observation(), held.reading)


def test_one_thing_reads_at_length_one_on_its_own_units_picture():
    held = Map(PLANE, CELLS, units=4, read="sheet")
    assert held.reads() == {"sheet": 4 * 120}
    middle = held.centers[5 * 10 + 4]
    held.moment(seen=[(2, middle)], lit=everywhere)
    pictures = held.observation().reshape(4, *CELLS)
    assert np.isclose(np.linalg.norm(pictures), 1.0, atol=1e-3)
    assert np.unravel_index(np.argmax(pictures[2]), CELLS) == (5, 4)
    assert not pictures[[0, 1, 3]].any()
    for _ in range(25):  # out of sight, held where it was
        held.moment(lit=nowhere)
    assert np.allclose(held.observation().reshape(4, *CELLS), pictures)


def test_overlapping_fields_read_the_same_thing_at_length_one_around_its_cell():
    held = Map(PLANE, CELLS, units=2, read="sheet", overlap=1.0)
    assert held.reads() == {"sheet": 2 * 120, "fields": 2 * 120}
    middle = held.centers[5 * 10 + 4]
    held.moment(seen=[(0, middle)], lit=everywhere)
    read = held.observation()
    fields = read[240:].reshape(2, *CELLS)
    assert np.isclose(np.linalg.norm(fields), 1.0, atol=1e-3)
    assert np.unravel_index(np.argmax(fields[0]), CELLS) == (5, 4)
    assert (fields[0] > 0).sum() > 9  # the neighbours share it
    plain = Map(PLANE, CELLS, units=2, read="sheet")
    plain.moment(seen=[(0, middle)], lit=everywhere)
    assert np.array_equal(read[:240], plain.observation())  # the sheet itself, as without the fields


def test_a_brain_reads_its_map_as_the_sense_space(tmp_path):
    brain = Brain.compose(senses={"touch": 3}, actions=2, seed=0, recall=False,
                          trained=[Map(PLANE, CELLS, units=2, read="sheet", overlap=1.0)])
    assert brain.senses["space"] == {"sheet": slice(3, 243), "fields": slice(243, 483)}
    brain.space.moment(seen=[(1, [1.1, 0.7])], lit=everywhere)
    touch = np.array([[1.0, 0.0, 0.0]])
    row = brain.observation_code({"touch": touch})
    assert np.allclose(row[0, 3:], brain.space.observation())
    brain.act({"touch": touch})
    loaded = Brain.load(brain.save(tmp_path / "sense"))
    assert loaded.space.read == "sheet" and loaded.space.overlap == 1.0
    assert np.allclose(loaded.space.observation(), brain.space.observation())


def test_a_read_is_refused_by_name():
    with pytest.raises(ValueError, match="read is"):
        Map(PLANE, CELLS, read="cells")
    with pytest.raises(ValueError, match="overlap"):
        Map(PLANE, CELLS, overlap=1.0)
    with pytest.raises(ValueError, match="overlap"):
        Map(PLANE, CELLS, read="sheet", overlap=-1.0)
