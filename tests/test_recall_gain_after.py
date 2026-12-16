"""``recall_gain_after``: the value path released once the read has formed, on the next ports,
whose gains start at a constant."""

from __future__ import annotations

import numpy as np
import pytest

import cadence as cd
from cadence._configuration import apart


def _brain(**options):
    """A brain with per-token gains; a constant among ``options`` as a saved brain holds it."""
    options = {"recall_gain": 1.0, "recall_tokens": list(range(6)), **options}
    return cd.Brain.compose(12, 6, backend="cpu", recall=True, seed=3, **apart(options))


def _lessons(brain, count, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        brain.reset()
        x = np.eye(12)[rng.integers(6, size=2)]
        brain.lesson(x, rng.integers(6, size=2))
        brain.act(x, greedy=True)


def test_the_gains_are_held_at_zero_and_released_on_the_next_ports():
    brain = _brain(recall_gain_after=3)
    assert not brain.recall.gains.any()
    _lessons(brain, 2)
    assert brain.recall.gain_lessons == 2 and not brain.recall.gains.any()
    _lessons(brain, 1, seed=1)
    assert brain.recall.gain_lessons == 3
    np.testing.assert_array_equal(brain.recall.gains, [0.0, 10.0])


def test_without_a_delay_every_gain_starts_at_zero():
    plain, named = _brain(), _brain(recall_gain_after=0)
    for brain in (plain, named):
        np.testing.assert_array_equal(brain.recall.gains, [0.0, 0.0])
        _lessons(brain, 4)
    np.testing.assert_array_equal(plain.recall.gains, named.recall.gains)
    assert "recall_gain_after" not in named.describe()["genes"]


@pytest.mark.parametrize("after, start", [(0, 4.0), (3, 4.0), (3, 0.0)])
def test_a_saved_brain_keeps_the_gain_its_next_ports_start_at(after, start, tmp_path):
    """0.110.1 took the start as a setting: a brain saved with another keeps it for life."""
    brain = _brain(recall_gain_after=after, recall_gain_next=start)
    loaded = cd.Brain.load(brain.save(tmp_path / "older.npz"))
    for b in (brain, loaded):
        assert b.recall.gain_next == start and b.describe()["genes"]["recall_gain_next"] == start
        np.testing.assert_array_equal(b.recall.gains, [0.0, 0.0 if after else start])
    if after:
        _lessons(loaded, after)
        np.testing.assert_array_equal(loaded.recall.gains, [0.0, start])


def test_the_count_is_saved_and_the_release_continues_after_a_load(tmp_path):
    brain = _brain(recall_gain_after=3)
    _lessons(brain, 2)
    loaded = cd.Brain.load(brain.save(tmp_path / "delayed"))
    assert loaded.recall.gain_lessons == 2 and loaded.recall.gain_after == 3
    for b in (brain, loaded):
        _lessons(b, 1, seed=1)
    np.testing.assert_array_equal(brain.recall.gains, loaded.recall.gains)
    np.testing.assert_array_equal(loaded.recall.gains, [0.0, 10.0])


@pytest.mark.parametrize("options, match", [
    ({"recall_gain": 0.0, "recall_gain_after": 3}, "gain_after is a setting of gain: it needs"),
    ({"recall_gain_after": -1}, "nonnegative integer"),
    ({"recall_gain_after": 2.5}, "nonnegative integer"),
    ({"recall_gain_next": -1.0}, "gain_next"),
])
def test_bad_settings_are_refused(options, match):
    with pytest.raises(ValueError, match=match):
        _brain(**options)
