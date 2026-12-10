"""A cache's read (#420): the recall memory reads only the slots that answer the moment.

``Brain.compose(recall_strength=True, recall_match=m)``. A read takes its whole mass from the
slots held, so a moment the memory holds nothing of reads the nearest slot at full strength, and
a question asked before reads its own earlier asking. With ``recall_match`` above 0 a read takes
only from the slots whose key is alike the moment's at that cosine or more, and leaves out the
slots the moment tells again (the cosine ``recall_again`` or more). The attention sums to one over
the slots that are left, and a moment with none reads silence on every port; the lessons read the
same slots."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

import cadence as cd

WIDTH, ACTIONS, MATCH = 12, 4, 0.75
TELLING, OTHER = (0, 1, 2, 8), (3, 4, 5, 9)
QUESTION, MISS, NOTHING = (0, 1, 2), (0, 6, 7), (10, 11)


def compose(**options):
    return cd.Brain.compose(WIDTH, ACTIONS, modules=(16,), seed=3, backend="cpu", episodic=False,
                            recall_capacity=8, recall_strength=True, **options)


def cells(*on: int) -> np.ndarray:
    x = np.zeros((1, WIDTH))
    x[0, list(on)] = 1.0
    return x


def told(brain: cd.Brain, *moments: tuple[int, ...]) -> cd.Brain:
    for on in moments:
        brain.act(cells(*on), greedy=True)
    return brain


def ports(brain: cd.Brain, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What the recall port and the next port hold at the read of ``x``."""
    drive = brain.stimulus(x)
    recall = brain.recall
    return (drive[:, np.asarray(recall.recall_neurons)], drive[:, np.asarray(recall.next_neurons)])


def test_it_needs_strength_and_a_value_below_again():
    with pytest.raises(ValueError, match="it needs strength"):
        cd.Brain.compose(WIDTH, ACTIONS, modules=(16,), seed=3, backend="cpu",
                         episodic=False, recall_match=MATCH)
    for wrong in (-0.1, 1.5, "0.5"):
        with pytest.raises(ValueError):
            compose(recall_match=wrong)
    with pytest.raises(ValueError, match="match must be below again"):
        compose(recall_match=0.95)


def test_a_life_retunes_it_and_a_memory_describes_it_away_from_the_founder():
    brain = compose()
    assert brain.recall.match == 0.0 and "match" not in brain.recall.to_dict()
    brain.retune(recall_match=MATCH)
    assert brain.recall.match == MATCH and brain.recall.to_dict()["match"] == MATCH
    assert brain.describe()["genes"]["recall_match"] == MATCH
    with pytest.raises(ValueError, match="match must be below again"):
        brain.retune(recall_match=0.97)
    with pytest.raises(ValueError, match="match must be below again"):
        brain.retune(recall_again=0.7)
    assert brain.recall.match == MATCH and brain.recall.again == 0.95


def test_the_founder_reads_the_nearest_slot_whatever_the_moment_brings():
    brain = told(compose(), TELLING, OTHER)
    amplitude = brain.recall.amplitude
    held, _ = ports(brain, cells(*MISS))
    assert held[0, 0] > 0.9 * amplitude and held[0, 8] > 0.9 * amplitude  # the telling, whole
    assert np.asarray(brain.recall.attended_heads[0]).sum() == pytest.approx(1.0)


def test_with_match_a_moment_the_memory_holds_nothing_of_reads_silence():
    brain = told(compose(recall_match=MATCH), TELLING, OTHER)
    for miss in (MISS, NOTHING):
        held, following = ports(brain, cells(*miss))
        assert not held.any() and not following.any()
        assert not np.asarray(brain.recall.attended_heads[0]).any()


def test_with_match_a_moment_the_memory_holds_reads_it_whole():
    brain = told(compose(recall_match=MATCH), TELLING, OTHER)
    held, following = ports(brain, cells(*QUESTION))
    attention = np.asarray(brain.recall.attended_heads[0])[0]
    values = brain.recall.values[0]
    telling = (values == cells(*TELLING)[0]).all(axis=1)
    assert telling.sum() == 1
    assert attention[telling].sum() == pytest.approx(1.0)  # the one slot that matches
    assert np.allclose(held[0], brain.recall.amplitude * cells(*TELLING)[0])
    assert np.allclose(following[0], brain.recall.amplitude * cells(*OTHER)[0])


def test_the_founder_reads_a_question_asked_before_from_its_own_asking():
    brain = told(compose(), TELLING, OTHER, QUESTION)
    held, _ = ports(brain, cells(*QUESTION))
    amplitude = brain.recall.amplitude
    # the asking's key is the question itself: it takes about half the read, the telling the rest
    assert held[0, 0] == pytest.approx(amplitude, rel=1e-2)
    assert held[0, 8] == pytest.approx(amplitude / 2, rel=5e-2)


def test_with_match_a_question_asked_before_reads_its_telling_whole():
    brain = told(compose(recall_match=MATCH), TELLING, OTHER, QUESTION)
    held, _ = ports(brain, cells(*QUESTION))
    attention = np.asarray(brain.recall.attended_heads[0])[0]
    values = brain.recall.values[0]
    asking = (values == cells(*QUESTION)[0]).all(axis=1) & brain.recall.held[0]
    assert asking.sum() == 1 and attention[asking].sum() == 0.0
    assert attention.sum() == pytest.approx(1.0)
    assert held[0, 8] == pytest.approx(brain.recall.amplitude, rel=1e-2)


def test_with_match_a_telling_told_again_reads_none_of_itself():
    brain = told(compose(recall_match=MATCH), TELLING)
    held, following = ports(brain, cells(*TELLING))
    assert not held.any() and not following.any()  # its one match is the moment itself


def test_with_match_a_question_whose_telling_left_reads_silence():
    brain = told(compose(recall_match=MATCH), OTHER, QUESTION)
    held, following = ports(brain, cells(*QUESTION))
    assert not held.any() and not following.any()
    assert brain.act(cells(*QUESTION), greedy=True).shape == (1,)  # and the brain acts on


def test_a_silent_read_leaves_the_ports_as_a_brain_without_its_memory_holds_them():
    brain = told(compose(recall_match=MATCH), OTHER)
    recall = brain.recall
    held = np.concatenate([np.asarray(recall.recall_neurons), np.asarray(recall.next_neurons)])
    x = cells(*QUESTION)
    assert np.array_equal(brain.stimulus(x)[:, held], brain.stimulus(x, memory=False)[:, held])


def test_the_sense_reads_no_match_at_a_silent_read():
    brain = told(compose(recall_match=MATCH, recall_sense=8), TELLING, OTHER)
    brain.stimulus(cells(*MISS))
    assert brain.recall.matched == pytest.approx([0.0])
    brain.stimulus(cells(*QUESTION))
    assert brain.recall.matched == pytest.approx([3 / np.sqrt(12)])


def moved(brain: cd.Brain, x: np.ndarray) -> float:
    """The rows the address lesson moves at a lesson on ``x`` whose label the brain does not
    give."""
    answer = int(np.asarray(copy.deepcopy(brain).act(x, greedy=True)).reshape(-1)[0])
    brain.lesson(x, [(answer + 1) % ACTIONS])
    return float(brain.last_learning["demonstration_address_rows"])


def test_the_address_lesson_reads_the_same_slots():
    # no slot to name: no row moves
    assert moved(told(compose(recall_match=MATCH), TELLING, OTHER), cells(*MISS)) == 0.0
    assert moved(told(compose(), TELLING, OTHER), cells(*MISS)) == 1.0
    assert moved(told(compose(recall_match=MATCH), TELLING, OTHER), cells(*QUESTION)) == 1.0


def test_a_paid_act_on_a_silent_read_credits_no_slot():
    worth = {}
    for match in (MATCH, 0.0):
        brain = told(compose(recall_match=match, recall_importance=True), TELLING, OTHER)
        brain.step(cells(*MISS))
        brain.step(cells(*NOTHING), reward=np.array([1.0]))
        worth[match] = bool(brain.recall.worth.any())
    assert worth == {MATCH: False, 0.0: True}  # a read of the nearest slot is credited


def test_every_stream_reads_its_own_slots():
    brain = compose(recall_match=MATCH)
    brain.act(np.concatenate([cells(*TELLING), cells(*OTHER)]), greedy=True)
    drive = brain.stimulus(np.concatenate([cells(*QUESTION), cells(*QUESTION)]))
    held = drive[:, np.asarray(brain.recall.recall_neurons)]
    assert np.allclose(held[0], brain.recall.amplitude * cells(*TELLING)[0])
    assert not held[1].any()


def test_a_saved_brain_continues_with_the_read(tmp_path):
    brain = told(compose(recall_match=MATCH), TELLING, OTHER, QUESTION)
    brain.lesson(cells(*QUESTION), [1])
    twin = cd.Brain.load(brain.save(tmp_path / "cache.npz"))
    assert twin.recall.match == MATCH
    for x in (cells(*QUESTION), cells(*MISS), cells(*TELLING)):
        assert np.array_equal(brain.stimulus(x), twin.stimulus(x))
        assert np.array_equal(brain.act(x, greedy=True), twin.act(x, greedy=True))


def test_a_file_names_the_read_only_where_a_brain_has_it(tmp_path):
    def features(brain: cd.Brain, name: str) -> list[str]:
        with np.load(brain.save(tmp_path / name)) as data:
            return list(json.loads(str(data["brain"]))["features"])

    assert "recall_cache" in features(compose(recall_match=MATCH), "match.npz")
    assert "recall_cache" not in features(compose(), "founder.npz")
