"""Records of bound moments keyed on a learned code (``bound`` with ``learned_code``): every
record is found by the present code of what it holds."""

from __future__ import annotations

import json

import numpy as np
import pytest

from cadence import Brain
from cadence.bound import BoundRecords
from cadence.longterm import LongTermMemory
from cadence.senses import Ear, Things

THINGS = Things({"hue": (0.0, 1.0), "shape": [(0.0, 1.0)] * 3}, per=8)
EAR = Ear(frames=8, bands=10)
WORDS = {w: np.random.default_rng(k).normal(size=(20, 10)) for k, w in enumerate(
    ("cup", "apple", "red", "white", "what colour"))}
CUP = {"hue": 0.85, "shape": [0.6, 0.3, 0.2]}
APPLE = {"hue": 0.0, "shape": [1.0, 0.1, 0.1]}
# the ear's code is a unit row; a learned code reads the senses at the scale they are given in,
# so the ear is given at about the eyes' length
LOUD = 3.0


def sound(word: str, rng: np.random.Generator, noise: float = 0.2) -> np.ndarray:
    return LOUD * EAR.code(WORDS[word] + noise * rng.normal(size=WORDS[word].shape))


def heard_as(said: np.ndarray) -> str | None:
    if not said.any():
        return None
    return max(WORDS, key=lambda w: float(said[0] @ EAR.code(WORDS[w])[0]))


def eyes(thing: dict) -> dict[str, np.ndarray]:
    return THINGS.rows({"hue": [thing["hue"]], "shape": [thing["shape"]]})


def learner(**options) -> Brain:
    return Brain.compose(senses={"eyes": THINGS.widths, "ear": EAR.width}, actions=2,
                         learned_code=64, bound=256, voice="ear", arousal=True, seed=0,
                         backend="cpu", **options)


def named(brain: Brain, rng: np.random.Generator, rounds: int = 3) -> None:
    for _ in range(rounds):
        for thing, word in ((CUP, "cup"), (APPLE, "apple")):
            brain.act({"eyes": eyes(thing), "ear": sound(word, rng)}, greedy=True)


def present(brain: Brain) -> tuple[np.ndarray, np.ndarray]:
    """The records' keys as held, and the present code of what each record holds."""
    store = brain.bound.store
    n = store.count
    return np.array(store.keys[:n]), brain._bound_keyed(np.asarray(store.values[:n]))


def test_compose_keys_the_records_on_the_learned_code():
    brain = learner()
    assert isinstance(brain.bound, BoundRecords) and brain.learned_code is not None
    assert brain.sparse_code is None
    assert brain.bound.store.width == brain.code_width
    assert brain.describe()["genes"]["bound"] == 256 and brain.learned_code.units == 64


@pytest.mark.parametrize("options, says", [
    ({"senses": {"ear": 8}, "bound": 16}, "learned_code=units"),
    ({"senses": {"ear": 40}, "code": 64, "learned_code": 32, "bound": 16}, "learned code"),
])
def test_compose_refuses_records_without_one_code(options, says):
    with pytest.raises(ValueError, match=says):
        Brain.compose(actions=2, **options)


def test_every_record_is_found_by_the_present_code_of_what_it_holds():
    rng = np.random.default_rng(0)
    brain = learner()
    named(brain, rng, rounds=1)
    written, _ = present(brain)
    tables = brain.learned_code.dictionary
    named(brain, rng, rounds=4)
    assert brain.learned_code.dictionary is not tables  # the code learned meanwhile
    brain.complete({"ear": sound("cup", rng)})  # a read keys the records anew
    held, now = present(brain)
    assert np.allclose(held, now, atol=1e-9)
    old = held[: len(written)]
    cosine = np.sum(old * written, axis=1) / np.maximum(
        np.linalg.norm(old, axis=1) * np.linalg.norm(written, axis=1), 1e-12)
    assert cosine.min() < 1.0 - 1e-9  # the first records' keys moved with the code


def test_a_code_that_has_not_moved_keys_nothing_again():
    rng = np.random.default_rng(1)
    brain = learner()
    named(brain, rng, rounds=1)
    brain.complete({"ear": sound("cup", rng)})
    made = brain.bound.keyed
    calls = []
    keyed = brain._bound_keyed
    brain._bound_keyed = lambda rows: calls.append(len(rows)) or keyed(rows)
    brain.complete({"ear": sound("apple", rng)})
    assert brain.bound.keyed is made and calls == [1]  # the cue alone is coded


def test_a_retuned_top_down_gain_keys_the_records_again():
    """The cold settle the keys are read from depends on the code's top-down gain."""
    rng = np.random.default_rng(9)
    brain = learner()
    named(brain, rng, rounds=1)
    brain.complete({"ear": sound("cup", rng)})
    brain.learned_code.top_down = 0.0
    brain.complete({"ear": sound("apple", rng)})
    held, now = present(brain)
    assert np.allclose(held, now, atol=1e-12)


def test_imagine_leaves_the_codes_work_and_reads_the_present_keys():
    rng = np.random.default_rng(10)
    brain = learner()
    named(brain, rng)
    region = brain.learned_code
    region.top_down = 0.5 * region.top_down + 0.01  # the keys are stale until a read
    work = dict(region.work)
    brain.imagine([{"eyes": eyes(CUP)}, {"ear": sound("apple", rng)}])
    assert region.work == work
    held, now = present(brain)
    assert np.allclose(held, now, atol=1e-12)


def test_a_fixed_code_keys_nothing_again():
    rng = np.random.default_rng(2)
    brain = Brain.compose(senses={"eyes": THINGS.widths, "ear": EAR.width}, actions=2,
                          code=512, bound=256, voice="ear", arousal=True, seed=0, backend="cpu")
    named(brain, rng)
    written = np.array(brain.bound.store.keys[: brain.bound.store.count])
    brain.complete({"ear": sound("cup", rng)})
    assert brain.bound.keyed is None
    assert np.array_equal(brain.bound.store.keys[: len(written)], written)


def test_a_sound_heard_alone_brings_back_the_thing_it_was_heard_with():
    rng = np.random.default_rng(3)
    brain = learner()
    named(brain, rng)
    back = brain.complete({"ear": sound("cup", rng)})["eyes"]
    cup = eyes(CUP)
    assert float(back["hue"][0] @ cup["hue"][0]) > 0.5 * float(cup["hue"][0] @ cup["hue"][0])


def test_a_reward_makes_what_was_said_the_answer():
    rng = np.random.default_rng(4)
    brain = learner()
    for word in WORDS:
        brain.act({"ear": sound(word, rng)}, greedy=True)
    question = {"eyes": eyes(CUP), "ear": sound("what colour", rng)}
    for _ in range(80):
        said = brain.say(question)
        right = heard_as(said) == "white"
        brain.live({**question, "voice": said})
        slot = int(brain.bound.written[0])
        brain.live({"eyes": eyes(CUP)}, reward=[1.0 if right else 0.0])
        if right:
            break
        assert brain.bound.refused[slot]
    assert right and brain.bound.paid[slot] == BoundRecords.PAY
    said = brain.say({"eyes": eyes(CUP), "ear": sound("what colour", rng)})
    assert heard_as(said) == "white" and brain.bound.said_from == ["said"]


def test_keying_records_leaves_the_moments_report_its_own():
    rng = np.random.default_rng(5)
    brain = learner()
    named(brain, rng, rounds=1)
    marker = {"code_steps": -1, "code_residual": -1.0}
    brain._code_settlement = dict(marker)
    brain._bound_keyed(np.asarray(brain.bound.store.values[: brain.bound.store.count]))
    assert brain._code_settlement == marker


def test_save_and_load_key_the_records_under_the_loaded_code(tmp_path):
    rng = np.random.default_rng(6)
    brain = learner()
    named(brain, rng)
    said = brain.say({"eyes": eyes(APPLE)})
    again = Brain.load(brain.save(tmp_path / "learner.npz"))
    assert again.learned_code is not None and again.bound.keyed is None
    take = sound("apple", rng)
    back, before = again.complete({"ear": take}), brain.complete({"ear": take})
    assert np.allclose(back["eyes"]["hue"], before["eyes"]["hue"])
    assert np.allclose(again.say({"eyes": eyes(APPLE)}), said)
    assert np.allclose(again.bound.store.keys[: again.bound.store.count],
                       brain.bound.store.keys[: brain.bound.store.count])


def test_the_file_names_the_feature_a_reader_must_hold(tmp_path):
    """A reader that keys bound records on a fixed code refuses the file by the feature's name;
    a brain with a fixed code saves without it."""
    for brain, held in ((learner(), True), (Brain.compose(
            senses={"eyes": THINGS.widths, "ear": EAR.width}, actions=2, code=128, bound=64,
            voice="ear", seed=0, backend="cpu"), False)):
        with np.load(brain.save(tmp_path / f"{held}.npz")) as data:
            features = json.loads(str(data["brain"]))["features"]
        assert "bound" in features and ("bound_learned_code" in features) == held


@pytest.mark.parametrize("address", [{}, {"direct": 0, "candidates": 4, "expansion": 64,
                                          "winners": 8},
                                     {"direct": 0, "candidates": 4, "expansion": 64,
                                      "winners": 8, "pairs": 4}])
def test_a_store_keys_its_records_again(address):
    rng = np.random.default_rng(7)
    store = LongTermMemory(16, 3, 32, cosine=True, seed=0, **address)
    keys = rng.normal(size=(12, 16))
    for k, key in enumerate(keys):
        store.write(key, np.array([k, 0.0, 1.0]), recognised=-1)
    moved = rng.normal(size=(12, 16))
    slots = np.arange(12)
    deep, writes = store.deep.copy(), store.writes
    store.rekey(slots[::-1], moved[::-1])
    assert store.writes == writes + 12  # a read cached under the count is read again
    assert np.allclose(store.keys[:12], moved)
    assert np.allclose(store.norms[:12], np.linalg.norm(moved, axis=1))
    assert np.array_equal(store.deep, deep)
    for k in range(12):  # each record is read under its new key, and none under its old one
        found, _ = store._candidates(moved[k])
        assert k in found.tolist()
        scores = store.keys[found] @ moved[k] / np.linalg.norm(store.keys[found], axis=1)
        assert int(found[int(np.argmax(scores))]) == k


@pytest.mark.parametrize("slots, keys, says", [
    ([0, 0], np.zeros((2, 16)), "once"),
    ([5], np.zeros((1, 16)), "held slots"),
    ([0], np.zeros((1, 15)), "finite row"),
    ([0], np.full((1, 16), np.nan), "finite row"),
    ([[0]], np.zeros((1, 16)), "one row"),
])
def test_a_store_refuses_keys_it_cannot_take(slots, keys, says):
    store = LongTermMemory(16, 3, 32, cosine=True, seed=0)
    for k in range(3):
        store.write(np.eye(16)[k], np.zeros(3), recognised=-1)
    held = store.keys.copy()
    with pytest.raises(ValueError, match=says):
        store.rekey(slots, keys)
    assert np.array_equal(store.keys, held)


def test_two_events_of_one_meaning_keep_records_of_their_own():
    rng = np.random.default_rng(8)
    brain = learner()
    red_cup = {"hue": 0.02, "shape": [0.6, 0.3, 0.2]}
    for _ in range(3):
        brain.act({"eyes": eyes(APPLE), "ear": sound("red", rng, noise=0.0)}, greedy=True)
    held = brain.bound.store.count
    brain.act({"eyes": eyes(red_cup), "ear": sound("red", rng, noise=0.0)}, greedy=True)
    assert brain.bound.store.count == held + 1  # another thing: a record of its own
    brain.act({"eyes": eyes(APPLE), "ear": sound("red", rng, noise=0.0)}, greedy=True)
    assert brain.bound.store.count == held + 1  # the apple told again revises its record
    assert brain.bound.by_content


def test_a_look_alike_refused_leaves_the_pay_of_the_thing_it_looks_like():
    # under a learned code two things of one meaning share a key: "red" said of an orange ball
    # and refused is an event of its own, and the red ball's paid record keeps its pay and what
    # it holds; the red ball seen again, a little differently, is still the same event
    named = {"eyes": {"colour": (0, 4), "shape": (4, 8)}, "ear": (8, 12), "voice": (12, 16)}
    red, orange, red_again = (np.array(hue) for hue in (
        [1.0, 0, 0, 0], [0.9, 0.436, 0, 0], [0.995, 0.1, 0, 0]))
    assert BoundRecords.AGREE <= float(orange @ red) < BoundRecords.REVISE <= float(red_again @ red)
    records = BoundRecords(named, 8, 16, 16, voice="voice", heard="ear")
    records.by_content = True
    one_meaning = np.eye(8)[:1]  # the learned code's key of both things

    def said_red(hue, reward):
        row = np.zeros((1, 16))
        row[0, 0:4], row[0, 4:8], row[0, 12:16] = hue, np.eye(4)[2], np.eye(4)[0]
        records.hear(row, one_meaning)
        records.pay([reward])
        return int(records.written[0])

    ball = said_red(red, 1.0)
    held = np.array(records.store.values[ball])
    assert said_red(orange, 0.0) != ball and records.store.count == 2
    assert records.paid[ball] > 0 and not records.refused[ball]
    np.testing.assert_array_equal(records.store.values[ball], held)
    assert said_red(red_again, 1.0) == ball and records.store.count == 2

