"""The playroom's instrument: its words, room, caregiver, twins, door and arms, small."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import caregiver as cg  # noqa: E402
import door  # noqa: E402
import playroom as pr  # noqa: E402
from arms import ReadoutPlayer, TablePlayer  # noqa: E402
from head import Head  # noqa: E402
from lexicon import ON, OVERLAP, WIDTH, WORDS, Lexicon  # noqa: E402
from world import AT_TABLE, HELD_UP, KINDS, Room, azimuth  # noqa: E402

LEXICON = Lexicon(0)
BODY = Head(LEXICON)  # held still


def small_brain(founder: int = 0):
    return door.compose(founder, BODY, code=256, bound=128)


def free_play(player, moments: int, seed: int = 3) -> door.Log:
    room = Room()
    schedule = cg.free_play(room, np.random.default_rng((seed, 1)), moments)
    return door.run(player, BODY, room, schedule, moments)


def test_each_word_lights_its_own_cells_and_is_read_back():
    for word in LEXICON.words:
        code = LEXICON.code(word)
        assert code.shape == (1, WIDTH) and np.count_nonzero(code) == ON
        assert np.isclose(np.linalg.norm(code), 1.0) and LEXICON.read(code) == word
    table = np.stack([LEXICON.codes[w] > 0 for w in WORDS]).astype(int)
    shared = table @ table.T - np.diag([ON] * len(WORDS))
    assert shared.max() <= OVERLAP  # no two words share more than OVERLAP cells
    assert LEXICON.read(np.zeros((1, WIDTH))) is None


def test_a_word_keeps_its_cells_when_words_are_added_and_founders_differ():
    few = Lexicon(0, {"ball": "kind", "red": "colour"})
    few.add({"cup": "kind"})
    assert few.words == ["ball", "red", "cup"]
    assert all(np.array_equal(few.codes[w], LEXICON.codes[w]) for w in ("ball", "red", "cup"))
    other = Lexicon(1)
    assert sum(np.array_equal(other.codes[w], LEXICON.codes[w]) for w in WORDS) == 0


def test_the_room_adds_and_moves_and_never_removes():
    room, rng = Room(), np.random.default_rng(0)
    cup = room.add(rng, "cup", colour="blue", size="big", material="china")
    room.add(rng, on="floor")
    assert not hasattr(room, "remove")
    with pytest.raises(ValueError, match="no colour"):
        room.add(rng, "apple", colour="blue")
    room.move(cup.id, (0.1, 0.5, 0.45))
    assert Room.restore(room.state()).state() == room.state()
    facts = room.things[cup.id].facets()
    assert facts["edible"] is False and facts["category"] == "home" and facts["shape"] == "round"
    assert all(set(k.sizes) <= {"small", "big"} for k in KINDS.values())


def test_a_thing_held_up_is_what_the_eyes_report():
    room, rng = Room(), np.random.default_rng(1)
    for _ in range(4):
        room.add(rng)
    behave = cg.Behaviours(rng=rng)
    for thing in room.things:
        act = behave.hold_up(thing)[0]
        observation, seen = BODY.observe(room, act, None)
        assert seen == thing.id
        assert set(observation) <= set(BODY.senses)  # only the declared senses reach the brain
    assert azimuth(HELD_UP)[1] == pytest.approx(AT_TABLE) and BODY.pitch == AT_TABLE


def test_a_seed_reproduces_a_lifes_log_to_the_bit():
    a = free_play(door.BrainPlayer(small_brain()), 24)
    b = free_play(door.BrainPlayer(small_brain()), 24)
    c = free_play(door.BrainPlayer(small_brain()), 24, seed=4)
    assert a.lines() == b.lines() and a.digest() == b.digest()
    assert a.digest() != c.digest()
    assert any(m["child"]["said"] is not None for m in a.moments)  # the child answered
    assert all(m["child"]["sent"] for m in a.moments)


def test_each_yoked_twin_carries_the_statistics_and_cuts_its_tie():
    master = free_play(TablePlayer(BODY, np.random.default_rng(0)), 160)
    statistics = cg.statistics(master.acts())
    assert statistics["looks"] > 0 and statistics["rewards"] > 0 and statistics["turns"] > 0
    assert pr.told(master)["agree"] == 1.0
    for channel in cg.CHANNELS:
        acts = cg.yoked(master.acts(), master.room_ids(), channel, np.random.default_rng(5))
        twin = door.run(TablePlayer(BODY, np.random.default_rng(0)), BODY, Room(), acts, 160,
                        rooms=master.states())
        assert cg.statistics(twin.acts()) == statistics, channel
        assert twin.states() == master.states()  # the room is the life's
        if channel == "rewards":  # paid at the life's moments, whatever the twin said
            assert [a["reward"] for a in twin.acts()] == [a["reward"] for a in master.acts()]
        else:
            assert pr.told(twin)["agree"] < 0.75, channel
    with pytest.raises(ValueError, match="yoked in one of"):
        next(cg.yoked(master.acts(), master.room_ids(), "faces", np.random.default_rng(0)))


def test_a_visitor_takes_over_a_behaviour_and_is_logged():
    room = Room()
    schedule = cg.free_play(room, np.random.default_rng((3, 1)), 12)
    visitor = cg.Visitor({2: cg.Act("tell", gaze="child", says="ball"),
                          5: lambda act: replace(act, reward=1.0)})
    log = door.run(TablePlayer(BODY, np.random.default_rng(0)), BODY, room, schedule, 12,
                   visitor=visitor)
    acts = log.acts()
    assert acts[2]["by"] == "visitor" and acts[2]["says"] == "ball"
    assert acts[5]["by"] == "visitor" and acts[5]["reward"] == 1.0
    assert {a["by"] for i, a in enumerate(acts) if i not in (2, 5)} == {"caregiver"}


def test_the_arms_live_through_the_door_and_are_read():
    table = free_play(TablePlayer(BODY, np.random.default_rng(0)), 200)
    readout = free_play(ReadoutPlayer(small_brain(), BODY, np.random.default_rng(0)), 200)
    for log in (table, readout):
        read = pr.answers(log)
        assert read["turns"] >= 15 and read["right"] is not None
    assert pr.answers(table)["right"] > 0  # the table keeps what it was paid for


def test_a_question_is_a_word_a_moment_with_the_turn_at_its_last():
    room, rng = Room(), np.random.default_rng(2)
    thing = room.add(rng)
    acts = cg.Behaviours(rng=rng).ask(("what", "is", "this"), thing)
    assert [a.says for a in acts] == ["what", "is", "this"]
    assert [a.turn for a in acts] == [False, False, True]
