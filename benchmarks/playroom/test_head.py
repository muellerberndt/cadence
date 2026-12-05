"""The head of #414 on the playroom's door: its declaration, its eyes, the born turn, and the
contract of a body's adapter (#285)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import caregiver as cg  # noqa: E402
import door  # noqa: E402
import head as hd  # noqa: E402
from lexicon import Lexicon  # noqa: E402
from world import HEAD, Room  # noqa: E402

import cadence as cd  # noqa: E402
from cadence.senses import Ear  # noqa: E402
from cadence.space.map import Map  # noqa: E402

EAR = Ear()
LEXICON = Lexicon(0, EAR)
VALUES = {"hue": 8, "shape": 24, "size": 8, "material": 16}


def a_head(**options):
    return hd.Head(EAR, LEXICON, **options)


def with_map(body: hd.Head, founder: int = 0) -> cd.Brain:
    space = Map(hd.PLANE, (16, 16), units=8, values=dict(VALUES), surprise=True, seed=founder)
    brain = door.compose(founder, body, code=256, bound=128, trained=[space], surprise=True)
    body.space = brain.space
    return brain


def at_bearing(degrees: float, ahead: float = 0.6) -> tuple[float, float, float]:
    return (ahead * math.sin(math.radians(degrees)), ahead * math.cos(math.radians(degrees)),
            0.45)


def test_the_head_is_declared_and_composes_through_the_door():
    body = a_head()
    assert body.slots == (13, 3) and body.neck.yaw[0] == -75.0 and body.neck.yaw[-1] == 75.0
    assert set(body.senses) == {"eyes", "carer", "neck", "ear", "heard_from"}
    brain = door.compose(0, body, code=256, bound=128)
    assert brain.inputs >= sum(np.sum(list(w.values())) if isinstance(w, dict) else w
                               for w in body.senses.values())
    with pytest.raises(ValueError, match="turns one of"):
        a_head(turn="spin")


def test_the_eyes_fields_a_persons_and_the_parrots():
    person, parrot = a_head(), a_head(eyes=hd.PARROT)
    ahead, side, behind = at_bearing(0), at_bearing(70), at_bearing(170)
    assert person.sees(ahead) == (True, True) and person.sees(side) == (False, False)
    assert parrot.sees(ahead) == (True, True)  # the 25 degrees both its eyes see
    assert parrot.sees(side) == (True, False) and parrot.sees(behind) == (False, False)
    parrot.yaw = 75.0
    assert parrot.sees(side) == (True, True)  # turned, the thing is ahead


def test_the_neck_refuses_a_bad_act_and_changes_nothing():
    body = a_head()
    body.move((12, 2))
    before = json.dumps(body.checkpoint(), sort_keys=True)
    for bad in [(13, 0), (0, 3), (-1, 0), (1.0, 0), (True, 0), (np.bool_(True), 0), "ab", None,
                (0,), (0, 0, 0), (float("nan"), 0)]:
        with pytest.raises(ValueError):
            body.move(bad)
        assert json.dumps(body.checkpoint(), sort_keys=True) == before
    assert body.yaw == 36.0 and body.pitch == 20.0  # rate-limited toward 75 and 20


def test_the_neck_holds_its_limits_and_rates():
    body = a_head()
    yaws = []
    for _ in range(4):
        body.move((12, 0))
        yaws.append(body.yaw)
    assert yaws == [36.0, 72.0, 75.0, 75.0] and body.pitch == -20.0
    for _ in range(6):
        body.move((0, 1))
        assert -75.0 <= body.yaw <= 75.0


def test_the_focus_turns_the_head_to_a_thing_that_moves():
    body = a_head()
    brain = with_map(body)
    room, rng = Room(), np.random.default_rng(2)
    for _ in range(4):
        room.add(rng)
    aims: list[float] = []

    def schedule():
        for _ in range(4):
            yield cg.Act()
        # a thing moves 45 degrees from where the head looks, inside the eyes' fields
        aims.append(body.yaw + (45.0 if body.yaw <= 0 else -45.0))
        yield cg.Act("do", moves=((3, at_bearing(aims[0])),))
        for _ in range(4):
            yield cg.Act()

    log = door.run(door.BrainPlayer(brain), body, room, schedule(), 9, seed=0)
    target = at_bearing(aims[0])
    assert body.sees(target)[0]
    bearing = math.degrees(math.atan2(target[0] - HEAD[0], target[1] - HEAD[1]))
    after = [m["body"]["yaw"] for m in log.moments[4:7]]
    assert any(abs(y - bearing) <= 12.5 for y in after), (bearing, after)


def test_a_still_head_does_not_turn_and_slots_turn_it():
    still = a_head(turn="still")
    assert still.after(Room(), [12, 2], [0.5, 0.5]) == {"yaw": 0.0, "pitch": 0.0,
                                                         "levels": [6, 1]}
    slots = a_head(turn="slots")
    assert slots.after(Room(), [12, 2], None)["levels"] == [12, 2]


class Counting(door.BrainPlayer):
    def __init__(self, brain: cd.Brain) -> None:
        super().__init__(brain)
        self.paid: list[float] = []

    def moment(self, observation, reward, turn):
        if reward is not None:
            self.paid.append(reward)
        return super().moment(observation, reward, turn)


def test_an_outcome_is_credited_once():
    body = a_head()
    player = Counting(with_map(body))
    room = Room()
    log = door.run(player, body, room, cg.free_play(room, np.random.default_rng((3, 1)), 60), 60,
                   seed=3)
    paid = [a["reward"] for a in log.acts() if a["reward"] is not None]
    assert player.paid == paid


def test_a_save_resumes_body_and_brain_to_the_bit(tmp_path):
    whole_body = a_head()
    room = Room()
    whole = door.run(door.BrainPlayer(with_map(whole_body)), whole_body, room,
                     cg.free_play(room, np.random.default_rng((3, 1)), 24), 24, seed=3)
    acts, rooms = whole.acts(), whole.states()

    body = a_head()
    brain = with_map(body)
    first = door.run(door.BrainPlayer(brain), body, Room(), cg.replay(acts[:12]), 12, seed=3,
                     rooms=rooms)
    path = brain.save(tmp_path / "brain")
    saved = json.loads(json.dumps(body.checkpoint()))
    resumed_body = a_head()
    resumed_body.restore(saved)
    resumed = cd.Brain.load(path)
    resumed_body.space = resumed.space
    second = door.run(door.BrainPlayer(resumed), resumed_body, Room(), cg.replay(acts[12:]), 12,
                      seed=3, rooms=rooms, start=12)
    strip = [{k: v for k, v in m.items() if k != "room"} for m in whole.moments]
    again = [{k: v for k, v in m.items() if k != "room"} for m in first.moments + second.moments]
    assert again == strip
    with pytest.raises(ValueError, match="another head"):
        a_head(eyes=hd.PARROT).restore(saved)
