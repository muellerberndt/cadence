"""The playroom's door: the body a brain lives in, the life that runs through it, and its log.

**The body.** A brain is declared as the assembly guide declares one (``docs/assembly.md``):
senses by name, a voice, records of bound moments, and a map of things when it has one. A body
names the senses it carries (``senses``) and the sense its voice speaks in (``hearing``), and makes
each moment's observation from the room, the caregiver's act and the sound in the room
(``observe``). The bodies of #414 plug in here. ``FixedHead`` is the symbols chamber's body: a
head that does not turn, looking ahead and down at the table. Its eyes report the thing nearest
their line of sight; a thing held up for the child is on that line. They also report the
caregiver's face and hand. Its ear hears the room's utterance as one code. ``written=True``
gives it the written form of each word in place of the sound: the written control.

**The player.** What lives through the door: a brain (``BrainPlayer``) or a control arm
(``arms.py``). At each moment it is given the observation and the caregiver's reward for its last
act, and at its turn it answers with a sound. A brain is reached through its senses, its voice
(``say``) and ``live`` alone; the log reads its focus.

**The life.** ``run`` lives a player through a caregiver's acts for a number of moments. Each
moment: the caregiver acts (a visitor may take over), the things it moves move, the caregiver's
utterance is said as a take (noise drawn from the life's seed and the moment), the body makes the
observation, the player lives the moment, and what the child said goes back to the caregiver as
the trainer hears it, and the body moves (``after``). A twin's life replays the room of the life
it is yoked to.

**The log.** One record a moment: the room's true state where it changed, the caregiver's act,
the child's side (the thing its eyes reported, its focus, the word it said as the trainer hears
it, its action, and digests of every array sent to it and of the sound it said) and the body's
(where its limbs are after the moment). A seed
gives the same log to the bit (``Log.digest``). Sentences are graded against it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from caregiver import Act, Heard, Visitor
from lexicon import WRITTEN, Lexicon
from world import (
    CARER,
    HEAD,
    HELD_UP,
    LOOK,
    Room,
    Thing,
    bearing,
    carer_sense,
    eyes_sense,
    face_turn,
    in_view,
    readings,
)

import cadence as cd
from cadence.senses import Ear

REST = np.array([0.3, 1.05, 0.45])  # the caregiver's hand at rest, on its side of the table
POSES = ("rest", "point", "hold")


class Body(Protocol):
    senses: dict[str, Any]
    hearing: str

    def observe(self, room: Room, act: Act, sound: np.ndarray | None
                ) -> tuple[dict[str, Any], int | None]: ...

    def sound(self, says: tuple[str, ...], voice: int, rng: np.random.Generator
              ) -> np.ndarray: ...

    def heard(self, code: np.ndarray) -> str | None: ...

    def after(self, room: Room, action: list[int], focus: list[float] | None
              ) -> dict[str, Any]: ...


def _digest(arrays: dict[str, Any]) -> str:
    h = hashlib.sha256()
    for name in sorted(arrays):
        value = arrays[name]
        if isinstance(value, dict):
            h.update(_digest(value).encode())
        else:
            a = np.ascontiguousarray(np.asarray(value, dtype=np.float64))
            h.update(name.encode() + str(a.shape).encode() + a.tobytes())
    return h.hexdigest()


class FixedHead:
    """A head that does not turn: eyes on the table, the caregiver in view, an ear, a voice."""

    def __init__(self, ear: Ear, lexicon: Lexicon, *, written: bool = False) -> None:
        self.eyes, self.carer, self.ear, self.lexicon = eyes_sense(), carer_sense(), ear, lexicon
        self.written = written
        self.hearing = "written" if written else "ear"
        self.senses = {"eyes": self.eyes.widths, "carer": self.carer.widths,
                       self.hearing: WRITTEN if written else ear.width}

    def seen_place(self, thing: Thing, act: Act) -> np.ndarray:
        held = act.hand == "hold" and act.at == thing.id
        return HELD_UP if held else np.asarray(thing.place)

    def report(self, room: Room, act: Act) -> Thing | None:
        """The thing nearest the line of sight among those in view; a thing held up is on it."""
        best, nearest = None, np.inf
        for thing in room.things:
            place = self.seen_place(thing, act)
            if not in_view(place, LOOK):
                continue
            direction, elevation, distance = bearing(place)
            off = (direction - LOOK[0]) ** 2 + (elevation - LOOK[1]) ** 2 + 1e-3 * distance
            if off < nearest:
                best, nearest = thing, off
        return best

    def observe(self, room: Room, act: Act, sound: np.ndarray | None
                ) -> tuple[dict[str, Any], int | None]:
        thing = self.report(room, act)
        observation: dict[str, Any] = {}
        if thing is not None:
            seen = readings(thing)
            place = self.seen_place(thing, act)
            seen["direction"], seen["elevation"], seen["distance"] = (
                [v] for v in bearing(place))
            observation["eyes"] = self.eyes.rows(seen)
        if act.gaze == "child":
            target = HEAD
        elif isinstance(act.gaze, int):
            target = self.seen_place(room.things[act.gaze], act)
        else:
            target = CARER + np.array([0.0, -1.0, 0.0])
        turn, tilt = face_turn(target)
        if act.hand == "rest" or act.at is None:
            hand = REST
        elif act.hand == "hold":
            hand = HELD_UP
        else:
            hand = CARER + 0.55 * (np.asarray(room.things[act.at].place) - CARER)
        direction, elevation, _ = bearing(hand)
        pose = [1.0 if act.hand == p else 0.0 for p in POSES]
        observation["carer"] = self.carer.rows({
            "turn": [turn], "tilt": [tilt], "contact": [1.0 if act.gaze == "child" else 0.0],
            "hand": [[direction, elevation]], "pose": [pose]})
        if sound is not None:
            observation[self.hearing] = sound
        return observation, None if thing is None else thing.id

    def sound(self, says: tuple[str, ...], voice: int, rng: np.random.Generator) -> np.ndarray:
        """The utterance as this body's hearing receives it."""
        if self.written:
            code = np.sum([self.lexicon.written(w) for w in says], axis=0)
            return code / np.linalg.norm(code)
        return self.lexicon.take(list(says), voice, rng)

    def heard(self, code: np.ndarray) -> str | None:
        """What the trainer hears in a sound the child said."""
        if not self.written:
            return self.lexicon.heard(code)
        code = np.asarray(code, dtype=np.float64).reshape(-1)
        if not np.any(code):
            return None
        forms = np.stack([self.lexicon.written_forms[w] for w in self.lexicon.words])
        return self.lexicon.words[int(np.argmax(forms @ code))]

    def after(self, room: Room, action: list[int], focus: list[float] | None
              ) -> dict[str, Any]:
        """A head that does not turn: nothing moves."""
        return {}


def compose(founder: int, body: Body, *, code: int = 512, bound: int = 512,
            **options: Any) -> cd.Brain:
    """A brain declared through the door: the body's senses and motor slots (two actions for a
    body that does not move), a voice in its hearing, records of bound moments, arousal. A
    step's protocol declares its own brain; this is the symbols chamber's."""
    slots = getattr(body, "slots", None)
    motor: dict[str, Any] = (
        {"actions": int(sum(slots)), "slots": tuple(slots)} if slots else {"actions": 2})
    return cd.Brain.compose(senses=body.senses, code=code, bound=bound, voice=body.hearing,
                            arousal=True, seed=founder, backend="cpu", **motor, **options)


class BrainPlayer:
    """A brain at the door: it lives each moment and says its answer at its turn."""

    def __init__(self, brain: cd.Brain) -> None:
        self.brain = brain

    def moment(self, observation: dict[str, Any], reward: float | None, turn: bool
               ) -> tuple[np.ndarray | None, list[int]]:
        """Lives the moment with the reward for the last act; at its turn says its answer and
        lives the moment again hearing itself. The action: one level a motor slot."""
        action = self.brain.live(observation, reward=None if reward is None else [reward])
        said = None
        if turn:
            said = self.brain.say(observation)
            self.brain.live({**observation, "voice": said})
        return said, [int(v) for v in np.asarray(action).reshape(-1)]

    def focus(self) -> list[float] | None:
        focus = self.brain.focus
        return None if focus is None else [float(v) for v in np.asarray(focus.place)]


@dataclass
class Log:
    moments: list[dict[str, Any]] = field(default_factory=list)

    def lines(self) -> list[str]:
        return [json.dumps(m, sort_keys=True, separators=(",", ":")) for m in self.moments]

    def digest(self) -> str:
        return hashlib.sha256("\n".join(self.lines()).encode()).hexdigest()

    def write(self, path: Path) -> None:
        path.write_text("\n".join(self.lines()) + "\n")

    def acts(self) -> list[dict[str, Any]]:
        return [m["carer"] for m in self.moments]

    def states(self) -> list[list[dict[str, Any]]]:
        """The room's true state at every moment."""
        out, state = [], []
        for m in self.moments:
            state = m.get("room", state)
            out.append(state)
        return out

    def room_ids(self) -> list[list[int]]:
        return [[t["id"] for t in s] for s in self.states()]


def run(player: Any, body: Body, room: Room, carer: Iterator[Act], moments: int, *,
        seed: int, visitor: Visitor | None = None,
        rooms: list[list[dict[str, Any]]] | None = None, start: int = 0) -> Log:
    """A life of ``moments`` moments through the door (fewer if the caregiver's schedule ends),
    numbered from ``start`` (a life continued from a save). ``rooms`` replays a logged room,
    moment by moment, indexed by the moment's number (a twin's life)."""
    log, heard, last = Log(), Heard(), None
    for t in range(start, start + moments):
        try:
            act = carer.send(heard) if t > start else next(carer)
        except StopIteration:
            break
        if visitor is not None:
            act = visitor.at(t, act)
        if rooms is not None:
            room.things = Room.restore(rooms[t]).things
        for thing_id, place in act.moves:
            room.move(thing_id, place)
        sound = (body.sound(act.says, act.voice, np.random.default_rng((seed, 19, t)))
                 if act.says else None)
        observation, seen = body.observe(room, act, sound)
        said, action = player.moment(observation, act.reward, act.turn)
        heard = Heard(body.heard(said) if said is not None else None)
        focus = player.focus()
        record: dict[str, Any] = {"t": t, "carer": act.record(), "child": {
            "seen": seen, "focus": focus, "said": heard.said, "action": action,
            "sent": _digest(observation),
            "said_code": None if said is None else _digest({"voice": said})},
            "body": body.after(room, action, focus)}
        state = room.state()
        if state != last:
            record["room"] = state
            last = state
        log.moments.append(record)
    return log
