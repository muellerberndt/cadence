"""The playroom's door: the body a brain lives in, the life that runs through it, and its log.

**The body.** A brain is declared as the assembly guide declares one (``docs/assembly.md``):
senses by name, a voice, records of bound moments, and a map of things when it has one. A body
names the senses it carries (``senses``), the sense its voice speaks in (``hearing``) and its
motor slots (``slots``); it makes each moment's observation from the room, the caregiver's act and
the word said in the room (``observe``), gives a word in its hearing (``text``), reads the word
the child said as the trainer does (``read``), and moves after the moment (``after``). The head of
#414 (``head.Head``) is the body; the later bodies of #414 plug in the same way.

**The player.** What lives through the door: a brain (``BrainPlayer``) or a control arm
(``arms.py``). At each moment it is given the observation and the caregiver's reward for its last
act, and at its turn it answers with a word. A brain is reached through its senses, its voice
(``say``) and ``live`` alone; the log reads its focus.

**The life.** ``run`` lives a player through a caregiver's acts for a number of moments. Each
moment: the caregiver acts (a visitor may take over), the things it moves move, the body makes
the observation with the caregiver's word, the player lives the moment, what the child said goes
back to the caregiver as the trainer reads it, and the body moves (``after``). A twin's life
replays the room of the life it is yoked to. Nothing in a life draws at random but the
caregiver's schedule and the brain, so their seeds give the same log to the bit
(``Log.digest``).

**The log.** One record a moment: the room's true state where it changed, the caregiver's act,
the child's side (the thing its eyes reported, its focus, the word it said as the trainer reads
it, its action, and digests of every array sent to it and of what it said) and the body's (where
its limbs are after the moment). Sentences are graded against it.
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
from world import Room

import cadence as cd


class Body(Protocol):
    senses: dict[str, Any]
    hearing: str
    slots: tuple[int, ...]

    def observe(self, room: Room, act: Act, word: np.ndarray | None
                ) -> tuple[dict[str, Any], int | None]: ...

    def text(self, word: str) -> np.ndarray: ...

    def read(self, code: np.ndarray) -> str | None: ...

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


def compose(founder: int, body: Body, *, code: int = 512, bound: int = 512,
            **options: Any) -> cd.Brain:
    """A brain declared through the door: the body's senses and motor slots, a voice in its
    hearing, records of bound moments, arousal. A step's protocol declares its own brain; this is
    the symbols chamber's."""
    return cd.Brain.compose(senses=body.senses, actions=int(sum(body.slots)),
                            slots=tuple(body.slots), code=code, bound=bound,
                            voice=body.hearing, arousal=True, seed=founder, backend="cpu",
                            **options)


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
        visitor: Visitor | None = None,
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
        word = body.text(act.says) if act.says is not None else None
        observation, seen = body.observe(room, act, word)
        said, action = player.moment(observation, act.reward, act.turn)
        heard = Heard(body.read(said) if said is not None else None)
        focus = player.focus()
        record: dict[str, Any] = {"t": t, "carer": act.record(), "child": {
            "seen": seen, "focus": focus, "said": heard.said, "action": action,
            "sent": _digest(observation),
            "said_code": None if said is None else _digest({"text": said})},
            "body": body.after(room, action, focus)}
        state = room.state()
        if state != last:
            record["room"] = state
            last = state
        log.moments.append(record)
    return log
