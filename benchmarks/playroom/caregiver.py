"""The playroom's caregiver: a face with a gaze, a hand and a voice, with behaviours of declared
parameters, a schedule a step writes, a seed, and its yoked twins (the design of #32).

**Acts.** At each moment the caregiver's ``Act`` says where its face looks (a thing, the child or
nothing), what its hand does (rests, points at a thing, holds a thing up), what it says (one
utterance: a word, or a phrase in one breath, in a voice), whether it is the child's turn to
answer, the reward it gives for the child's last act, and the things it moves. ``by`` names who
acted: the caregiver, a yoked twin, or a visitor. Words said apart are acts of their own.

**Behaviours.** Each returns the moments it takes as acts, with the parameters it is given:

- ``look_at(thing, moments)``, ``point_at(thing, moments)``, ``hold_up(thing, moments)``
- ``name(thing, facet, look, hold)``: looks at the thing (or holds it up) and says the word of
  one of its facets
- ``ask(words, thing)``: says a question about the thing and gives the child the turn
- ``answer(word, thing)``: says the answer to its own question
- ``mirror(word)``: says back the word it heard the child say, in its own voice
- ``reward(value)``: pays the child's last act
- ``do(verb, thing, to)``: moves a thing (``give`` brings it to the child, ``put`` sets it down)
- ``tell(words)``: says a sentence

**Schedules.** A step's schedule is a generator that yields the caregiver's acts one moment at a
time and is sent what the child said at that moment (``Heard``): the caregiver answers, mirrors
and pays what it hears. ``free_play`` is the schedule of the room's own tests: it holds up,
points at and names things, asks what a thing is and pays a right answer.

**Yoked twins.** A twin replays a life's acts moment by moment with one channel cut from what it
tells (``yoked``):

- ``looks``: the same looks, points and holds at the same moments for as long, each at a thing
  drawn at random from the room, so where the caregiver looks tells nothing of what it says or
  of what happens next (the things it moves move as in the life);
- ``words``: the same utterances, each moved to a moment drawn at random from the life, so a word
  comes with whatever is then in view;
- ``rewards``: the same rewards at the same moments, whatever the child said.

A twin carries the statistics of its behaviour exactly, because it replays the counts and
durations it was yoked to. The visitor (``Visitor``) takes over any behaviour at a moment: its
acts replace the schedule's and are logged as the visitor's.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterator
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
from lexicon import CAREGIVER, HELD_OUT, VOICES
from world import Room, Thing

CHANNELS = ("looks", "words", "rewards")
LESSON_VOICES = tuple(v for v in range(len(VOICES)) if v not in HELD_OUT)


@dataclass(frozen=True)
class Act:
    behaviour: str = "wait"
    gaze: int | str | None = None  # a thing's id, "child", or None
    hand: str = "rest"  # rest, point or hold
    at: int | None = None  # the thing the hand points at or holds
    says: tuple[str, ...] = ()
    voice: int = CAREGIVER
    turn: bool = False  # the child's turn to answer
    reward: float | None = None  # for the child's last act
    moves: tuple[tuple[int, tuple[float, float, float]], ...] = ()  # (thing, new place)
    by: str = "caregiver"

    def record(self) -> dict[str, Any]:
        out = asdict(self)
        out["says"] = list(self.says)
        out["moves"] = [[t, list(p)] for t, p in self.moves]
        return out


@dataclass(frozen=True)
class Heard:
    """What the caregiver heard at a moment: the word the child said, as the trainer hears it."""

    said: str | None = None


@dataclass
class Behaviours:
    """The caregiver's behaviours with their declared parameters."""

    look: int = 2  # moments a look, a point or a hold-up lasts
    voice: int = CAREGIVER
    voices: tuple[int, ...] = (CAREGIVER,)  # voices the caregiver speaks in, drawn per utterance
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def _voice(self) -> int:
        return int(self.rng.choice(self.voices)) if len(self.voices) > 1 else self.voices[0]

    def look_at(self, thing: Thing, moments: int | None = None) -> list[Act]:
        return [Act("look_at", gaze=thing.id)] * (moments or self.look)

    def point_at(self, thing: Thing, moments: int | None = None) -> list[Act]:
        return [Act("point_at", gaze=thing.id, hand="point", at=thing.id)] * (moments or self.look)

    def hold_up(self, thing: Thing, moments: int | None = None) -> list[Act]:
        return [Act("hold_up", gaze="child", hand="hold", at=thing.id)] * (moments or self.look)

    def name(self, thing: Thing, facet: str = "kind", *, hold: bool = False,
             point: bool = True) -> list[Act]:
        """Says the word of one of the thing's facets while it holds the thing up (looking at
        the child) or looks at it, pointing or not."""
        word = getattr(thing, facet) if facet != "edible" else ("yes" if thing.edible else "no")
        hand = "hold" if hold else "point" if point else "rest"
        base = Act("name", gaze="child" if hold else thing.id, hand=hand,
                   at=None if hand == "rest" else thing.id)
        return [replace(base, says=(word,), voice=self._voice())]

    def ask(self, words: tuple[str, ...], thing: Thing, *, hold: bool = False) -> list[Act]:
        base = Act("ask", gaze="child", hand="hold" if hold else "point", at=thing.id)
        return [replace(base, says=tuple(words), voice=self._voice(), turn=True)]

    def answer(self, word: str, thing: Thing) -> list[Act]:
        return [Act("answer", gaze=thing.id, hand="point", at=thing.id, says=(word,),
                    voice=self._voice())]

    def mirror(self, word: str) -> list[Act]:
        return [Act("mirror", gaze="child", says=(word,), voice=self.voice)]

    def reward(self, value: float = 1.0) -> list[Act]:
        return [Act("reward", gaze="child", reward=float(value))]

    def do(self, verb: str, thing: Thing, room: Room, to: Any = None) -> list[Act]:
        """``give``: the thing to the child's hands; ``put``: the thing at ``to`` or a free place
        on the table."""
        if verb == "give":
            place = (0.0, 0.3, 0.5)
        elif verb == "put":
            place = tuple(to) if to is not None else room.free_place(self.rng)
        else:
            raise ValueError(f"the caregiver does give or put, not {verb!r}")
        return [Act("do", gaze=thing.id, hand="hold", at=thing.id,
                    moves=((thing.id, tuple(float(v) for v in place)),))]

    def tell(self, words: tuple[str, ...]) -> list[Act]:
        return [Act("tell", gaze="child", says=tuple(words), voice=self._voice())]


Schedule = Generator[Act, Heard, None]


def free_play(room: Room, rng: np.random.Generator, moments: int, *, things: int = 4,
              ask_every: int = 3) -> Schedule:
    """The room's own play: ``things`` things on the table; the caregiver holds one up or points
    at it and names its kind; every ``ask_every``-th turn it asks "what is this" instead, pays a
    right answer, and otherwise answers itself. ``moments`` acts in all."""
    for _ in range(things):
        room.add(rng)
    act = Behaviours(rng=rng)
    done, turn = 0, 0
    while done < moments:
        thing = room.things[int(rng.integers(len(room.things)))]
        hold = bool(rng.random() < 0.5)
        show = act.hold_up(thing) if hold else act.point_at(thing)
        if turn % ask_every == ask_every - 1:
            acts = [*show, *act.ask(("what", "is", "this"), thing, hold=hold)]
        else:
            acts = [*show, *act.name(thing, hold=hold)]
        for a in acts:
            heard = yield a
            done += 1
            if a.turn and done < moments:
                right = heard.said == thing.kind
                follow = act.reward(1.0) if right else act.answer(thing.kind, thing)
                yield follow[0]
                done += 1
            if done >= moments:
                return
        turn += 1


@dataclass
class Visitor:
    """Acts that take over the schedule at given moments: ``acts[t]`` is the visitor's act at
    moment ``t``; a callable takes the schedule's act and returns the visitor's."""

    acts: dict[int, Act | Callable[[Act], Act]] = field(default_factory=dict)

    def at(self, moment: int, planned: Act) -> Act:
        took = self.acts.get(moment)
        if took is None:
            return planned
        act = took(planned) if callable(took) else took
        return replace(act, by="visitor")


def yoked(acts: list[dict[str, Any]], room_ids: list[list[int]], channel: str,
          rng: np.random.Generator) -> Iterator[Act]:
    """A twin of a life's caregiver acts (``acts``, one record a moment, as logged) with one
    channel cut from what it tells. ``room_ids[t]`` are the things in the room at moment ``t``.
    A look that lasts several moments stays on its drawn thing for as long."""
    if channel not in CHANNELS:
        raise ValueError(f"a twin is yoked in one of {CHANNELS}")
    records = [dict(a) for a in acts]
    if channel == "words":
        spoken = [t for t, a in enumerate(records) if a["says"]]
        moved = sorted(rng.choice(len(records), size=len(spoken), replace=False).tolist())
        order = rng.permutation(len(spoken))
        words = [{k: records[t][k] for k in ("says", "voice", "turn")} for t in spoken]
        for t in spoken:
            records[t] = {**records[t], "says": [], "turn": False}
        for k, t in enumerate(moved):
            records[t] = {**records[t], **words[int(order[k])]}
    last: tuple[int | None, int | None] = (None, None)  # (the master's target, the twin's draw)
    for t, a in enumerate(records):
        act = Act(**{**a, "says": tuple(a["says"]),
                     "moves": tuple((m[0], tuple(m[1])) for m in a["moves"]),
                     "by": f"yoked {channel}"})
        if channel == "looks":
            target = _target(a)
            if target is not None:
                draw = last[1] if last[0] == target else _drawn(room_ids[t], rng)
                act = replace(act, gaze=draw if isinstance(act.gaze, int) else act.gaze,
                              at=draw if act.at is not None else None)
                last = (target, draw)
            else:
                last = (None, None)
        yield act


def replay(acts: list[dict[str, Any]]) -> Iterator[Act]:
    """A life's caregiver acts, as logged, again: a life continued from a save, or the life a
    twin is read beside."""
    for a in acts:
        yield Act(**{**a, "says": tuple(a["says"]),
                     "moves": tuple((m[0], tuple(m[1])) for m in a["moves"])})


def _target(a: dict[str, Any]) -> int | None:
    """The thing an act shows: the one the hand points at or holds, else the one looked at."""
    if a["at"] is not None:
        return int(a["at"])
    return int(a["gaze"]) if isinstance(a["gaze"], int) else None


def _drawn(ids: list[int], rng: np.random.Generator) -> int:
    return int(ids[int(rng.integers(len(ids)))])


def statistics(acts: list[dict[str, Any]]) -> dict[str, Any]:
    """The statistics a twin must carry: looks, points and holds (count and moments), each word's
    count, and the rewards' count and sum."""
    looks = sum(1 for a in acts if isinstance(a["gaze"], int))
    hands = {pose: sum(1 for a in acts if a["hand"] == pose) for pose in ("point", "hold")}
    words: dict[str, int] = {}
    for a in acts:
        for w in a["says"]:
            words[w] = words.get(w, 0) + 1
    paid = [a["reward"] for a in acts if a["reward"] is not None]
    return {"moments": len(acts), "looks": looks, **hands, "words": dict(sorted(words.items())),
            "utterances": sum(1 for a in acts if a["says"]), "rewards": len(paid),
            "paid": round(float(sum(paid)), 9)}
