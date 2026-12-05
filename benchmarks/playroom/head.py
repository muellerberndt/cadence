"""The head (#414): two eyes, a neck, and words in and out as text, the playroom's one body.

**The neck** is two motor slots of fixed levels (``Neck``): a yaw of 13 levels from -75 to 75
degrees, 12.5 apart, and a pitch of 3 levels, -20, 0 and 20 degrees. It starts at rest, looking
ahead and down at the table (``world.AT_TABLE``), and moves toward the levels named at most
``yaw_rate`` and ``pitch_rate`` degrees a second, ``MOMENT`` seconds a moment. A turn of the face to
the right is a positive yaw; up is a positive pitch.

**The turn** (``turn``) is declared and named in every result:

- ``"still"``: the neck holds at rest, the symbols chamber's body. A thing the caregiver holds up
  is on its line of sight (``world.HELD_UP``).
- ``"born"``: the focus turns the head. Each moment the neck's levels are those nearest the
  bearing of the brain's focus (``brain.focus``, a place on the map), and the pitch nearest the
  elevation of the thing at that place. This is the born turn of step 2 (#401), a controller
  outside the brain, as the Doom player's eye is.
- ``"slots"``: the brain's action names the levels.

**The eyes** (``Eyes``): two, their axes ``axis`` degrees either side of the face's forward, each
seeing ``half`` degrees around its axis across and ``high`` degrees up and down. The default is a
person's: both eyes forward, 60 degrees across. ``PARROT`` is the parrot's of the demos: axes 75
degrees out and 87.5 degrees a side, which leaves 25 degrees ahead seen by both eyes and 35 behind
seen by neither. Until the eye of #415 learns from images they report one thing a moment, the one
nearest the face's forward among those both eyes see, else among those one eye sees, as tuned
cells (``cadence.senses.Things``): its hue, shape, size, material (hardness and sheen), its
direction and elevation from the face, its distance, and whether both eyes see it. Every thing an
eye sees goes to the brain's map of things, when it has one, at its place on the room's floor
plan (``x`` across, ``y`` ahead), with the eyes' fields as what the map's camera sees
(``brain.space.moment(seen=..., lit=...)``). A report names the thing by its index in the room,
as a tracker would; it carries no kind.

**The caregiver** is seen while it is in view: where its face turns and tilts in its own frame,
whether it looks at the child, where its hand is and whether it rests, points or holds. Where its
look lands is not reported: a brain learns it from what happens where the caregiver looks.

**Words** come in as text, one word a moment, through the sense ``text`` (``lexicon.Lexicon``:
each word lights its cells), and go out the same way: the brain says a word in that sense
(``say``) and reads it back as it is said. There is no sound. **The neck sense** reports the
head's yaw and pitch.

**The contract** of a body's adapter (#285): an act the neck refuses changes nothing; a save of
the head (``checkpoint``, JSON) with the brain's save resumes both to the bit, and a checkpoint
of another declaration is refused.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from caregiver import Act
from lexicon import WIDTH, Lexicon
from world import (
    AT_TABLE,
    CARER,
    COLOURS,
    HEAD,
    HELD_UP,
    KINDS,
    MATERIALS,
    REACH,
    Room,
    Thing,
    azimuth,
    face_turn,
)

from cadence.senses import Things

MOMENT = 0.1  # seconds a moment
PLANE = (-1.3, 1.3, -0.4, 1.6)  # the map's floor plan: x across, y ahead
TURNS = ("still", "born", "slots")
HAND_AT_REST = np.array([0.3, 1.05, 0.45])  # the caregiver's hand on its side of the table
POSES = ("rest", "point", "hold")
IDENTITY = ("hue", "shape", "size", "material")  # what a thing is, apart from where


@dataclass(frozen=True)
class Neck:
    yaw: tuple[float, ...] = tuple(np.linspace(-75.0, 75.0, 13).tolist())
    pitch: tuple[float, ...] = (-20.0, 0.0, 20.0)
    yaw_rate: float = 360.0  # degrees a second
    pitch_rate: float = 240.0


@dataclass(frozen=True)
class Eyes:
    axis: float = 0.0  # degrees either side of the face's forward
    half: float = 60.0  # degrees each eye sees around its axis, across
    high: float = 45.0  # degrees each eye sees up and down


PARROT = Eyes(axis=75.0, half=87.5, high=60.0)


def _wrap(degrees: float) -> float:
    return (degrees + 180.0) % 360.0 - 180.0


class Head:
    """Two eyes, a neck, and words as text, at the playroom's door."""

    hearing = "text"  # the sense words come in by, and the brain's voice says them in

    def __init__(self, lexicon: Lexicon, *, turn: str = "still", neck: Neck | None = None,
                 eyes: Eyes | None = None) -> None:
        if turn not in TURNS:
            raise ValueError(f"the head turns one of {TURNS}")
        self.lexicon, self.turn = lexicon, turn
        self.neck, self.fields = neck or Neck(), eyes or Eyes()
        self.eyes = Things({"hue": (0.0, 1.0), "shape": [(0.0, 1.0)] * 3, "size": (0.0, 1.0),
                            "material": [(0.0, 1.0)] * 2, "direction": (-1.0, 1.0),
                            "elevation": (-1.0, 1.0), "distance": (0.0, 1.0),
                            "both": (0.0, 1.0)}, per=8)
        self.carer = Things({"turn": (-1.0, 1.0), "tilt": (-1.0, 1.0), "contact": (0.0, 1.0),
                             "hand": [(-1.0, 1.0)] * 2, "pose": [(0.0, 1.0)] * 3}, per=8)
        self.proprio = Things({"yaw": (-1.0, 1.0), "pitch": (-1.0, 1.0)}, per=8)
        self.senses = {"eyes": self.eyes.widths, "carer": self.carer.widths,
                       "neck": self.proprio.widths, self.hearing: WIDTH}
        self.slots = (len(self.neck.yaw), len(self.neck.pitch))
        self.space: Any = None  # the brain's map of things, when it has one
        self.rest = (len(self.neck.yaw) // 2,
                     int(np.argmin(np.abs(np.asarray(self.neck.pitch) - AT_TABLE))))
        self.levels = self.rest
        self.yaw, self.pitch = self.neck.yaw[self.rest[0]], self.neck.pitch[self.rest[1]]

    # the declaration and its save

    def declaration(self) -> dict[str, Any]:
        """The head's declaration as JSON holds it."""
        out = {"neck": asdict(self.neck), "eyes": asdict(self.fields), "turn": self.turn,
               "moment": MOMENT}
        return dict(json.loads(json.dumps(out)))

    def checkpoint(self) -> dict[str, Any]:
        return {"declaration": self.declaration(), "yaw": self.yaw, "pitch": self.pitch,
                "levels": list(self.levels)}

    def restore(self, saved: dict[str, Any]) -> None:
        """Continue from a checkpoint of a head of this declaration; another is refused."""
        if saved.get("declaration") != self.declaration():
            raise ValueError("a checkpoint of another head's declaration")
        self.yaw, self.pitch = float(saved["yaw"]), float(saved["pitch"])
        self.levels = (int(saved["levels"][0]), int(saved["levels"][1]))

    # the neck

    def check(self, levels: Any) -> tuple[int, int]:
        """The neck's two levels, or a ValueError before anything changes."""
        if isinstance(levels, (str, bytes)) or not hasattr(levels, "__len__") or len(levels) != 2:
            raise ValueError("the neck takes two levels: a yaw level and a pitch level")
        out = []
        for value, count, name in zip(levels, self.slots, ("yaw", "pitch"), strict=True):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"a {name} level is an integer")
            if not 0 <= int(value) < count:
                raise ValueError(f"a {name} level is 0 to {count - 1}")
            out.append(int(value))
        return out[0], out[1]

    def move(self, levels: Any) -> None:
        """Turn toward the named levels for one moment, at the neck's rates."""
        self.levels = self.check(levels)
        for name, rate, table, index in (("yaw", self.neck.yaw_rate, self.neck.yaw, 0),
                                         ("pitch", self.neck.pitch_rate, self.neck.pitch, 1)):
            now, goal = getattr(self, name), table[self.levels[index]]
            step = rate * MOMENT
            setattr(self, name, goal if abs(goal - now) <= step
                    else now + math.copysign(step, goal - now))

    def toward(self, room: Room, place: Any) -> tuple[int, int]:
        """The born turn: the levels nearest the bearing of a place on the floor plan, and the
        pitch nearest the elevation of the thing nearest that place."""
        x, y = float(place[0]), float(place[1])
        bearing = math.degrees(math.atan2(x - HEAD[0], y - HEAD[1]))
        yaw = int(np.argmin(np.abs(np.asarray(self.neck.yaw) - bearing)))
        pitch = self.levels[1]
        if room.things:
            near = min(room.things, key=lambda t: math.dist(t.place[:2], (x, y)))
            if math.dist(near.place[:2], (x, y)) <= 0.25:
                elevation = azimuth(near.place)[1]
                pitch = int(np.argmin(np.abs(np.asarray(self.neck.pitch) - elevation)))
        return yaw, pitch

    def after(self, room: Room, action: list[int], focus: list[float] | None
              ) -> dict[str, Any]:
        """The neck moves for the moment: to the focus (born), as the brain's slots name, or
        not at all; returns where the head is."""
        if self.turn == "born" and focus is not None:
            self.move(self.toward(room, focus))
        elif self.turn == "slots" and action:
            self.move(action[:2])
        return {"yaw": self.yaw, "pitch": self.pitch, "levels": list(self.levels)}

    # the eyes

    def sees(self, point: Any) -> tuple[bool, bool]:
        """Whether one eye and whether both eyes see a point."""
        bearing, elevation, _ = azimuth(point)
        across = _wrap(bearing - self.yaw)
        if abs(elevation - self.pitch) > self.fields.high:
            return False, False
        left = abs(_wrap(across + self.fields.axis)) <= self.fields.half
        right = abs(_wrap(across - self.fields.axis)) <= self.fields.half
        return left or right, left and right

    def lit(self, points: np.ndarray) -> np.ndarray:
        """Which places of the floor plan an eye sees, by bearing alone."""
        points = np.asarray(points, dtype=np.float64)
        across = (np.degrees(np.arctan2(points[:, 0] - HEAD[0], points[:, 1] - HEAD[1]))
                  - self.yaw + 180.0) % 360.0 - 180.0
        left = np.abs((across + self.fields.axis + 180.0) % 360.0 - 180.0) <= self.fields.half
        right = np.abs((across - self.fields.axis + 180.0) % 360.0 - 180.0) <= self.fields.half
        return left | right

    def seen_place(self, thing: Thing, act: Act) -> np.ndarray:
        held = act.hand == "hold" and act.at == thing.id
        return HELD_UP if held else np.asarray(thing.place)

    def readings(self, thing: Thing, place: Any, both: bool) -> dict[str, list]:
        bearing, elevation, distance = azimuth(place)
        return {"hue": [COLOURS[thing.colour]], "shape": [list(KINDS[thing.kind].shape)],
                "size": [thing.scale], "material": [list(MATERIALS[thing.material])],
                "direction": [_wrap(bearing - self.yaw) / 180.0],
                "elevation": [max(-1.0, min(1.0, (elevation - self.pitch) / 90.0))],
                "distance": [min(1.0, distance / REACH)], "both": [1.0 if both else 0.0]}

    def observe(self, room: Room, act: Act, word: np.ndarray | None
                ) -> tuple[dict[str, Any], int | None]:
        """The moment's observation and the index of the thing the eyes report."""
        seen, best, nearest = [], None, (2, np.inf)
        for thing in room.things:
            place = self.seen_place(thing, act)
            one, both = self.sees(place)
            if not one:
                continue
            seen.append((thing, place, both))
            bearing, elevation, distance = azimuth(place)
            off = (0 if both else 1, math.hypot(_wrap(bearing - self.yaw), elevation - self.pitch)
                   + 1e-3 * distance)
            if off < nearest:
                best, nearest = (thing, place, both), off
        if self.space is not None:
            self.space.moment(seen=[(t.id, [float(p[0]), float(p[1])], {
                f: rows[0] for f, rows in self.eyes.rows(self.readings(t, p, b)).items()
                if f in IDENTITY}) for t, p, b in seen], lit=self.lit)
        observation: dict[str, Any] = {}
        if best is not None:
            observation["eyes"] = self.eyes.rows(self.readings(*best))
        if self.sees(CARER)[0]:
            observation["carer"] = self._carer(room, act)
        observation["neck"] = self.proprio.rows({"yaw": [self.yaw / 75.0],
                                                 "pitch": [self.pitch / 45.0]})
        if word is not None:
            observation[self.hearing] = word
        return observation, None if best is None else best[0].id

    def _carer(self, room: Room, act: Act) -> dict[str, np.ndarray]:
        if act.gaze == "child":
            target = HEAD
        elif isinstance(act.gaze, int):
            target = self.seen_place(room.things[act.gaze], act)
        else:
            target = CARER + np.array([0.0, -1.0, 0.0])
        turn, tilt = face_turn(target)
        if act.hand == "rest" or act.at is None:
            hand = HAND_AT_REST
        elif act.hand == "hold":
            hand = HELD_UP
        else:
            hand = CARER + 0.55 * (np.asarray(room.things[act.at].place) - CARER)
        bearing, elevation, _ = azimuth(hand)
        return self.carer.rows({
            "turn": [turn / 180.0], "tilt": [tilt / 90.0],
            "contact": [1.0 if act.gaze == "child" else 0.0],
            "hand": [[_wrap(bearing - self.yaw) / 180.0, (elevation - self.pitch) / 90.0]],
            "pose": [[1.0 if act.hand == p else 0.0 for p in POSES]]})

    # words in and out

    def text(self, word: str) -> np.ndarray:
        """A word as the head's text sense receives it: the cells it lights."""
        return self.lexicon.code(word)

    def read(self, code: np.ndarray) -> str | None:
        """The word the child said, as the trainer reads it."""
        return self.lexicon.read(code)
