"""A head (#414): two eyes, an ear, a voice and a neck that turns, on the playroom's door.

**The neck** is two motor slots of fixed levels (``Neck``): a yaw of 13 levels from -75 to 75
degrees, 12.5 apart, and a pitch of 3 levels, -20, 0 and 20 degrees. The head moves toward the
levels named at most ``yaw_rate`` and ``pitch_rate`` degrees a second, ``MOMENT`` seconds a
moment. A turn of the face to the right is a positive yaw; up is a positive pitch.

**The eyes** (``Eyes``): two, their axes ``axis`` degrees either side of the face's forward,
each seeing ``half`` degrees around its axis across and ``high`` degrees up and down. The default
is a person's: both eyes forward, 60 degrees across. ``PARROT`` is the parrot's of the demos:
axes 75 degrees out and 87.5 degrees a side, which leaves 25 degrees ahead seen by both eyes
and 35 degrees behind seen by neither. The eyes report one thing a moment, the one nearest the
face's forward among those both eyes see, else among those one eye sees: its hue, shape, size,
material, its direction and elevation from the face, its distance, and whether both eyes see it
(``both``). Every thing an eye sees goes to the brain's map of things at its place on the
room's floor plan (``x`` across, ``y`` ahead), with the eyes' fields as what the map's camera
sees, the way the assembly guide's eyes report (``brain.space.moment(seen=..., lit=...)``).
A report names the thing by its index in the room, as a tracker would; it carries no kind.

**The ear** hears the room's utterance as one code, and where it came from (``heard_from``: its
direction from the face). The caregiver's voice comes from its face. **The voice** is the brain's
(``say``), as on the fixed head. **The neck sense** reports the head's yaw and pitch.

**The turn** (``turn``) is declared and named in every result:

- ``"born"``: the focus turns the head. Each moment the neck's levels are those nearest the
  bearing of the brain's focus (``brain.focus``, a place on the map), and the pitch nearest the
  elevation of the thing at that place. This is the born turn of step 2 (#401), a controller
  outside the brain, as the Doom player's eye is.
- ``"slots"``: the brain's action names the levels.
- ``"still"``: the neck holds.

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
from lexicon import Lexicon
from world import (
    CARER,
    COLOURS,
    HEAD,
    HELD_UP,
    KINDS,
    MATERIALS,
    Room,
    Thing,
    carer_sense,
    face_turn,
)

from cadence.senses import Ear, Things

MOMENT = 0.1  # seconds a moment
PLANE = (-1.3, 1.3, -0.4, 1.6)  # the map's floor plan: x across, y ahead
TURNS = ("born", "slots", "still")
REST = np.array([0.3, 1.05, 0.45])
POSES = ("rest", "point", "hold")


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


def azimuth(point: Any) -> tuple[float, float, float]:
    """A point's bearing from the head in degrees (to the right positive), its elevation in
    degrees and its distance."""
    d = np.asarray(point, dtype=np.float64) - HEAD
    ground = math.hypot(d[0], d[1])
    return (math.degrees(math.atan2(d[0], d[1])), math.degrees(math.atan2(d[2], ground)),
            math.sqrt(ground ** 2 + d[2] ** 2))


class Head:
    """A head with two eyes, an ear, a voice and a neck, at the playroom's door."""

    def __init__(self, ear: Ear, lexicon: Lexicon, *, neck: Neck | None = None,
                 eyes: Eyes | None = None, turn: str = "born") -> None:
        if turn not in TURNS:
            raise ValueError(f"the head turns one of {TURNS}")
        self.ear, self.lexicon = ear, lexicon
        self.neck, self.fields, self.turn = neck or Neck(), eyes or Eyes(), turn
        self.eyes = Things({"hue": (0.0, 1.0), "shape": [(0.0, 1.0)] * 3, "size": (0.0, 1.0),
                            "material": [(0.0, 1.0)] * 2, "direction": (-1.0, 1.0),
                            "elevation": (-1.0, 1.0), "distance": (0.0, 1.0),
                            "both": (0.0, 1.0)}, per=8)
        self.carer = carer_sense()
        self.proprio = Things({"yaw": (-1.0, 1.0), "pitch": (-1.0, 1.0)}, per=8)
        self.bearing_sense = Things({"direction": (-1.0, 1.0)}, per=8)
        self.hearing = "ear"
        self.senses = {"eyes": self.eyes.widths, "carer": self.carer.widths,
                       "neck": self.proprio.widths, "ear": ear.width,
                       "heard_from": self.bearing_sense.widths}
        self.slots = (len(self.neck.yaw), len(self.neck.pitch))
        self.space: Any = None  # the brain's map of things, when it has one
        self.yaw, self.pitch = 0.0, 0.0
        self.levels = (len(self.neck.yaw) // 2, len(self.neck.pitch) // 2)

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
            setattr(self, name, goal if abs(goal - now) <= step else now + math.copysign(step,
                                                                                       goal - now))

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
                "distance": [min(1.0, distance / 1.6)], "both": [1.0 if both else 0.0]}

    def observe(self, room: Room, act: Act, sound: np.ndarray | None
                ) -> tuple[dict[str, Any], int | None]:
        seen, best, nearest = [], None, (2, np.inf)
        for thing in room.things:
            place = self.seen_place(thing, act)
            one, both = self.sees(place)
            if not one:
                continue
            seen.append((thing, place, both))
            bearing, elevation, _ = azimuth(place)
            off = (0 if both else 1, math.hypot(_wrap(bearing - self.yaw), elevation - self.pitch))
            if off < nearest:
                best, nearest = (thing, place, both), off
        if self.space is not None:
            self.space.moment(seen=[(t.id, [float(p[0]), float(p[1])], {
                f: rows[0] for f, rows in self.eyes.rows(self.readings(t, p, b)).items()
                if f in ("hue", "shape", "size", "material")}) for t, p, b in seen],
                lit=self.lit)
        observation: dict[str, Any] = {}
        if best is not None:
            observation["eyes"] = self.eyes.rows(self.readings(*best))
        carer = self._carer(room, act)
        if carer:
            observation["carer"] = carer
        observation["neck"] = self.proprio.rows({"yaw": [self.yaw / 75.0],
                                                 "pitch": [self.pitch / 45.0]})
        if sound is not None:
            observation["ear"] = sound
            bearing = _wrap(azimuth(CARER)[0] - self.yaw)
            observation["heard_from"] = self.bearing_sense.rows({"direction": [bearing / 180.0]})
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
            hand = REST
        elif act.hand == "hold":
            hand = HELD_UP
        else:
            hand = CARER + 0.55 * (np.asarray(room.things[act.at].place) - CARER)
        bearing, elevation, _ = azimuth(hand)
        face_seen, _ = self.sees(CARER)
        pose = [1.0 if act.hand == p else 0.0 for p in POSES]
        if not face_seen:  # the caregiver out of view: its face and hand are not seen
            return {}
        return self.carer.rows({
            "turn": [turn], "tilt": [tilt], "contact": [1.0 if act.gaze == "child" else 0.0],
            "hand": [[_wrap(bearing - self.yaw) / 180.0, (elevation - self.pitch) / 90.0]],
            "pose": [pose]})

    # the ear and the voice, as the fixed head's

    def sound(self, says: tuple[str, ...], voice: int, rng: np.random.Generator) -> np.ndarray:
        return self.lexicon.take(list(says), voice, rng)

    def heard(self, code: np.ndarray) -> str | None:
        return self.lexicon.heard(code)

    def after(self, room: Room, action: list[int], focus: list[float] | None
              ) -> dict[str, Any]:
        """The neck moves for the moment: to the focus (born), as the brain's slots name, or
        not at all; returns where the head is."""
        if self.turn == "born" and focus is not None:
            self.move(self.toward(room, focus))
        elif self.turn == "slots" and action:
            self.move(action[:2])
        return {"yaw": self.yaw, "pitch": self.pitch, "levels": list(self.levels)}
