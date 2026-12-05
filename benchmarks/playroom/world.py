"""The playroom's room: a table and a floor with things, and what a body's eyes report of them.

**Things.** A thing has a kind, a colour, a shape (three readings: round, long, flat), a size, a
material and whether it can be eaten. ``KINDS`` gives each kind its shape, the colours it comes
in, its sizes, its materials, its category (``fruit``, ``toy``, ``food`` or ``home``) and whether
it is eaten. A thing in the room is one instance: a colour, a size and a material drawn from its
kind's, and a place.

**The room.** The child's head is at the origin, looking along +y, at the height ``HEAD``. The
table stands in front of it and the floor around it; the caregiver sits across the table. A step
adds things and takes none away (``Room.add``; there is no way to remove a thing): in the order
experiment of the earlier nursery the forgetting came from worlds that vanished (#39). Things
move (``Room.move``): the caregiver holds one up, puts it down, hands it over.

**What the eyes report.** Before the eye of #415 learns from pixels, a body's eyes report each
thing in view as readings (``eyes_sense``: hue, shape, size, material as hardness and sheen, and
its place from the head as a direction, an elevation and a distance), each a population of tuned
cells (``cadence.senses.Things``). The caregiver is seen through ``carer_sense``: where its face
turns and tilts in its own frame, whether it looks at the child, where its hand is and whether
the hand rests, points or holds. Where the caregiver's look lands is not reported: a brain learns
it from what happens where the caregiver looks.

Everything here is the world. Nothing in it is part of a brain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from cadence.senses import Things

COLOURS = {"red": 0.0, "yellow": 0.17, "green": 0.33, "blue": 0.62, "white": 0.85}
MATERIALS = {  # hardness, sheen
    "wood": (0.7, 0.2), "plastic": (0.6, 0.7), "metal": (1.0, 0.95), "cloth": (0.05, 0.05),
    "rubber": (0.35, 0.4), "china": (0.9, 0.8), "flesh": (0.25, 0.3), "crumb": (0.45, 0.1),
}
SIZES = {"small": (0.15, 0.4), "big": (0.6, 0.9)}  # the size readings each size word spans


@dataclass(frozen=True)
class Kind:
    shape: tuple[float, float, float]  # round, long, flat
    colours: tuple[str, ...]
    sizes: tuple[str, ...]
    materials: tuple[str, ...]
    category: str
    edible: bool


KINDS: dict[str, Kind] = {
    "apple": Kind((1.0, 0.1, 0.1), ("red", "green"), ("small", "big"), ("flesh",), "fruit", True),
    "banana": Kind((0.2, 1.0, 0.2), ("yellow", "green"), ("small", "big"), ("flesh",), "fruit",
                   True),
    "pear": Kind((0.8, 0.5, 0.1), ("green", "yellow"), ("small", "big"), ("flesh",), "fruit",
                 True),
    "cookie": Kind((0.7, 0.05, 1.0), ("yellow", "white"), ("small", "big"), ("crumb",), "food",
                   True),
    "ball": Kind((0.95, 0.05, 0.05), ("red", "blue"), ("small", "big"), ("rubber", "plastic"),
                 "toy", False),
    "block": Kind((0.1, 0.4, 0.5), ("yellow", "white", "red"), ("small", "big"),
                  ("wood", "plastic"), "toy", False),
    "duck": Kind((0.5, 0.6, 0.3), ("yellow", "white"), ("small", "big"), ("rubber", "plastic"),
                 "toy", False),
    "car": Kind((0.3, 0.7, 0.4), ("red", "blue", "green"), ("small", "big"), ("metal", "plastic"),
                "toy", False),
    "cup": Kind((0.6, 0.3, 0.2), ("white", "blue"), ("small", "big"), ("china", "plastic"),
                "home", False),
    "key": Kind((0.05, 0.8, 0.9), ("yellow", "blue"), ("small",), ("metal",), "home", False),
    "spoon": Kind((0.15, 0.9, 0.6), ("white", "blue"), ("small", "big"), ("metal", "wood"),
                  "home", False),
    "sock": Kind((0.2, 0.7, 0.8), ("red", "blue", "white"), ("small", "big"), ("cloth",), "home",
                 False),
}
CATEGORIES = ("fruit", "toy", "food", "home")
SHAPES = ("round", "long", "flat")

HEAD = np.array([0.0, 0.0, 0.7])  # the child's eyes: x across, y ahead, z up
CARER = np.array([0.0, 1.3, 0.85])  # the caregiver's eyes, across the table, facing the child
LOOK = (0.0, -0.25)  # where a head that does not turn looks: ahead, down at the table
HELD_UP = np.array([0.0, 0.45, 0.7 + 0.45 * math.tan(LOOK[1] * math.pi / 2)])  # on that line
TABLE = ((-0.6, 0.6), (0.35, 0.9), 0.45)  # x span, y span, the top's height
FLOOR = ((-1.0, 1.0), (0.25, 1.1), 0.0)
REACH = 1.6  # the farthest distance the eyes report, the edge of the distance cells


@dataclass(frozen=True)
class Thing:
    """One thing in the room: its kind, colour, size word, size reading, material, and place."""

    id: int
    kind: str
    colour: str
    size: str
    scale: float
    material: str
    place: tuple[float, float, float]

    @property
    def edible(self) -> bool:
        return KINDS[self.kind].edible

    @property
    def category(self) -> str:
        return KINDS[self.kind].category

    @property
    def shape(self) -> str:
        """The shape word: the largest of the kind's three shape readings."""
        return SHAPES[int(np.argmax(KINDS[self.kind].shape))]

    def facets(self) -> dict[str, Any]:
        """Every fact of the thing a sentence can be graded against."""
        return {"id": self.id, "kind": self.kind, "colour": self.colour, "size": self.size,
                "scale": self.scale, "material": self.material,
                "edible": self.edible, "category": self.category, "shape": self.shape,
                "place": list(self.place)}


def bearing(point: Any, head: Any = HEAD) -> tuple[float, float, float]:
    """A point's direction across (-1 far left to 1 far right), elevation (-1 down to 1 up) and
    distance (0 to 1 over ``REACH``) from a head looking along +y."""
    d = np.asarray(point, dtype=np.float64) - np.asarray(head, dtype=np.float64)
    ground = math.hypot(d[0], d[1])
    direction = math.atan2(d[0], d[1]) / math.pi
    elevation = math.atan2(d[2], ground) / (math.pi / 2)
    distance = min(1.0, math.sqrt(ground ** 2 + d[2] ** 2) / REACH)
    return direction, elevation, distance


def in_view(point: Any, look: tuple[float, float] = (0.0, 0.0), field: float = 0.45) -> bool:
    """Whether a point lies in the eyes' field around the look's direction and elevation."""
    direction, elevation, _ = bearing(point)
    return abs(direction - look[0]) <= field and abs(elevation - look[1]) <= field


def eyes_sense() -> Things:
    """The eyes' report of a thing: hue, shape, size, material and place from the head."""
    return Things({"hue": (0.0, 1.0), "shape": [(0.0, 1.0)] * 3, "size": (0.0, 1.0),
                   "material": [(0.0, 1.0)] * 2, "direction": (-1.0, 1.0),
                   "elevation": (-1.0, 1.0), "distance": (0.0, 1.0)}, per=8)


def carer_sense() -> Things:
    """The eyes' report of the caregiver: its face's turn and tilt in its own frame, eye contact,
    and its hand's place from the head and pose (rest, point, hold)."""
    return Things({"turn": (-1.0, 1.0), "tilt": (-1.0, 1.0), "contact": (0.0, 1.0),
                   "hand": [(-1.0, 1.0)] * 2, "pose": [(0.0, 1.0)] * 3}, per=8)


def readings(thing: Thing) -> dict[str, list]:
    """The eyes' readings of a thing, one row."""
    kind = KINDS[thing.kind]
    direction, elevation, distance = bearing(thing.place)
    return {"hue": [COLOURS[thing.colour]], "shape": [list(kind.shape)],
            "size": [thing.scale], "material": [list(MATERIALS[thing.material])],
            "direction": [direction], "elevation": [elevation], "distance": [distance]}


def face_turn(target: Any) -> tuple[float, float]:
    """The caregiver's face turned to a point, in its own frame: across (its left to its right,
    -1 to 1) and up or down. It faces the child, so its right is the child's left."""
    d = np.asarray(target, dtype=np.float64) - CARER
    across = math.atan2(-d[0], -d[1]) / math.pi
    tilt = math.atan2(d[2], math.hypot(d[0], d[1])) / (math.pi / 2)
    return across, tilt


class Room:
    """The table and the floor with their things. Things are added and moved, never removed."""

    def __init__(self) -> None:
        self.things: list[Thing] = []

    def add(self, rng: np.random.Generator, kind: str | None = None, *, colour: str | None = None,
            size: str | None = None, material: str | None = None, on: str = "table") -> Thing:
        """A new thing of ``kind`` (drawn where not given) at a free place on the table or the
        floor; its colour, size and material drawn from its kind's where not given."""
        kind = str(rng.choice(list(KINDS))) if kind is None else kind
        spec = KINDS[kind]
        colour = str(rng.choice(spec.colours)) if colour is None else colour
        size = str(rng.choice(spec.sizes)) if size is None else size
        material = str(rng.choice(spec.materials)) if material is None else material
        for name, value, allowed in (("colour", colour, spec.colours),
                                     ("size", size, spec.sizes),
                                     ("material", material, spec.materials)):
            if value not in allowed:
                raise ValueError(f"a {kind} has no {name} {value!r}: it comes in {allowed}")
        low, high = SIZES[size]
        thing = Thing(len(self.things), kind, colour, size, float(rng.uniform(low, high)),
                      material, self.free_place(rng, on))
        self.things.append(thing)
        return thing

    def free_place(self, rng: np.random.Generator, on: str = "table", apart: float = 0.18
                   ) -> tuple[float, float, float]:
        """A place on the table or the floor at least ``apart`` from every thing."""
        (x0, x1), (y0, y1), z = {"table": TABLE, "floor": FLOOR}[on]
        for _ in range(200):
            place = (float(rng.uniform(x0, x1)), float(rng.uniform(y0, y1)), float(z))
            if all(math.dist(place[:2], t.place[:2]) >= apart for t in self.things):
                return place
        raise RuntimeError(f"no free place on the {on}")

    def move(self, thing_id: int, place: Any) -> Thing:
        moved = replace(self.things[thing_id], place=tuple(float(v) for v in place))
        self.things[thing_id] = moved
        return moved

    def state(self) -> list[dict[str, Any]]:
        """The room's true state: every thing's facets."""
        return [t.facets() for t in self.things]

    @classmethod
    def restore(cls, state: list[dict[str, Any]]) -> Room:
        """The room a logged state describes."""
        room = cls()
        room.things = [Thing(f["id"], f["kind"], f["colour"], f["size"], float(f["scale"]),
                             f["material"], tuple(float(v) for v in f["place"])) for f in state]
        return room
