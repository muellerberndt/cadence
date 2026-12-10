"""The world and the teaching of the consolidation chambers (``recall_consolidation``, #420):
``hierarchy.py`` and ``shared.py`` read it.

The facts of the recall-strength chamber (a name of 6 of 32 cells and a value of 1 of 8, a context
cell lit). Eight name cells are rule cells; the other 24 are plain. A plain name is six plain
cells; a fresh fact is a plain name and a value drawn for it.

``teach`` gives a founder's brain (``recall_strength`` and ``recall_importance``, its reward steps
off and its position maps unpaid, ``keep.QUIET``) the chamber's lessons: a fresh fact is told,
up to five other facts follow, and the brain is taught to answer the fact's value from its name.
The last ``REHEARSED`` lessons are taught with ``learning_rehearsal=1``, so their rows are in the
reservoir a consolidation lesson's replay draws from. With ``live`` the brain is composed with
the arousal of the strength chamber's paid life (``need=0.2``, a youth of 300 moments).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import keep  # noqa: E402
from keep import ACTIVE, NAME, VALUES, WIDTH, moment  # noqa: E402

import cadence as cd  # noqa: E402

RULES = 8  # the first name cells: a ruled fact's value follows its one rule cell
REHEARSED = 600  # the last lessons of the teaching, whose rows the reservoir keeps
CAPACITY = 128
GAP = (4, 40)  # moments between a fact and its question
CONTEXT = 0  # every fact's context cell here: the kinds differ by use, not by a cell
PLAIN = np.arange(RULES, NAME)


def told(name: np.ndarray, value: int) -> np.ndarray:
    return moment(name, value, CONTEXT)


def plain(rng: np.random.Generator) -> np.ndarray:
    return np.sort(rng.choice(PLAIN, size=ACTIVE, replace=False))


def fresh(rng: np.random.Generator) -> tuple[np.ndarray, int]:
    return plain(rng), int(rng.integers(VALUES))


def teach(founder: int, lessons: int, *, live: bool = False, modules: int = 32,
          capacity: int = CAPACITY) -> cd.Brain:
    """The founder's brain after the chamber's lessons on facts told once."""
    options = {"recall_capacity": capacity, "recall_strength": True, "recall_importance": True,
               **keep.QUIET}
    if live:
        options["arousal"] = cd.ArousalConfig(need=0.2, youth=300)
    brain = cd.Brain.compose(WIDTH, VALUES, modules=(modules,), seed=founder, backend="cpu",
                             episodic=False, **options)
    rng = np.random.default_rng([founder, 420, 0])
    for _ in range(capacity):
        brain.act(told(*fresh(rng)), greedy=True)
    for lesson in range(lessons):
        if lesson == lessons - REHEARSED:  # from here the lessons' rows join the reservoir
            brain.retune(learning_rehearsal=1.0)
        name, value = fresh(rng)
        brain.act(told(name, value), greedy=True)
        for _ in range(int(rng.integers(0, 6))):
            brain.act(told(*fresh(rng)), greedy=True)
        brain.lesson(moment(name), [value])
        brain.act(moment(name), greedy=True)
    return brain
