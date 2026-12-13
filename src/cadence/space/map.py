"""A map of things: what is where, held in a sheet's own settled activity.

The map is one sheet of neurons, ``cells`` of a plane by ``units`` of a kind's code. A unit at a
cell is active where a thing whose kind's code holds that unit is at that cell. The sheet's
activity is the whole state: no list of things is given to the map and none is kept beside it.

- **Carry.** The potentials the sheet settled to are the next moment's drive onto the sheet's
  own neurons, one for one. A neuron under a drive and no synapse settles at that drive, so
  with no sensory information the activity stays exactly as it is, and a thing's last known
  place stays, for any number of moments. Nothing sets a gain or a height in the carry.
- **A thing enters when it is sensed.** A report is a kind and a place. It drives the four
  cells around the place on the units of the kind's code. Two things of one kind are two peaks
  on the same units.
- **Sight of an empty place.** A cell the camera sees is held at zero by the settle's mask (a
  multiplication in every sweep), unless a report writes the cell at this moment. ``empty``
  says what becomes of a thing whose place is seen empty with no report of its kind nearby:
  ``"near"`` drives it onto the cells out of sight around where it was held, ``"clear"`` leaves
  it known by its kind with no place, ``"keep"`` leaves it where it was.
- **Reading by settling, both ways.** For a kind as a cue the carried potentials drive the
  input region ``held``, which projects onto the sheet cell to cell. Each code unit's cells and
  one reference neuron form a pool of an apical compartment (``cadence.brain.Apical``), and
  the kind's code drives the references. A pool's gain is a multiplication by its reference,
  so a pool whose reference is silent passes nothing, and ``where`` (a neuron a cell) settles
  on the places of that kind. A place as a cue keeps the cells around it (the settle's mask on
  the rest) and ``what`` (a neuron a code unit) settles on the code of the thing there.
- **Time and doubt.** ``clock`` (a neuron a cell) carries its own potential and a bias of
  one, so it counts the moments since a sense last wrote its cell. ``doubt`` (a neuron a cell)
  carries a one where the cell holds a thing that was not seen to be there: the cells a thing
  is driven onto when its place is seen empty.

The map's graph has no taught synapse: it is wiring and carried activity. The program beside
it turns a report into the drive on four cells, passes the camera's seen cells as the mask,
carries the potentials forward, sets a question's cue and reads the peaks.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np

PASS = 2.0  # the efficacy that passes activity one for one: the inverse of the slope at rest
FORMAT = "cadence-space-map/1"
SENSES = ("seen", "heard", "felt")  # the senses a report comes by


def _in_order(products: np.ndarray) -> Any:
    """A sum over the first axis, entry after entry from zero: a product's sum as NumPy sums it
    without BLAS (under Pyodide) and as the compiled kernels sum it. NumPy's
    BLAS (Accelerate, OpenBLAS) sums in orders of its own, which part in the last bits, and a
    thing seen empty with a cell exactly two reaches from its middle is decided by them. A
    sum of no entries is zero, as the product's is."""
    if len(products) == 0:
        return np.zeros(np.shape(products)[1:])
    return np.cumsum(products, axis=0)[-1] + 0.0


def _length(offset: np.ndarray) -> float:
    """The length of a place's offset, its squares summed in order."""
    return float(np.sqrt(_in_order(np.asarray(offset) ** 2)))


def _whole(value: Any, many: int) -> int | None:
    """``value`` as one of ``many`` numbers from zero, or None where it names none: an integer
    in any NumPy form (a 0-d array, a device's scalar) or a float with no fraction names one; a
    boolean, a fraction, NaN, an infinity, a string and a number out of range name none."""
    held = np.asarray(value)
    if held.shape != () or held.dtype.kind not in "iuf" or (
            held.dtype.kind == "f" and not (np.isfinite(held) and held == np.floor(held))):
        return None
    number = int(held)
    return number if 0 <= number < many else None


def _flags(given: Any, count: int) -> np.ndarray:
    """What the camera says it sees, as ``count`` flags: booleans, or numbers that are each 0 or
    1. Any other value (NaN, a fraction, a number past one, a string) is refused."""
    held = np.asarray(given)
    if held.dtype.kind != "b" and (held.dtype.kind not in "iuf" or not np.isin(held, (0, 1)).all()):
        raise ValueError("the camera's sight (lit) is flags: booleans, or numbers that are each 0 "
                         "or 1")
    return held.astype(bool).reshape(count)


def sparse_codes(kinds: int, units: int, weight: int = 3, seed: int = 0) -> np.ndarray:
    """``kinds`` codes of ``weight`` units among ``units``, any two sharing one unit at most:
    ``(kinds, units)`` of zeros and ones."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 320, int(units)]))
    every = list(itertools.combinations(range(units), weight))
    chosen: list[tuple[int, ...]] = []
    used: set[tuple[int, int]] = set()
    for index in rng.permutation(len(every)):
        pairs = set(itertools.combinations(every[index], 2))
        if not pairs & used:
            chosen.append(every[index])
            used |= pairs
            if len(chosen) == kinds:
                break
    if len(chosen) < kinds:
        raise ValueError(f"{units} units hold {len(chosen)} codes of {weight} units that share "
                         f"one unit at most, not {kinds}: more units")
    out = np.zeros((kinds, units))
    for row, held in enumerate(chosen):
        out[row, list(held)] = 1.0
    return out


class Map:
    """What is where, over ``cells`` of a plane, for kinds given as codes of ``units`` units.

    ``plane`` is ``(x low, x high, y low, y high)`` in metres. A kind is a number: a row of
    ``codes``, given as an integer in any NumPy form or as a float with no fraction (a boolean,
    a fraction or a number past the rows is refused). Without ``kinds`` the codes are one unit
    a kind (``units`` kinds, one sheet a kind); with ``kinds`` above ``units`` each kind takes
    ``weight`` units and any two kinds share one unit at most; ``codes`` gives a table of the
    caller's own. ``level`` is the length a report's potentials are written at on each of its
    units.

    Settings of the rules, each stated with its reading in the guide: ``empty`` (above),
    ``reach`` (the width in metres of the peak a thing is driven by when its place is seen
    empty; cells farther than two reaches take none), ``step`` (a report within this distance
    of a piece of its kind's activity is that thing, seen again) and ``stride`` (a report of a
    kind with none of it within ``step``: the nearest piece of the kind within ``stride`` is
    that thing, moved unseen; with none, it is a new thing) and ``margin`` (a place a sense wrote
    the moment before counts as seen where the camera sees a place this near it).

    With ``values``, groups of what a thing is like (``{"colour": 6}``: a group's name and its
    count of values), each value is one more unit at every cell, after the kinds' units: the
    sheet is ``units`` plus every group's count wide (``width``). A report may name values
    (``(kind, place, {"colour": 2})``); they are written on the report's cells with its kind's
    weights, carried with the thing and moved with it, and ``values_at``,
    ``where_is_value`` and ``things`` read them. Which report is which thing is read on the
    kinds' units alone. A value is a number (a one on its unit) or a code: one amount in 0 to 1
    for each unit of its group, as a sense's tuned cells report a hue or a size. ``thing_at``
    reads one thing whole, its codes as they were reported and its place in the body's frame.

    With ``trace`` every settle begins with the sheet at rest, runs two sweeps and is kept
    by sweep in ``trajectory``: ``asked`` (``"moment"``, ``"where_is"`` or ``"what_is_at"``),
    ``sweeps`` (2) and every region's activity above rest by sweep: ``map`` and ``held``
    ``(sweeps + 1, cells x, cells y, width)``; ``where``, ``clock`` and ``doubt``
    ``(sweeps + 1, cells x, cells y)``; ``what``, ``reference`` and ``lost`` ``(sweeps + 1,
    width)``. Row 0 is the state the settle begins from, row 1 the sheet settled and row 2
    ``where`` and ``what`` settled on it. The moments a cell's clock counts are its potential
    (``Map.clock``), which its activity saturates over.

    ``moment`` takes one moment's reports and the cells in sight. ``where_is`` and
    ``what_is_at`` ask by settling, ``things`` reads the inventory off the map and ``reset``
    empties it. ``arrays`` is the carried state, ``save`` and ``load`` write and read it.

    With ``surprise`` (True, or the genes of ``cadence.surprise.Surprise`` by name) every moment
    measures how far it moved each thing from where the map carried it into the moment (its
    carried activity, or with physics that has learned the map's own ``forecast(1)``), in units
    of ``step``, a thing that appears or is gone moving 1 (``moves``), and ``surprise`` holds
    each cell's surprise against the cell's learned usual move: seen, heard and felt things on
    one sheet. A brain that holds the map (``Brain.space``) draws its focus from it; on its own,
    ``cadence.surprise.Orienting().attend(held.surprise.last[0], held.centers)``. The map's
    activity is the same with and without it."""

    def __init__(self, plane: tuple[float, float, float, float],
                 cells: tuple[int, int] = (32, 26), *, units: int = 16, kinds: int | None = None,
                 weight: int = 3, codes: np.ndarray | None = None, level: float = 0.02,
                 empty: str = "near", reach: float = 0.15, step: float = 0.15,
                 stride: float = 0.5, margin: float = 0.02, seed: int = 0,
                 values: dict[str, int] | None = None,
                 trace: bool = False, physics: Any = None, backend: Any = "cpu",
                 surprise: Any = None, read: str = "settled", overlap: float = 0.0):
        from ..brain import Apical
        from ..brain import Brain as Graph
        from ..connectome import Connectome
        from ..learning import learning_neuron_model

        x_low, x_high, y_low, y_high = (float(v) for v in plane)
        nx, ny = int(cells[0]), int(cells[1])
        if not (x_high > x_low and y_high > y_low) or min(nx, ny) < 3:
            raise ValueError("a map takes a plane with low below high and 3 cells or more an axis")
        if empty not in ("near", "clear", "keep"):
            raise ValueError("empty is 'near', 'clear' or 'keep'")
        if read not in ("settled", "sheet"):
            raise ValueError("read is 'settled' (where and what, as a question settled them) or "
                             "'sheet' (every unit's activity at every cell, at a sense's length)")
        overlap = float(overlap)
        if not np.isfinite(overlap) or overlap < 0 or (overlap and read != "sheet"):
            raise ValueError("overlap is the width in cells of the fields the sheet is read "
                             "through a second time: a finite number, 0 or more, with read='sheet'")
        if codes is not None:
            table = np.asarray(codes, dtype=np.float64)
            if table.ndim != 2 or not np.isin(table, (0.0, 1.0)).all() or not (
                    table.any(axis=1).all()):
                raise ValueError("codes is (kinds, units) of zeros and ones, a one in every row")
            units = table.shape[1]
        elif kinds is None or int(kinds) <= int(units):
            table = np.eye(int(units))[: int(units) if kinds is None else int(kinds)]
        else:
            table = sparse_codes(int(kinds), int(units), int(weight), seed)
        self.codes = table
        self.plane, self.cells, self.units = (x_low, x_high, y_low, y_high), (nx, ny), int(units)
        self.level, self.empty = float(level), empty
        self.reach, self.step, self.stride = float(reach), float(step), float(stride)
        self.margin = float(margin)
        self.settings = {"plane": list(self.plane), "cells": [nx, ny], "units": self.units,
                         "level": self.level, "empty": empty, "reach": self.reach,
                         "step": self.step, "stride": self.stride, "margin": self.margin}
        # what a brain that holds the map reads of it (``observation``); a map read as it was
        # before the choice keeps the record it had
        self.read, self.overlap = read, overlap
        if read != "settled":
            self.settings["read"] = read
        if overlap:
            self.settings["overlap"] = overlap
        # each group of values: its units on the sheet, after the kinds' units
        self.values: dict[str, slice] = {}
        for name, many in (values or {}).items():
            if not isinstance(name, str) or isinstance(many, bool) or int(many) != many or (
                    int(many) < 1):
                raise ValueError("values names each group with its count of values, 1 or more")
            start = self.units + sum(s.stop - s.start for s in self.values.values())
            self.values[name] = slice(start, start + int(many))
        if self.values:
            self.settings["values"] = {k: s.stop - s.start for k, s in self.values.items()}
        self._valued = np.arange(self.units, self.units + sum(
            s.stop - s.start for s in self.values.values()), dtype=np.intp)
        self.width = self.units + len(self._valued)  # the sheet's units a cell
        # learned physics on the map (off unless given): True, its settings, or a ``Physics``
        # (which several maps may share)
        self.physics: Any = None
        if physics is not None and physics is not False:
            from .physics import Physics

            self.physics = physics if isinstance(physics, Physics) else Physics(
                **({} if physics is True else dict(physics)))
            self.settings["physics"] = self.physics.settings()
        self.count = count = nx * ny
        d = self.width
        self._low = np.array([x_low, y_low])
        self.size = np.array([(x_high - x_low) / nx, (y_high - y_low) / ny])  # a cell, in metres
        xs = x_low + (np.arange(nx) + 0.5) * self.size[0]
        ys = y_low + (np.arange(ny) + 0.5) * self.size[1]
        self.centers = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
        # neurons, each region one run:
        # reference | held | map | where | what | clock | lost | doubt
        ends = np.cumsum([d, count * d, count * d, count, d, count, d, count])
        self._runs = {name: slice(int(a), int(b)) for name, a, b in zip(
            ("reference", "held", "map", "where", "what", "clock", "lost", "doubt"),
            np.concatenate([[0], ends[:-1]]), ends, strict=True)}
        self.neurons = n = int(ends[-1])
        held = np.arange(ends[0], ends[1], dtype=np.int64)
        sheet = held + count * d
        where = np.arange(ends[2], ends[3], dtype=np.int64)
        what = np.arange(ends[3], ends[4], dtype=np.int64)
        self.connectome = Connectome.from_synapses(
            n, label="map",
            pre=np.concatenate([held, sheet, sheet]),
            post=np.concatenate([sheet, np.repeat(where, d), np.tile(what, count)]),
            populations={name: list(range(run.start, run.stop))
                         for name, run in self._runs.items()})
        pools = np.full(n, -1, dtype=np.int64)
        pools[self._runs["reference"]] = np.arange(d)
        pools[self._runs["map"]] = np.tile(np.arange(d), count)
        bias = np.zeros(n)
        bias[self._runs["clock"]] = 1.0  # a moment a settle
        self._model = learning_neuron_model(dt=1.0)
        self.graph = Graph(
            self.connectome, self._model, efficacy=np.full(self.connectome.synapses, PASS),
            bias=bias, backend=backend, apical=Apical(
                np.isin(np.asarray(self.connectome.post), sheet), pools, fraction=self.level,
                floor=1e-6))
        # the same synapses without the compartment: a moment and a question by place use no
        # pool, and settle without one
        self._plain = Graph(self.connectome, self._model,
                            efficacy=np.full(self.connectome.synapses, PASS), bias=bias,
                            backend=backend)
        # surprise with a place (off unless given): True, or the genes of ``Surprise`` by name
        self.surprise: Any = None
        if surprise is not None and surprise is not False:
            from ..surprise import Surprise

            if surprise is not True and not isinstance(surprise, dict):
                raise ValueError("surprise is True or the genes of cadence.surprise.Surprise "
                                 "by name")
            self.surprise = Surprise(count, **({} if surprise is True else surprise))
            self.settings["surprise"] = self.surprise.settings()
        self._floor = 1e-3 * self.level  # activity under this is no thing
        self.trace = bool(trace)
        self.trajectory: dict[str, Any] = {}  # the latest settle by sweep, with ``trace``
        self.work = {"moments": 0, "questions": 0}
        self.reset()

    # -- the carried state

    def reset(self) -> None:
        """Empty the carried activity: the map then holds no thing. With surprise the latest
        reading is emptied with it; what each cell is used to is learned and stays."""
        if getattr(self, "surprise", None) is not None:
            self.surprise.reset()
        self.potential = np.zeros((self.count, self.width))  # the sheet's carried potentials
        self.clock = np.zeros(self.count)  # the moments since a sense wrote each cell
        self.lost = np.zeros(self.width)  # the code units of things known with no place
        self.doubt = np.zeros(self.count)  # one where a cell holds a thing not seen to be there
        self._sensed: list[tuple[int, str]] = []
        self.reading = np.zeros(self.count + self.width)  # ``where`` and ``what``, settled
        # what the camera saw around each report of the moment before
        self._views: list[tuple[np.ndarray, np.ndarray]] = []
        if getattr(self, "physics", None) is not None:
            from .physics import FIELDS

            # with physics: what the brain knows of each thing's motion, at the thing's cells
            # (one record a cell and unit of the carried sheet, whatever units it holds)
            self.motion = np.zeros(self.potential.shape + (FIELDS,))

    def arrays(self) -> dict[str, np.ndarray]:
        """The carried state of the sheet: the potentials of ``map``, ``clock``, ``lost`` and
        ``doubt``; with physics, ``motion``, each thing's motion record at its cells. ``parts``
        adds what the last moment's reports leave for the next (``sensed``, ``views_place``,
        ``views_seen``)."""
        out = {"potential": self.potential.copy(), "clock": self.clock.copy(),
               "lost": self.lost.copy(), "doubt": self.doubt.copy()}
        if self.physics is not None:
            out["motion"] = self.motion.copy()
        return out

    def parts(self) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """The map as a record (its settings) and arrays (its codes and carried state): what a
        map file and a brain that holds a map keep. Three arrays keep what a record alone
        loses: ``values_order``, the declared order of the values' fields as places among their
        sorted names (a brain writes its record with sorted keys); ``sensed``, each report of
        the last moment as its kind and the place of its sense in ``SENSES``; and
        ``views_place`` and ``views_seen``, what the camera saw around each, which the next
        moment judges a held place by. Each is written only when it holds something, so a map
        with nothing to keep saves as before."""
        record: dict[str, Any] = {"format": FORMAT, **self.settings}
        arrays = {"codes": self.codes, **self.arrays()}
        names = sorted(self.values or {})
        if list(self.values or {}) != names:  # a declared order a sorted record would lose
            arrays["values_order"] = np.array([names.index(n) for n in self.values],
                                              dtype=np.int64)
        if self._sensed:
            arrays["sensed"] = np.array([[int(kind), SENSES.index(sense)]
                                         for kind, sense in self._sensed], dtype=np.int64)
        if self._views:
            arrays["views_place"] = np.array([place for place, _ in self._views], dtype=np.float64)
            arrays["views_seen"] = np.array([seen for _, seen in self._views], dtype=np.float64)
        if self.physics is not None:  # its settings as they are now, and what it learned
            record["physics"] = self.physics.settings()
            arrays.update({f"physics/{k}": v for k, v in self.physics.arrays().items()})
        if self.surprise is not None:  # what each cell is used to, and the latest reading
            record["surprise"] = self.surprise.to_dict()
            arrays.update({f"surprise_{k}": v for k, v in self.surprise.arrays().items()})
        return record, arrays

    @classmethod
    def from_parts(cls, record: dict[str, Any], arrays: Any, **settings: Any) -> Map:
        """A map from ``parts``, with the state it carried."""
        told = dict(record)
        if told.pop("format", None) != FORMAT:
            raise ValueError(f"a map's record states {FORMAT!r}")
        if isinstance(told.get("values"), dict) and "values_order" in arrays:
            fields = sorted(told["values"])  # the fields in their declared order
            order = np.asarray(arrays["values_order"]).reshape(-1)
            if (order.dtype.kind not in "iu"
                    or sorted(order.tolist()) != list(range(len(fields)))):
                raise ValueError("the map's 'values_order' is no order of its values' fields")
            told["values"] = {fields[int(i)]: told["values"][fields[int(i)]] for i in order}
        told.update(settings)
        taught = told.get("physics")
        if isinstance(taught, dict) and "physics/stats" in arrays:
            from .physics import Physics

            told["physics"] = Physics(**taught, arrays={
                "stats": arrays["physics/stats"], "estimate": arrays["physics/estimate"]})
        surprised = told.get("surprise")
        if isinstance(surprised, dict):  # its genes build it; what it learned follows below
            from ..surprise import Surprise

            told["surprise"] = {k: v for k, v in surprised.items() if k in Surprise.GENES}
        out = cls(tuple(told.pop("plane")), tuple(told.pop("cells")),
                  codes=np.asarray(arrays["codes"], dtype=np.float64),
                  **{k: v for k, v in told.items() if k != "units"})
        names = ("potential", "clock", "lost", "doubt") + (
            ("motion",) if out.physics is not None and "motion" in arrays else ())
        for name in names:
            value = np.asarray(arrays[name], dtype=np.float64)
            if value.shape != getattr(out, name).shape:
                raise ValueError(f"the map's {name!r} does not fit its cells")
            setattr(out, name, value.copy())
        if out.surprise is not None and "surprise_usual" in arrays:
            from ..surprise import Surprise

            learned = Surprise.from_dict(
                {**out.surprise.settings(), "moments": dict(surprised or {}).get("moments", 0)},
                {k[len("surprise_"):]: v for k, v in arrays.items()
                 if k in ("surprise_usual", "surprise_last")})
            if learned.size != out.count or len(learned.last) != 1:
                raise ValueError("the map's 'surprise_usual' does not fit its cells")
            out.surprise = learned
        if "sensed" in arrays:
            sensed = np.asarray(arrays["sensed"])
            if (sensed.dtype.kind not in "iu" or sensed.ndim != 2 or sensed.shape[1] != 2
                    or not np.isin(sensed[:, 1], range(len(SENSES))).all()):
                raise ValueError("the map's 'sensed' is no list of kinds and senses")
            out._sensed = [(int(kind), SENSES[int(sense)]) for kind, sense in sensed]
        if ("views_place" in arrays) != ("views_seen" in arrays):
            raise ValueError("the map's 'views_place' and 'views_seen' come together")
        if "views_place" in arrays:
            places = np.asarray(arrays["views_place"], dtype=np.float64)
            seen = np.asarray(arrays["views_seen"], dtype=np.float64)
            looked = 81 if out.margin else 1  # the places the camera's judgment reads at once
            if (places.ndim != 2 or places.shape[1] != 2 or not np.isfinite(places).all()
                    or seen.shape != (len(places), looked)):
                raise ValueError("the map's 'views_seen' does not fit its 'views_place'")
            out._views = [(place.copy(), flags > 0.5) for place, flags in zip(places, seen,
                                                                               strict=True)]
        out.reading = out._read()
        return out

    def _read(self) -> np.ndarray:
        """``where`` and ``what`` as the carried state gives them: a settle on what the map
        holds, which changes nothing in it."""
        run = self._runs
        v = self._settle()
        return np.asarray(np.maximum(np.tanh(np.concatenate([v[run["where"]], v[run["what"]]])
                                             / 2.0), 0.0))

    def save(self, path: str | Path, *, card: dict[str, Any] | None = None) -> Path:
        """Write the map as a file: its settings, codes and carried state as arrays and one JSON
        record, with a checksum of every array and a ``card`` (what it was raised on and its
        readings). No pickled object is written. The file is written at ``path`` as given, and
        takes the place of a file there once it is complete: a save that fails leaves that file
        as it was."""
        from ..checkpoint import _replace
        from ..modules import _checksum

        path = Path(path)
        record, arrays = self.parts()
        stored = {k.replace("/", "_"): np.asarray(v) for k, v in arrays.items()}
        record["checksums"] = {k: _checksum(v) for k, v in sorted(stored.items())}
        record["card"] = dict(card or {})
        from .. import __version__

        record["library"] = __version__
        written: dict[str, Any] = {"record": np.array(json.dumps(record)), **stored}
        _replace(written, path)
        return path

    @classmethod
    def load(cls, path: str | Path, **settings: Any) -> Map:
        """A map from a file ``save`` wrote, with the state it carried. Nothing in the file is
        run: the archive is read without pickled objects, every array is checked against its
        checksum, and a file that fails is refused by what is wrong with it."""
        from ..modules import _checksum

        name = Path(path).name
        try:
            with np.load(Path(path), allow_pickle=False) as held:
                stored = {key: held[key] for key in held.files}
        except Exception:  # a text file, a pickled object, a broken archive: nothing of it is run
            raise ValueError(f"{name} is no map file: a map file is a NumPy archive of arrays "
                             "and one JSON record, with no pickled object") from None
        try:
            record = json.loads(str(stored.pop("record")))
        except (KeyError, json.JSONDecodeError):
            raise ValueError(f"{name} is no map file: it holds no record") from None
        if not isinstance(record, dict):
            raise ValueError(f"{name} is no map file: its record must be a JSON object")
        sums = record.pop("checksums", None)
        record.pop("card", None)
        record.pop("library", None)
        if not isinstance(sums, dict):
            raise ValueError(f"{name}: the map's record holds no checksums of its arrays")
        if set(sums) != set(stored):
            odd = sorted(set(sums) ^ set(stored))[0]
            raise ValueError(f"{name}: array {odd!r} is in the file or in the record alone")
        for key, value in stored.items():
            if _checksum(value) != sums[key]:
                raise ValueError(f"{name}: array {key!r} differs from its checksum")
        arrays = {key.replace("physics_", "physics/"): value for key, value in stored.items()}
        try:
            return cls.from_parts(record, arrays, **settings)
        except (IndexError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{name} is no map file this version reads: {error}") from None

    @staticmethod
    def card_of(path: str | Path) -> dict[str, Any]:
        """A map file's card and the library version that wrote it, read without loading it."""
        with np.load(Path(path), allow_pickle=False) as held:
            record = json.loads(str(held["record"]))
        return {**dict(record.get("card") or {}), "library": record.get("library")}

    def observation(self) -> np.ndarray:
        """What a brain that holds the map reads of it (``reads`` gives the parts and widths).

        With ``read="settled"``: the activity of ``where`` (one value a cell) and of ``what``
        (one a code unit) as the latest moment or question settled them, side by side,
        ``(cells + width,)``.

        With ``read="sheet"``: the sheet's carried activity, a picture of the plane for each
        unit (``(width, cells x, cells y)`` raveled), so which kind is where is read for every
        kind at once. A sense's gain is born with it: the picture is read at two over
        ``level``, the gain at which one thing whose code lights one unit (a kind of its own
        unit, no named value) reads at length one at a cell's middle, as a sense at unit
        length: within a ten-thousandth at the founder ``level``, shorter at a larger one (the
        activity is the potential's tanh). A thing whose code lights k units reads at about
        the root of k. With ``overlap`` each picture is read a second time through overlapping
        fields (a cell's activity spread over its neighbours by a bell of ``overlap`` cells), at
        the gain that reads the same thing at the same length through them."""
        if self.read == "settled":
            return self.reading.copy()
        pictures = self._activity().T.reshape(self.width, *self.cells) * (2.0 / self.level)
        parts = [pictures.ravel()]
        if self.overlap:
            along_x, along_y = (self._bell(n) for n in self.cells)
            spread = along_x @ pictures @ along_y.T  # along x, then along y, each unit's picture
            # one thing at a cell's middle, away from the edges, spreads to the bell's outer
            # product, whose length is the bell's squares summed
            parts.append(spread.ravel() / float(np.sum(self._bell(1, whole=True) ** 2)))
        return np.concatenate(parts)

    def reads(self) -> dict[str, int]:
        """The parts of ``observation``, each with its width, in order: ``where`` and ``what``
        with ``read="settled"``; ``sheet`` with ``read="sheet"``, and ``fields`` (the sheet
        through overlapping fields) with ``overlap``. A brain that holds the map reads them
        as the fields of its sense ``space``."""
        if self.read == "settled":
            return {"where": self.count, "what": self.width}
        out = {"sheet": self.width * self.count}
        if self.overlap:
            out["fields"] = self.width * self.count
        return out

    def _bell(self, n: int, whole: bool = False) -> np.ndarray:
        """The overlapping fields along an axis of ``n`` cells, ``(n, n)``: column b spreads
        cell b over its neighbours by a bell of ``overlap`` cells (to three of them), summing to
        one where no edge cuts it. ``whole``: the bell itself, uncut, ``(2 reach + 1,)``."""
        reach = int(np.ceil(3 * self.overlap))
        whole_bell = np.exp(-0.5 * (np.arange(-reach, reach + 1) / self.overlap) ** 2)
        whole_bell /= whole_bell.sum()
        if whole:
            return whole_bell
        offset = np.arange(n)[:, None] - np.arange(n)[None, :]
        out = np.zeros((n, n))
        near = np.abs(offset) <= reach
        out[near] = whole_bell[offset[near] + reach]
        return out

    # -- places as weights on cells

    def weights(self, point: np.ndarray) -> np.ndarray:
        """A place as weights on the four cells around it, ``(cells,)`` summing to one, whose
        mean is the place. A place beyond the outer cells' middles is read at them."""
        return self._spread(np.asarray(point, dtype=np.float64).reshape(1, 2), np.ones(1))

    def _pieces(self, active: np.ndarray) -> list[np.ndarray]:
        """The connected pieces of ``active`` cells (cells that touch, corners too), each as
        its cells' numbers."""
        nx, ny = self.cells
        from .. import compiled

        if compiled.available("_map_pieces"):  # the same pieces in the same order, compiled
            return compiled.map_pieces(active, nx, ny)
        left = set(np.flatnonzero(active).tolist())
        out: list[np.ndarray] = []
        while left:
            stack, piece = [left.pop()], []
            while stack:
                cell = stack.pop()
                piece.append(cell)
                i, j = divmod(cell, ny)
                for a in (i - 1, i, i + 1):
                    for b in (j - 1, j, j + 1):
                        other = a * ny + b
                        if 0 <= a < nx and 0 <= b < ny and other in left:
                            left.remove(other)
                            stack.append(other)
            out.append(np.array(sorted(piece), dtype=np.intp))
        return out

    def _around(self, piece: np.ndarray) -> np.ndarray:
        """A piece's cells and every cell that touches one of them."""
        nx, ny = self.cells
        i, j = np.divmod(piece, ny)
        a = (i[:, None] + np.array([-1, 0, 1])[None, :]).clip(0, nx - 1)
        b = (j[:, None] + np.array([-1, 0, 1])[None, :]).clip(0, ny - 1)
        return np.unique((a[:, :, None] * ny + b[:, None, :]).ravel()).astype(np.intp)

    def _activity(self) -> np.ndarray:
        """The sheet's carried activity above rest, ``(cells, units)``."""
        return np.asarray(np.maximum(np.tanh(self.potential / 2.0), 0.0))

    def _of_kind(self, kind: int, activity: np.ndarray) -> np.ndarray:
        """The activity of a kind's own units at every cell: the least of them, ``(cells,)``."""
        units = np.flatnonzero(self.codes[int(kind)])
        return np.asarray(activity[:, units].min(axis=1))

    def kind_of(self, code: np.ndarray) -> int | None:
        """The kind whose code a pattern over the units matches best, or None for no
        activity. A pattern over the sheet's ``width`` is read on the kinds' units."""
        held = np.asarray(code, dtype=np.float64).ravel()
        held = np.maximum((held[: self.units] if len(held) == self.width else held).reshape(
            self.units), 0.0)
        if not held.max() > 0:
            return None
        held = held / held.max()
        score = (_in_order((self.codes * held).T) - _in_order(((1.0 - self.codes) * held).T)
                 ) / self.codes.sum(axis=1)
        return int(np.argmax(score))

    # -- one moment

    def _settle(self, *, write: np.ndarray | None = None, carried: np.ndarray | None = None,
                clock: np.ndarray | None = None, fresh: np.ndarray | None = None,
                kept: np.ndarray | None = None, doubt: np.ndarray | None = None,
                sure: np.ndarray | None = None, cue: np.ndarray | None = None,
                asked: str = "moment") -> np.ndarray:
        """Settle the graph: every neuron's potential.

        Without ``cue`` the sheet's own neurons are driven by the potentials they carried
        (those ``carried`` keeps, flags ``(cells, units)``) and by ``write``; a unit that keeps
        nothing and is written nothing is held at zero by the settle's mask, and so is every
        cell ``kept`` (flags on cells) leaves out. With ``cue``, a kind's code, the carried
        potentials drive ``held`` in place of the sheet, the code drives the pools' references
        and the sheet settles on the pools the code opens. ``clock`` and ``doubt`` drive those
        regions in place of what they carried; ``fresh`` and ``sure`` (flags on cells) hold
        them at zero.

        The settle begins with every driven neuron at the potential its drive gives it and
        takes one sweep for ``where`` and ``what`` (two with a cue: the sheet, then the two
        regions that read it). With ``trace`` it begins with the sheet at rest and takes two
        sweeps, kept by sweep."""
        from ..brain import BrainState

        if not self.trace:  # the same settle in one compiled call, where the kernels run
            from .. import compiled

            graph = self.graph if cue is not None else self._plain
            if (compiled.available() and graph.backend == "cpu" and graph._solves_alone()
                    and graph._fused_blocks() is not None):
                runs = self.__dict__.get("_kernel_runs")
                if runs is None:
                    runs = self.__dict__["_kernel_runs"] = compiled.runs_of(self._runs)
                if runs is not None:
                    return compiled.map_settle(
                        graph, runs, self.potential, self.clock if clock is None else clock,
                        self.lost, self.doubt if doubt is None else doubt, write, carried,
                        fresh, kept, sure, cue, 2 if cue is not None else 1)
        run = self._runs
        drive = np.zeros((1, self.neurons))
        held = self.potential if carried is None else self.potential * carried
        mask = np.ones((1, self.neurons))
        if cue is not None:
            drive[0, run["reference"]] = cue
            drive[0, run["held"]] = held.ravel()
        else:
            drive[0, run["map"]] = (held if write is None else held + write).ravel()
            if carried is not None:
                alive = carried if write is None else carried | (write != 0)
                mask[0, run["map"]] = alive.ravel()
        if kept is not None:
            mask[0, run["map"]] *= np.repeat(kept, self.width)
        drive[0, run["clock"]] = self.clock if clock is None else clock
        drive[0, run["lost"]] = self.lost
        drive[0, run["doubt"]] = self.doubt if doubt is None else doubt
        if fresh is not None:
            mask[0, run["clock"]] = ~fresh
        if sure is not None:
            mask[0, run["doubt"]] = ~sure
        begun = drive.copy()
        begun[0, run["clock"]] += 1.0
        sweeps = 2 if cue is not None else 1
        if self.trace or cue is not None:
            begun[0, run["map"]] = 0.0  # the sheet at rest: the settle is watched from there
            sweeps = 2
        begun *= mask
        state = BrainState(v=begun, activation=self._model.activation(begun),
                           adaptation=np.zeros_like(begun), steps=0)
        first = np.maximum(np.asarray(state.activation)[0], 0.0)
        graph = self.graph if cue is not None else self._plain
        state = graph.settle_batch(drive, steps=sweeps, tolerance=None, mask=mask, state=state,
                                   trajectory=self.trace)
        if self.trace:  # the settle by sweep, for a reader who watches it
            rows = np.maximum(np.concatenate(
                [first[None], np.asarray(state.trajectory)[:, 0]], axis=0), 0.0)
            nx, ny = self.cells
            self.trajectory = {
                "asked": asked, "sweeps": sweeps,
                "map": rows[:, run["map"]].reshape(sweeps + 1, nx, ny, self.width),
                "held": rows[:, run["held"]].reshape(sweeps + 1, nx, ny, self.width),
                "where": rows[:, run["where"]].reshape(sweeps + 1, nx, ny),
                "what": rows[:, run["what"]].copy(),
                "reference": rows[:, run["reference"]].copy(),
                "clock": rows[:, run["clock"]].reshape(sweeps + 1, nx, ny),
                "doubt": rows[:, run["doubt"]].reshape(sweeps + 1, nx, ny),
                "lost": rows[:, run["lost"]].copy()}
        return np.asarray(np.asarray(state.v, dtype=np.float64)[0])

    def moment(self, seen: Any = (), heard: Any = (), felt: Any = (), lit: Any = None) -> None:
        """One moment. ``seen``, ``heard`` and ``felt`` hold this moment's reports by sense,
        each a kind and a place ``(kind, (x, y))``: what the camera sees, what a sound names
        and what the body's own readings name. ``lit`` says which cells the camera sees: flags
        ``(cells,)`` or a function of ``(points, 2)`` places that gives a flag a place; None
        where nothing says. A flag is a boolean or a number that is 0 or 1, and flags of any
        other value (NaN, a fraction, a string) are refused. A thing is seen empty where the
        camera sees its held place (the mean of its piece) and no report claims it: a function
        judges the place itself, flags the cell that holds it. A place a sense wrote the moment
        before is a report, as far off as the camera's error: it is seen empty where the camera
        sees around it, within ``margin``, everything it saw there the moment before, and
        something. A hand last seen at a shadow's edge may have been reported just past it, and
        the camera that did not move sees it empty; a camera turning away from a thing it
        reported sees less of what it saw around it, and the thing stays. Any other held place
        is seen empty where the camera sees all of it within ``margin``: the camera's error
        never decides it.

        A report writes its place on its kind's units, in place of what its cells carried, and
        the pieces of its kind's activity within ``step`` of it are that thing: they are
        cleared. With none there, the nearest piece of the kind within ``stride`` is the thing,
        moved unseen, and is cleared; with none, the report is a new thing. The pieces of the
        kind that lie on cells of doubt are cleared as well: a thing of the kind is found. A
        cell in sight loses what it carried. A piece seen empty with no report of its kind is
        treated as ``empty`` says."""
        # with surprise: the sheet the map carries into the moment, to measure the moment by
        told = [(sense, report) for sense, given in (("seen", seen), ("heard", heard),
                                                      ("felt", felt)) for report in given]
        reports = []
        for sense, (kind, point, *_) in told:
            number = _whole(kind, len(self.codes))
            if number is None:
                raise ValueError("a spatial report needs a kind of the map: a whole number from 0 "
                                 f"to {len(self.codes) - 1}")
            place = np.asarray(point, dtype=np.float64).reshape(2)
            if not np.isfinite(place).all():
                raise ValueError("a spatial report needs two finite coordinates")
            reports.append((number, place, sense))
        said = [self._said(report) for _, report in told]  # the values each report names
        sight = np.zeros(self.count, dtype=bool)
        if callable(lit):
            sight = _flags(lit(self.centers), self.count)
        elif lit is not None:
            sight = _flags(lit, self.count)
        looks = self._looks(lit, sight)
        expected = self._expected() if self.surprise is not None else None
        before = self.potential.copy()  # the map as the moment before left it
        sensed = self.clock < 0.5  # the cells a sense wrote the moment before
        activity = self._activity()
        carried = np.ones((self.count, self.width), dtype=bool)
        write = np.zeros((self.count, self.width))
        clock = self.clock.copy()
        fresh = np.zeros(self.count, dtype=bool)
        doubt = self.doubt.copy()
        lost = self.lost.copy()
        claimed = np.zeros((self.count, self.width), dtype=bool)
        physics = self.physics
        # with physics: each report's record, and the highest identity given so far
        lines: list[tuple[np.ndarray, np.ndarray, str]] = []
        if physics is not None:
            from .physics import IDENT

            self._identity = float(self.motion[:, :, IDENT].max())
        from .. import compiled

        compiled_reports = compiled.available("_map_report")
        for (kind, place, sense), named in zip(reports, said, strict=True):
            units = np.flatnonzero(self.codes[kind])
            took = compiled.map_report(self, kind, place, named, activity, claimed, write, fresh,
                                       lost) if compiled_reports else None
            if took is not None:  # its pieces, claims and writes in one compiled call
                if physics is not None:  # its line reads none of what the call writes
                    lines.append((units, self._line(units, took, place, sense), sense))
                continue
            apart = np.linalg.norm(self.centers - place, axis=1)
            pieces = self._pieces(np.asarray(self._of_kind(kind, activity) > self._floor))
            near = [p for p in pieces if apart[p].min() <= self.step]
            if not near:  # none of its kind here: the nearest piece within a stride moved unseen
                within = [p for p in pieces if apart[p].min() <= self.stride]
                near = [min(within, key=lambda p: float(apart[p].min()))] if within else []
            # a thing of the kind is sensed: the doubt about where one of it went is over
            doubtful = [p for p in pieces if self.doubt[p].mean() > 0.5]
            if physics is not None:
                # a thing the physics carries is its own thing: the report takes all of it
                # where it claims a piece of it, or where it claims nothing (a thing of the kind
                # come back where none was expected); another carried thing of the kind stays
                theirs = self._carried(int(units[0]))
                mine = np.unique(np.concatenate([theirs[p] for p in near]) if near else theirs)
                mine = mine[mine > 0]
                doubtful = [p for p in doubtful
                            if not theirs[p].any() or np.isin(theirs[p], mine).any()]
                claimed[np.ix_(np.flatnonzero(np.isin(theirs, mine)), units)] = True
            near += doubtful
            if physics is not None:  # the thing's motion record, carried on by this report
                lines.append((units, self._line(units, near, place, sense), sense))
            for piece in near:  # its cells, and around them those its kind alone holds
                around = self._around(piece)
                alone = around[(activity[around][:, units] > 0).any(axis=1)
                               & ~np.isin(around, self._other_kinds(kind, activity))]
                claimed[np.ix_(np.union1d(piece, alone), units)] = True
            weights = self.weights(place)
            cells = weights > 0
            claimed[np.ix_(np.flatnonzero(cells), units)] = True  # the report takes its cells
            write[:, units] += (self.level * weights / np.linalg.norm(weights))[:, None]
            if self.values:  # its values, named or carried from the thing it takes
                self._write_values(kind, near, weights, named, activity, claimed, write)
            fresh |= cells
            lost[units] = 0.0  # a thing of the kind with no place is found
        carried &= ~claimed
        held_by_physics = np.zeros((self.count, self.width), dtype=bool)
        pending: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        if physics is not None and physics.taught:  # things out of view that move
            held_by_physics = self._predict(activity, claimed, sight, lit, write, clock, doubt,
                                            lost, pending)
        # a thing whose held place the camera sees, with no report that claims it, is not there
        empty = np.zeros(self.count, dtype=bool)
        for kind in self._present(activity):
            units = np.flatnonzero(self.codes[kind])
            own = self._of_kind(kind, activity) * ~claimed[:, units].any(axis=1)
            own = own * ~held_by_physics[:, units].any(axis=1)
            for piece in self._pieces(np.asarray(own > self._floor)):
                at = _in_order(own[piece][:, None] * self.centers[piece]) / own[piece].sum()
                # a place a sense wrote the moment before is a report, as far off as the
                # camera's error: it is seen empty where the camera sees around it, within
                # ``margin``, all it saw there when it reported it (where the field moved off
                # it, the thing stays); any other held place where the camera sees all of it
                # within ``margin``
                if self.doubt[piece].mean() > 0.5 and self.empty == "near":
                    # a thing in doubt was placed out of sight once; sight only takes away the
                    # cells it sees, and with none left the thing is not known where
                    seen_here = piece[sight[piece]]
                    if len(seen_here):
                        carried[np.ix_(seen_here, units)] = False
                        self._lift(kind, seen_here, activity, carried)
                        empty[seen_here] = True
                        if len(seen_here) == len(piece) and not (
                                own[~sight] > self._floor).any():
                            lost[units] = 1.0
                    continue
                views = [(p, f) for p, f in self._views if _length(p - at) <= self.step]
                if sensed[piece].any() and views:
                    place, then = min(views, key=lambda v: _length(v[0] - at))
                    now = looks(place, self.margin)
                    seen_empty = bool(now.any()) and not (then & ~now).any()
                else:  # a held place: the camera sees all of it, as far as its own error
                    seen_empty = bool(looks(at, self.margin).all())
                seen_empty = seen_empty and self.empty != "keep"
                if not seen_empty:
                    continue  # the thing stays where the map held it
                carried[np.ix_(piece, units)] = False
                moved = self._lift(kind, piece, activity, carried)  # its values go with it
                empty[piece] = True
                if self.empty == "near":
                    apart = np.linalg.norm(self.centers - at, axis=1)
                    wide = np.exp(-0.5 * (apart / self.reach) ** 2) * (
                        ~sight & (apart <= 2.0 * self.reach))
                    if wide.any():  # onto the cells out of sight around where it was held
                        length = _length(before[piece][:, units].max(axis=1))
                        write[:, units] += (length * wide / _length(wide))[:, None]
                        write[:, self._valued] += (length * wide / _length(wide)
                                                   )[:, None] * moved[None, :]
                        clock = np.where(wide > 0, float(self.clock[piece].max()), clock)
                        doubt = np.where(wide > 0, 1.0, doubt)
                        continue
                lost[units] = 1.0  # known by its kind, with no place
        self.lost = lost
        # a cell a sense writes, or one seen empty, holds no doubt
        sure = fresh | claimed.any(axis=1) | empty | (sight & ~(activity > self._floor).any(axis=1))
        v = self._settle(write=write if write.any() else None, carried=carried, clock=clock,
                         fresh=fresh, doubt=doubt, sure=sure)
        run = self._runs
        self.potential = v[run["map"]].reshape(self.count, self.width).copy()
        self.clock = v[run["clock"]].copy()
        self.lost = v[run["lost"]].copy()
        self.doubt = v[run["doubt"]].copy()
        self.reading = np.maximum(np.tanh(np.concatenate([v[run["where"]], v[run["what"]]])
                                          / 2.0), 0.0)
        if physics is not None:
            self._carry_records(claimed, reports, lines, pending)
        if expected is not None:
            self.surprise.observe(self.moves(expected))
        self._sensed = [(kind, sense) for kind, _, sense in reports]
        # what the camera saw around each report, for the next moment's judgment
        self._views = [(place, looks(place, self.margin)) for _, place, _ in reports]
        self.work["moments"] += 1

    # -- learned physics: things out of view that move (``cadence.space.physics``)

    _GRID = np.linspace(-2.5, 2.5, 7)
    _OFFSETS = np.stack(np.meshgrid(_GRID, _GRID, indexing="ij"), axis=-1).reshape(-1, 2)
    _DENSITY = np.exp(-0.5 * (_OFFSETS**2).sum(axis=1)) / np.exp(-0.5 * (_OFFSETS**2).sum(
        axis=1)).sum()

    def _inside(self) -> tuple[np.ndarray, np.ndarray]:
        """The plane's corners less the camera's error: a thing does not leave the plane."""
        high = self._low + np.array(self.cells) * self.size
        return self._low + self.margin, high - self.margin

    def _spread(self, points: np.ndarray, masses: np.ndarray) -> np.ndarray:
        """Places with masses as weights on cells, each as ``weights`` gives it: ``(cells,)``."""
        nx, ny = self.cells
        at = np.clip((points - self._low) / self.size - 0.5, 0.0, [nx - 1.0, ny - 1.0])
        ix = np.minimum(at[:, 0].astype(np.intp), nx - 2)
        iy = np.minimum(at[:, 1].astype(np.intp), ny - 2)
        ax, ay = at[:, 0] - ix, at[:, 1] - iy
        cell = ix * ny + iy
        return np.bincount(
            np.concatenate([cell, cell + ny, cell + 1, cell + ny + 1]),
            np.concatenate([masses * (1 - ax) * (1 - ay), masses * ax * (1 - ay),
                            masses * (1 - ax) * ay, masses * ax * ay]),
            minlength=self.count)

    def _points(self, mean: np.ndarray, var: float) -> tuple[np.ndarray, np.ndarray]:
        """A bump's places and their shares: a grid of 7 by 7 places over 2.5 standard
        deviations, or its middle alone where it has no width."""
        sd = float(np.sqrt(max(var, 0.0)))
        if sd < 1e-4:
            return np.asarray(mean, dtype=np.float64).reshape(1, 2), np.ones(1)
        return np.asarray(mean, dtype=np.float64)[None] + sd * self._OFFSETS, self._DENSITY

    def _bump(self, mean: np.ndarray, var: float, mass: float) -> np.ndarray:
        """A bump of ``mass`` around ``mean`` with variance ``var`` an axis, on cells."""
        if not mass > 0:
            return np.zeros(self.count)
        points, shares = self._points(mean, var)
        return self._spread(points, mass * shares)

    def _sees(self, lit: Any, sight: np.ndarray, points: np.ndarray) -> np.ndarray:
        """Whether the camera sees each of ``points``: by ``lit`` where it is a function of
        places, by the flag of the cell that holds a place where it flags cells; nothing where
        nothing says."""
        if callable(lit):
            return _flags(lit(points), len(points))
        if lit is None:
            return np.zeros(len(points), dtype=bool)
        nx, ny = self.cells
        i = np.clip(np.floor((points - self._low) / self.size).astype(np.intp), 0,
                    [nx - 1, ny - 1])
        return np.asarray(sight[i[:, 0] * ny + i[:, 1]])

    def _trim(self, mass: float, mean: np.ndarray, var: float, dark: np.ndarray
              ) -> tuple[float, np.ndarray, float, bool]:
        """Sight takes the share of a bump it sees (``dark``: whether the camera does not see
        each of the bump's places, ``_points``); the bump is centred on what is left, no wider
        than it was. Gives its mass, middle and variance, and whether sight took any."""
        if not mass > 0:
            return 0.0, mean, var, False
        points, shares = self._points(mean, var)
        share = float(_in_order(shares * dark))
        if share <= 0.0:
            return 0.0, mean, var, True
        if share >= 1.0:
            return mass, mean, var, False
        kept = shares * dark / share
        middle = _in_order(kept[:, None] * points)
        spread = float(_in_order(((points - middle) ** 2).sum(axis=1) * kept)) / 2.0
        return mass * share, middle, min(var, spread), True

    def _carried(self, unit: int) -> np.ndarray:
        """The identity of the thing the physics carries out of view at each cell, on one
        unit; 0 where it carries none: ``(cells,)``."""
        from .physics import HIDDEN, IDENT

        records = self.motion[:, unit]
        return np.asarray(np.where(records[:, HIDDEN] > 0, records[:, IDENT], 0.0))

    def _line(self, units: np.ndarray, near: list[np.ndarray], place: np.ndarray, sense: str
              ) -> np.ndarray:
        """The motion record a report carries on: the record of the thing its claimed pieces
        hold (the one whose line runs through the most reports), or a new one with an identity
        of its own. The camera's report continues the line (``Physics.see``); a place another
        sense names carries the thing's identity on and no line."""
        from .physics import COUNT, FIELDS, IDENT

        record = None
        if near:
            cells = np.unique(np.concatenate(near))
            held = cells[self.motion[cells, units[0], IDENT] > 0]
            if len(held):
                records = self.motion[held, units[0]]
                record = records[int(np.lexsort((self.potential[held, units[0]],
                                                 records[:, COUNT]))[-1])]
        ident = 0.0
        if record is None:  # a thing first sensed: the next identity
            self._identity += 1.0
            ident = self._identity
        if sense != "seen":
            named = np.zeros(FIELDS)
            named[IDENT] = ident if record is None else record[IDENT]
            return named
        return np.asarray(self.physics.see(record, place, ident, self._inside()))

    def _predict(self, activity: np.ndarray, claimed: np.ndarray, sight: np.ndarray, lit: Any,
                 write: np.ndarray, clock: np.ndarray, doubt: np.ndarray, lost: np.ndarray,
                 pending: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
                 ) -> np.ndarray:
        """Things out of view that move, one moment on, as the physics predicts and sight
        allows (``cadence.space.physics``). A thing the camera reported the moment before and
        no sense reports now goes out of view: where its line more likely says it moves, the
        share that moves becomes the core and the rest stays where it was; where it more likely
        rests, the map holds it by its own rules. The thing's whole pattern over its units
        moves with it. Sight takes away what it sees unless ``empty`` is ``"keep"``. A part
        under a thousandth of the thing comes to rest, and a thing all at rest is the map's to
        hold. Gives the cells and units the physics holds, flags ``(cells, units)``; the drive
        goes into ``write``, the clock, doubt and lost into their arrays, and each thing's
        record into ``pending``."""
        from .physics import CORE, COUNT, ERROR, EST, HIDDEN, IDENT, TAIL, VEL

        ph = self.physics
        held = np.zeros((self.count, self.width), dtype=bool)
        idents = self.motion[:, :, IDENT]
        alive = self.potential > 0
        lo, hi = self._inside()
        for ident in np.unique(idents[(idents > 0) & alive]):
            mine = (idents == ident) & alive
            units = np.flatnonzero(mine.any(axis=0))
            cells = np.flatnonzero(mine.any(axis=1))
            if claimed[np.ix_(cells, units)].any():
                continue  # a report took it this moment
            records = self.motion[cells, units[0]]  # the one whose line runs through the most
            rec = records[int(np.lexsort((self.potential[cells, units[0]],
                                          records[:, COUNT]))[-1])].copy()
            k = int(rec[HIDDEN])
            if k < 0:
                continue  # at rest out of view: the map holds it
            field_units = np.where(mine[:, units], self.potential[:, units], 0.0)
            field = field_units.sum(axis=1)
            whole = float(field.sum())
            profile = field_units.sum(axis=0) / whole
            cm, tm = rec[CORE + 7], rec[TAIL + 3]
            if k == 0:  # it goes out of view now
                share = ph.moving(rec[VEL], int(rec[COUNT]), float(rec[ERROR][2])) if (
                    self.clock[cells] < 0.5).any() else 0.0
                if share < 0.5:  # its line more likely says it rests: the map holds it
                    rec[HIDDEN] = -1.0
                    pending.append((cells, cells, units, rec))
                    continue
                px, pxv, pv = rec[ERROR]  # the line's own error as it went out of view
                rec[CORE:CORE + 8] = [*rec[EST], *rec[VEL], px, pxv, pv, share * whole]
                trail = (1.0 - share) * field
                cm = share * whole
            else:
                spread = rec[CORE + 4] + 2 * k * rec[CORE + 5] + k * k * rec[CORE + 6]
                trail = field - self._bump(rec[CORE:CORE + 2], spread, cm) - self._bump(
                    rec[TAIL:TAIL + 2], rec[TAIL + 2], tm)
                trail = np.maximum(trail, 0.0)
            k += 1
            cx, cv = rec[CORE:CORE + 2].copy(), rec[CORE + 2:CORE + 4].copy()
            px, pxv, pv = float(rec[CORE + 4]), float(rec[CORE + 5]), float(rec[CORE + 6])
            tx, tvar = rec[TAIL:TAIL + 2].copy(), float(rec[TAIL + 2])
            speed = _length(cv)
            u = cv / speed if speed > 0 else np.zeros(2)
            if tm > 0:  # the tail: a share comes to rest, it goes ahead and widens
                trail = trail + self._bump(tx, tvar, ph.rest * tm)
                tm *= 1.0 - ph.rest
                tx = np.clip(tx + ph.ahead * speed * u, lo, hi)
                tvar = (np.sqrt(tvar) + ph.aside * speed) ** 2
            if cm > 0:  # the core: a share comes to rest, a share leaves its line, it moves on
                was = px + 2 * (k - 1) * pxv + (k - 1) ** 2 * pv
                trail = trail + self._bump(cx, was, ph.rest * cm)
                leave = ph.leave * cm
                if leave > 0:
                    total = tm + leave
                    middle = (tm * tx + leave * cx) / total
                    tvar = (tm * (tvar + float(((tx - middle) ** 2).sum()) / 2.0)
                            + leave * (was + float(((cx - middle) ** 2).sum()) / 2.0)) / total
                    tx, tm = middle, total
                cm *= 1.0 - ph.rest - ph.leave
                ahead = cx + cv
                if ((ahead < lo) | (ahead > hi)).any():  # the plane's edge: it rests there
                    trail = trail + self._bump(cx, was, cm)
                    cm = 0.0
                cx = ahead
            var = px + 2 * k * pxv + k * k * pv
            if self.empty != "keep":  # sight: the trail's cells it sees, the share of each bump
                trail = trail * ~sight
                core_at = self._points(cx, var)[0] if cm > 0 else np.zeros((0, 2))
                tail_at = self._points(tx, tvar)[0] if tm > 0 else np.zeros((0, 2))
                dark = ~self._sees(lit, sight, np.concatenate([core_at, tail_at]))  # one look
                cm, cx, var2, cut = self._trim(cm, cx, var, dark[:len(core_at)])
                if cut and var2 < var:  # what sight left is narrower: the line's place is surer
                    px = max(var2 - 2 * k * pxv - k * k * pv, 0.0)
                tm, tx, tvar, _ = self._trim(tm, tx, tvar, dark[len(core_at):])
            left = float(trail.sum()) + cm + tm
            if not left > 1e-12 and k == 1:
                # reported the moment before, and sight finds no part of it now: the map's own
                # rule for a place seen empty decides (``empty``)
                rec[CORE:TAIL + 4] = 0.0
                rec[HIDDEN] = -1.0
                pending.append((cells, cells, units, rec))
                continue
            held[np.ix_(cells, units)] = True
            others = np.asarray((np.delete(activity, units, axis=1) > self._floor).any(axis=1))
            if not left > 1e-12:  # sight took all of it: known by its kind, with no place
                lost[units] = 1.0
                write[np.ix_(cells, units)] -= field_units[cells]
                doubt[cells[~others[cells]]] = 0.0
                pending.append((cells, np.zeros(0, dtype=np.intp), units, rec))
                continue
            scale = whole / left  # the parts keep their sum
            trail, cm, tm = trail * scale, cm * scale, tm * scale
            if cm < 1e-3 * whole:  # a part under a thousandth of the thing: it has come to rest
                trail, cm = trail + self._bump(cx, px + 2 * k * pxv + k * k * pv, cm), 0.0
            if tm < 1e-3 * whole:
                trail, tm = trail + self._bump(tx, tvar, tm), 0.0
            new = trail + self._bump(cx, px + 2 * k * pxv + k * k * pv, cm) + self._bump(
                tx, tvar, tm)
            now = np.flatnonzero(new > self._floor * whole)
            new = np.where(np.isin(np.arange(self.count), now), new, 0.0)
            write[:, units] += new[:, None] * profile[None] - field_units
            # the doubt and the clock of its cells, where no other thing holds them
            gone = np.setdiff1d(cells, now)
            doubt[gone[~others[gone]]] = 0.0
            doubt[now[~others[now]]] = 1.0
            clock[now[~others[now]]] = float(k - 1)  # the clock's bias counts this moment
            held[np.ix_(now, units)] = True
            rec[HIDDEN] = float(k) if cm + tm > 0 else -1.0  # all at rest: the map holds it
            rec[CORE:CORE + 8] = [*cx, *cv, px, pxv, pv, cm]
            rec[TAIL:TAIL + 4] = [*tx, tvar, tm]
            pending.append((cells, now, units, rec))
        return held

    def _carry_records(self, claimed: np.ndarray, reports: list[Any],
                       lines: list[tuple[np.ndarray, np.ndarray, str]],
                       pending: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
                       ) -> None:
        """The motion records follow their things: a report's record at its cells (the
        camera's over another sense's where both name a thing), a thing out of view's record at
        the cells it holds now; a record lives only where its thing does."""
        from .physics import IDENT

        held = self.motion[:, :, IDENT] > 0  # the records there are
        self.motion[claimed & held] = 0.0
        for old, now, units, rec in pending:
            self.motion[np.ix_(old, units)] = 0.0
            self.motion[np.ix_(now, units)] = rec
        extra = np.arange(self.units, self.potential.shape[1])  # units beyond the kinds' codes
        for seen in (False, True):
            for (_, place, _), (units, rec, sense) in zip(reports, lines, strict=True):
                if (sense == "seen") == seen:
                    cells = np.flatnonzero(self.weights(place) > 0)
                    # the record goes with every unit the report's thing holds there, so all of
                    # its pattern (its values too) moves with it
                    if len(extra):
                        held = np.asarray(
                            (self.potential[np.ix_(cells, extra)] > 0).any(axis=0))
                        units = np.concatenate([units, extra[held]])
                    self.motion[np.ix_(cells, units)] = rec
        self.motion[(self.motion[:, :, IDENT] > 0) & (self.potential <= 0)] = 0.0
    # -- values carried with a thing (``values``)

    def _said(self, report: Any) -> dict[str, np.ndarray]:
        """The values a report names, each as amounts on its group's units, from its third
        part, or none: a value's number is a one on its unit, a code is its own amounts."""
        if len(report) < 3:
            return {}
        if not self.values:
            raise ValueError("a report is a kind and a place; values take a map with values=")
        out: dict[str, np.ndarray] = {}
        for group, value in dict(report[2] or {}).items():
            many = self.values[group].stop - self.values[group].start if (
                group in self.values) else 0
            if np.ndim(value) == 0:
                if not 0 <= int(value) < many:
                    raise ValueError(f"no value {value!r} of a group {group!r} on this map")
                amounts = np.zeros(many)
                amounts[int(value)] = 1.0
            else:
                amounts = np.asarray(value, dtype=np.float64)
                if not many or amounts.shape != (many,) or not np.isfinite(amounts).all() or (
                        amounts.min() < 0.0 or amounts.max() > 1.0):
                    raise ValueError(f"a code of a group {group!r} on this map is {many} "
                                     "amounts in 0 to 1, one for each of its units")
            out[group] = amounts
        return out

    def _values_of(self, cells: np.ndarray, activity: np.ndarray) -> np.ndarray:
        """The value units ``cells`` hold: in each group, the unit of most activity over them,
        where it is above the floor."""
        out = []
        for units in self.values.values():
            summed = activity[np.asarray(cells, dtype=np.intp)][:, units].sum(axis=0)
            if len(summed) and summed.max() > self._floor:
                out.append(units.start + int(np.argmax(summed)))
        return np.asarray(out, dtype=np.intp)

    def _amounts_of(self, kind: int, cells: np.ndarray, activity: np.ndarray) -> np.ndarray:
        """What a thing of ``kind`` on ``cells`` holds on every value unit, as amounts of its
        kind's own activity there, ``(value units,)``: a one for a value written with the
        thing, a code as it was reported, zero for a group it holds nothing of."""
        cells = np.asarray(cells, dtype=np.intp)
        held = np.column_stack([self._of_kind(kind, activity)[cells],
                                activity[cells][:, self._valued]]).sum(axis=0)
        if not held[0] > self._floor:
            return np.zeros(len(self._valued))
        return np.asarray(np.clip(held[1:] / held[0], 0.0, 1.0))

    def _write_values(self, kind: int, near: list[np.ndarray], weights: np.ndarray,
                      named: dict[str, np.ndarray], activity: np.ndarray, claimed: np.ndarray,
                      write: np.ndarray) -> None:
        """A report's values on its cells, at its kind's weights: those it names, and for a
        group it names none, what the pieces it takes held. The value units of its cells
        and of those pieces (where no other kind is) are claimed: the value replaces theirs."""
        from .. import compiled

        if (compiled.available("_map_write_values") and claimed.flags.c_contiguous
                and write.flags.c_contiguous and write.dtype == np.float64):
            compiled.map_write_values(self, kind, near, weights, named, activity, claimed, write)
            return  # the same claims and writes, compiled
        units = np.flatnonzero(self.codes[kind])
        taken = [np.union1d(piece, around[(activity[around][:, units] > 0).any(axis=1)])
                 for piece in near for around in [self._around(piece)]]
        cells = np.flatnonzero(weights > 0)
        held = np.setdiff1d(np.concatenate([cells, *taken]),
                            self._other_kinds(kind, activity)).astype(np.intp)
        amounts = self._amounts_of(kind, np.concatenate(taken), activity) if taken else (
            np.zeros(len(self._valued)))
        for group, code in named.items():
            run = self.values[group]
            amounts[run.start - self.units:run.stop - self.units] = code
        claimed[np.ix_(np.union1d(held, cells), self._valued)] = True
        if amounts.any():
            write[:, self._valued] += (self.level * weights / np.linalg.norm(weights)
                                       )[:, None] * amounts[None, :]

    def _lift(self, kind: int, cells: np.ndarray, activity: np.ndarray,
              carried: np.ndarray) -> np.ndarray:
        """A thing's values leave ``cells`` with it (where no other kind is): the amounts it
        held there on every value unit, which go wherever its kind's units go."""
        if not self.values:
            return np.zeros(0)
        moved = self._amounts_of(kind, cells, activity)
        off = np.setdiff1d(cells, self._other_kinds(kind, activity)).astype(np.intp)
        carried[np.ix_(off, self._valued)] = False
        return moved

    def _cue(self, code: np.ndarray) -> np.ndarray:
        """A code over the kinds' units as a drive on every pool's reference."""
        if not self.values:
            return code
        out = np.zeros(self.width)
        out[: len(code)] = code
        return out

    def _looks(self, lit: Any, sight: np.ndarray) -> Any:
        """What the camera sees of a place: whether it sees the place, or with a distance which
        of the 81 places on a grid of that half-width around it it sees. ``lit`` judges a
        place where it is a function of places; with flags on cells, the flag of the cell that
        holds it; nothing is seen where nothing says. Flags judge a place by its
        cell's middle, so a thing just outside the field whose cell's middle is inside it reads
        as seen: give a function where the field's edge crosses cells."""
        nx, ny = self.cells
        grid = np.linspace(-1.0, 1.0, 9)
        around = np.stack(np.meshgrid(grid, grid, indexing="ij"), axis=-1).reshape(-1, 2)

        def seen(at: np.ndarray, within: float = 0.0) -> np.ndarray:
            points = np.asarray(at, dtype=np.float64)[None] + (
                within * around if within else np.zeros((1, 2)))
            return self._sees(lit, sight, points)

        return seen

    def _other_kinds(self, kind: int, activity: np.ndarray) -> np.ndarray:
        """The cells where a kind other than ``kind`` holds a thing."""
        others = np.zeros(self.count, dtype=bool)
        for other in self._present(activity):
            if other != kind:
                others |= self._of_kind(other, activity) > self._floor
        return np.flatnonzero(others)

    def _present(self, activity: np.ndarray) -> list[int]:
        """The kinds whose every code unit holds activity somewhere."""
        held = np.asarray((activity > self._floor).any(axis=0))[: self.units]
        return [kind for kind in range(len(self.codes)) if held[self.codes[kind] > 0].all()]

    # -- questions, answered by settling

    def where_is(self, kind: int) -> np.ndarray:
        """Where the things of a kind are, ``(things, 2)``: the kind's code drives the pools'
        references, so the sheet settles on that kind's units alone. For a code of one unit
        ``where`` then holds the kind's places. For a code of several units a place is a cell
        where every one of them is active, and the least of them is read there. Each connected
        piece is one place, the mean of its activity."""
        code = self.codes[int(kind)]
        v = self._settle(cue=self._cue(code), asked="where_is")
        self.work["questions"] += 1
        if code.sum() == 1:
            found = np.maximum(np.tanh(v[self._runs["where"]] / 2.0), 0.0)
        else:
            settled = v[self._runs["map"]].reshape(self.count, self.width)
            found = self._of_kind(int(kind), np.maximum(np.tanh(settled / 2.0), 0.0))
        return np.array([(found[p] @ self.centers[p]) / found[p].sum()
                         for p in self._pieces(found > self._floor)]).reshape(-1, 2)

    def what_is_at(self, place: np.ndarray | None, within: float | None = None, *,
                   cells: np.ndarray | None = None) -> int | None:
        """What is at a place: the settle keeps the sheet's cells ``within`` metres of it (a
        cell and a half unless given), or the cells ``cells`` flags, and holds the others at
        zero, ``what`` settles on the code there, and the kind whose code it matches is the
        answer; None where those cells hold no thing."""
        code = self._what(place, within, cells)
        kinds = code[: self.units]
        return self.kind_of(kinds) if kinds.max() > self._floor else None

    def _what(self, place: np.ndarray | None, within: float | None,
              cells: np.ndarray | None) -> np.ndarray:
        """``what`` settled on the cells a question keeps, ``(width,)``."""
        if cells is not None:
            near = np.asarray(cells, dtype=bool).reshape(self.count)
        else:
            reach = 1.5 * float(self.size.max()) if within is None else float(within)
            near = np.linalg.norm(self.centers - np.asarray(place, dtype=np.float64),
                                  axis=1) <= reach
        v = self._settle(kept=near, asked="what_is_at")
        self.work["questions"] += 1
        return np.asarray(np.maximum(np.tanh(v[self._runs["what"]] / 2.0), 0.0))

    def values_at(self, place: np.ndarray | None, within: float | None = None, *,
                  cells: np.ndarray | None = None) -> dict[str, int | None]:
        """What the thing at a place is like, ``{group: value}``: the settle of
        ``what_is_at``, ``what`` read on each group's units; None for a group whose units
        hold nothing there."""
        code = self._what(place, within, cells)
        return {group: (int(np.argmax(code[units])) if code[units].max() > self._floor
                        else None) for group, units in self.values.items()}

    def thing_at(self, place: np.ndarray | None, within: float | None = None, *,
                 cells: np.ndarray | None = None, body: Any = (0.0, 0.0),
                 heading: float = 0.0) -> dict[str, Any] | None:
        """The one thing at a place, read whole for a brain that attends it: the settle of
        ``what_is_at`` on the cells ``within`` metres of the place (or the cells ``cells``
        flags), ``what`` read on every unit and ``where`` on the cells kept. The answer holds
        ``kind``; ``values``, each group's amounts on its units as shares of the kind's own
        activity (a value written with the thing reads one on its unit, a code reads as it was
        reported); ``place``, the mean of ``where``; and that place in the body's frame:
        ``bearing``, the angle in radians from ``heading`` (where a body at ``body`` points),
        positive to the left, and ``distance`` in metres. None where the cells hold no thing.
        Cells that hold two things read both together: keep ``within`` under what lies between
        them."""
        if cells is not None:
            near = np.asarray(cells, dtype=bool).reshape(self.count)
        else:
            reach = 1.5 * float(self.size.max()) if within is None else float(within)
            near = np.linalg.norm(self.centers - np.asarray(place, dtype=np.float64),
                                  axis=1) <= reach
        v = self._settle(kept=near, asked="what_is_at")
        self.work["questions"] += 1
        run = self._runs
        what = np.asarray(np.maximum(np.tanh(v[run["what"]] / 2.0), 0.0))
        where = np.asarray(np.maximum(np.tanh(v[run["where"]] / 2.0), 0.0))
        if not what[: self.units].max() > self._floor:
            return None
        kind = self.kind_of(what[: self.units])
        assert kind is not None
        own = float(what[np.flatnonzero(self.codes[kind])].min())
        at = _in_order(where[:, None] * self.centers) / where.sum()
        offset = at - np.asarray(body, dtype=np.float64).reshape(2)
        bearing = float(np.angle(np.exp(1j * (np.arctan2(offset[1], offset[0]) - heading))))
        return {"kind": kind,
                "values": {group: np.asarray(np.clip(what[units] / own, 0.0, 1.0))
                           for group, units in self.values.items()},
                "place": at, "bearing": bearing, "distance": _length(offset)}

    def where_is_value(self, group: str, value: int) -> np.ndarray:
        """Where the things with a value are, ``(things, 2)`` (``"what is red?"``): the value's
        unit drives its pool's reference, the sheet settles on that unit alone and ``where``
        holds its places, each connected piece one place."""
        units = self.values[group]
        if not 0 <= int(value) < units.stop - units.start:
            raise ValueError(f"no value {value!r} of a group {group!r} on this map")
        cue = np.zeros(self.width)
        cue[units.start + int(value)] = 1.0
        v = self._settle(cue=cue, asked="where_is")
        self.work["questions"] += 1
        found = np.maximum(np.tanh(v[self._runs["where"]] / 2.0), 0.0)
        return np.array([(found[p] @ self.centers[p]) / found[p].sum()
                         for p in self._pieces(found > self._floor)]).reshape(-1, 2)

    # -- the inventory, read off the map

    def things(self) -> list[dict[str, Any]]:
        """Every thing the map holds, read off its carried activity: ``kind``, ``place`` (the
        mean of its activity), ``cells`` (its cells, numbers into ``centers``), ``pieces``
        (the cells by connected piece), ``since`` (the moments since a sense wrote it) and
        ``state``: ``"seen"``, ``"heard"`` or ``"felt"`` at the moment a sense wrote it,
        ``"held"`` at its last known place, ``"near"`` on the cells out of sight around where it
        was seen to be missing; with ``values``, ``values`` (``{group: value}``, None for a
        group its cells hold none of). A thing in doubt that lies in several pieces, sensed
        last at one moment, is one entry with every piece. A kind known with no place is
        listed with ``place`` None and ``"not known where"``. With physics, a thing out of
        view of which half or more moves is ``"moving"`` and its entry holds
        ``velocity``, metres a moment."""
        activity = self._activity()
        out: list[dict[str, Any]] = []
        for kind in range(len(self.codes)):
            own = self._of_kind(kind, activity)
            groups: dict[int, list[np.ndarray]] = {}
            for piece in self._pieces(np.asarray(own > self._floor)):
                since = int(round(float(self.clock[piece[int(np.argmax(own[piece]))]])))
                groups.setdefault(since, []).append(piece)
            for since, pieces in groups.items():
                cells = np.concatenate(pieces)
                doubt = bool(self.doubt[cells].mean() > 0.5)
                # the pieces a thing in doubt left, sensed last at one moment, are one thing;
                # things at rest are a thing a piece
                for group in ([pieces] if doubt else [[p] for p in pieces]):
                    held = np.concatenate(group)
                    state = "near" if doubt else "held"
                    velocity = self._moving(kind, held)
                    if velocity is not None:
                        state = "moving"
                    if since == 0:
                        state = next((sense for k, sense in self._sensed if k == kind), "seen")
                    entry = {"kind": kind, "place": _in_order(own[held][:, None]
                                                              * self.centers[held])
                             / own[held].sum(), "cells": held, "pieces": group, "since": since,
                             "state": state}
                    if velocity is not None:
                        entry["velocity"] = velocity
                    if self.values:  # what it is like, read on its cells
                        found = self._values_of(held, activity)
                        entry["values"] = {name: next((int(u) - units.start for u in found
                                                       if units.start <= u < units.stop), None)
                                           for name, units in self.values.items()}
                    out.append(entry)
            if self.lost[np.flatnonzero(self.codes[kind])].min() > 0.5 and not (
                    own > self._floor).any():
                out.append({"kind": kind, "place": None, "cells": np.zeros(0, dtype=np.intp),
                            "pieces": [], "since": None, "state": "not known where",
                            **({"values": dict.fromkeys(self.values)} if self.values else {})})
        return out

    def _moving(self, kind: int, cells: np.ndarray) -> np.ndarray | None:
        """With physics: the velocity of a thing out of view of which half or more moves (the
        mean over its core and its tail, metres a moment); None for any other thing."""
        if self.physics is None:
            return None
        from .physics import CORE, TAIL

        units = np.flatnonzero(self.codes[int(kind)])
        carried = np.flatnonzero(self._carried(int(units[0]))[cells] > 0)
        if not len(carried):
            return None
        record = self.motion[cells[carried[0]], units[0]]
        core, tail = float(record[CORE + 7]), float(record[TAIL + 3])
        whole = float(np.maximum(self.potential[np.ix_(cells, units)], 0.0).sum())
        if core + tail < 0.5 * whole:
            return None
        return np.array(record[CORE + 2:CORE + 4] * (core + self.physics.ahead * tail)
                        / (core + tail))

    def forecast(self, moments: int = 1) -> Map:
        """With physics: the map ``moments`` moments on as its physics predicts, with nothing
        seen, as a copy (read it with ``where_is``, ``area``, ``things``). The map itself is
        left as it is and the physics learns nothing from a forecast: it is no experience."""
        import copy

        if self.physics is None:
            raise ValueError("a forecast is read with physics: Map(..., physics=True)")
        ahead = copy.copy(self)
        ahead.surprise = None  # a forecast is no experience: it surprises and teaches no cell
        for name in ("potential", "clock", "lost", "doubt", "reading", "motion"):
            setattr(ahead, name, getattr(self, name).copy())
        ahead._sensed, ahead._views = list(self._sensed), list(self._views)
        ahead.trajectory, ahead.work, ahead.trace = {}, dict(self.work), False
        learning = self.physics.learning
        self.physics.learning = False
        try:
            for _ in range(int(moments)):
                ahead.moment()
        finally:
            self.physics.learning = learning
        return ahead

    def area(self, kind: int, rate: float = 0.9) -> np.ndarray:
        """The smallest set of cells that holds ``rate`` of a kind's activity, as flags
        ``(cells,)``: where the things of that kind are, at that rate. No cell for a kind the
        map does not hold."""
        own = self._of_kind(int(kind), self._activity())
        out = np.zeros(self.count, dtype=bool)
        if not own.sum() > 0:
            return out
        order = np.argsort(-own)
        need = int(np.searchsorted(np.cumsum(own[order]), rate * own.sum())) + 1
        out[order[:need]] = True
        return out

    def sheet(self, kind: int | None = None) -> np.ndarray:
        """The map's activity as a picture ``(cells x, cells y)``: of one kind, or of every
        unit summed."""
        activity = self._activity()
        held = activity.sum(axis=1) if kind is None else self._of_kind(int(kind), activity)
        return np.asarray(held.reshape(self.cells))

    # -- surprise with a place (``cadence.surprise``)

    def _expected(self) -> np.ndarray:
        """The sheet the map carries into the next moment: its carried potentials, or with
        physics that has learned from lessons the potentials of ``forecast(1)``."""
        if self.physics is None or not self.physics.taught:
            return np.asarray(self.potential.copy())
        return np.asarray(self.forecast(1).potential)

    def moves(self, expected: np.ndarray) -> np.ndarray:
        """How far the moment moved each thing from the sheet ``expected`` (the potentials the
        map carried into it), in units of ``step``, on the cells of the thing before and after
        ``(cells,)``: a thing of a kind is the nearest piece of that kind's activity within
        ``stride``, and its move the distance between the middles of its activity; a thing that
        appears or is gone moves 1."""
        from .. import compiled

        if (compiled.available("_map_moves") and self.codes.shape[1] <= self.width
                and np.shape(expected) == self.potential.shape):
            return compiled.map_moves(self, expected)  # the same moves, compiled
        out = np.zeros(self.count)
        after = self._activity()
        before = np.maximum(np.tanh(np.asarray(expected, dtype=np.float64) / 2.0), 0.0)
        for kind in sorted(set(self._present(after)) | set(self._present(before))):
            pieces = []
            for held in (after, before):
                own = self._of_kind(kind, held)
                pieces.append([(p, (own[p] @ self.centers[p]) / own[p].sum())
                               for p in self._pieces(np.asarray(own > self._floor))])
            free = list(range(len(pieces[1])))
            for cells, at in pieces[0]:
                gaps = [float(np.linalg.norm(at - pieces[1][j][1])) for j in free]
                if gaps and min(gaps) <= self.stride:
                    j = free.pop(int(np.argmin(gaps)))
                    cells = np.union1d(cells, pieces[1][j][0])
                    moved = min(gaps) / self.step
                else:
                    moved = 1.0  # it appears
                out[cells] = np.maximum(out[cells], moved)
            for j in free:  # it is gone
                out[pieces[1][j][0]] = np.maximum(out[pieces[1][j][0]], 1.0)
        return out


class Sense:
    """A sense's projection onto a map's cells: a reading that names a place, settled into it.

    The reading (a sound's direction and distance, the arm's joint readings) lights a sheet of
    tuned inputs, one unit a combination of the readings' tuned values, and every unit projects
    onto ``cells``, one neuron a cell of the map. The settled activity of ``cells`` is the place
    the reading names, read as the mean within a cell and a half of its peak. The synapses
    start at zero and are taught by the library's free and nudged phases with a quadratic
    nudge, at the moments a thing is heard or felt while the camera sees it: the target is the
    seen place as weights on its four cells. ``Map.moment(heard=...)`` and ``felt=`` take the
    place ``named`` gives.

    ``ranges`` holds each reading's ``(low, high)`` and ``per`` the tuned inputs of each;
    ``rate`` is the share of a lesson's error one lesson closes."""

    def __init__(self, held: Map, ranges: Any, per: Any, *, rate: float = 0.3,
                 efficacy: np.ndarray | None = None, backend: Any = "cpu"):
        from ..brain import Brain as Graph
        from ..connectome import Connectome
        from ..learning import learning_neuron_model
        from ..tuning import PopulationCode

        self.map, self.rate = held, float(rate)
        self.ranges = [(float(a), float(b)) for a, b in ranges]
        self.per = [int(n) for n in per]
        if len(self.ranges) != len(self.per) or not self.per or min(self.per) < 2:
            raise ValueError("a sense takes a (low, high) range and 2 tuned inputs or more a "
                             "reading")
        self._codes = [PopulationCode([r], per=n)
                       for r, n in zip(self.ranges, self.per, strict=True)]
        self.units = units = int(np.prod(self.per))
        count = held.count
        self.neurons = units + count
        self.connectome = Connectome.from_synapses(
            self.neurons, label="sense", pre=np.repeat(np.arange(units), count),
            post=np.tile(units + np.arange(count), units),
            populations={"sheet": list(range(units)), "cells": list(range(units, self.neurons))})
        self._model = learning_neuron_model(dt=1.0)
        start = np.zeros(self.connectome.synapses) if efficacy is None else np.asarray(
            efficacy, dtype=np.float64).reshape(self.connectome.synapses)
        self.graph = Graph(self.connectome, self._model, efficacy=start, backend=backend)
        self._learner: Any = None
        self.lessons = 0

    def code(self, readings: np.ndarray) -> np.ndarray:
        """``(rows, readings)`` readings as the sheet's drive ``(rows, units)``: each unit the
        product of its tuned inputs' responses."""
        given = np.asarray(readings, dtype=np.float64).reshape(-1, len(self.per))
        out = np.ones((len(given), 1))
        for k, tuned in enumerate(self._codes):
            out = (out[:, :, None] * tuned(given[:, k : k + 1])[:, None, :]).reshape(len(given), -1)
        return out

    def named(self, reading: np.ndarray) -> np.ndarray | None:
        """The place a reading names: ``cells`` settled on the sheet, read as the mean within
        a cell and a half of the most active cell; None where no cell is above rest."""
        drive = np.zeros((1, self.neurons))
        drive[0, : self.units] = self.code(reading)[0]
        state = self._learner.free(drive) if self._learner is not None else (
            self.graph.settle_batch(drive, steps=2, tolerance=None))
        found = np.maximum(np.asarray(state.activation)[0, self.units :], 0.0)
        if not found.max() > 1e-6:
            return None
        centers = self.map.centers
        near = np.linalg.norm(centers - centers[int(found.argmax())], axis=1) <= (
            1.5 * float(self.map.size.max()))
        return np.asarray((found * near) @ centers / (found * near).sum())

    def teach(self, readings: np.ndarray, places: np.ndarray) -> float:
        """Lessons: ``(rows, readings)`` readings taken while the camera saw the thing at
        ``(rows, 2)`` places. Gives the mean distance between the free answer and the target,
        as a share of the target."""
        import dataclasses

        from ..learning import Learner, LearnerConfig

        code = self.code(readings)
        at = np.asarray(places, dtype=np.float64).reshape(len(code), 2)
        drive = np.zeros((len(code), self.neurons))
        drive[:, : self.units] = code
        target = np.zeros_like(drive)
        for row, place in enumerate(at):
            weights = self.map.weights(place)
            target[row, self.units :] = 0.5 * weights / np.linalg.norm(weights)
        if self._learner is None:
            self._learner = Learner(
                self.graph, list(range(self.units, self.neurons)),
                LearnerConfig(nudge="quadratic", beta=0.1, eta=1.0, eta_bias=0.0, free_steps=2,
                              nudged_steps=4, tolerance=None),
                reciprocal=False, plastic_neurons=np.zeros(self.neurons, dtype=bool))
        learner = self._learner
        lit = np.tanh(code / 2.0)
        # a synapse steps by its batch-mean contrast. The step that closes ``rate`` of the
        # batch's error: the rows' summed activity over the sheet squared, a row
        shared = float((lit.sum(axis=0) ** 2).sum()) / len(code)
        learner.config = dataclasses.replace(
            learner.config, eta=self.rate / (0.25 * max(shared, 1e-12)))
        free = learner.free(drive)
        plus = learner.nudged(drive, free, target)
        minus = learner.nudged(drive, free, target, sign=-1.0)
        learner.update(free, plus, minus)
        self.graph = learner.brain
        self.lessons += len(code)
        answer = np.asarray(free.activation)[:, self.units :]
        wanted = target[:, self.units :]
        return float(np.abs(answer - wanted).sum() / np.abs(wanted).sum())

    def arrays(self) -> dict[str, np.ndarray]:
        """What a file keeps of a sense: its taught efficacies."""
        return {"efficacy": np.asarray(self.graph.efficacy, dtype=np.float32).copy()}


__all__ = ["FORMAT", "PASS", "Map", "Sense", "sparse_codes"]
