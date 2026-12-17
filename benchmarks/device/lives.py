"""Seconds per life: many continuing lives of one topology, four ways.

A life is ``Brain.compose(35, 18, seed=k)``, the chamber's default brain, stepping ``--moments``
moments of ``step`` on observations and rewards of its own. ``--composition lives`` composes it
with ``episodic=False``, the default composition without the store; ``--composition plain`` with
``recall=False`` as well; ``--composition default`` holds the store (``episodic=True``), with
``--fade`` its ``memory_fade`` and with ``--maturity`` each life's maturity. ``--teach N`` gives
every N-th moment a teacher's label. ``--live`` composes each life with arousal (``arousal=True``,
its youth ``--youth`` moments) and runs ``live`` in place of ``step``: each life's own rewards and
episode ends (one moment in ``--ends``), calm and aroused moments mixing once its youth is over.
Four ways to run ``--lives`` of them (``streams`` holds no ``--live``, which follows one stream a
brain):

* ``serial``: one process steps every life in turn on ``--backend``; each life is its own brain.
* ``pool``: ``--workers`` processes on the CPU, one thread each, each stepping its share of the
  lives in turn; each life is its own brain.
* ``streams``: one brain on ``--backend`` steps every life as one of its streams, in one call per
  moment. Its streams share the brain's parameters and learning, so this is one brain's lives, a
  bound on what a batch of independent lives in one call could reach on that device, and not
  independent lives.
* ``lives``: ``cadence.Lives`` on ``--backend``, every life a brain of its own with its own
  parameters, one call per moment for all of them (``--composition lives`` or ``plain``).

Each reading states the seconds to build the lives and the seconds per life and moment of the
stepping that follows (after ``--warm`` moments of each life)::

    python benchmarks/device/lives.py --ways serial pool --lives 12 128 --workers 8
    python benchmarks/device/lives.py --ways streams --backend mlx --lives 12 128
    python benchmarks/device/lives.py --ways streams serial --backend torch:cuda --lives 12 128
    python benchmarks/device/lives.py --composition lives --ways lives streams pool \
        --backend torch:cuda --lives 12 128
    python benchmarks/device/lives.py --composition lives --live --ways lives pool \
        --backend torch:cuda --lives 12 128 1024

This is a benchmark of a source checkout: ``PYTHONPATH=src`` from the repository's root.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ledger import _place, _sync, environment  # noqa: E402

import cadence as cd  # noqa: E402

INPUTS, MOTOR = 35, 18
COMPOSITION: dict[str, object] = {}  # ``--composition``: lives episodic=False; plain no recall
TEACH = 0  # every ``TEACH``-th moment a teacher's label, 0 none
LIVE: dict[str, float] = {}  # ``--live``: {"ends": share of moments that end an episode}


def _world(seed: int, rows: int, moments: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Every moment's observations and the rewards of the moment before, for ``rows`` lives."""
    rng = np.random.default_rng(seed)
    xs = [rng.random((rows, INPUTS)) * (rng.random((rows, INPUTS)) < 0.3) for _ in range(moments)]
    rs = [(rng.random(rows) < 0.3).astype(float) for _ in range(moments)]
    return xs, rs


def _ends(seed: int, rows: int, moments: int) -> list[np.ndarray]:
    """Every moment's episode ends of the moment before, for ``rows`` lives (``--live``)."""
    rng = np.random.default_rng(seed + 7)
    return [rng.random(rows) < LIVE.get("ends", 0.0) for _ in range(moments)]


def _teacher(t: int, rows: int) -> np.ndarray | None:
    """The teacher's labels of moment ``t``, a function of the moment alone; None between."""
    if not TEACH or t % TEACH:
        return None
    return np.asarray((np.arange(rows) * 7 + t) % MOTOR)


def _compose(seed: int, backend: str) -> cd.Brain:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cd.Brain.compose(INPUTS, MOTOR, seed=seed, **_place(backend), **COMPOSITION)


def _live(brain: cd.Brain, xs: list[np.ndarray], rs: list[np.ndarray], first: int, last: int,
          row: slice, ds: list[np.ndarray] | None = None) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for t in range(first, last):
            if ds is not None:  # ``--live``: each life's own outcomes and ends
                outcome = {"reward": rs[t][row], "done": ds[t][row]} if t else {}
                brain.live(xs[t][row], **outcome)
                continue
            teacher = _teacher(t, len(xs[t]))
            taught = {} if teacher is None else {"teacher": teacher[row]}
            if t:
                brain.step(xs[t][row], reward=rs[t][row], **taught)
            else:
                brain.step(xs[t][row], **taught)


def _share(
    lives: list[int], backend: str, moments: int, warm: int,
    composition: dict[str, Any] | None = None, teach: int | None = None,
    live: dict[str, float] | None = None,
) -> tuple[float, float]:
    """A worker's lives, in turn: seconds to build them and seconds of their measured moments."""
    global TEACH
    if composition is not None:
        COMPOSITION.update(composition)
    if teach is not None:
        TEACH = teach
    if live is not None:
        LIVE.update(live)
    start = time.perf_counter()
    brains = [_compose(k, backend) for k in lives]
    built = time.perf_counter() - start
    worlds = [_world(1000 + k, 1, moments + warm) for k in lives]
    ends = [_ends(1000 + k, 1, moments + warm) if LIVE else None for k in lives]
    for brain, (xs, rs), ds in zip(brains, worlds, ends, strict=True):
        _live(brain, xs, rs, 0, warm, slice(None), ds)
        _sync(brain)
    start = time.perf_counter()
    for brain, (xs, rs), ds in zip(brains, worlds, ends, strict=True):
        _live(brain, xs, rs, warm, warm + moments, slice(None), ds)
    for brain in brains:
        _sync(brain)
    return built, time.perf_counter() - start


def _ready(barrier: Any) -> None:
    """Hold a worker until every worker has started and imported this module."""
    barrier.wait()


def serial(lives: int, backend: str, moments: int, warm: int) -> dict[str, Any]:
    built, stepped = _share(list(range(lives)), backend, moments, warm)
    return {"built": built, "per_life_moment": stepped / (lives * moments)}


def pool(lives: int, workers: int, moments: int, warm: int) -> dict[str, Any]:
    shares = [list(range(lives))[w::workers] for w in range(workers)]
    shares = [s for s in shares if s]
    thread_names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS")
    previous = {name: os.environ.get(name) for name in thread_names}
    # Fresh workers read their own caps at import without inheriting a running Numba pool.
    try:
        os.environ.update(dict.fromkeys(thread_names, "1"))
        spawn = get_context("spawn")
        with (spawn.Manager() as manager,
              ProcessPoolExecutor(len(shares), mp_context=spawn) as executor):
            ready = manager.Barrier(len(shares), timeout=600)
            list(executor.map(_ready, [ready] * len(shares)))  # every worker starts, then the clock
            start = time.perf_counter()
            results = list(executor.map(_share, shares, ["cpu"] * len(shares),
                                        [moments] * len(shares), [warm] * len(shares),
                                        [dict(COMPOSITION)] * len(shares), [TEACH] * len(shares),
                                        [dict(LIVE)] * len(shares)))
            wall = time.perf_counter() - start
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    built = max(r[0] for r in results)
    stepped = max(r[1] for r in results)
    return {"built": built, "per_life_moment": stepped / (lives * moments), "wall": wall,
            "workers": len(shares)}


def streams(lives: int, backend: str, moments: int, warm: int) -> dict[str, Any]:
    start = time.perf_counter()
    brain = _compose(0, backend)
    built = time.perf_counter() - start
    xs, rs = _world(1000, lives, moments + warm)
    _live(brain, xs, rs, 0, warm, slice(None))
    _sync(brain)
    start = time.perf_counter()
    _live(brain, xs, rs, warm, warm + moments, slice(None))
    _sync(brain)
    return {"built": built, "per_life_moment": (time.perf_counter() - start) / (lives * moments),
            "placement": brain.placement["backend"]}


def batched(lives: int, backend: str, moments: int, warm: int) -> dict[str, Any]:
    """``cadence.Lives``: the lives' own parameters, one call per moment for all of them."""
    place = _place(backend)
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        held = cd.Lives(INPUTS, MOTOR, lives, **place, **COMPOSITION)
    built = time.perf_counter() - start
    xs, rs = _world(1000, lives, moments + warm)
    if LIVE:  # each life's own world, as the serial and pool ways give it
        worlds = [_world(1000 + k, 1, moments + warm) for k in range(lives)]
        xs = [np.concatenate([w[0][t] for w in worlds]) for t in range(moments + warm)]
        rs = [np.concatenate([w[1][t] for w in worlds]) for t in range(moments + warm)]
        ends = [_ends(1000 + k, 1, moments + warm) for k in range(lives)]
        ds = [np.concatenate([e[t] for e in ends]) for t in range(moments + warm)]
    calm = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for t in range(warm):
            if LIVE:
                held.live(xs[t], **({"reward": rs[t], "done": ds[t]} if t else {}))
                continue
            held.step(xs[t], teacher=_teacher(t, lives), **({"reward": rs[t]} if t else {}))
        start = time.perf_counter()
        for t in range(warm, warm + moments):
            if LIVE:
                held.live(xs[t], reward=rs[t], done=ds[t])
                continue
            held.step(xs[t], reward=rs[t], teacher=_teacher(t, lives))
    if held.brain is not None:
        _sync(held.brain)
    seconds = time.perf_counter() - start
    row: dict[str, Any] = {"built": built, "per_life_moment": seconds / (lives * moments)}
    if LIVE:
        calm = sum(a.moments["routine"] for a in held.arousals)
        row["calm_share"] = calm / max(sum(a.age for a in held.arousals), 1)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ways", nargs="+", default=["serial", "pool", "streams"],
                        choices=["serial", "pool", "streams", "lives"])
    parser.add_argument("--composition", default="default",
                        choices=["default", "lives", "plain"])
    parser.add_argument("--teach", type=int, default=0,
                        help="every N-th moment a teacher's label (0: none)")
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--lives", nargs="+", type=int, default=[12, 128])
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--moments", type=int, default=20)
    parser.add_argument("--warm", type=int, default=3)
    parser.add_argument("--live", action="store_true",
                        help="live with arousal, rewards and episode ends in place of step")
    parser.add_argument("--youth", type=int, default=10, help="--live: the arousal's youth")
    parser.add_argument("--ends", type=float, default=0.05,
                        help="--live: the share of moments that end an episode")
    parser.add_argument("--fade", type=float, default=0.0, help="memory_fade of the store")
    parser.add_argument("--maturity", action="store_true", help="each life's maturity")
    parser.add_argument("--out")
    args = parser.parse_args()
    global TEACH
    TEACH = args.teach
    if args.live:
        if "streams" in args.ways:
            parser.error("--live follows one stream a brain: the ways serial, pool and lives")
        if args.teach:
            parser.error("--live takes no teacher")
        COMPOSITION.update(arousal=True, arousal_youth=args.youth)
        LIVE.update(ends=args.ends)
    if args.composition == "lives":
        COMPOSITION.update(episodic=False)
    elif args.composition == "plain":
        COMPOSITION.update(recall=False, episodic=False)
    else:  # the default composition, its store named for ``Lives``, which composes without it
        COMPOSITION.update(episodic=True)
    if args.fade:
        COMPOSITION.update(memory_fade=args.fade)
    if args.maturity:
        COMPOSITION.update(maturity=True)
    sink = open(args.out, "a") if args.out else sys.stdout
    print(json.dumps({"environment": environment()}), file=sink, flush=True)
    for lives in args.lives:
        for way in args.ways:
            if way == "pool":
                row = pool(lives, args.workers, args.moments, args.warm)
                backend = "cpu"
            elif way == "lives":
                row = batched(lives, args.backend, args.moments, args.warm)
                backend = args.backend
            elif way == "serial":
                row = serial(lives, args.backend, args.moments, args.warm)
                backend = args.backend
            else:
                row = streams(lives, args.backend, args.moments, args.warm)
                backend = args.backend
            row = {"way": way, "lives": lives, "backend": backend,
                   "composition": args.composition, "teach": args.teach,
                   "fade": args.fade, "maturity": args.maturity,
                   **({"live": True, "youth": args.youth, "ends": args.ends} if args.live else {}),
                   **row}
            print(json.dumps(row), file=sink, flush=True)
            if sink is not sys.stdout:
                print(f"{way:8} {backend:11} {lives:4} lives  "
                      f"{row['per_life_moment'] * 1e3:8.3f} ms per life and moment, "
                      f"built in {row['built']:.2f} s", flush=True)


if __name__ == "__main__":
    main()
