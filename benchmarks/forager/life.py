"""The forager's life on rewards (#391): does a brain taught by the chamber's lessons keep its skill
while it lives on through ``Brain.live``, rewarded for each plant it eats?

For each founder:

1. **The brain.** The chamber's ``code`` brain (``chamber.compose``) with what a living brain
   needs added (``LIVING``): an apical compartment, the arousal genes ``live`` asks for, and the
   composed teaching point and temperature by name.
2. **The lessons.** The chamber's own life of lessons (``chamber.Lessons``): 16 bodies, 1,200
   moments of ``Brain.lesson`` on the teacher's action.
3. **The life.** For every arm, ``BODIES`` copies of the taught brain (``copy.deepcopy``,
   ``reset``, a sampling seed of its own) live ``MOMENTS`` moments each, in a world of its own
   that no lesson used. Body ``b`` begins in the same world, with the same sampling seed, in every
   arm. A plant eaten is a reward of 1.0. The arms (``ARMS``):

   - ``teacher``, ``random``: the references, no brain;
   - ``frozen greedy``: ``act(greedy=True)``, never learning;
   - ``live``: ``live`` as composed;
   - ``live, consolidation``: ``live`` with ``actor_consolidation=1.0``;
   - ``live, kept``: ``live`` with ``KEPT``, the settings that keep the whole skill
     (consolidation, a base temperature of 0.05, no extra heat when aroused, and the associative
     store's records out of the act).

   ``--harmful``: plants of two kinds, green and red (``Worlds(kinds=2)``; the lessons are given
   in such worlds too), and from the middle of the life a red plant's bite is a reward of -1: does
   a living brain come to leave the red plants? ``--diagnose``: the arms that take the loss apart
   (``DIAGNOSIS``).

   A moment at which ``live`` refuses (``RuntimeError`` or ``ValueError``) is counted and takes
   a random action; its reward is carried to the next moment that has a pending action.
4. **The readings**, per arm over its bodies: the plants eaten a body per 100 moments, over the
   life and over its first and last ``WINDOW`` moments, and the share of moments ``live`` chose
   aroused; with ``--harmful``, each kind's bites a body per 100 moments before and after the red
   plants turn harmful.

One process a founder (``--jobs`` at a time); ``--split k`` gives a founder's bodies to ``k``
processes, each teaching the founder's brain again.

    PYTHONPATH=src python benchmarks/forager/life.py --founders 0 1 2 3 --jobs 8 --out life.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chamber  # noqa: E402
from chamber import ARMS as CHAMBER  # noqa: E402
from chamber import MODULES, RECALL, Lessons  # noqa: E402
from chamber import MOMENTS as LESSONS  # noqa: E402
from world import ACTIONS, SENSES, Worlds, flat, teach  # noqa: E402

import cadence as cd  # noqa: E402

BODIES = 8
MOMENTS = 1500
WINDOW = 500  # the first and the last moments of a life, read apart
LIVING: dict[str, Any] = {
    "apical": 0.25, "teaching": "deep", "temperature": 0.2,
    "arousal": {"threshold": 0.2, "youth": 0, "need": 0.0, "heat": 0.3},
}
# what keeps the whole skill: the reward steps consolidated, the aroused play near the brain's
# answer, and the associative store's records (which favour a bite where the lessons walk) out of
# the act
KEPT: dict[str, Any] = {"actor_consolidation": 1.0, "temperature": 0.05, "arousal_heat": 0.0,
                        "memory_amplitude": 0.0}
# an arm: how its bodies choose, and for a brain the settings retuned before its life
ARMS: dict[str, dict[str, Any]] = {
    "teacher": {"how": "teacher"},
    "random": {"how": "random"},
    "frozen greedy": {"how": "act"},
    "live": {"how": "live"},
    "live, consolidation": {"how": "live", "retune": {"actor_consolidation": 1.0}},
    "live, kept": {"how": "live", "retune": KEPT},
}
_SILENT = {"actor_eta": 0.0, "actor_eta_bias": 0.0}  # no reward step
_QUIET = {"temperature": 0.01, "arousal_heat": 0.0}
DIAGNOSIS: dict[str, dict[str, Any]] = {
    "frozen greedy": {"how": "act"},
    "live, no reward step": {"how": "live", "retune": _SILENT},
    "live, no reward step, quiet": {"how": "live", "retune": {**_SILENT, **_QUIET}},
    "live, no reward step, no store writes": {
        "how": "live", "retune": {**_SILENT, "memory_rate": 0.0}},
    "live, no reward step, no recall reward": {
        "how": "live", "retune": {**_SILENT, "recall_position_reward": 0.0}},
    "live, no reward step, quiet, no store read": {
        "how": "live", "retune": {**_SILENT, **_QUIET, "memory_amplitude": 0.0}},
    "live, no reward step, never aroused": {
        "how": "live", "retune": {**_SILENT, "arousal_threshold": 1e9}},
    "live": {"how": "live"},
    "live, a tenth": {"how": "live", "share": 0.1},
    "live, consolidation": {"how": "live", "retune": {"actor_consolidation": 1.0}},
    "live, consolidation, quiet": {"how": "live", "retune": {"actor_consolidation": 1.0, **_QUIET}},
    "live, kept without consolidation": {
        "how": "live", "retune": {k: v for k, v in KEPT.items() if k != "actor_consolidation"}},
    "live, kept": {"how": "live", "retune": KEPT},
}


def compose(founder: int) -> cd.Brain:
    """The chamber's ``code`` brain (``chamber.compose``) with ``LIVING`` added."""
    return cd.Brain.compose(senses=SENSES, actions=len(ACTIONS), modules=MODULES,
                            recall_capacity=RECALL, seed=founder, backend="cpu",
                            **CHAMBER["code"], **LIVING)


def prepared(taught: cd.Brain, arm: dict, founder: int, body: int) -> cd.Brain:
    """A copy of the taught brain with the arm's settings and its own sampling seed."""
    brain = copy.deepcopy(taught)
    brain.reset()
    brain.basal_ganglia.rng = np.random.default_rng([founder, body, 1])
    if arm.get("retune"):
        brain.retune(**arm["retune"])
    if arm.get("share") is not None:
        actor = brain.basal_ganglia.config
        share = arm["share"]
        brain.retune(actor_eta=share * actor.eta, actor_eta_bias=share * actor.eta_bias)
    return brain


def one_body(taught: cd.Brain, founder: int, body: int, arm: dict, moments: int,
             harmful: bool) -> dict:
    """One body of ``arm`` in its world: the plants it ate at each moment (the kind it ate with
    ``harmful``), and for a living brain its aroused moments and refusals."""
    how = arm["how"]
    # the lessons' worlds are seeded founder * 7 + 1 + 7919 * t, the chamber's readings + 1000
    world = Worlds(1, seed=10**6 * (founder + 1) + 10 * body, kinds=2 if harmful else 1)
    dice = np.random.default_rng([founder, body, 0])  # a random body's and a refused moment's
    brain = prepared(taught, arm, founder, body) if how in ("act", "live") else None
    ate = np.full(moments, -1, dtype=int)  # the kind eaten at each moment, -1 for none
    aroused = refused = 0
    owed = 0.0  # the reward of the actions since the last outcome ``live`` took
    for t in range(moments):
        x = flat(world.senses())
        if how == "teacher":
            action = teach(world)
        elif how == "random":
            action = dice.integers(0, len(ACTIONS), 1)
        elif how == "act":
            action = brain.act(x, greedy=True)
        else:
            pending = brain.pending_feedback  # an issued action owns the next outcome
            try:
                action = brain.live(x, reward=[owed]) if pending else brain.live(x)
                aroused += brain.last_arousal["mode"] == "aroused"
                taken = pending
            except (RuntimeError, ValueError):  # a refused settle: a random action instead
                refused += 1
                action = dice.integers(0, len(ACTIONS), 1)
                taken = pending and not brain.pending_feedback  # refused after the outcome
            if taken:
                owed = 0.0
        world.step(action)
        ate[t] = world.ate_kind[0]
        if ate[t] >= 0:
            owed += -1.0 if (harmful and ate[t] == 1 and t >= moments // 2) else 1.0
    out: dict[str, Any] = {"ate": ate}
    if how == "live":
        out.update(aroused=int(aroused), refused=refused)
    return out


def read(bodies: list[dict], moments: int, harmful: bool) -> dict:
    """An arm's readings over its bodies."""
    kinds = np.array([body["ate"] for body in bodies])  # bodies by moments
    ate = kinds >= 0
    rate = lambda eaten: round(100.0 * float(eaten.mean()), 3)  # noqa: E731
    out: dict[str, Any] = {
        "whole": rate(ate), "first": rate(ate[:, :WINDOW]), "last": rate(ate[:, -WINDOW:]),
        "eaten_by_body": ate.sum(1).tolist(),
    }
    if harmful:
        half = moments // 2
        for name, part in (("before", kinds[:, :half]), ("after", kinds[:, half:])):
            for kind, colour in ((0, "green"), (1, "red")):
                out[f"{colour} {name}"] = rate(part == kind)
    if "aroused" in bodies[0]:
        refused = sum(body["refused"] for body in bodies)
        out["aroused"] = round(sum(b["aroused"] for b in bodies) / (ate.size - refused), 4)
        out["refused"] = refused
    return out


def lives(founder: int, bodies: list[int], moments: int, harmful: bool, arms: dict) -> dict:
    """One founder's brain, taught by the chamber's lessons (in worlds of two kinds with
    ``harmful``), and the lives of ``bodies`` in every arm. Processes that share a founder's bodies
    each teach its brain: the same seed, the same lessons, the same synapses (``main`` checks)."""
    began = time.time()
    if harmful:  # the lessons, given in worlds of two kinds: the teacher eats both
        chamber.Worlds = lambda n, seed: Worlds(n, seed, kinds=2)
    brain = compose(founder)
    agreement = Lessons(brain, founder).next(LESSONS)
    out: dict[str, Any] = {
        "founder": founder, "cadence": cd.__version__, "moments": moments, "harmful": harmful,
        "taught": agreement, "lesson_updates": int(brain.learner.updates),
        "taught_synapses": float(np.abs(np.asarray(brain.brain.efficacy)).sum()), "arms": {},
    }
    for name, arm in arms.items():
        out["arms"][name] = [one_body(brain, founder, body, arm, moments, harmful)
                             for body in bodies]
        print(f"founder {founder}, bodies {bodies}: {name} done ({time.time() - began:.0f} s)",
              file=sys.stderr, flush=True)
    return out


def table(results: list[dict], harmful: bool) -> str:
    """Each arm's mean over the founders, and its whole-life rate founder by founder."""
    arms = list(results[0]["arms"])
    keys = (["green before", "red before", "green after", "red after"] if harmful
            else ["whole", "first", "last"])
    rows = [f"{'arm':<44}" + "".join(f"{k:>13}" for k in keys) + f"{'aroused':>9}   by founder"]
    for arm in arms:
        r = [res["arms"][arm] for res in results]
        aroused = f"{np.mean([x['aroused'] for x in r]):>9.3f}" if "aroused" in r[0] else " " * 9
        rows.append(f"{arm:<44}" + "".join(f"{np.mean([x[k] for x in r]):>13.2f}" for k in keys)
                    + f"{aroused}   {[round(x['whole'], 2) for x in r]}")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--founders", nargs="+", type=int, required=True)
    parser.add_argument("--moments", type=int, default=MOMENTS)
    parser.add_argument("--jobs", type=int, default=1, help="processes at a time")
    parser.add_argument("--split", type=int, default=1, help="processes a founder's bodies take")
    parser.add_argument("--harmful", action="store_true",
                        help="plants of two kinds, the red turning harmful at mid-life")
    parser.add_argument("--diagnose", action="store_true", help="the arms that take the loss apart")
    parser.add_argument("--arms", nargs="*", help="a subset of the arms, by name")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    arms = DIAGNOSIS if args.diagnose else ARMS
    if args.arms:
        arms = {name: arms[name] for name in args.arms}
    shares = [(founder, [int(body) for body in part]) for founder in args.founders
              for part in np.array_split(np.arange(BODIES), args.split)]
    n = len(shares)
    with ProcessPoolExecutor(args.jobs) as pool:
        parts = list(pool.map(lives, *zip(*shares, strict=True), [args.moments] * n,
                              [args.harmful] * n, [arms] * n))
    results: list[dict] = []
    for founder in args.founders:
        mine = [part for part in parts if part["founder"] == founder]
        assert len({part["taught_synapses"] for part in mine}) == 1, "one taught brain a founder"
        results.append({**mine[0], "bodies": BODIES, "arms": {
            arm: read([body for part in mine for body in part["arms"][arm]], args.moments,
                      args.harmful)
            for arm in arms}})
    args.out.write_text(json.dumps(results, indent=1, default=float))
    what = ("bites a body per 100 moments of each kind, before and after the red plants turn "
            "harmful" if args.harmful else
            f"plants eaten a body per 100 moments (whole life, first and last {WINDOW} moments)")
    print(what + "; the mean over the founders\n" + table(results, args.harmful))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
