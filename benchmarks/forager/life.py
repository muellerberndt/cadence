"""The forager's life on rewards: does a brain taught by imitation keep its skill when it lives on
through ``Brain.live``, compared with the same brain never learning? (cadence 0.104.3)

For each founder:

1. **The brain.** The chamber's ``code`` brain (``chamber.compose``) with what a living brain
   needs added (``LIVING``): an apical compartment, the arousal genes ``live`` asks for, and the
   composed teaching point and temperature by name. The actor keeps its composed settings.
2. **The lessons.** The chamber's own life of lessons (``chamber.Lessons``): 16 bodies, 1,200
   moments of ``Brain.lesson`` on the teacher's action.
3. **The life.** For every arm, ``BODIES`` independent copies of the taught brain
   (``copy.deepcopy``, ``reset``, one stream each) live ``MOMENTS`` moments, each in a world of
   its own that no lesson used. Body ``b`` begins in the same world, with the same sampling
   seed, in every arm. The reward of an action is the plants it ate (``Worlds.step``: 0 or 1):
   one plant eaten is a reward of 1.0, its energy over ``world.MEAL``; the upkeep is left out.

   - ``frozen sampled``: ``act(greedy=False)``, never learning
   - ``frozen greedy``: ``act(greedy=True)``, never learning
   - ``live, no reward step``: ``live`` after ``retune(actor_eta=0.0, actor_eta_bias=0.0)``
   - ``live``: ``live`` as composed
   - ``live, a tenth``: ``live`` with the actor's ``eta`` and ``eta_bias`` at a tenth each
   - ``teacher`` and ``random`` (a uniform choice): the references, no brain

   A moment at which ``live`` refuses (``RuntimeError`` or ``ValueError``) is counted and takes
   a random action; its reward is carried to the next moment that has a pending action.
4. **The readings**, per arm over its bodies: the plants eaten a body per 100 moments, over the
   life and over its first and last ``WINDOW`` moments; the share of moments ``live`` chose
   aroused; the reward updates (``basal_ganglia.updates``); and the mean absolute change of a
   synapse per reward update by projection (``pre region->post region``, the mean over every
   reward update, also those that move no synapse), with the ratio of ``association->motor``
   to each projection.

One process a founder (``--jobs`` at a time); ``--split k`` gives a founder's bodies to ``k``
processes, each teaching the founder's brain again.

    PYTHONPATH=src python benchmarks/forager/life.py --founders 0 1 2 3 --jobs 4 --out life.json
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

from chamber import ARMS as CHAMBER  # noqa: E402
from chamber import MODULES, RECALL, Lessons
from chamber import MOMENTS as LESSONS
from world import ACTIONS, SENSES, Worlds, flat, teach  # noqa: E402

import cadence as cd  # noqa: E402

BODIES = 8
MOMENTS = 1500
WINDOW = 500  # the first and the last moments of a life, read apart
LIVING: dict[str, Any] = {
    "apical": 0.25, "teaching": "deep", "temperature": 0.2,
    "arousal": {"threshold": 0.2, "youth": 0, "need": 0.0, "heat": 0.3},
}
# an arm: how its bodies choose, and for ``act`` whether greedily, for ``live`` the actor's
# reward steps as a share of the composed ones
ARMS: dict[str, tuple[str, Any]] = {
    "teacher": ("teacher", None),
    "random": ("random", None),
    "frozen sampled": ("act", False),
    "frozen greedy": ("act", True),
    "live, no reward step": ("live", 0.0),
    "live": ("live", 1.0),
    "live, a tenth": ("live", 0.1),
}
MOTOR = "association->motor"


def compose(founder: int) -> cd.Brain:
    """The chamber's ``code`` brain (``chamber.compose``) with ``LIVING`` added."""
    return cd.Brain.compose(senses=SENSES, actions=len(ACTIONS), modules=MODULES,
                            recall_capacity=RECALL, seed=founder, backend="cpu",
                            **CHAMBER["code"], **LIVING)


def projections(brain: cd.Brain) -> dict[str, np.ndarray]:
    """The synapses of each projection, by the regions of their two ends."""
    region = np.full(brain.connectome.n, "", dtype=object)
    for name, neurons in brain.connectome.populations.items():
        if "/" not in name:  # a name with a slash is a part of a region
            region[np.asarray(neurons)] = name
    names = region[brain.connectome.pre] + "->" + region[brain.connectome.post]
    return {name: np.flatnonzero(names == name) for name in sorted(set(names))}


def one_body(taught: cd.Brain, founder: int, body: int, arm: str, moments: int) -> dict:
    """One body of ``arm`` in its world: the plants it ate at each moment, and for a living
    brain its aroused moments, refusals, reward updates and the synapses' summed steps."""
    how, setting = ARMS[arm]
    # the lessons' worlds are seeded founder * 7 + 1 + 7919 * t, the chamber's readings + 1000
    world = Worlds(1, seed=10**6 * (founder + 1) + 10 * body)
    dice = np.random.default_rng([founder, body, 0])  # a random body's and a refused moment's
    brain = None
    if how in ("act", "live"):
        brain = copy.deepcopy(taught)
        brain.reset()
        brain.basal_ganglia.rng = np.random.default_rng([founder, body, 1])  # its own sampling
        if how == "live" and setting != 1.0:
            actor = brain.basal_ganglia.config
            brain.retune(actor_eta=setting * actor.eta, actor_eta_bias=setting * actor.eta_bias)
    groups = projections(taught)
    moved = dict.fromkeys(groups, 0.0)
    ate = np.zeros(moments, dtype=int)
    aroused = refused = 0
    owed = 0.0  # the reward of the actions since the last outcome ``live`` took
    for t in range(moments):
        x = flat(world.senses())
        if how == "teacher":
            action = teach(world)
        elif how == "random":
            action = dice.integers(0, len(ACTIONS), 1)
        elif how == "act":
            action = brain.act(x, greedy=setting)
        else:
            before = np.array(brain.brain.efficacy)
            updates = brain.basal_ganglia.updates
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
            if brain.basal_ganglia.updates > updates:  # a reward update: how far it stepped
                step = np.abs(np.asarray(brain.brain.efficacy) - before)
                for name, synapses in groups.items():
                    moved[name] += float(step[synapses].mean())
        ate[t] = world.step(action)[0]
        owed += float(ate[t])
    out: dict[str, Any] = {"ate": ate}
    if how == "live":
        out.update(aroused=int(aroused), refused=refused, moved=moved,
                   updates=int(brain.basal_ganglia.updates - taught.basal_ganglia.updates))
    return out


def read(bodies: list[dict], moments: int) -> dict:
    """An arm's readings over its bodies."""
    ate = np.array([body["ate"] for body in bodies])  # bodies by moments
    rate = lambda eaten: round(100.0 * float(eaten.mean()), 3)  # noqa: E731
    out: dict[str, Any] = {
        "whole": rate(ate), "first": rate(ate[:, :WINDOW]), "last": rate(ate[:, -WINDOW:]),
        "eaten_by_body": ate.sum(1).tolist(),
        "by_hundred": (ate.reshape(len(ate), -1, 100).sum(-1).mean(0)).round(3).tolist(),
    }
    if "updates" in bodies[0]:
        updates = sum(body["updates"] for body in bodies)
        refused = sum(body["refused"] for body in bodies)
        out["aroused"] = round(sum(b["aroused"] for b in bodies) / (ate.size - refused), 4)
        out["updates"], out["refused"] = updates, refused
        out["updates_by_body"] = [body["updates"] for body in bodies]
        if updates:
            step = {name: sum(body["moved"][name] for body in bodies) / updates
                    for name in bodies[0]["moved"]}
            out["step"] = step
            out["ratio"] = {name: round(step[MOTOR] / value, 3) if value else None
                            for name, value in step.items()}
    return out


def lives(founder: int, bodies: list[int], moments: int) -> dict:
    """One founder's brain, taught by the chamber's lessons, and the lives of ``bodies`` in every
    arm. Processes that share a founder's bodies each teach its brain: the same seed, the same
    lessons, the same synapses (``main`` checks their sum)."""
    began = time.time()
    brain = compose(founder)
    agreement = Lessons(brain, founder).next(LESSONS)  # the chamber's lessons, as it gives them
    actor, learner = brain.basal_ganglia.config, brain.learner.config
    out: dict[str, Any] = {
        "founder": founder, "cadence": cd.__version__, "moments": moments,
        "taught": agreement, "lesson_updates": int(brain.learner.updates),
        "taught_synapses": float(np.abs(np.asarray(brain.brain.efficacy)).sum()),
        "actor": {name: getattr(actor, name) for name in (
            "eta", "eta_bias", "eligibility_steps", "lam", "gamma", "eta_critic",
            "dopamine_cap")},
        "learner": {name: getattr(learner, name) for name in (
            "eta", "normalize", "normalize_relative", "nudged_steps", "temperature")},
        "arousal": brain.arousal.config.to_dict(),
        "synapses": {name: len(index) for name, index in projections(brain).items()},
        "arms": {},
    }
    for arm in ARMS:
        out["arms"][arm] = [one_body(brain, founder, body, arm, moments) for body in bodies]
        print(f"founder {founder}, bodies {bodies}: {arm} done ({time.time() - began:.0f} s)",
              file=sys.stderr, flush=True)
    return out


def table(results: list[dict]) -> str:
    """Founder by arm, then each arm's mean over the founders."""
    rows = [f"{'founder':>7}  {'arm':<21}{'whole':>7}{'first':>7}{'last':>7}"
            f"{'aroused':>9}{'updates':>9}{'refused':>9}"]
    mean = {"founder": "mean", "arms": {
        arm: {key: float(np.mean([r["arms"][arm][key] for r in results]))
              for key in ("whole", "first", "last", "aroused", "updates", "refused")
              if key in results[0]["arms"][arm]} for arm in ARMS}}
    for result in [*results, mean]:
        for arm, r in result["arms"].items():
            lived = (f"{r['aroused']:>9.3f}{r['updates'] / BODIES:>9.1f}{r['refused']:>9.1f}"
                     if "updates" in r else "")
            rows.append(f"{result['founder']:>7}  {arm:<21}{r['whole']:>7.2f}{r['first']:>7.2f}"
                        f"{r['last']:>7.2f}{lived}")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--founders", nargs="+", type=int, required=True)
    parser.add_argument("--moments", type=int, default=MOMENTS, help="of a life, in hundreds")
    parser.add_argument("--jobs", type=int, default=1, help="processes at a time")
    parser.add_argument("--split", type=int, default=1, help="processes a founder's bodies take")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    # each founder's bodies in ``split`` processes
    shares = [(founder, [int(body) for body in part]) for founder in args.founders
              for part in np.array_split(np.arange(BODIES), args.split)]
    with ProcessPoolExecutor(args.jobs) as pool:
        parts = list(pool.map(lives, *zip(*shares, strict=True), [args.moments] * len(shares)))
    results: list[dict] = []
    for founder in args.founders:
        mine = [part for part in parts if part["founder"] == founder]
        assert len({part["taught_synapses"] for part in mine}) == 1, "one taught brain a founder"
        results.append({**mine[0], "bodies": BODIES, "arms": {
            arm: read([body for part in mine for body in part["arms"][arm]], args.moments)
            for arm in ARMS}})
    args.out.write_text(json.dumps(results, indent=1))
    print("plants eaten a body per 100 moments (whole life, first and last "
          f"{WINDOW} moments); updates a body\n" + table(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
