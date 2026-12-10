"""What a full recall bank keeps when the brain learns which moments matter (``recall_importance``,
#391): a development chamber, no declared protocol.

The facts of the recall-strength chamber (a name of 6 of 32 cells and a value of 1 of 8), each told
once with one of three context cells lit, every cell at the same strength. For each founder one
context is ``paid``: its facts are asked again by name after a delay and a right answer pays 1.
One is ``asked``: asked the same way, and a right answer pays nothing. One is chatter, never asked.
Which cell plays which part turns with the founder, so that no wired cell can pass. A paid and an
asked fact are a fifth of the tellings each, chatter the rest, and a question comes ``delay``
capacities after its fact, the delays drawn evenly from ``DELAYS``.

The brain is taught to answer a fact's value from its name by the chamber's lessons (facts of every
context, as ``strength.py``'s ``taught``), then lives every moment through ``step``: the answer to
a question is its act, and the pay reaches the brain with the next moment as the reward of that
act. Its reward steps are off (``actor_eta=0``, ``actor_eta_bias=0``) and its position maps take no
step from the reward (``recall_position_reward=0``), so the answers stay as taught and the pay
reaches only what an arm lets it reach; a temperature of 0.02 samples the taught answer.

Arms, at 128 slots unless named: ``plain`` (the oldest slot goes), ``plain, 4x`` (512 slots),
``strength`` (``recall_strength``), ``importance`` (``recall_strength`` and
``recall_importance``), ``importance, position reward`` (the same with the position maps stepping
on the reward at the composed 4.0) and ``importance, learned code`` (the same keyed on the
observation and a learned code of 64 units). With ``--switch`` the paid and the asked contexts
trade parts halfway through the life, and a question pays by the part its context holds when it
is asked. With ``--live`` the brain is composed with the arousal of the strength chamber's paid
life (``need=0.2``, a youth of 300 moments) and lives every moment through ``live``, reward
only, at a temperature of 0.02 and no extra heat when aroused.

Readings over the life's second half (its last quarter with ``--switch``): the share right on paid
and on asked questions by delay, and what the bank holds at the end.

    PYTHONPATH=src python benchmarks/recall_strength/keep.py --founders 0 1 2 3 4 5 --out k.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import cadence as cd

NAME, ACTIVE, VALUES, CONTEXTS = 32, 6, 8, 3
WIDTH = NAME + VALUES + CONTEXTS
CAPACITY = 128
DELAYS = (0.25, 0.5, 1.0, 2.0, 4.0, 6.0)  # capacities of moments between a fact and its question
SHARE = {"paid": 0.2, "asked": 0.2}  # chatter the rest
PARTS = ("paid", "asked", "chatter")
ARMS = {
    "plain": {},
    "plain, 4x": {},  # four times the bank's capacity
    "strength": {"recall_strength": True},
    "importance": {"recall_strength": True, "recall_importance": True},
    "importance, position reward": {"recall_strength": True, "recall_importance": True,
                                    "recall_position_reward": 4.0},
    "importance, learned code": {"recall_strength": True, "recall_importance": True,
                                 "learned_code": 64},
}
QUIET = {"actor_eta": 0.0, "actor_eta_bias": 0.0, "recall_position_reward": 0.0}


def parts_of(founder: int) -> dict[str, int]:
    """Which context cell plays which part: the six orders in turn."""
    orders = [(0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (2, 1, 0), (1, 0, 2)]
    return dict(zip(PARTS, orders[founder % 6], strict=True))


def moment(name: np.ndarray, value: int | None = None, context: int | None = None) -> np.ndarray:
    x = np.zeros((1, WIDTH))
    x[0, name] = 1.0
    if value is not None:
        x[0, NAME + value] = 1.0
    if context is not None:
        x[0, NAME + VALUES + context] = 1.0
    return x


def life(founder: int, arm: str, moments: int, lessons: int, switch: bool,
         live: bool = False, capacity: int = CAPACITY) -> dict:
    """One founder's life in one arm; ``capacity`` is the bank's slots and the unit of the
    delays (an arm's own capacity, as ``plain, 4x``'s, holds beside it)."""
    start = time.perf_counter()
    parts = parts_of(founder)
    first = dict(parts)
    options = {"recall_capacity": capacity, **QUIET, **ARMS[arm]}
    if arm == "plain, 4x":
        options["recall_capacity"] = 4 * capacity
    if live:
        options["arousal"] = cd.ArousalConfig(need=0.2, youth=300)
    brain = cd.Brain.compose(WIDTH, VALUES, modules=(32,), seed=founder, backend="cpu",
                             episodic=False, **options)
    rng = np.random.default_rng([founder, 391, 2])

    def name() -> np.ndarray:
        return np.sort(rng.choice(NAME, size=ACTIVE, replace=False))

    def fact(part: str) -> tuple[np.ndarray, np.ndarray, int]:
        n, v = name(), int(rng.integers(VALUES))
        return moment(n, v, parts[part]), n, v

    # the teaching: the chamber's lessons, on facts of every context
    for _ in range(options["recall_capacity"]):
        brain.act(fact("chatter")[0], greedy=True)
    for _ in range(lessons):
        x, n, v = fact(PARTS[int(rng.integers(3))])
        brain.act(x, greedy=True)
        for _ in range(int(rng.integers(0, 6))):
            brain.act(fact("chatter")[0], greedy=True)
        brain.lesson(moment(n), [v])
        brain.act(moment(n), greedy=True)
    taught = time.perf_counter() - start
    brain.retune(temperature=0.02, **({"arousal_heat": 0.0} if live else {}))
    act = brain.live if live else brain.step

    due: dict[int, list[tuple[int, np.ndarray, int, float]]] = {}
    rows, owed, acted = [], 0.0, False
    for t in range(moments):
        if switch and t == moments // 2:  # the paid and the asked contexts trade parts
            parts["paid"], parts["asked"] = first["asked"], first["paid"]
        question = None
        if due.get(t):
            question = due[t].pop(0)
            if due[t]:  # questions due at the same moment come one a moment
                due.setdefault(t + 1, []).extend(due[t])
            del due[t]
            x = moment(question[1])
        else:
            draw = rng.random()
            part = "paid" if draw < SHARE["paid"] else (
                "asked" if draw < SHARE["paid"] + SHARE["asked"] else "chatter")
            x, n, v = fact(part)
            if part != "chatter":
                delay = DELAYS[int(rng.integers(len(DELAYS)))]
                at = t + max(1, int(round(delay * capacity)))
                due.setdefault(at, []).append((parts[part], n, v, delay))
        acts = act(x, reward=np.array([owed])) if acted else act(x)
        answer = int(np.asarray(acts).reshape(-1)[0])
        acted, owed = True, 0.0
        if question is not None:
            context, _, value, delay = question
            part = next(p for p, c in parts.items() if c == context)
            right = answer == value
            owed = float(right) if part == "paid" else 0.0
            rows.append({"t": t, "part": part, "delay": delay, "right": bool(right)})
    # what the bank holds, by the context of the moment each slot holds (its value is the moment)
    cells = brain.recall.values[0][brain.recall.held[0]][:, NAME + VALUES:WIDTH]
    bank = {part: int((cells[:, parts[part]] > 0).sum()) for part in PARTS}
    return {"founder": founder, "arm": arm, "switch": switch, "live": live, "parts": first,
            "moments": moments,
            "lessons": lessons, "taught seconds": round(taught, 1),
            "seconds": round(time.perf_counter() - start, 1), "rows": rows, "bank": bank}


def lives(founder: int, arms: list[str], moments: int, lessons: int, switch: bool,
          live: bool = False) -> list[dict]:
    out = []
    for arm in arms:
        out.append(life(founder, arm, moments, lessons, switch, live))
        print(f"founder {founder}: {arm} ({out[-1]['seconds']} s)", file=sys.stderr, flush=True)
    return out


def summary(results: list[list[dict]]) -> str:
    lines = []
    for i, arm in enumerate(r["arm"] for r in results[0]):
        runs = [founder[i] for founder in results]
        since = runs[0]["moments"] * (3 if runs[0]["switch"] else 2) // 4
        for part in ("paid", "asked"):
            cells = []
            for d in DELAYS:
                shares = [np.mean([r["right"] for r in run["rows"]
                                   if r["t"] >= since and r["part"] == part and r["delay"] == d])
                          for run in runs]
                cells.append(f"{np.mean(shares):5.2f}")
            bank = ""
            if part == "paid":
                bank = "   bank " + "/".join(
                    str(round(np.mean([run["bank"][p] for run in runs]))) for p in PARTS)
            lines.append(f"{arm:28s} {part:6s} " + " ".join(cells) + bank)
    head = f"{'arm':28s} part   " + " ".join(f"{d:>5}" for d in DELAYS) + "   (capacities)"
    return "\n".join([head, *lines])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--founders", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--arms", nargs="*", choices=list(ARMS), default=list(ARMS))
    ap.add_argument("--moments", type=int, default=12000)
    ap.add_argument("--lessons", type=int, default=2400)
    ap.add_argument("--switch", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    n = len(args.founders)
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lives, args.founders, [args.arms] * n, [args.moments] * n,
                                [args.lessons] * n, [args.switch] * n, [args.live] * n))
    args.out.write_text(json.dumps(results))
    print(summary(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
