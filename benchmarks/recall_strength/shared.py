"""What many moments share (``recall_consolidation``, #420, test C4).

The facts of ``consolidate.py``. A name is 6 of 32 cells; the first
eight name cells are rule cells. ``known`` facts have plain names and a value of their own.
``ruled`` facts have one rule cell and five plain cells, and the rule cell sets the value (a
permutation drawn for the founder); a life keeps meeting ``per_rule`` ruled facts for each rule
cell. ``once`` facts are fresh and told once. A met fact is told again and again and asked by name
4 to 40 moments after each telling; a right answer pays 1. The brain is taught on facts told once
(``consolidate.teach``) and lives every moment through ``step`` with its reward steps off, at a
temperature of 0.02.

A setting is one life, and it names the numbers that differ from the chamber's (``FOUNDER``):
``per_rule`` (met facts a rule), ``moments``, ``ruled`` and ``known`` (the share of moments that
tell a fact of the kind), ``rate`` (``recall_consolidation``, 0 for the memory's importance
alone), ``match`` (``recall_match``, a cache's read; 0 for the founder's read), ``rehearsal``
(``learning_rehearsal`` in the life), ``modules`` (the association's units; the brain is taught
at that size), ``lessons`` (the teaching) and ``asks`` (the questions that follow each telling of
a known or a ruled fact, each 4 to 40 moments after the one before; a ``once`` fact is asked
once). Each founder is taught once per size and copied for every setting.

Readings, every ``EVERY`` moments, from the cortex alone (``predict``, which reads no memory),
with the consolidation lessons taken so far:

- ``ruled``: the met ruled facts answered;
- ``never told``: ruled names no life tells (eight for each rule), answered by the rule;
- ``rule cell``: the rule cell lit alone, answered by the rule;
- ``rule off``: the never-told names with their rule cell dark, scored by the rule they had: at
  chance where the answer is read from the rule cell and above it where it is read from the plain
  cells the names share with met facts;
- ``plain``: plain names never told, scored by a value drawn for each: at chance by construction
  unless the probe is biased;
- ``known``: the known facts answered;

and from the life's second half: the share right with the memory on by kind (``once`` is the
taught skill), and the ``once`` facts answered by the cortex alone at their question.

    PYTHONPATH=src python benchmarks/recall_strength/shared.py --founders 0 1 --jobs 2 \\
        --setting "" --setting rate=0 --out shared
    PYTHONPATH=src python benchmarks/recall_strength/shared.py --results shared.f*.jsonl
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import consolidate  # noqa: E402
from consolidate import CONTEXT, GAP, PLAIN, RULES, fresh  # noqa: E402
from keep import ACTIVE, VALUES, WIDTH, moment  # noqa: E402

import cadence as cd  # noqa: E402

KNOWN = 12
EVERY = 500
HELD = 8  # never-told names a rule
FOUNDER = {  # a setting's numbers where it names none
    "per_rule": 24, "moments": 12000, "ruled": 0.12, "known": 0.12, "once": 0.15, "rate": 2.0,
    "rehearsal": 1.0, "modules": 64, "lessons": 2400, "asks": 3, "match": 0.75,
}


def cells(name: np.ndarray) -> np.ndarray:
    return moment(name)[0]


def life(taught: cd.Brain, founder: int, setting: dict) -> dict:
    """One setting's life of a copy of the taught brain."""
    start = time.perf_counter()
    s = {**FOUNDER, **setting}
    brain = copy.deepcopy(taught)
    rng = np.random.default_rng([founder, 420, 1])
    rule_value = rng.permutation(VALUES)[:RULES]

    def ruled(draw: np.random.Generator, rule: int) -> np.ndarray:
        return np.sort(np.append(draw.choice(PLAIN, size=ACTIVE - 1, replace=False), rule))

    known = [fresh(rng) for _ in range(KNOWN)]
    met: list[tuple[np.ndarray, int]] = []
    while len(met) < s["per_rule"] * RULES:
        rule = len(met) % RULES
        name = ruled(rng, rule)
        if not any(np.array_equal(name, other) for other, _ in met):
            met.append((name, int(rule_value[rule])))
    apart = np.random.default_rng([founder, 420, 2])  # the names no life tells
    held_out: list[tuple[np.ndarray, int]] = []
    while len(held_out) < HELD * RULES:
        rule = len(held_out) % RULES
        name = ruled(apart, rule)
        if not any(np.array_equal(name, other) for other, _ in (*met, *held_out)):
            held_out.append((name, int(rule_value[rule])))
    plain = [fresh(apart) for _ in range(HELD * RULES)]
    retune = {"temperature": 0.02, "learning_rehearsal": float(s["rehearsal"])}
    if s["rate"]:
        retune["recall_consolidation"] = float(s["rate"])
    if s["match"]:
        retune["recall_match"] = float(s["match"])
    brain.retune(**retune)

    def alone(rows: list[np.ndarray]) -> np.ndarray:
        """The cortex's own answers to a list of observation rows, read together."""
        return np.asarray(brain.predict(np.stack(rows))).reshape(len(rows), -1)[:, 0]

    def share(rows: list[np.ndarray], values: list[int]) -> float:
        return float(np.mean(alone(rows) == np.asarray(values)))

    only = []  # each rule cell lit alone
    for rule in range(RULES):
        x = np.zeros(WIDTH)
        x[rule] = 1.0
        only.append(x)
    off = [cells(name[name >= RULES]) for name, _ in held_out]  # the rule cell dark

    work = {"paid": 0.0, "needed": 0.0, "taught": 0.0, "rehearsed": 0.0}

    def probe(t: int) -> dict:
        return {
            "t": t, "lessons": work["taught"],
            "ruled": share([cells(n) for n, _ in met], [v for _, v in met]),
            "never told": share([cells(n) for n, _ in held_out], [v for _, v in held_out]),
            "rule cell": share(only, [int(v) for v in rule_value]),
            "rule off": share(off, [v for _, v in held_out]),
            "plain": share([cells(n) for n, _ in plain], [v for _, v in plain]),
            "known": share([cells(n) for n, _ in known], [v for _, v in known]),
        }

    shares = {"known": s["known"], "ruled": s["ruled"], "once": s["once"]}
    due: dict[int, list[tuple[str, np.ndarray, int]]] = {}
    rows, probes, owed, acted = [], [probe(0)], 0.0, False
    for t in range(s["moments"]):
        question = None
        if due.get(t):
            question = due[t].pop(0)
            if due[t]:
                due.setdefault(t + 1, []).extend(due[t])
            del due[t]
            x = moment(question[1])
        else:
            draw = rng.random()
            kind = "chatter"
            for name_, part in shares.items():
                if draw < part:
                    kind = name_
                    break
                draw -= part
            if kind == "known":
                name, value = known[int(rng.integers(KNOWN))]
            elif kind == "ruled":
                name, value = met[int(rng.integers(len(met)))]
            else:
                name, value = fresh(rng)
            x = moment(name, value, CONTEXT)
            at = t
            for _ in range(0 if kind == "chatter" else 1 if kind == "once" else s["asks"]):
                at += int(rng.integers(GAP[0], GAP[1] + 1))
                due.setdefault(at, []).append((kind, name, value))
        before = None
        if question is not None and question[0] == "once":
            before = int(alone([cells(question[1])])[0])
        acts = brain.step(x, reward=np.array([owed])) if acted else brain.step(x)
        if acted and owed:
            for name_ in work:
                work[name_] += brain.last_learning.get("consolidation_" + name_, 0.0)
        acted, owed = True, 0.0
        if question is not None:
            kind, _, value = question
            right = int(np.asarray(acts).reshape(-1)[0]) == value
            owed = float(right)
            rows.append({"t": t, "kind": kind, "right": bool(right),
                         "alone": None if before is None else bool(before == value)})
        if (t + 1) % EVERY == 0:
            probes.append(probe(t + 1))
    return {"founder": founder, "setting": setting, "numbers": s,
            "seconds": round(time.perf_counter() - start, 1), "rows": rows, "probes": probes,
            "work": work}


def lives(founder: int, settings: list[dict], out: str) -> list[dict]:
    """Every setting's life of one founder, taught once per size; each life is appended to the
    founder's file as it ends."""
    began = time.perf_counter()
    taught: dict[tuple[int, int], cd.Brain] = {}
    results = []
    path = Path(f"{out}.f{founder}.jsonl")
    for setting in settings:
        s = {**FOUNDER, **setting}
        size = (int(s["modules"]), int(s["lessons"]))
        if size not in taught:
            taught[size] = consolidate.teach(founder, size[1], modules=size[0])
            print(f"founder {founder}: taught at {size[0]} units "
                  f"({time.perf_counter() - began:.0f} s)", file=sys.stderr, flush=True)
        results.append(life(taught[size], founder, setting))
        with path.open("a") as file:
            file.write(json.dumps(results[-1]) + "\n")
        print(f"founder {founder}: {label(setting)} ({results[-1]['seconds']} s)",
              file=sys.stderr, flush=True)
    return results


def label(setting: dict) -> str:
    return ",".join(f"{name}={value:g}" for name, value in setting.items()) or "founder setting"


def read(runs: list[dict]) -> dict:
    """The readings of one setting over its founders."""
    last = [run["probes"][-1] for run in runs]
    half = runs[0]["numbers"]["moments"] // 2
    late = [[r for r in run["rows"] if r["t"] >= half] for run in runs]

    def right(kind: str, field: str = "right") -> float:
        picked = [[r[field] for r in rows if r["kind"] == kind] for rows in late]
        return float(np.mean([np.mean(p) for p in picked if p])) if any(picked) else float("nan")

    out = {name: float(np.mean([p[name] for p in last]))
           for name in ("ruled", "never told", "rule cell", "rule off", "plain", "known")}
    out["never told, by founder"] = [p["never told"] for p in last]
    out.update({
        "once, memory": right("once"), "once, alone": right("once", "alone"),
        "ruled, memory": right("ruled"), "known, memory": right("known"),
        "lessons": float(np.mean([run["work"]["taught"] for run in runs])),
        "replays": float(np.mean([run["work"]["rehearsed"] for run in runs])),
        "seconds": float(np.mean([run["seconds"] for run in runs])),
        "curve": [
            (float(np.mean([run["probes"][k]["lessons"] for run in runs])),
             float(np.mean([run["probes"][k]["never told"] for run in runs])),
             float(np.mean([run["probes"][k]["ruled"] for run in runs])))
            for k in range(len(runs[0]["probes"]))
        ],
    })
    return out


def summary(results: list[list[dict]]) -> str:
    lines = ["cortex alone at the end: ruled met, never told (by founder), rule cell, rule off, "
             "plain, known | with the memory, second half: once (alone), ruled, known | work"]
    for i in range(len(results[0])):
        runs = [founder[i] for founder in results]
        r = read(runs)
        each = " ".join(f"{v:.2f}" for v in r["never told, by founder"])
        lines.append(
            f"{label(runs[0]['setting']):44s} {r['ruled']:.2f}  {r['never told']:.2f} ({each})  "
            f"{r['rule cell']:.2f}  {r['rule off']:.2f}  {r['plain']:.2f}  {r['known']:.2f} | "
            f"{r['once, memory']:.2f} ({r['once, alone']:.2f})  {r['ruled, memory']:.2f}  "
            f"{r['known, memory']:.2f} | lessons {r['lessons']:.0f}, replays {r['replays']:.0f}, "
            f"{r['seconds']:.0f} s"
        )
        step = max(1, len(r["curve"]) // 8)
        lines.append(f"{'':44s} never told (ruled met) by lessons: " + "  ".join(
            f"{lessons:.0f}: {never:.2f} ({met:.2f})"
            for lessons, never, met in r["curve"][::step]))
    return "\n".join(lines)


ABOVE, BELOW, WITHIN = 0.65, 0.30, 0.05  # the bars of ``gates``


def gates(results: list[list[dict]]) -> str:
    """The bars of the declared protocol (``PROTOCOL.md``) by founder, with the founders that
    hold each: every founder's first life with consolidation against its first without."""
    lines, held = [], {}
    for founder in results:
        on = next((run for run in founder if run["numbers"]["rate"]), None)
        off = next((run for run in founder if not run["numbers"]["rate"]), None)
        if on is None or off is None:
            continue

        def once_right(run: dict) -> float:
            half = run["numbers"]["moments"] // 2
            return float(np.mean([r["right"] for r in run["rows"]
                                  if r["kind"] == "once" and r["t"] >= half]))

        end, bare = on["probes"][-1], off["probes"][-1]
        marks = {
            "C4a": end["never told"] >= ABOVE,
            "C4b": bare["never told"] <= BELOW,
            "C4c": end["rule off"] <= BELOW and end["plain"] <= BELOW,
            "C2b": once_right(on) >= once_right(off) - WITHIN,
        }
        for name, mark in marks.items():
            held.setdefault(name, []).append(bool(mark))
        lines.append(
            f"founder {on['founder']}: never told {end['never told']:.2f} (without consolidation "
            f"{bare['never told']:.2f}), rule cell dark {end['rule off']:.2f}, plain "
            f"{end['plain']:.2f}, ruled met {end['ruled']:.2f} ({bare['ruled']:.2f}) | once "
            f"{once_right(on):.2f} ({once_right(off):.2f}) | "
            + " ".join(name for name, mark in marks.items() if mark)
        )
    lines += [f"{name}: {sum(marks)} of {len(marks)}" for name, marks in held.items()]
    return "\n".join(lines)


def parsed(text: str) -> dict:
    """A setting from ``name=value,name=value``."""
    out: dict = {}
    for part in filter(None, text.split(",")):
        name, _, value = part.partition("=")
        if name not in FOUNDER:
            raise argparse.ArgumentTypeError(f"unknown number of a setting: {name!r}")
        out[name] = type(FOUNDER[name])(float(value))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--founders", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--setting", action="append", type=parsed, default=None,
                    help="one life's numbers, name=value,...; repeat for more lives")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", type=str,
                    help="the stem of the output: <out>.f<founder>.jsonl, a life a line")
    ap.add_argument("--results", nargs="+", type=Path,
                    help="founders' files to read in place of a run")
    args = ap.parse_args(argv)
    if args.results:
        results = [[json.loads(line) for line in path.read_text().splitlines()]
                   for path in sorted(args.results)]
        print(summary(results))
        print(gates(results))
        return 0
    if args.out is None:
        ap.error("--out names the stem of the files a run writes")
    settings = args.setting or [{}]
    n = len(args.founders)
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lives, args.founders, [settings] * n, [args.out] * n))
    print(summary(results))
    print(gates(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
