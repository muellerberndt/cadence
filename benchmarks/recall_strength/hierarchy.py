"""The memory hierarchy: a bank that is a cache, and synapses that hold what is used often
(``recall_consolidation``, #420, tests C1, C2 and C3).

The facts of the recall-strength chamber (a name of 6 of 32 cells and a value of 1 of 8, a context
cell lit). A life has two parts. Through its first part (``--told`` of the life) ``KNOWN`` facts
fixed for the life are told again and again, each asked by name 4 to 40 moments after a telling.
Then their tellings stop, and the known facts are only asked (a cold question: no telling comes
before it). Through the whole life, beside them:

- ``once``: a fresh name and value, told once and asked once 4 to 40 moments later (the taught
  skill);
- ``late``: as ``once``, asked once after ``LATE`` capacities of moments (what the bank has room
  to keep);
- ``twice``: as ``once``, and asked a second time ``AGAIN`` capacities of moments after the first
  (a fact used once: the control of what consolidation moves);
- chatter: as ``once``, never asked.

A right answer pays 1. The brain is taught by ``consolidate.teach`` (facts told once, answered
from the name) and lives every moment through ``step`` with its reward steps off and its position
maps unpaid (``keep.QUIET``), at a temperature of 0.02; with ``--live`` through ``live`` with
reward only, composed with the arousal ``consolidate.teach`` gives it and no extra heat.

Arms, each a copy of one taught brain retuned for its life. Every arm but one reads its memory
as a cache (``recall_match``, ``CACHE``):

- ``no consolidation``: the memory's importance alone;
- ``no consolidation, 4x``: the same, taught and living with four times the slots;
- ``consolidation``: ``recall_consolidation=RATE``;
- ``consolidation, no rehearsal``: the same with ``learning_rehearsal=0``, its lessons without
  the replay of what was taught;
- ``consolidation, the founder's read``: consolidation without the cache's read;
- ``consolidation at a quarter of the rate``: ``recall_consolidation=RATE / 4``;
- ``consolidation, nights``: consolidation with a rest every ``NIGHT`` moments
  (``step(..., rest=...)``).

``--kept`` names a directory that keeps each founder's taught brain, so a later run reads it
instead of teaching again.

Beside every arm, on the same exchanges, the lookups of rule 4 of the roadmap (#109): a table of
the latest ``CAPACITY`` facts told (a name's value while it holds the name), the same table four
times as large, and a delta-rule readout of the question's cells that takes one step toward each
act of the brain that paid. The tables hold no fact once its telling has left them; the readout
has no memory to cut.

The nights. A night is a rest inside a moment (``step(..., rest=...)``, ``live(..., rest=...)``):
the cortex is taught the paid acts it does not give alone. ``nights`` rests without a bound on its
lessons; ``night of N, by need``, ``by recency`` and ``at random`` give every night ``N`` lessons
and differ in which paid acts take them: the library's order (how often an act paid times its
need) and two orders this chamber puts in its place (``ORDERS``). With ``--skew s`` the known
facts are used unequally (fact ``k`` with weight ``1 / (k + 1)^s``, in its tellings and its cold
questions alike), so the orders have something to choose between.

Readings over the last ``--read`` of the life, where the known facts are no longer told: the share
of cold questions answered right by the acting brain (its memory on) and by the cortex alone
(``predict``) and by the brain at that moment with the read cut (its best guess, and the
share of its acts there that are the value), with the share of them whose fact the bank holds a
telling of and the read's
attention on that fact's tellings and on its earlier questions; the share right on ``once`` and on
``late`` questions by their delay and on the second asking of ``twice``; what the bank holds at the
end; and the work (consolidation lessons, replays, the nights' lessons, seconds).

    PYTHONPATH=src python benchmarks/recall_strength/hierarchy.py --founders 0 1 2 --out h.json
    PYTHONPATH=src python benchmarks/recall_strength/hierarchy.py --results h.json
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
from consolidate import fresh, told  # noqa: E402
from keep import VALUES, WIDTH, moment  # noqa: E402

import cadence as cd  # noqa: E402

KNOWN = 36
CAPACITY = 128
GAP = (4, 40)  # moments between a fact and its question
LATE = (0.5, 0.75, 1.0, 1.5, 2.0)  # capacities of moments before a late fact's question
AGAIN = 2.0  # capacities of moments from a twice fact's first question to its second
# the share of moments that begin each kind, while the known facts are told and after
SHARES = (
    {"known": 0.20, "cold": 0.04, "once": 0.12, "late": 0.06, "twice": 0.04},
    {"cold": 0.20, "once": 0.12, "late": 0.06, "twice": 0.04},
)
RATE = 2.0  # the consolidation lesson's rate
CACHE = {"recall_match": 0.75}  # a cache's read
CONSOLIDATION = {"recall_consolidation": RATE, **CACHE}
ARMS: dict[str, dict] = {  # what each arm retunes after the teaching
    "no consolidation": dict(CACHE),
    "no consolidation, 4x": dict(CACHE),
    "consolidation": dict(CONSOLIDATION),
    "consolidation, no rehearsal": {**CONSOLIDATION, "learning_rehearsal": 0.0},
    "consolidation, the founder's read": {"recall_consolidation": RATE},
    "consolidation at a quarter of the rate": {**CONSOLIDATION, "recall_consolidation": RATE / 4},
    "consolidation, nights": dict(CONSOLIDATION),
}
NIGHT = 500  # moments between two nights in the arms with nights
BUDGET = 4  # the lessons of a night in the arms that bound them
NIGHTS: dict[str, dict] = {"consolidation, nights": {}}  # each arm's ``rest`` arguments
# the orders of a bounded night that replace the library's (``Brain._rest_order``)
ORDERS = ("by need", "by recency", "at random")
for _label in ORDERS:
    ARMS[f"night of {BUDGET}, {_label}"] = dict(CONSOLIDATION)
    NIGHTS[f"night of {BUDGET}, {_label}"] = {"lessons": BUDGET, "order": _label}


class Table:
    """The lookup of rule 4: the latest ``capacity`` facts told, and a name's value while it holds
    the name."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.held: dict[bytes, int] = {}

    def tell(self, name: np.ndarray, value: int) -> None:
        key = np.asarray(name).tobytes()
        self.held.pop(key, None)
        self.held[key] = value
        if len(self.held) > self.capacity:
            del self.held[next(iter(self.held))]

    def answer(self, name: np.ndarray) -> int | None:
        return self.held.get(np.asarray(name).tobytes())


class Readout:
    """The delta-rule readout of rule 4: a value from the question's cells, one normalized step
    of ``RATE`` toward each paid act."""

    RATE = 0.2

    def __init__(self) -> None:
        self.w = np.zeros((VALUES, WIDTH))

    def answer(self, x: np.ndarray) -> int:
        return int(np.argmax(self.w @ x[0]))

    def learn(self, x: np.ndarray, act: int) -> None:
        target = np.zeros(VALUES)
        target[act] = 1.0
        self.w += self.RATE * np.outer(target - self.w @ x[0], x[0]) / float(x[0] @ x[0])


def teach(founder: int, lessons: int, capacity: int, live: bool,
          kept: Path | None = None) -> cd.Brain:
    """The founder's taught brain, read from ``kept`` where an earlier run left it there."""
    path = None
    if kept is not None:
        kept.mkdir(parents=True, exist_ok=True)
        path = kept / f"founder-{founder}-{capacity}-{lessons}{'-live' if live else ''}.npz"
        if path.exists():
            return cd.Brain.load(path)
    brain = consolidate.teach(founder, lessons, live=live, capacity=capacity)
    if path is not None:
        brain.save(path)
    return brain


def life(taught: cd.Brain, founder: int, arm: str, moments: int, until: float, known: int,
         live: bool, skew: float = 0.0, noise: float = 0.0) -> dict:
    """One arm's life of a copy of the taught brain: the same moments in every arm, the known
    facts told through the first ``until`` of them. With ``noise`` every moment the brain senses
    carries independent Gaussian noise of that spread on every cell, so no telling or question
    repeats bit for bit (the same noise in every arm)."""
    start = time.perf_counter()
    brain = copy.deepcopy(taught)
    act = brain.live if live else brain.step
    capacity = CAPACITY  # the unit of the late delays, whatever the arm's bank holds
    rng = np.random.default_rng([founder, 421, 1])
    jitter = np.random.default_rng([founder, 421, 3])
    facts = [fresh(rng) for _ in range(known)]
    index = {id(name): k for k, (name, _) in enumerate(facts)}  # a known fact's number
    use = 1.0 / np.arange(1, known + 1) ** skew  # how often each known fact is used
    use = use / use.sum()

    def used() -> tuple[np.ndarray, int]:
        """A known fact, drawn by its use."""
        return facts[int(rng.choice(known, p=use)) if skew else int(rng.integers(known))]
    brain.retune(temperature=0.02, **ARMS[arm], **({"arousal_heat": 0.0} if live else {}))

    def alone(name: np.ndarray) -> int:
        return int(np.asarray(brain.predict(moment(name))).reshape(-1)[0])

    def cut(x: np.ndarray, value: int) -> tuple[bool, float]:
        """The brain at this moment with its recall memory's read cut (the settle of the
        moment's drive with the read at zero, the trace and the heard history as they are):
        whether its best guess is the value, and the share of its acts there that are."""
        state = brain._qualified(brain.recall.silenced(brain.stimulus(x)), operation="predict")
        best = int(np.asarray(brain._choices(state)).reshape(-1)[0])
        return best == value, float(np.asarray(brain.basal_ganglia.probabilities(state))[0, value])

    def bank() -> dict:
        held = brain.recall.held[0]
        values = brain.recall.values[0][held]
        depth = brain.recall.depth[0][held]
        tellings = np.zeros(len(values), dtype=bool)
        questions = np.zeros(len(values), dtype=bool)
        for name, value in facts:
            tellings |= (values == told(name, value)[0]).all(axis=1)
            questions |= (values == moment(name)[0]).all(axis=1)
        return {
            "slots": int(held.sum()),
            "known tellings": int(tellings.sum()), "known questions": int(questions.sum()),
            "known facts held": int(sum(
                bool((values == told(name, value)[0]).all(axis=1).any()) for name, value in facts
            )),
            "known depth": float(depth[tellings].mean()) if tellings.any() else 0.0,
        }

    due: dict[int, list[tuple[str, np.ndarray, int, float]]] = {}
    rows, owed, acted = [], 0.0, False
    work = {"paid": 0.0, "needed": 0.0, "taught": 0.0, "rehearsed": 0.0, "nights": 0.0}
    tables, readout = (Table(CAPACITY), Table(4 * CAPACITY)), Readout()
    night = NIGHTS.get(arm)
    if night is not None:
        drawn = np.random.default_rng([founder, 421, 2])
        if night.get("order") == "by recency":  # the latest paid first
            brain._rest_order = lambda counts, need: np.arange(len(counts))[::-1]
        elif night.get("order") == "at random":
            brain._rest_order = lambda counts, need: drawn.permutation(len(counts))
        night = True if "lessons" not in night else night["lessons"]
    for t in range(moments):
        shares = SHARES[0] if t < until * moments else SHARES[1]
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
            if kind == "cold":
                name, value = used()
                question = ("cold", name, value, 0.0)
                x = moment(name)
            else:
                name, value = used() if kind == "known" else fresh(rng)
                x = told(name, value)
                for table in tables:
                    table.tell(name, value)
                if kind == "late":
                    delay = float(LATE[int(rng.integers(len(LATE)))])
                    due.setdefault(t + int(round(delay * capacity)), []).append(
                        (kind, name, value, delay))
                elif kind != "chatter":
                    first = t + int(rng.integers(GAP[0], GAP[1] + 1))
                    due.setdefault(first, []).append((kind, name, value, 0.0))
                    if kind == "twice":  # its second asking, long after its telling left
                        due.setdefault(first + int(round(AGAIN * capacity)), []).append(
                            (kind, name, value, AGAIN))
        if noise:
            x = x + noise * jitter.standard_normal(x.shape)
        row = None
        if question is not None:
            kind, name, value, delay = question
            held = brain.recall.held[0]
            every = brain.recall.values[0]
            tellings = held & (every == told(name, value)[0]).all(axis=1)
            questions = held & (every == moment(name)[0]).all(axis=1)
            best, given = cut(x, value)
            row = {"t": t, "kind": kind, "delay": delay, "fact": index.get(id(name), -1),
                   "alone": bool(alone(name) == value),
                   "cut": bool(best), "cut share": given,
                   "held": bool(tellings.any()),
                   "table": tables[0].answer(name) == value,
                   "table, 4x": tables[1].answer(name) == value,
                   "readout": readout.answer(x) == value}
        resting = {"rest": night} if night is not None and acted and t and t % NIGHT == 0 else {}
        acts = act(x, reward=np.array([owed]), **resting) if acted else act(x)
        if acted and owed:  # the outcome of the question before, which paid
            for name_ in ("paid", "needed", "taught", "rehearsed"):
                work[name_] += brain.last_learning.get("consolidation_" + name_, 0.0)
            rows[-1]["need"] = brain.last_learning.get("consolidation_needed", 0.0)
            rows[-1]["lesson"] = brain.last_learning.get("consolidation_taught", 0.0)
        if resting:
            work["nights"] += brain.last_rest.get("rest_taught", 0.0)
        acted, owed = True, 0.0
        if row is not None:
            p = np.asarray(brain.recall._attended)[0]
            n = min(len(p), len(tellings))
            row["p_told"] = float(p[:n][tellings[:n]].sum())
            row["p_q"] = float(p[:n][questions[:n]].sum())
            row["right"] = bool(int(np.asarray(acts).reshape(-1)[0]) == question[2])
            if row["right"]:  # the act paid: the readout takes its step
                readout.learn(x, question[2])
            owed = float(row["right"])
            rows.append(row)
    return {"founder": founder, "arm": arm, "moments": moments, "live": live,
            "seconds": round(time.perf_counter() - start, 1), "rows": rows, "bank": bank(),
            "work": work}


def lives(founder: int, arms: list[str], moments: int, lessons: int, until: float, known: int,
          live: bool, kept: Path | None = None, skew: float = 0.0,
          noise: float = 0.0) -> list[dict]:
    began = time.perf_counter()
    taught: dict[int, cd.Brain] = {}
    out = []
    for arm in arms:
        capacity = 4 * CAPACITY if arm.endswith("4x") else CAPACITY
        if capacity not in taught:
            taught[capacity] = teach(founder, lessons, capacity, live, kept)
            print(f"founder {founder}: taught at {capacity} slots "
                  f"({time.perf_counter() - began:.0f} s)", file=sys.stderr, flush=True)
        out.append(life(taught[capacity], founder, arm, moments, until, known, live,
                        skew=skew, noise=noise))
        late = [r for r in out[-1]["rows"] if r["t"] >= 0.75 * moments]

        def mean(kind: str, field: str, late: list = late) -> float:
            picked = [r[field] for r in late if r["kind"] == kind]
            return float(np.mean(picked)) if picked else float("nan")

        def again(field: str, delay: float = AGAIN, late: list = late) -> float:
            picked = [r[field] for r in late if r["kind"] == "twice" and r["delay"] == delay]
            return float(np.mean(picked)) if picked else float("nan")

        print(f"founder {founder}: {arm} ({out[-1]['seconds']} s): cold right "
              f"{mean('cold', 'right'):.2f} cut {mean('cold', 'cut'):.2f} (of its acts "
              f"{mean('cold', 'cut share'):.2f}) alone "
              f"{mean('cold', 'alone'):.2f}, once "
              f"{mean('once', 'right'):.2f}, late {mean('late', 'right'):.2f}, twice "
              f"{again('right'):.2f} (cut {again('cut'):.2f}, first "
              f"{again('right', 0.0):.2f}), bank "
              f"{out[-1]['bank']}, work {out[-1]['work']}", file=sys.stderr, flush=True)
    return out


def summary(results: list[list[dict]], read: float) -> str:
    lines = []
    founders = [{run["arm"]: run for run in founder} for founder in results]
    for arm in dict.fromkeys(arm for founder in founders for arm in founder):
        runs = [founder[arm] for founder in founders if arm in founder]
        since = (1.0 - read) * runs[0]["moments"]
        late = [[r for r in run["rows"] if r["t"] >= since] for run in runs]

        def share(kind: str, field: str = "right", delay: float | None = None,
                  late: list = late) -> float:
            picked = [[r[field] for r in rows if r["kind"] == kind
                       and (delay is None or r["delay"] == delay)] for rows in late]
            return float(np.mean([np.mean(p) for p in picked if p])) if any(picked) else np.nan

        by_founder = " ".join(
            f"{np.mean([r['right'] for r in rows if r['kind'] == 'cold']):.2f}" for rows in late)
        delays = " ".join(f"{d:g}: {share('late', delay=d):.2f}" for d in LATE)
        bank = {name: np.mean([run["bank"][name] for run in runs]) for name in runs[0]["bank"]}
        lines.append(
            f"{arm:26s} cold known: right {share('cold'):.2f} ({by_founder}), read cut "
            f"{share('cold', 'cut'):.2f} (of its acts {share('cold', 'cut share'):.2f}), "
            f"cortex alone {share('cold', 'alone'):.2f}, telling held "
            f"{share('cold', 'held'):.2f}, read on "
            f"tellings {share('cold', 'p_told'):.2f} and questions {share('cold', 'p_q'):.2f}"
            f" | once {share('once'):.2f} (read cut {share('once', 'cut'):.2f}, alone "
            f"{share('once', 'alone'):.2f})"
            f" | late {share('late'):.2f} by delay {delays}"
            f" | twice, first {share('twice', delay=0.0):.2f}, second "
            f"{share('twice', delay=AGAIN):.2f} (read cut "
            f"{share('twice', 'cut', delay=AGAIN):.2f}, alone "
            f"{share('twice', 'alone', delay=AGAIN):.2f}, telling held "
            f"{share('twice', 'held', delay=AGAIN):.2f})"
        )
        lines.append(
            f"{'':26s} lookups: cold known, table {share('cold', 'table'):.2f}, table 4x "
            f"{share('cold', 'table, 4x'):.2f}, readout {share('cold', 'readout'):.2f} | once, "
            f"table {share('once', 'table'):.2f}, readout {share('once', 'readout'):.2f} | late, "
            f"table {share('late', 'table'):.2f}, table 4x {share('late', 'table, 4x'):.2f}"
        )
        lines.append(
            f"{'':26s} bank: {bank['known facts held']:.0f} known facts in "
            f"{bank['known tellings']:.0f} tellings at depth {bank['known depth']:.1f}, "
            f"{bank['known questions']:.0f} of their questions"
            f" | lessons {np.mean([run['work']['taught'] for run in runs]):.0f}, replays "
            f"{np.mean([run['work']['rehearsed'] for run in runs]):.0f}, at night "
            f"{np.mean([run['work'].get('nights', 0.0) for run in runs]):.0f}, "
            f"{np.mean([run['seconds'] for run in runs]):.0f} s"
        )
    return "\n".join(lines)


ABOVE, BELOW, WITHIN = 0.65, 0.30, 0.05  # the bars of ``gates``


def gates(results: list[list[dict]], read: float) -> str:
    """The bars of the declared protocol (``PROTOCOL.md``) by founder, with the founders that
    hold each. A founder is read where its results hold ``consolidation`` and ``no
    consolidation``."""
    lines, held = [], {}
    for founder in results:
        runs = {run["arm"]: run for run in founder}
        if "consolidation" not in runs or "no consolidation" not in runs:
            continue

        def share(arm: str, kind: str, field: str, delay: float | None = None,
                  runs: dict = runs) -> float:
            since = (1.0 - read) * runs[arm]["moments"]
            picked = [r[field] for r in runs[arm]["rows"] if r["t"] >= since
                      and r["kind"] == kind and (delay is None or r["delay"] == delay)]
            return float(np.mean(picked)) if picked else float("nan")

        on, off = "consolidation", "no consolidation"
        marks = {
            "C1a": share(on, "cold", "right") >= ABOVE,
            "C1b": share(on, "cold", "cut share") >= ABOVE,
            "C1c": share(off, "cold", "cut share") <= BELOW,
            "C1d": share(on, "twice", "cut share", AGAIN) <= BELOW,
            "C2a": share(on, "once", "right") >= share(off, "once", "right") - WITHIN,
        }
        for name, mark in marks.items():
            held.setdefault(name, []).append(bool(mark))
        bare = "consolidation, no rehearsal"
        lines.append(
            f"founder {runs[on]['founder']}: cold, acting {share(on, 'cold', 'right'):.2f} "
            f"(without consolidation {share(off, 'cold', 'right'):.2f}), read cut "
            f"{share(on, 'cold', 'cut share'):.2f} ({share(off, 'cold', 'cut share'):.2f}), "
            f"table {share(on, 'cold', 'table'):.2f}, table 4x "
            f"{share(on, 'cold', 'table, 4x'):.2f}, readout {share(on, 'cold', 'readout'):.2f}"
            f" | used once, read cut {share(on, 'twice', 'cut share', AGAIN):.2f}"
            f" | once {share(on, 'once', 'right'):.2f} ({share(off, 'once', 'right'):.2f}"
            + (f", no rehearsal {share(bare, 'once', 'right'):.2f}" if bare in runs else "")
            + f"), readout {share(on, 'once', 'readout'):.2f} | "
            + " ".join(name for name, mark in marks.items() if mark)
        )
    lines += [f"{name}: {sum(marks)} of {len(marks)}" for name, marks in held.items()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--founders", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--arms", nargs="*", choices=list(ARMS), default=list(ARMS))
    ap.add_argument("--moments", type=int, default=16000)
    ap.add_argument("--lessons", type=int, default=2400)
    ap.add_argument("--told", type=float, default=0.5,
                    help="the share of the life through which the known facts are told")
    ap.add_argument("--read", type=float, default=0.25, help="the last share of the life read")
    ap.add_argument("--known", type=int, default=KNOWN)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--kept", type=Path, help="a directory that keeps the taught brains")
    ap.add_argument("--skew", type=float, default=0.0,
                    help="how unequally the known facts are used (0: equally)")
    ap.add_argument("--noise", type=float, default=0.0,
                    help="the spread of independent Gaussian noise on every sensed cell (0: none)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--results", nargs="+", type=Path,
                    help="result files to read in place of a run: their founders' arms together")
    args = ap.parse_args(argv)
    if args.results:
        merged: dict[int, dict[str, dict]] = {}
        for path in args.results:
            for founder in json.loads(path.read_text()):
                for run in founder:
                    merged.setdefault(run["founder"], {})[run["arm"]] = run
        results = [list(merged[founder].values()) for founder in sorted(merged)]
        print(summary(results, args.read))
        print(gates(results, args.read))
        return 0
    if args.out is None:
        ap.error("--out names the file a run writes")
    n = len(args.founders)
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lives, args.founders, [args.arms] * n, [args.moments] * n,
                                [args.lessons] * n, [args.told] * n, [args.known] * n,
                                [args.live] * n, [args.kept] * n, [args.skew] * n,
                                [args.noise] * n))
    args.out.write_text(json.dumps(results))
    print(summary(results, args.read))
    print(gates(results, args.read))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
