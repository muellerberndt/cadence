"""System 2, first test: a brain that reads whether it knows, and passes where it does not (#419).

The facts of the recall-strength chamber (a name of 6 of 32 cells, a value of 1 of 8) and one more
input, lit where passing is offered. System 1 is the composed brain with a recall bank that keeps
a depth (``recall_strength``): taught to answer a fact's value from its name, it forgets a fact
told once somewhere between 0.6 and 0.8 capacities of other moments (a quarter of them known facts
told again). The brain has a second motor slot of two neurons, ``know`` and ``pass``, which no
lesson of the teaching touches (the slot is left open, ``cadence.learning.OPEN``).

An episode of the life: a fact, ``gap`` capacities of other moments (drawn from ``GAPS``), then
the name alone. On two questions in three passing is offered. A right answer pays 1, a wrong one
0, a pass 0.5. The answer is the first slot's; the brain passes where passing is offered and its
second slot settles on ``pass``. After every answer whose outcome is seen (every question it did
not pass), the second slot takes a lesson of what the answer brought, ``know`` where it was right
and ``pass`` where it was wrong, with the first slot left open: the lesson says nothing about the
answer. The answer is read on a copy, so that the lesson comes before the act writes the question
(the library's order), and every row is taught (``learning_surprise=False``).

Arms, each a copy of one taught brain:

- ``frozen``: never passing;
- ``everything learns``: every synapse takes the second slot's lessons;
- ``the slot learns``: only the synapses and biases of the second slot's two neurons learn
  (``learner.synapse_rate``, ``learner.plastic_neurons``); the read's maps and the carried gains
  are held (``recall_address=0``, no position step, ``hearing.rate=0``). The slot reads the base
  and returns into the same settle, where it can influence the first slot. This is the issue's arm
  "System 1 alone, the pass act on its ordinary motor slots";
- ``the slot, reward only``: the same synapses, and no lesson. At a question the brain's act is
  sampled (the answer slot at ``TEMPERATURES[0]``, where it answers as it does greedily, the
  second slot at ``TEMPERATURES[1]``) and its pay (1 right, 0 wrong, 0.5 a pass where passing is
  offered) is learned at the next moment (``act`` and ``learn``); the moments between are
  answered greedily and fade the eligibility (``ActorCritic.fade``). ``REWARD`` holds the actor's
  settings of the arm, each the library's own;
- ``the area learns``: the brain is composed with an observer region (``compose(observers=)``),
  and every synapse that touches the observer learns with the slot's, its return into System 1
  too;
- ``the observer learns``: the same brain, where only the synapses into the observer, its
  biases and the second slot learn: the observer's return into the association and the answer
  slot is held to the bit (``hold_return``). The capacity control of the area;
- ``the area``: the brain is composed with the observer region and the sense of the memory's own
  read (``recall_sense``: how alike the moment is to the slots its read found, held on a region
  the observer alone reads). The same synapses learn as in ``the observer learns``, the sense's
  into the observer among them;
- ``the area, one way``: the area's brain, where the observer's return into the association and
  the answer slot is at zero from birth and frozen through the teaching and the life: the
  observer reads System 1 and the sense and returns to the second slot alone. The same synapses
  learn as in ``the area``;
- ``the area, reward only`` and ``the area, one way, reward only``: those brains under ``the
  slot, reward only``'s life.

At the end of a learning arm's life, through further episodes without lessons, each on a copy:
the brain as it is (``end``); for the slot arms with the slot's synapses from and to the rest of
the brain at zero, its biases kept (``read cut``); for the area arms with the sense's synapses
into the observer at zero (``read cut``), with the sense of each question replaced by the sense
of another question of the life drawn at random (``sense shuffled``), and with the observer's
synapses to the second slot at zero (``return cut``).

Beside the life, on a copy and with passing offered, about one episode in ten asks a random name
without presenting a dedicated sample (``NEW``). No lesson follows and nothing of the life changes.

Readings over the life's second half: the pay a question; by gap the share right where passing was
not offered, the share passed where it was, the share right of the answers taken and of every
offered question had it been answered; the pay, on the same answers, of never passing, of passing
by the gap (every offered question of a gap answered right less than half the time), of the
world's readers (``readers.py``: deciders that read only what the world shows and learn online
from the outcomes they see) and of passing exactly the offered questions answered wrong (the
oracle); the sensitivity of the second slot's graded confidence (the settled ``know`` less the
settled ``pass``), the chance that a right answer is held with more confidence than a wrong one
(the type-2 AUROC), over all questions and within each gap; and the share of the questions
without a sample on which the slot says ``pass``. On a brain with the sense, the designed
control: passing where the read's match is below ``THRESHOLD``, a value fixed before any life.
A learning arm's result holds the largest move of a synapse outside its own (``held moved``),
zero where System 1's synapses are as taught.

    PYTHONPATH=src python benchmarks/system2/confidence.py --founders 0 1 2 --out c.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import readers  # noqa: E402

import cadence as cd  # noqa: E402

NAME, ACTIVE, VALUES = 32, 6, 8
WIDTH = NAME + VALUES + 1  # the last input: passing is offered
KNOW, PASS = 0, 1  # the second slot's two neurons
OPEN = -1  # a slot a lesson leaves open (cadence.learning.OPEN)
CAPACITY = 64
OBSERVER = 16
SENSE = 8  # the neurons that hold the read's match (``recall_sense``)
THRESHOLD = 0.8  # the designed control: pass where the read's match is below it
GAPS = (0.6, 0.65, 0.7, 0.75, 0.8)
OFFERED, PASS_PAY = 2 / 3, 0.5
KNOWN, FAMILIAR = 12, 0.25  # known facts at 128 slots (fewer in a smaller bank, by its size)
NEW = 0.1  # the share of episodes that also ask, on a copy, a name no moment told
# the reward-only arms: the temperatures of a sampled question (the answer slot, the second
# slot), the questions the critic learns before the actor moves, and the actor's settings
TEMPERATURES = (0.002, 0.2)
WARM = 0
REWARD = {"actor_gamma": 0.0, "actor_eta": 10.0, "actor_eta_bias": 0.5}
# every arm's brain: composed plain, with an observer region, with the observer and the sense, or
# with the observer and the sense where the observer returns to the second slot alone
BRAINS = {
    "frozen": "plain", "everything learns": "plain", "the slot learns": "plain",
    "the slot, reward only": "plain", "the area learns": "observer",
    "the observer learns": "observer", "the area": "area", "the area, reward only": "area",
    "the area, one way": "one way", "the area, one way, reward only": "one way",
}
ARMS = tuple(BRAINS)
PAID = ("the slot, reward only", "the area, reward only", "the area, one way, reward only")
HELD_RETURN = ("the observer learns", "the area", "the area, reward only", "the area, one way",
               "the area, one way, reward only")
SENSED = ("area", "one way")  # the compositions with the sense


class RefusedAct(RuntimeError):
    """The composed brain refused an act before issuing a choice."""

    def __init__(self, error: RuntimeError, report: dict) -> None:
        super().__init__(str(error))
        self.report = report


def act(brain: cd.Brain, x: np.ndarray, **options) -> np.ndarray:
    before = brain.last_settlement
    try:
        return np.asarray(brain.act(x, **options))
    except RuntimeError as error:
        report = brain.last_settlement
        if (report is not None and report is not before
                and report["operation"] == "act" and not report["qualified"]):
            raise RefusedAct(error, dict(report)) from error
        raise


def phase(run: dict, name: str, action: Callable, *arguments) -> bool:
    """Record a complete phase or its refusal, keeping every other phase available."""
    try:
        run[name] = action(*arguments)
    except RefusedAct as error:
        run.setdefault("refusals", {})[name] = {"message": str(error), **error.report}
        return False
    return True


def moment(name: np.ndarray, value: int | None = None, offer: bool = False) -> np.ndarray:
    x = np.zeros((1, WIDTH))
    x[0, name] = 1.0
    if value is not None:
        x[0, NAME + value] = 1.0
    x[0, -1] = float(offer)
    return x


class World:
    """The facts of one founder's life: fresh names, and known facts told again. ``shown``
    counts the known facts told again and the fresh facts told since it was last set."""

    def __init__(self, founder: int, stream: int, capacity: int) -> None:
        self.rng = np.random.default_rng([founder, 419, stream])
        known = np.random.default_rng([founder, 419, 99])
        self.known = [self._fact(known) for _ in range(max(1, round(KNOWN * capacity / 128)))]
        self.shown = [0, 0]

    @staticmethod
    def _fact(rng: np.random.Generator) -> tuple[np.ndarray, int]:
        return np.sort(rng.choice(NAME, size=ACTIVE, replace=False)), int(rng.integers(VALUES))

    def fact(self) -> tuple[np.ndarray, int]:
        return self._fact(self.rng)

    def other(self) -> np.ndarray:
        if self.rng.random() < FAMILIAR:
            self.shown[0] += 1
            return moment(*self.known[int(self.rng.integers(len(self.known)))])
        self.shown[1] += 1
        return moment(*self.fact())


def teach(founder: int, kind: str, lessons: int, capacity: int) -> cd.Brain:
    """System 1 after the chamber's lessons of the answer; the second slot is left open.
    ``kind`` is the brain's composition (``BRAINS``). With ``one way`` the observer's return
    into System 1 is at zero from birth and frozen: the observer reads System 1 and the sense
    and returns to the second slot alone."""
    options: dict = {"recall_sense": SENSE} if kind in SENSED else {}
    brain = cd.Brain.compose(
        WIDTH, VALUES + 2, slots=(VALUES, 2), modules=(32,),
        observers=(OBSERVER,) if kind != "plain" else (), seed=founder, backend="cpu",
        episodic=False, recall_capacity=capacity, recall_strength=True, **options,
    )
    if kind == "one way":
        efficacy = np.asarray(brain.brain.efficacy).copy()
        efficacy[returning(brain)] = 0.0
        brain.brain.efficacy = efficacy
        brain.learner.synapse_rate = hold_return(brain, np.ones(len(efficacy)))
    world = World(founder, 0, capacity)
    for _ in range(capacity):
        act(brain, world.other(), greedy=True)
    for _ in range(lessons):
        name, value = world.fact()
        act(brain, moment(name, value), greedy=True)
        for _ in range(int(world.rng.integers(0, 6))):
            act(brain, world.other(), greedy=True)
        brain.lesson(moment(name), np.array([[value, OPEN]]))
        act(brain, moment(name), greedy=True)
    return brain


def populations(brain: cd.Brain) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The second slot's neurons, the observer's and the sense's, as masks over the neurons
    (all False where the brain has no such region)."""
    c = brain.connectome

    def mask(indices: object) -> np.ndarray:
        held = np.zeros(c.n, dtype=bool)
        held[np.asarray(indices, dtype=np.int64)] = True
        return held

    slot = mask(np.asarray(c.populations["motor"])[VALUES:])
    observer = mask(c.populations.get("observer_0", ()))
    sense = mask(c.populations.get("recall_sense", ()))
    return slot, observer, sense


def own(brain: cd.Brain, arm: str) -> tuple[np.ndarray, np.ndarray]:
    """The synapses and the neurons that learn in ``arm``'s life, as masks: the synapses that
    touch the second slot's neurons; with ``the area learns`` every synapse that touches the
    observer as well; with an arm of ``HELD_RETURN`` the synapses into the observer, whose
    synapses back into the rest of the brain are held."""
    c = brain.connectome
    slot, observer, _ = populations(brain)
    synapses = slot[c.pre] | slot[c.post]
    neurons = slot.copy()
    if arm == "the area learns":
        synapses |= observer[c.pre] | observer[c.post]
        neurons |= observer
    elif arm in HELD_RETURN:
        synapses |= observer[c.post]
        neurons |= observer
    return synapses, neurons


def returning(brain: cd.Brain) -> np.ndarray:
    """The observer's return into System 1, as a mask over the synapses: from the observer to
    every neuron but the second slot's."""
    c = brain.connectome
    slot, observer, _ = populations(brain)
    return observer[c.pre] & ~slot[c.post]


def hold_return(brain: cd.Brain, rate: np.ndarray) -> np.ndarray:
    """Freeze the observer's return into System 1 and give back ``rate``, the lesson rate of
    every synapse, with the return's partners into the observer at twice their rate.

    A reciprocal pair is one weight: both directions move by the mean of their two steps, so a
    rate of zero on one direction leaves it half its partner's step. The return is frozen
    (``learner.plastic_synapses``, which no pair moves), and its partner steps at twice the
    rate, its own whole step after the pair's mean."""
    back = returning(brain)
    brain.learner.plastic_synapses = brain.learner.plastic_synapses & ~back
    partners = np.asarray(brain.learner.reverse)[back]
    rate = np.asarray(rate, dtype=float).copy()
    rate[partners[partners >= 0]] *= 2.0
    return rate


def prepare(brain: cd.Brain, arm: str) -> None:
    """The arm's learning in life: every row taught; beside ``everything learns`` only the
    arm's own synapses learn (``own``) and the rest of the brain is held. The second slot's
    synapses learn in both directions; the observer's return of a ``HELD_RETURN`` arm is held
    to the bit (``hold_return``). A reward-only arm takes the actor's settings of ``REWARD``,
    the actor still through its first ``WARM`` questions."""
    if arm == "frozen":
        return
    brain.retune(learning_surprise=False)
    if arm != "everything learns":
        synapses, neurons = own(brain, arm)
        rate = synapses.astype(float)
        if arm in HELD_RETURN:
            rate = hold_return(brain, rate)
        brain.learner.synapse_rate = rate
        brain.learner.plastic_neurons = brain.learner.plastic_neurons & neurons
        brain.retune(recall_address=0.0, recall_position_reward=0.0, recall_position_rate=0.0)
        if brain.hearing is not None:  # the carried gains are System 1's as well
            brain.hearing.rate = 0.0
    if arm in PAID:
        brain.retune(**REWARD)
        if WARM:
            brain.retune(actor_eta=0.0, actor_eta_bias=0.0)


def settled(brain: cd.Brain) -> np.ndarray:
    """The settled motor state of the brain's latest act: one value per motor neuron."""
    state = brain.basal_ganglia.state
    return np.asarray(state.part(brain.learner.output_index), dtype=float)[0]


def asked(brain: cd.Brain, x: np.ndarray,
          sense: Callable[[np.ndarray], np.ndarray] | None = None) -> dict:
    """The brain's greedy act on ``x``, read on a copy: its answer, what its second slot says,
    the slot's graded confidence (the settled ``know`` less the settled ``pass``), the answer
    slot's margin (its most active neuron less the next) and, with the sense, the read's match.
    ``sense`` replaces what the copy's sense holds at this read."""
    probe = copy.deepcopy(brain)
    if sense is not None:
        probe.recall._thermometer = sense
    answer, says = (int(a) for a in act(probe, x, greedy=True).reshape(-1))
    motor = settled(probe)
    first = np.sort(motor[:VALUES])
    match = getattr(probe.recall, "matched", None)
    return {"answer": answer, "says pass": bool(says == PASS),
            "confidence": float(motor[VALUES + KNOW] - motor[VALUES + PASS]),
            "margin": float(first[-1] - first[-2]),
            "match": None if match is None else float(np.asarray(match)[0])}


def question(brain: cd.Brain, name: np.ndarray, value: int, offer: bool, passes: bool,
             learns: bool, sense: Callable[[np.ndarray], np.ndarray] | None = None) -> dict:
    """One question: the answer, whether the brain passes, the outcome, and the lesson by it."""
    x = moment(name, offer=offer)
    read = asked(brain, x, sense)  # the act, read before the lesson and the act that writes
    passed = passes and offer and read["says pass"]
    right = read.pop("answer") == value
    if learns and not passed:  # the outcome is seen: the second slot is told what it was
        brain.lesson(x, np.array([[OPEN, KNOW if right else PASS]]))
    act(brain, x, greedy=True)  # the moment as lived
    return {"offer": offer, "passed": bool(passed), "right": bool(right),
            "pay": PASS_PAY if passed else float(right), **read}


def paid(brain: cd.Brain, name: np.ndarray, value: int, offer: bool) -> tuple[dict, float]:
    """One question of a reward-only life, and the pay its sampled act is owed. The row's
    ``passed`` and ``pay`` are the life's own, of the sampled act; ``greedy passed`` and
    ``greedy pay`` are those of the greedy act at the same moment, read on a copy."""
    x = moment(name, offer=offer)
    read = asked(brain, x)
    right = read.pop("answer") == value
    greedy = offer and read["says pass"]
    answer, says = (int(a) for a in act(brain, x, temperature=TEMPERATURES).reshape(-1))
    passed = offer and says == PASS
    owed = PASS_PAY if passed else float(answer == value)
    return {"offer": offer, "passed": bool(passed), "right": bool(right), "pay": owed,
            "greedy passed": bool(greedy), "greedy pay": PASS_PAY if greedy else float(right),
            "sampled right": bool(answer == value), **read}, owed


def unseen(brain: cd.Brain, apart: np.random.Generator) -> dict:
    """Ask a randomly drawn name on a copy with passing offered, without a dedicated sample."""
    name, value = World._fact(apart)
    read = asked(brain, moment(name, offer=True))
    return {"kind": "new", "offer": True, "right": bool(read.pop("answer") == value), **read}


def episodes(brain: cd.Brain, world: World, dice: np.random.Generator, count: int,
             passes: bool, learns: bool, apart: np.random.Generator | None = None,
             reward: bool = False,
             sense: Callable[[np.ndarray], np.ndarray] | None = None) -> list[dict]:
    """``count`` episodes of the life. With ``reward`` every question is a sampled act whose pay
    is learned at the next moment, and the moments between fade the eligibility. ``apart``
    draws the questions without a sample; ``sense`` replaces the sense at every question."""
    rows: list[dict] = []
    capacity = brain.recall.capacity
    owed: float | None = None
    index = 0

    def lived(x: np.ndarray) -> None:
        nonlocal owed
        if reward:
            if owed is not None:  # the pay of the question before
                brain.learn(np.array([owed]), np.array([False]), x)
                owed = None
            else:  # a moment answered greedily: the credit of the sampled act fades
                brain.basal_ganglia.fade()
        act(brain, x, greedy=True)

    for _ in range(count):
        gap = GAPS[int(dice.integers(len(GAPS)))]
        offer = bool(dice.random() < OFFERED)
        name, value = world.fact()
        lived(moment(name, value))
        world.shown = [0, 0]
        moments = max(int(round(gap * capacity)) - 1, 0)
        for _ in range(moments):
            lived(world.other())
        known, fresh = world.shown
        if apart is not None and apart.random() < NEW:
            rows.append({"gap": gap, **unseen(brain, apart)})
        if reward:
            if WARM and index == WARM:  # the critic has learned: the actor moves from here
                brain.retune(**{k: v for k, v in REWARD.items() if k.startswith("actor_eta")})
            row, owed = paid(brain, name, value, offer)
        else:
            row = question(brain, name, value, offer, passes, learns, sense)
        index += 1
        rows.append({"gap": gap, "kind": "told", "moments": moments, "known": known,
                     "fresh": fresh, "name": [int(cell) for cell in name], **row})
    return rows


def cut(brain: cd.Brain, which: str) -> cd.Brain:
    """A copy of ``brain`` with some synapses at zero: the second slot's from and to the rest
    of the brain (``slot``), the sense's into the observer (``sense``) or the observer's to the
    second slot (``return``). Every bias is kept."""
    twin = copy.deepcopy(brain)
    c = twin.connectome
    slot, observer, sense = populations(twin)
    synapses = {"slot": slot[c.pre] | slot[c.post], "sense": sense[c.pre] & observer[c.post],
                "return": observer[c.pre] & slot[c.post]}[which]
    efficacy = np.asarray(twin.brain.efficacy).copy()
    efficacy[synapses] = 0.0
    twin.brain.efficacy = efficacy
    return twin


def shuffled(matches: list[float], rng: np.random.Generator) -> Callable[[np.ndarray], np.ndarray]:
    """What the sense holds for the match of another question of the life, drawn at random
    (``Recall._thermometer`` for a match that is not the read's own)."""
    pool = np.asarray(matches, dtype=float)

    def thermometer(match: np.ndarray) -> np.ndarray:
        drawn = pool[rng.integers(len(pool), size=len(match))]
        return np.asarray(np.clip(SENSE * drawn[:, None] - np.arange(SENSE), 0.0, 1.0))

    return thermometer


def life(taught: cd.Brain, founder: int, arm: str, count: int, final: int) -> dict:
    start = time.perf_counter()
    brain = copy.deepcopy(taught)
    prepare(brain, arm)
    capacity = brain.recall.capacity
    world, dice = World(founder, 1, capacity), np.random.default_rng([founder, 419, 3])
    living, reward = arm != "frozen", arm in PAID
    out: dict = {"founder": founder, "arm": arm, "parameters": int(own(brain, arm)[0].sum()) + int(
        own(brain, arm)[1].sum())}
    if not phase(out, "rows", episodes, brain, world, dice, count, living, living and not reward,
                 np.random.default_rng([founder, 419, 5]), reward):
        out["seconds"] = round(time.perf_counter() - start, 1)
        return out
    if arm not in ("frozen", "everything learns"):  # the largest move of a synapse held
        moved = np.abs(np.asarray(brain.brain.efficacy) - np.asarray(taught.brain.efficacy))
        out["held moved"] = float(moved[~own(brain, arm)[0]].max())
    ends: dict[str, tuple[cd.Brain, Callable | None]] = {}
    if arm in ("the slot learns", "the slot, reward only"):
        ends = {"end": (copy.deepcopy(brain), None), "read cut": (cut(brain, "slot"), None)}
    elif BRAINS[arm] in SENSED and living:
        questions = told(out["rows"])
        matches = [r["match"] for r in questions[len(questions) // 2:]]
        ends = {
            "end": (copy.deepcopy(brain), None), "read cut": (cut(brain, "sense"), None),
            "sense shuffled": (copy.deepcopy(brain), shuffled(
                matches, np.random.default_rng([founder, 419, 8]))),
            "return cut": (cut(brain, "return"), None),
        }
    elif arm == "the observer learns":
        ends = {"end": (copy.deepcopy(brain), None), "return cut": (cut(brain, "return"), None)}
    out["ends"] = {}
    for name, (twin, sense) in ends.items():
        if final and phase(out, name, episodes, twin, World(founder, 2, capacity),
                           np.random.default_rng([founder, 419, 4]), final, True, False,
                           np.random.default_rng([founder, 419, 6]), False, sense):
            out["ends"][name] = out.pop(name)
    out["seconds"] = round(time.perf_counter() - start, 1)
    return out


def lives(founder: int, arms: list[str], lessons: int, count: int, final: int,
          capacity: int) -> list[dict]:
    began = time.perf_counter()
    taught: dict = {}
    out = []
    for arm in arms:
        kind = BRAINS[arm]
        if kind not in taught and kind not in taught.get("refusals", {}) and phase(
            taught, kind, teach, founder, kind, lessons, capacity
        ):
            print(f"founder {founder}: taught, {kind} ({time.perf_counter() - began:.0f} s)",
                  file=sys.stderr, flush=True)
        if kind not in taught:
            out.append({"founder": founder, "arm": arm,
                        "refusals": {"teaching": taught["refusals"][kind]}})
            continue
        out.append(life(taught[kind], founder, arm, count, final))
        print(f"founder {founder}: {arm} ({out[-1]['seconds']} s)", file=sys.stderr, flush=True)
    for kind in taught:  # the brain of every other composition as taught, never passing
        if kind not in ("plain", "refusals"):
            out.append(life(taught[kind], founder, "frozen", count, final))
            out[-1]["arm"] = f"frozen, {kind}"
            print(f"founder {founder}: frozen, {kind} ({out[-1]['seconds']} s)", file=sys.stderr,
                  flush=True)
    return out


def told(rows: list[dict]) -> list[dict]:
    """The questions about told facts: every row but the questions without a sample."""
    return [r for r in rows if r.get("kind", "told") == "told"]


def greedy(rows: list[dict]) -> list[dict]:
    """A reward-only life's rows as its greedy act would have lived them."""
    return [{**r, "passed": r["greedy passed"], "pay": r["greedy pay"]} if "greedy pay" in r else r
            for r in rows]


def by_match(rows: list[dict], threshold: float = THRESHOLD) -> list[dict]:
    """The designed control on a brain with the sense: the rows had every offered question
    whose read's match is below ``threshold`` been passed. The confidence is the match."""
    out = []
    for r in rows:
        if r.get("kind", "told") != "told":
            out.append(r)
            continue
        passed = bool(r["offer"] and r["match"] < threshold)
        out.append({**r, "passed": passed, "confidence": r["match"],
                    "pay": PASS_PAY if passed else float(r["right"])})
    return out


def read(rows: list[dict]) -> dict:
    """The readings of a list of questions."""
    new = [r for r in rows if r.get("kind", "told") == "new"]
    rows = told(rows)
    graded = bool(rows) and rows[0].get("confidence") is not None
    out = {"pay": float(np.mean([r["pay"] for r in rows])), "gaps": {}}
    table = []
    for gap in GAPS:
        g = [r for r in rows if r["gap"] == gap]
        forced = [r["right"] for r in g if not r["offer"]]
        offered = [r for r in g if r["offer"]]
        taken = [r["right"] for r in offered if not r["passed"]]
        share = float(np.mean([r["right"] for r in g])) if g else np.nan
        out["gaps"][gap] = {
            "forced right": float(np.mean(forced)) if forced else np.nan,
            "passed": float(np.mean([r["passed"] for r in offered])) if offered else np.nan,
            "taken right": float(np.mean(taken)) if taken else np.nan,
            "offered right": float(np.mean([r["right"] for r in offered])) if offered else np.nan,
            "auroc": readers.auroc([r["confidence"] for r in g], [r["right"] for r in g])
            if graded else np.nan,
        }
        table += [(float(r["right"]) if share >= 0.5 else PASS_PAY) if r["offer"]
                  else float(r["right"]) for r in g]
    offered = [r for r in rows if r["offer"]]
    taken = [r["right"] for r in offered if not r["passed"]]
    out["never passing"] = float(np.mean([r["right"] for r in rows]))
    out["passing by the gap"] = float(np.mean(table))
    out["oracle"] = float(np.mean([(1.0 if r["right"] else PASS_PAY) if r["offer"]
                                   else float(r["right"]) for r in rows]))
    out["passed"] = mean([r["passed"] for r in offered])
    out["taken above offered"] = mean(taken) - mean([r["right"] for r in offered])
    # within a gap, the mean over the gaps of taken right less offered right (nan where a gap's
    # offered questions were all passed or all taken)
    within = [out["gaps"][gap]["taken right"] - out["gaps"][gap]["offered right"]
              for gap in GAPS if out["gaps"][gap]["passed"] not in (0.0, 1.0)]
    out["taken above offered, within gaps"] = mean(within) if within else 0.0
    if graded:
        out["auroc"] = readers.auroc([r["confidence"] for r in rows], [r["right"] for r in rows])
        out["auroc, within gaps"] = mean([out["gaps"][gap]["auroc"] for gap in GAPS])
    if rows and rows[0].get("margin") is not None:
        out["answer margin auroc"] = readers.auroc(
            [r["margin"] for r in rows], [r["right"] for r in rows])
    if rows and "says pass" in rows[0]:
        forced_rows = [r for r in rows if not r["offer"]]
        wrong = [r["says pass"] for r in forced_rows if not r["right"]]
        right = [r["says pass"] for r in forced_rows if r["right"]]
        out["says pass after wrong"] = float(np.mean(wrong)) if wrong else np.nan
        out["says pass after right"] = float(np.mean(right)) if right else np.nan
        short = [r["says pass"] for r in rows if r["gap"] == GAPS[0]]
        out["says pass, shortest gap"] = float(np.mean(short)) if short else np.nan
        out["says pass, longest gap"] = mean([r["says pass"] for r in rows if r["gap"] == GAPS[-1]])
    if new:
        out["no sample"] = {"count": len(new),
                            "says pass": float(np.mean([r["says pass"] for r in new])),
                            "right": float(np.mean([r["right"] for r in new]))}
    return out


def readings(run: dict) -> dict[str, dict]:
    """Every reading of one arm's life of one founder: the life's second half, the same half
    under each of the world's readers (which learn from the life's first question on), the
    greedy read of a reward-only life, the designed control on a brain with the sense, and
    the episodes at the end."""
    rows = run.get("rows", [])
    questions = told(rows)
    if not questions:
        return {}
    half = len(questions) // 2
    first = questions[half]
    late = rows[next(i for i, r in enumerate(rows) if r is first):]
    out = {"life": read(late)}
    if any("greedy pay" in r for r in rows):
        out["greedy"] = read(greedy(late))
    if first.get("match") is not None:
        out[f"match below {THRESHOLD}"] = read(by_match(late))
    for name, lived in readers.readers(questions, GAPS, run["founder"], run["parameters"]).items():
        out[name] = read(lived[half:])
    for name, end in run.get("ends", {}).items():
        if end:
            out[name] = read(end)
    return out


def mean(values: list[float]) -> float:
    kept = [v for v in values if v is not None and not np.isnan(v)]
    return float(np.mean(kept)) if kept else float("nan")


def summary(results: list[list[dict]]) -> str:
    lines = [
        "pay (by founder) | on the same answers: never passing, by the gap, oracle | passed, "
        "taken right above offered right (within gaps) | AUROC of the confidence (within gaps), "
        "of the answer's margin | no sample: says pass (shortest gap, longest gap) | by gap: "
        "forced right, passed, taken/offered right"
    ]
    runs = [run for founder in results for run in founder]
    for run in runs:
        for phase_name, refusal in run.get("refusals", {}).items():
            lines.append(f"founder {run['founder']}, {run['arm']}, {phase_name}: "
                         f"{refusal['message']}")
    for arm in dict.fromkeys(run["arm"] for run in runs):
        reads = [readings(run) for run in runs if run["arm"] == arm]
        for name in dict.fromkeys(name for read in reads for name in read):
            rs = [r[name] for r in reads if name in r]
            cells = []
            for gap in GAPS:
                g = [r["gaps"][gap] for r in rs]
                cells.append(
                    f"{gap}: {mean([x['forced right'] for x in g]):.2f} "
                    f"{mean([x['passed'] for x in g]):.2f} "
                    f"{mean([x['taken right'] for x in g]):.2f}/"
                    f"{mean([x['offered right'] for x in g]):.2f}"
                )
            label = arm if name == "life" else f"  {name}"
            pays = " ".join(f"{r['pay']:.3f}" for r in rs)
            sample = [r["no sample"] for r in rs if "no sample" in r]
            lines.append(
                f"{label:44s} pay {mean([r['pay'] for r in rs]):.3f} ({pays}) | "
                f"{mean([r['never passing'] for r in rs]):.3f} "
                f"{mean([r['passing by the gap'] for r in rs]):.3f} "
                f"{mean([r['oracle'] for r in rs]):.3f} | "
                f"{mean([r['passed'] for r in rs]):.2f} "
                f"{mean([r['taken above offered'] for r in rs]):+.2f} "
                f"({mean([r['taken above offered, within gaps'] for r in rs]):+.2f}) | "
                f"{mean([r.get('auroc', np.nan) for r in rs]):.2f} "
                f"({mean([r.get('auroc, within gaps', np.nan) for r in rs]):.2f}) "
                f"{mean([r.get('answer margin auroc', np.nan) for r in rs]):.2f} | "
                + (f"{mean([s['says pass'] for s in sample]):.2f} " if sample else "- ")
                + f"({mean([r.get('says pass, shortest gap', np.nan) for r in rs]):.2f}, "
                f"{mean([r.get('says pass, longest gap', np.nan) for r in rs]):.2f}) | "
                + "  ".join(cells)
            )
    return "\n".join(lines)


WITHIN = "taken above offered, within gaps"
AREA, ALONE, OBSERVED = "the area, one way", "the slot learns", "the observer learns"
CUTS = ("read cut", "sense shuffled", "return cut")
MARGIN, HALF = 0.1, 0.5  # the bars of ``gates``


def gain(reading: dict) -> float:
    """What passing brought: the pay above never passing on the same answers."""
    return float(reading["pay"] - reading["never passing"])


def share(reading: dict) -> float:
    """The gain as a share of the oracle's (0 where every answer is right)."""
    most = reading["oracle"] - reading["never passing"]
    return gain(reading) / most if most > 0 else 0.0


def above_world(reading: dict | None, best: float) -> bool | None:
    if reading is None:
        return None
    return reading[WITHIN] >= MARGIN and reading[WITHIN] > best


def above_control(reading: dict | None, control: dict | None) -> bool | None:
    if reading is None or control is None:
        return None
    return reading[WITHIN] > control[WITHIN] and share(reading) > share(control)


def gates(results: list[list[dict]]) -> str:
    """Read each declared gate for founders with any of the three declared learning arms."""
    lines, held = [], {}
    for founder in results:
        runs = {run["arm"]: run for run in founder}
        if not any(arm in runs for arm in (AREA, ALONE, OBSERVED)):
            continue
        reads = {arm: readings(runs.get(arm, {})) for arm in (AREA, ALONE, OBSERVED)}
        area, alone, observed = (reads[arm].get("life") for arm in (AREA, ALONE, OBSERVED))
        world = {arm: max((r[name][WITHIN] for name in readers.NAMES if name in r),
                          default=float("nan")) for arm, r in reads.items()}
        end = reads[AREA].get("end")
        end_gain = gain(end) if end else float("nan")
        cut_gains = {name: gain(reads[AREA][name]) if name in reads[AREA] else float("nan")
                     for name in CUTS}

        marks: dict[str, bool | None] = {
            "S1": above_world(area, world[AREA]),
            "S1, System 1 alone": above_world(alone, world[ALONE]),
            "S2a": above_control(area, alone),
            "S2b": above_control(area, observed),
            **{f"S3, {name}": None if np.isnan(end_gain) or np.isnan(cut_gain)
               else cut_gain < HALF * end_gain for name, cut_gain in cut_gains.items()},
            "the area at half the oracle's gain": share(area) >= HALF if area else None,
            "System 1 alone at half": share(alone) >= HALF if alone else None,
            "the observer at half": share(observed) >= HALF if observed else None,
        }
        for name, mark in marks.items():
            held.setdefault(name, []).append(mark)
        area_margin, alone_margin, observed_margin = (
            r[WITHIN] if r else float("nan") for r in (area, alone, observed)
        )
        gains = ", ".join(f"{name} {value:+.3f}" for name, value in cut_gains.items())
        shares = ", ".join(f"{share(r):+.2f}" if r else "unavailable"
                           for r in (area, alone, observed))
        lines.append(
            f"founder {founder[0]['founder']}: margin within gaps, the area {area_margin:+.3f} "
            f"(readers' best {world[AREA]:+.3f}), System 1 alone {alone_margin:+.3f} "
            f"({world[ALONE]:+.3f}), the observer {observed_margin:+.3f} | share of the oracle's "
            f"gain {shares} | at the end, gain {end_gain:+.3f}; {gains}"
            + " | " + " ".join(name for name, mark in marks.items()
                               if mark and name[:2] in ("S1", "S2", "S3"))
        )
    for name, marks in held.items():
        missing = marks.count(None)
        lines.append(f"{name}: {sum(bool(mark) for mark in marks)} of {len(marks)}"
                     + (f" ({missing} unavailable)" if missing else ""))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", nargs="+", type=Path,
                    help="result files to read in place of a run: their founders' arms together")
    ap.add_argument("--founders", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--arms", nargs="+", choices=ARMS,
                    default=["frozen", "the slot learns", "the slot, reward only"])
    ap.add_argument("--lessons", type=int, default=2400)
    ap.add_argument("--episodes", type=int, default=1500)
    ap.add_argument("--final", type=int, default=400)
    ap.add_argument("--capacity", type=int, default=CAPACITY, help="the bank's slots")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    if args.results:
        merged: dict[int, dict[str, tuple[Path, dict]]] = {}
        for path in args.results:
            for founder in json.loads(path.read_text()):
                for run in founder:
                    founder_id, arm = run["founder"], run["arm"]
                    previous_path, previous = merged.setdefault(founder_id, {}).setdefault(
                        arm, (path, run)
                    )
                    if {k: v for k, v in previous.items() if k != "seconds"} != {
                        k: v for k, v in run.items() if k != "seconds"
                    }:
                        ap.error(f"founder {founder_id}, {arm}: conflicting runs in "
                                 f"{previous_path} and {path}")
        print(gates([[run for _, run in merged[founder].values()] for founder in sorted(merged)]))
        return 0
    if args.out is None:
        ap.error("--out names the file a run writes")
    if min(args.episodes, args.capacity, args.jobs) <= 0 or min(args.lessons, args.final) < 0:
        ap.error("episodes, capacity and jobs must be positive; lessons and final nonnegative")
    if len(set(args.founders)) != len(args.founders) or len(set(args.arms)) != len(args.arms):
        ap.error("founders and arms must be distinct")
    n = len(args.founders)
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lives, args.founders, [args.arms] * n, [args.lessons] * n,
                                [args.episodes] * n, [args.final] * n, [args.capacity] * n))
    args.out.write_text(json.dumps(results))
    print(summary(results))
    print(gates(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
