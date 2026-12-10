"""Readers of what the world shows, and the sensitivity of a confidence (#419, rule 4 of #109).

A decider that reads only the shown trial (the delay, the words, what the gap told) takes a
question at the same rate whether the brain's memory held or not. These readers live the same
life as the brain's second slot, on the same answers: before each question a reader forecasts
whether the answer will be right from what the world shows of the question, passes an offered
question where the forecast is below one half, and learns from every outcome it sees (every
question it did not pass, as the slot does). None reads the brain.

- ``Table``: a running share right for each key of the shown trial (the gap; the gap and the
  count of known facts told again within it);
- ``Delta``: a delta-rule readout of the shown trial's code (``shown``);
- ``Perceptron``: a network of one hidden layer on the same code, sized to the slot's parameter
  count. This machine holds no transformer library; the issue's transformer reading is left out.

``auroc`` is the type-2 sensitivity of a graded confidence: the chance that a right answer is
held with more confidence than a wrong one (0.5: none).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

NAME = 32  # the name's cells in the chamber's observation
PASS_PAY = 0.5


def auroc(confidence: Sequence[float], right: Sequence[bool]) -> float:
    """The chance that a right answer's confidence exceeds a wrong one's, ties counted half;
    nan where every answer is right or every answer is wrong."""
    c = np.asarray(confidence, dtype=float)
    y = np.asarray(right, dtype=bool)
    if not y.any() or y.all():
        return float("nan")
    order = np.argsort(c, kind="mergesort")
    ranks = np.empty(len(c))
    ranks[order] = np.arange(1, len(c) + 1)
    for value in np.unique(c):  # ties share the mean rank
        tied = c == value
        if tied.sum() > 1:
            ranks[tied] = ranks[tied].mean()
    hits, misses = int(y.sum()), int((~y).sum())
    return float((ranks[y].sum() - hits * (hits + 1) / 2) / (hits * misses))


def shown(row: dict, gaps: Sequence[float]) -> np.ndarray:
    """What the world shows of a question: the name's cells, whether passing is offered, the
    gap (a cell for each of the chamber's gaps and its length in capacities), the share of the
    gap's moments that told a known fact again, and a constant."""
    x = np.zeros(NAME + 1 + len(gaps) + 3)
    x[np.asarray(row["name"], dtype=int)] = 1.0
    x[NAME] = float(row["offer"])
    x[NAME + 1 + list(gaps).index(row["gap"])] = 1.0
    x[-3] = row["gap"]
    x[-2] = row["known"] / max(row["known"] + row["fresh"], 1)
    x[-1] = 1.0
    return x


class Table:
    """The share right of the seen outcomes under each key; a key without one forecasts right."""

    def __init__(self, key: Callable[[dict], tuple]) -> None:
        self.key = key
        self.seen: dict[tuple, list[float]] = {}

    def forecast(self, row: dict, x: np.ndarray) -> float:
        count, right = self.seen.get(self.key(row), (0.0, 0.0))
        return right / count if count else 1.0

    def learn(self, row: dict, x: np.ndarray, right: float) -> None:
        held = self.seen.setdefault(self.key(row), [0.0, 0.0])
        held[0] += 1.0
        held[1] += right


class Delta:
    """A delta-rule readout of the shown code: ``w`` steps by ``rate`` times the error along the
    code at unit length. It starts forecasting right (the constant's weight at one)."""

    def __init__(self, width: int, rate: float) -> None:
        self.w = np.zeros(width)
        self.w[-1] = 1.0
        self.rate = rate

    def forecast(self, row: dict, x: np.ndarray) -> float:
        return float(self.w @ x)

    def learn(self, row: dict, x: np.ndarray, right: float) -> None:
        self.w += self.rate * (right - self.w @ x) * x / (x @ x)


class Perceptron:
    """One hidden layer of ``hidden`` tanh units and a logistic output, taught one outcome at a
    time by the gradient of the cross-entropy at ``rate``. It starts forecasting right."""

    def __init__(self, width: int, hidden: int, rate: float, seed: int) -> None:
        rng = np.random.default_rng([seed, 419, 7])
        self.a = rng.normal(0.0, 1.0 / np.sqrt(width), (hidden, width))
        self.b = np.zeros(hidden)
        self.c = np.zeros(hidden)
        self.d = 1.0
        self.rate = rate

    @property
    def parameters(self) -> int:
        return self.a.size + self.b.size + self.c.size + 1

    def _hidden(self, x: np.ndarray) -> np.ndarray:
        return np.tanh(self.a @ x + self.b)

    def forecast(self, row: dict, x: np.ndarray) -> float:
        return float(1.0 / (1.0 + np.exp(-(self.c @ self._hidden(x) + self.d))))

    def learn(self, row: dict, x: np.ndarray, right: float) -> None:
        h = self._hidden(x)
        error = right - 1.0 / (1.0 + np.exp(-(self.c @ h + self.d)))
        back = error * self.c * (1.0 - h * h)
        self.c += self.rate * error * h
        self.d += self.rate * error
        self.a += self.rate * np.outer(back, x)
        self.b += self.rate * back


def lived(reader: Table | Delta | Perceptron, rows: list[dict],
          gaps: Sequence[float]) -> list[dict]:
    """The reader's life on the brain's answers, in order: each question's forecast, whether the
    reader passes it (offered, and forecast right below one half), and its pay. It learns from
    the outcomes it sees."""
    out = []
    for row in rows:
        x = shown(row, gaps)
        forecast = reader.forecast(row, x)
        passed = bool(row["offer"] and forecast < 0.5)
        if not passed:
            reader.learn(row, x, float(row["right"]))
        out.append({"gap": row["gap"], "offer": row["offer"], "right": row["right"],
                    "passed": passed, "confidence": forecast,
                    "pay": PASS_PAY if passed else float(row["right"])})
    return out


RATES = (0.01, 0.03, 0.1, 0.3)  # each learning reader is read at every rate; the best is kept
NAMES = ("table by the gap", "table by the gap and the known facts told", "delta-rule readout",
         "perceptron")  # the readers of ``readers``


def readers(rows: list[dict], gaps: Sequence[float], seed: int, parameters: int) -> dict:
    """Every world reader's life on ``rows`` (the told questions of one life, in order). A
    learning reader is read at each of ``RATES`` and kept at the rate of the highest pay over the
    life's second half, a choice made after the fact in the reader's favour."""
    width = len(shown(rows[0], gaps))
    hidden = max(1, (parameters - 1) // (width + 2))
    half = len(rows) // 2
    out = {
        "table by the gap": lived(Table(lambda r: (r["gap"],)), rows, gaps),
        "table by the gap and the known facts told": lived(
            Table(lambda r: (r["gap"], r["known"] // 3)), rows, gaps),
    }
    for name, make in (
        ("delta-rule readout", lambda rate: Delta(width, rate)),
        ("perceptron", lambda rate: Perceptron(width, hidden, rate, seed)),
    ):
        lives = [lived(make(rate), rows, gaps) for rate in RATES]
        pays = [float(np.mean([r["pay"] for r in life[half:]])) for life in lives]
        out[name] = lives[int(np.argmax(pays))]
    return out
