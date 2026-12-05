"""The playroom's control arms: a lookup table and a delta-rule readout that live through the same
door as a brain, on the same caregiver (rule 4 of #109: a test either passes is kept as a reading
and sets no bar).

**The table** (``TablePlayer``) keys a thing by the cells its eyes' hue, shape, size and material
light (its place left out). When a word comes with a thing in view it counts the word with the
thing. At its turn it says the answer paid before for the thing and the word that came with the
turn, else the word counted most with the thing, else a word drawn among those it has had; a
reward keeps the answer it paid.

**The readout** (``ReadoutPlayer``) reads a brain's code (``Brain.observation_code``; the brain
gives its code and does not live). When a word comes with a thing in view, the code of the
moment without the word is taught that word by the delta rule; at its turn it reads the code of
the whole moment and chooses a word by softmax at ``temperature``; a reward teaches the chosen
word's weight by the delta rule.

Both say a word in the text sense and are read by the trainer as a brain's word is.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from head import IDENTITY, Head

import cadence as cd


def _read(body: Head, observation: dict[str, Any]) -> str | None:
    word = observation.get(body.hearing)
    return None if word is None else body.read(word)


def _thing(observation: dict[str, Any]) -> tuple | None:
    eyes = observation.get("eyes")
    if eyes is None:
        return None
    return tuple((f, tuple(np.asarray(eyes[f]).reshape(-1, 8).argmax(axis=1).tolist()))
                 for f in IDENTITY)


class TablePlayer:
    def __init__(self, body: Head, rng: np.random.Generator) -> None:
        self.body, self.rng = body, rng
        self.counts: dict[tuple, dict[str, int]] = {}
        self.paid: dict[tuple, str] = {}
        self.words: list[str] = []
        self.last: tuple[tuple, str] | None = None

    def moment(self, observation: dict[str, Any], reward: float | None, turn: bool
               ) -> tuple[np.ndarray | None, list[int]]:
        if reward is not None and reward > 0 and self.last is not None:
            self.paid[self.last[0]] = self.last[1]
        self.last = None
        word, thing = _read(self.body, observation), _thing(observation)
        if word is not None and word not in self.words:
            self.words.append(word)
        if not turn:
            if word is not None and thing is not None:
                row = self.counts.setdefault(thing, {})
                row[word] = row.get(word, 0) + 1
            return None, []
        key = (thing, word)
        counted = self.counts.get(thing)
        if key in self.paid:
            answer = self.paid[key]
        elif counted:
            answer = max(counted, key=lambda w: (counted[w], w))
        elif self.words:
            answer = self.words[int(self.rng.integers(len(self.words)))]
        else:
            return None, []
        self.last = (key, answer)
        return self.body.text(answer), []

    def focus(self) -> None:
        return None


class ReadoutPlayer:
    def __init__(self, brain: cd.Brain, body: Head, rng: np.random.Generator, *,
                 rate: float = 0.5, temperature: float = 0.15) -> None:
        self.brain, self.body, self.rng = brain, body, rng
        self.rate, self.temperature = rate, temperature
        self.words = body.lexicon.words
        self.w = np.zeros((int(brain.code_width), len(self.words)))
        self.last: tuple[np.ndarray, int] | None = None

    def _code(self, observation: dict[str, Any]) -> np.ndarray:
        return np.asarray(self.brain.observation_code(observation), dtype=np.float64)[0]

    def moment(self, observation: dict[str, Any], reward: float | None, turn: bool
               ) -> tuple[np.ndarray | None, list[int]]:
        if reward is not None and self.last is not None:
            x, choice = self.last
            self.w[:, choice] += self.rate * x * (reward - float(x @ self.w[:, choice]))
        self.last = None
        word = _read(self.body, observation)
        if not turn:
            if word is not None and "eyes" in observation:
                x = self._code({k: v for k, v in observation.items() if k != self.body.hearing})
                target = np.zeros(len(self.words))
                target[self.words.index(word)] = 1.0
                self.w += self.rate * np.outer(x, target - x @ self.w)
            return None, []
        x = self._code(observation)
        logits = x @ self.w
        p = np.exp((logits - logits.max()) / self.temperature)
        choice = int(self.rng.choice(len(self.words), p=p / p.sum()))
        self.last = (x, choice)
        return self.body.text(self.words[choice]), []

    def focus(self) -> None:
        return None
