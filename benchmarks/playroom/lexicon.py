"""The playroom's words: each founder's lexicon of words as text, and the trainer's reading.

**Words.** ``WORDS`` gives every word the playroom says with the facet it names: a kind, a colour,
a shape, a size, a material, a category, being eaten, a question word, a function word or a word
of the caregiver's routine. A step adds words (``Lexicon.add``) and takes none away.

**Text.** Words are text: the caregiver says one word a moment, a brain says one word a moment,
and a person types and reads the words themselves. A word reaches a brain through a sense of
``WIDTH`` cells in which it lights ``ON`` cells drawn for the founder and the word alone
(``Lexicon.code``), a token with no form of its own: the same word lights other cells in another
founder's lexicon, no cells are chosen by hand, and adding words never changes an earlier word's
cells. A brain says a word in the same sense (``compose(voice="text")``), and the trainer reads
what it said as the word whose cells are nearest (``Lexicon.read``).
"""

from __future__ import annotations

import hashlib

import numpy as np

WIDTH, ON = 128, 6
OVERLAP = 2  # two words of one lexicon share at most this many cells

WORDS: dict[str, str] = {
    **{k: "kind" for k in ("apple", "banana", "pear", "cookie", "ball", "block", "duck", "car",
                           "cup", "key", "spoon", "sock")},
    **{c: "colour" for c in ("red", "yellow", "green", "blue", "white")},
    **{s: "shape" for s in ("round", "long", "flat")},
    **{s: "size" for s in ("big", "small")},
    **{m: "material" for m in ("wood", "plastic", "metal", "cloth", "rubber", "china")},
    **{c: "category" for c in ("fruit", "toy", "food")},
    "eat": "edible",
    **{q: "question" for q in ("what", "which", "where", "is", "can")},
    **{f: "function" for f in ("colour", "shape", "size", "this", "that", "the", "a", "it",
                               "yes", "no", "and", "you", "made", "of")},
    **{r: "routine" for r in ("look", "good", "here")},
}


def _key(word: str) -> int:
    return int.from_bytes(hashlib.sha256(word.encode()).digest()[:8], "little")


class Lexicon:
    """One founder's words: each word's cells, and the trainer's reading of a said word."""

    def __init__(self, founder: int, words: dict[str, str] | None = None) -> None:
        self.founder = int(founder)
        self.facets: dict[str, str] = {}
        self.codes: dict[str, np.ndarray] = {}
        self._table = np.zeros((0, WIDTH))
        self.add(WORDS if words is None else words)

    @property
    def words(self) -> list[str]:
        return list(self.codes)

    def add(self, words: dict[str, str]) -> None:
        """Add words (word to facet); a word already held keeps its cells."""
        for word, facet in words.items():
            if word in self.codes:
                continue
            for attempt in range(1000):
                rng = np.random.default_rng((self.founder, 13, _key(word), attempt))
                code = np.zeros(WIDTH)
                code[rng.choice(WIDTH, size=ON, replace=False)] = 1.0 / np.sqrt(ON)
                if all(np.sum((code > 0) & (other > 0)) <= OVERLAP
                       for other in self.codes.values()):
                    break
            else:
                raise RuntimeError(f"no free cells for {word!r}")
            self.codes[word] = code
            self.facets[word] = facet
        self._table = np.stack(list(self.codes.values()))

    def code(self, word: str) -> np.ndarray:
        """The cells ``word`` lights, ``(1, WIDTH)``."""
        return self.codes[word][None, :].copy()

    def read(self, code: np.ndarray) -> str | None:
        """The word a said code is read as: the word whose cells are nearest; None for none."""
        code = np.asarray(code, dtype=np.float64).reshape(-1)
        if not np.any(code):
            return None
        return self.words[int(np.argmax(self._table @ code))]
