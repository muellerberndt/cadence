"""The playroom's words: each founder's lexicon of sound forms, the voices that say them, and the
trainer's ear.

**Words.** ``WORDS`` gives every word the playroom says with the facet it names: a kind, a colour,
a shape, a size, a material, a category, being eaten, a question word, a function word or a word
of the caregiver's routine. A step adds words (``Lexicon.add``) and takes none away. The glosses
are English for reading the logs; a brain never receives a gloss.

**Sound forms.** Each founder hears its own lexicon: a word's form is a string of syllables
drawn for that founder from its own inventory of consonants and vowels (``Inventory``), one
syllable for a question or function word and one to three for the rest. A form is drawn from the
founder and the word alone, so adding words never changes an earlier word's form, and two words
of one lexicon never share a form. The same word sounds unrelated in two founders' lexicons.

**Voices.** A take of a form is said by one of ``VOICES``: a voice has a vocal tract that shifts
every band, a pitch whose harmonics ripple across the bands, a rate, a spectral tilt, a breath
and a loudness, and each take varies its timing and level, with the room's noise. ``HELD_OUT``
voices are kept from every lesson. A take is log-mel frames (40 bands); the brain's ear hears it
as one code (``cadence.senses.Ear``). A phrase is the words run together in one breath, one
take.

**The written form** of each word is a control: a sparse binary code of ``WRITTEN`` cells, drawn
for the founder and the word as its sound form is.

**The trainer's ear** knows what a take says by the nearest word (``Lexicon.heard``): a template
of each word in each voice, held-out voices included, and the word whose nearest template is the
nearest. It measures; it is never part of a brain.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from cadence.senses import Ear

BANDS = 40
WRITTEN, WRITTEN_ON = 64, 4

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
SHORT = ("question", "function")  # facets whose words are one syllable


@dataclass(frozen=True)
class Voice:
    tract: float  # every band's place scaled by it
    pitch: float  # bands between the harmonics' ripples
    rate: float
    tilt: float  # level added from the lowest band to the highest
    breath: float  # noise on the upper bands
    loud: float


def _voices(n: int = 8, seed: int = 2026) -> tuple[Voice, ...]:
    rng = np.random.default_rng((seed, 5))
    return tuple(Voice(float(rng.uniform(0.88, 1.12)), float(rng.uniform(2.5, 6.0)),
                       float(rng.uniform(0.85, 1.2)), float(rng.uniform(-1.5, 1.5)),
                       float(rng.uniform(0.0, 0.4)), float(rng.uniform(-1.0, 1.0)))
                 for _ in range(n))


VOICES = _voices()
HELD_OUT = (6, 7)  # voices no lesson uses
CAREGIVER = 0  # the caregiver's own voice
NEUTRAL = Voice(1.0, 0.0, 1.0, 0.0, 0.0, 0.0)


def _key(word: str) -> int:
    return int.from_bytes(hashlib.sha256(word.encode()).digest()[:8], "little")


@dataclass(frozen=True)
class Inventory:
    """A founder's sounds: consonants as (band, width, frames, level) and vowels as (first
    formant's band, second formant's band, frames)."""

    consonants: tuple[tuple[float, float, int, float], ...]
    vowels: tuple[tuple[float, float, int], ...]

    @classmethod
    def drawn(cls, founder: int) -> Inventory:
        rng = np.random.default_rng((founder, 11))
        consonants = tuple((float(rng.uniform(6, 36)), float(rng.uniform(1.5, 5.0)),
                            int(rng.integers(2, 5)), float(rng.uniform(2.5, 4.5)))
                           for _ in range(8))
        vowels: list[tuple[float, float, int]] = []
        while len(vowels) < 6:  # vowels at least four bands apart in their two formants
            v = (float(rng.uniform(4, 14)), float(rng.uniform(16, 34)), int(rng.integers(7, 13)))
            if all(abs(v[0] - w[0]) + abs(v[1] - w[1]) >= 4.0 for w in vowels):
                vowels.append(v)
        return cls(consonants, tuple(vowels))


class Lexicon:
    """One founder's words: sound forms, written forms, takes in voices, and the trainer's ear."""

    def __init__(self, founder: int, ear: Ear, words: dict[str, str] | None = None) -> None:
        if ear.bands != BANDS:
            raise ValueError(f"the playroom's words are {BANDS} bands; the ear has {ear.bands}")
        self.founder = int(founder)
        self.ear = ear
        self.inventory = Inventory.drawn(self.founder)
        self.facets: dict[str, str] = {}
        self.forms: dict[str, tuple[tuple[int, int], ...]] = {}
        self.written_forms: dict[str, np.ndarray] = {}
        self.templates = np.zeros((1 + len(VOICES), 0, ear.width))  # (voice, word, width)
        self.add(WORDS if words is None else words)

    @property
    def words(self) -> list[str]:
        return list(self.forms)

    def add(self, words: dict[str, str]) -> None:
        """Add words (gloss to facet); a word already held keeps its form."""
        taken = set(self.forms.values())
        for word, facet in words.items():
            if word in self.forms:
                continue
            for attempt in range(1000):
                rng = np.random.default_rng((self.founder, 13, _key(word), attempt))
                syllables = 1 if facet in SHORT else int(rng.choice([1, 2, 2, 2, 3]))
                form = tuple((int(rng.integers(len(self.inventory.consonants))),
                              int(rng.integers(len(self.inventory.vowels))))
                             for _ in range(syllables))
                if form not in taken:
                    break
            else:
                raise RuntimeError(f"no free form for {word!r}")
            taken.add(form)
            self.forms[word] = form
            self.facets[word] = facet
            rng = np.random.default_rng((self.founder, 17, _key(word)))
            code = np.zeros(WRITTEN)
            code[rng.choice(WRITTEN, size=WRITTEN_ON, replace=False)] = 1.0
            self.written_forms[word] = code / np.sqrt(WRITTEN_ON)
        self.templates = np.stack([
            np.concatenate([self.ear.code(self.frames([w], voice, None)) for w in self.forms])
            for voice in (NEUTRAL, *VOICES)])

    def frames(self, words: list[str], voice: Voice, rng: np.random.Generator | None,
               noise: float = 0.3) -> np.ndarray:
        """Log-mel frames ``(time, BANDS)`` of ``words`` run together in ``voice``; ``rng`` None
        says them without variation or noise."""
        band = np.arange(BANDS)[None, :]
        segments = []
        for word in words:
            for c, v in self.forms[word]:
                place, width, length, level = self.inventory.consonants[c]
                f1, f2, vlength = self.inventory.vowels[v]
                for centres, widths, levels, frames in (
                        ((place,), (width,), (level,), length),
                        ((f1, f2), (2.5, 3.0), (4.0, 3.0), vlength)):
                    stretch = voice.rate * (1.0 if rng is None else rng.uniform(0.9, 1.1))
                    n = max(1, int(round(frames * stretch)))
                    seg = np.full((n, BANDS), -4.0)
                    for centre, w, lv in zip(centres, widths, levels, strict=True):
                        seg = seg + lv * np.exp(-0.5 * ((band - centre * voice.tract) / w) ** 2)
                    segments.append(seg)
        said = np.concatenate(segments)
        said = said + voice.tilt * (band / (BANDS - 1) - 0.5)
        if voice.pitch > 0:
            said = said + 0.6 * np.cos(2 * np.pi * band / voice.pitch) * (band < 24)
        if rng is not None:
            said = said + voice.loud + rng.uniform(-0.5, 0.5)
            said = said + noise * rng.normal(size=said.shape)
            said = said + voice.breath * rng.normal(size=said.shape) * (band >= 24)
        return said

    def take(self, words: str | list[str], voice: int, rng: np.random.Generator,
             noise: float = 0.3) -> np.ndarray:
        """One take of a word, or of a phrase in one breath, by voice ``voice``, as the brain's
        ear codes it ``(1, width)``."""
        words = [words] if isinstance(words, str) else list(words)
        return self.ear.code(self.frames(words, VOICES[voice], rng, noise))

    def written(self, word: str) -> np.ndarray:
        """The written form of ``word`` ``(1, WRITTEN)``: the control for the sound."""
        return self.written_forms[word][None, :].copy()

    def heard(self, code: np.ndarray) -> str | None:
        """What a take, or a sound a brain says, is heard as: the nearest word; None for
        silence."""
        code = np.asarray(code, dtype=np.float64).reshape(-1)
        if not np.any(code):
            return None
        return self.words[int(np.argmax((self.templates @ code).max(axis=0)))]
