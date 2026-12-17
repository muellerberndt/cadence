"""The streaming reader (cadence.speech.stream): frames and steps as samples arrive."""

from __future__ import annotations

import numpy as np
import pytest

from cadence import Brain
from cadence.speech.decode import Alphabet, WordBeam, collapse
from cadence.speech.frontend import Hearing, log_mel
from cadence.speech.stream import StreamReader

MELS, WINDOW = 8, 12
ALPHABET = Alphabet("ab")  # blank, a, b, space: four symbols


def hearing() -> Hearing:
    return Hearing(np.zeros(MELS), np.ones(MELS), window=WINDOW)


def ears(seed: int) -> Brain:
    return Brain.compose((MELS, WINDOW), ALPHABET.size, seed=seed, learned_fields=4,
                         recall=False, backend="cpu")


def audio(seed: int, seconds: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(16000 * seconds)
    return rng.standard_normal(n) * np.abs(np.sin(np.linspace(0, 20, n)))


def test_the_reader_hears_what_the_front_end_makes_of_the_whole_utterance():
    sound = audio(0, 1.07)
    brain = ears(0)
    brain.fields.learning = False
    reader = StreamReader(brain, hearing(), alphabet=ALPHABET)
    said, at = "", 0
    for size in (37, 1000, 1, 399, 5000, 3, 4000):
        said += reader.push(sound[at : at + size])
        at += size
    said += reader.push(sound[at:])
    rows = hearing().steps(log_mel(sound, mels=MELS))
    assert len(reader.actions) == len(rows)
    brain.reset()
    acted = [int(brain.act(row[None], greedy=True)[0]) for row in rows]
    assert reader.actions == acted
    assert said == ALPHABET.decode(collapse(acted)) == reader.finish() == reader.text()
    assert len(reader.beliefs) == len(acted)
    assert np.allclose([np.exp(b).sum() for b in reader.beliefs], 1.0)
    latency = reader.latency()
    assert latency["step_median_s"] > 0 and latency["seconds_per_audio_second"] > 0
    reader.reset()
    assert reader.actions == [] and reader.push(sound[:100]) == ""
    assert reader.latency() == {}


def test_finish_reads_the_beliefs_against_a_word_list_where_one_is_given():
    class Words:
        def __init__(self) -> None:
            self.seen: list[tuple[int, ...]] = []

        def decode(self, beliefs: np.ndarray) -> str:
            self.seen.append(beliefs.shape)
            return "ab"

    words = Words()
    reader = StreamReader(ears(1), hearing(), alphabet=ALPHABET, words=words)  # type: ignore[arg-type]
    reader.push(audio(1, 0.5))
    assert reader.finish() == "ab" and words.seen == [(len(reader.actions), ALPHABET.size)]


@pytest.mark.parametrize("window", [2, 4, 7, 24])
def test_streamed_windows_match_full_audio_without_retaining_the_block(window, monkeypatch):
    front = Hearing(np.zeros(MELS), np.ones(MELS), window=window, stack=4)
    brain = Brain.compose(MELS * window, ALPHABET.size, modules=(8,), recall=False, backend="cpu")
    reader = StreamReader(brain, front, alphabet=ALPHABET)
    sound = audio(3, 1.07)
    seen = []
    original = front.rows

    def capture(held):
        result = original(held)
        seen.append(result)
        return result

    expected = front.steps(log_mel(sound, mels=MELS))
    with monkeypatch.context() as patch:
        patch.setattr(front, "rows", capture)
        for block in np.split(sound, [401, 811, 1253, 6421]):
            reader.push(block)
    np.testing.assert_array_equal(np.concatenate(seen), expected)
    assert reader._samples.base is None and reader._frames.base is None
    assert len(reader._frames) < max(window, front.stack)


@pytest.mark.parametrize("temperature", [0, -1, np.nan, np.inf])
def test_invalid_temperature_is_refused_before_reading(temperature):
    with pytest.raises(ValueError, match="temperature"):
        StreamReader(ears(2), hearing(), alphabet=ALPHABET, temperature=temperature)


def test_a_brain_of_another_symbol_count_is_refused():
    with pytest.raises(ValueError):
        StreamReader(ears(2), hearing())


def test_a_word_list_uses_the_same_alphabet_as_the_reader():
    words = WordBeam(["ab"], alphabet=ALPHABET)
    assert StreamReader(ears(0), hearing(), words=words).alphabet == ALPHABET
    with pytest.raises(ValueError, match="same alphabet"):
        StreamReader(ears(0), hearing(), words=words, alphabet=Alphabet("ba"))


def test_a_brain_with_multiple_motor_slots_is_refused():
    brain = Brain.compose(MELS * WINDOW, ALPHABET.size, modules=(8,), slots=2, backend="cpu")
    with pytest.raises(ValueError, match="one motor slot"):
        StreamReader(brain, hearing(), alphabet=ALPHABET)


def test_a_refused_audio_step_can_resume_without_resending_samples(monkeypatch):
    sound = audio(4, 0.3)
    brain = ears(4)
    reader = StreamReader(brain, hearing(), alphabet=ALPHABET)
    act = brain.act

    def refuse_second(row, **options):
        if len(reader.actions) == 1:
            raise RuntimeError("settle refused")
        return act(row, **options)

    with monkeypatch.context() as patch:
        patch.setattr(brain, "act", refuse_second)
        with pytest.raises(RuntimeError, match="settle refused"):
            reader.push(sound)
    assert len(reader.actions) == 1
    assert reader._frames.base is None
    resumed = reader.push([])
    control = StreamReader(ears(4), hearing(), alphabet=ALPHABET)
    assert resumed == control.push(sound)
    assert reader.actions == control.actions
    np.testing.assert_array_equal(reader.beliefs, control.beliefs)


def test_beliefs_stay_normalized_at_a_tiny_positive_temperature():
    reader = StreamReader(ears(0), hearing(), alphabet=ALPHABET,
                          temperature=np.finfo(float).smallest_subnormal)
    reader.push(audio(5, 0.1))
    assert reader.beliefs
    np.testing.assert_allclose(np.exp(reader.beliefs).sum(axis=1), 1.0)
