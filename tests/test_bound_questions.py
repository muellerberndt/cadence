"""A question learns what it asks about (``compose(question=sense)``, ``BoundRecords.question``)."""

from __future__ import annotations

import numpy as np
import pytest

from cadence import Brain
from cadence.bound import BoundRecords
from cadence.senses import Ear, Things

# records laid out by hand, each field's codes apart (cosine 0) or the same (cosine 1)
NAMED = {"eyes": {"colour": (0, 4), "shape": (4, 8), "material": (8, 12), "size": (12, 14)},
         "asked": (14, 18), "ear": (18, 26), "voice": (26, 34)}
WIDTH = 34
COLOUR = {c: np.eye(4)[k] for k, c in enumerate(("red", "yellow", "green", "white"))}
SHAPE = {s: np.eye(4)[k] for k, s in enumerate(("round", "long", "cup"))}
MATERIAL = {m: np.eye(4)[k] for k, m in enumerate(("wood", "metal", "plastic"))}
ASKED = {"colour": np.eye(4)[0], "shape": np.eye(4)[1], "name": np.eye(4)[2]}
SAID = {w: np.eye(8)[k] for k, w in enumerate(
    ("red", "yellow", "green", "round", "long", "apple", "spoon"))}


def moment(colour, shape, material, asked=None, word=None):
    out = np.zeros(WIDTH)
    out[0:4], out[4:8], out[8:12] = COLOUR[colour], SHAPE[shape], MATERIAL[material]
    out[12:14] = (1.0, 0.2)  # one size for every thing
    if asked is not None:
        out[14:18] = ASKED[asked]
    if word is not None:
        out[26:34] = SAID[word]
    return out[None]


class Lesson:
    """Records written and paid by hand: each telling an event of its own (a record each)."""

    def __init__(self, question: str | None = "asked") -> None:
        self.records = BoundRecords(NAMED, WIDTH + 16, WIDTH, 64, voice="voice", heard="ear",
                                    question=question)
        self.records.ANSWER = 0.7
        self.events = 0

    def key(self, row, event=None):
        out = np.zeros((1, WIDTH + 16))
        out[0, :WIDTH] = row[0]
        if event is not None:
            out[0, WIDTH + event] = 1.5
        return out

    def told(self, row, reward):
        self.records.hear(row, self.key(row, self.events))
        self.records.pay([reward])
        self.events += 1

    def say(self, row):
        sound = self.records.say(row, self.key(row))
        if not sound.any():
            return None, self.records.said_from[0]
        word = max(SAID, key=lambda w: float(sound[0] @ SAID[w]))
        return word, self.records.said_from[0]


def colours_taught(lesson: Lesson) -> None:
    """Colour words paid under the colour question: "red" on two things of other shapes and
    materials, "yellow" on one, and "green", a new word, on one round wooden thing."""
    lesson.told(moment("red", "round", "wood", "colour", "red"), 1.0)
    lesson.told(moment("red", "long", "metal", "colour", "red"), 1.0)
    lesson.told(moment("yellow", "long", "plastic", "colour", "yellow"), 1.0)
    lesson.told(moment("green", "round", "wood", "colour", "green"), 1.0)


def test_a_question_asks_about_the_field_its_words_hold_alike_within_and_apart_between():
    lesson = Lesson()
    colours_taught(lesson)
    weights = lesson.records._attention(ASKED["colour"], ["eyes/colour", "eyes/shape",
                                                          "eyes/material", "eyes/size"])
    assert weights["eyes/colour"] == pytest.approx(1.0)
    for field in ("eyes/shape", "eyes/material", "eyes/size"):  # (the size: alike everywhere)
        assert weights[field] == pytest.approx(0.0, abs=1e-12)
    # a question no reward was paid under asks about every field alike
    unasked = lesson.records._attention(ASKED["shape"], ["eyes/colour", "eyes/shape"])
    assert unasked == {"eyes/colour": 1.0, "eyes/shape": 1.0}


def test_a_word_paid_once_answers_its_question_of_a_thing_that_shares_only_what_is_asked():
    # "green" was paid once, on a round wooden thing; a green plastic cup, asked its colour
    lesson = Lesson()
    colours_taught(lesson)
    assert lesson.say(moment("green", "cup", "plastic", "colour")) == ("green", "said")
    # the control, the question one field among the rest: the cup shares too little with the
    # one green thing, and the words paid on two things share another colour
    control = Lesson(question=None)
    colours_taught(control)
    assert control.say(moment("green", "cup", "plastic", "colour"))[1] != "said"


def test_a_refusal_answers_what_a_question_asks_about_before_two_words_are_paid():
    # one word paid on one thing and refused on another of another colour and the same shape:
    # what differs where it was wrong is what the question asks about
    lesson = Lesson()
    lesson.told(moment("red", "round", "wood", "colour", "red"), 1.0)
    lesson.told(moment("yellow", "round", "wood", "colour", "red"), 0.0)
    weights = lesson.records._attention(ASKED["colour"], ["eyes/colour", "eyes/shape"])
    assert weights == {"eyes/colour": 1.0, "eyes/shape": 0.0}
    assert lesson.say(moment("red", "cup", "plastic", "colour")) == ("red", "said")


def test_a_word_paid_under_one_question_does_not_answer_another():
    # "apple" paid when a red round wooden thing was asked its name; asked its colour, nothing
    # paid under that question answers, and the answer is not "apple"
    lesson = Lesson()
    lesson.told(moment("red", "round", "wood", "name", "apple"), 1.0)
    assert lesson.say(moment("red", "round", "wood", "name")) == ("apple", "said")
    word, source = lesson.say(moment("red", "round", "wood", "colour"))
    assert source != "said"
    # the control: the name's word, paid on the same thing, answers its colour
    control = Lesson(question=None)
    control.told(moment("red", "round", "wood", "name", "apple"), 1.0)
    assert control.say(moment("red", "round", "wood", "colour")) == ("apple", "said")


def test_each_question_weighs_the_fields_its_own_words_tell_apart():
    # colours and shapes paid on the same things: asked the colour of a long red thing, "red";
    # asked its shape, "long"
    lesson = Lesson()
    colours_taught(lesson)
    lesson.told(moment("red", "round", "wood", "shape", "round"), 1.0)
    lesson.told(moment("yellow", "round", "plastic", "shape", "round"), 1.0)
    lesson.told(moment("yellow", "long", "plastic", "shape", "long"), 1.0)
    weights = lesson.records._attention(ASKED["shape"], ["eyes/colour", "eyes/shape"])
    assert weights["eyes/shape"] == pytest.approx(1.0) and weights["eyes/colour"] == 0.0
    assert lesson.say(moment("red", "long", "metal", "colour")) == ("red", "said")
    assert lesson.say(moment("green", "long", "wood", "shape")) == ("long", "said")


def test_a_moment_not_asked_reads_every_question_s_words_as_before():
    lesson, control = Lesson(), Lesson(question=None)
    for each in (lesson, control):
        colours_taught(each)
    for row in (moment("green", "round", "wood"), moment("red", "cup", "plastic")):
        assert lesson.say(row) == control.say(row)


def test_bound_records_refuse_a_question_they_do_not_hold():
    with pytest.raises(ValueError, match="question names"):
        BoundRecords(NAMED, WIDTH, WIDTH, 8, voice="voice", heard="ear", question="nose")
    with pytest.raises(ValueError, match="question names"):
        BoundRecords(NAMED, WIDTH, WIDTH, 8, voice="voice", heard="ear", question="voice")
    with pytest.raises(ValueError, match="question names"):
        BoundRecords(NAMED, WIDTH, WIDTH, 8, question="asked")


# a composed brain: the senses for things and sound, the question its own sense
THINGS = Things({"hue": (0.0, 1.0), "shape": [(0.0, 1.0)] * 3}, per=8)
EAR = Ear(frames=8, bands=10)
WORDS = {w: np.random.default_rng(k).normal(size=(20, 10)) for k, w in enumerate(
    ("cup", "white", "what is this", "what colour"))}
CUP = THINGS.rows({"hue": [0.85], "shape": [[0.6, 0.3, 0.2]]})


def sound(word: str, rng: np.random.Generator) -> np.ndarray:
    return EAR.code(WORDS[word] + 0.2 * rng.normal(size=WORDS[word].shape))


def asker(**options) -> Brain:
    return Brain.compose(senses={"eyes": THINGS.widths, "asked": EAR.width, "ear": EAR.width},
                         actions=2, code=512, bound=256, voice="ear", arousal=True, seed=0,
                         backend="cpu", **options)


def heard_as(said: np.ndarray) -> str | None:
    if not said.any():
        return None
    return max(WORDS, key=lambda w: float(said[0] @ EAR.code(WORDS[w])[0]))


def taught(brain: Brain, rng: np.random.Generator) -> None:
    """"cup" said of the cup when asked "what is this", and paid."""
    for word in WORDS:
        brain.act({"ear": sound(word, rng)}, greedy=True)
    brain.live({"eyes": CUP, "asked": sound("what is this", rng), "voice": sound("cup", rng)})
    brain.live({"eyes": CUP}, reward=[1.0])


def test_compose_takes_a_question_and_a_saved_brain_keeps_it(tmp_path):
    rng = np.random.default_rng(1)
    brain = asker(question="asked")
    assert brain.bound.question == "asked" and brain.describe()["genes"]["question"] == "asked"
    taught(brain, rng)
    name = {"eyes": CUP, "asked": sound("what is this", rng)}
    assert heard_as(brain.say(name)) == "cup" and brain.bound.said_from == ["said"]
    colour = {"eyes": CUP, "asked": sound("what colour", rng)}
    brain.say(colour)
    assert brain.bound.said_from != ["said"]
    control = asker()
    taught(control, np.random.default_rng(1))
    assert heard_as(control.say(colour)) == "cup" and control.bound.said_from == ["said"]
    again = Brain.load(brain.save(tmp_path / "asker.npz"))
    assert again.bound.question == "asked"
    assert np.allclose(again.say(name), brain.say(name))


@pytest.mark.parametrize("options, says", [
    ({"bound": 16, "question": "asked"}, "question names"),
    ({"bound": 16, "voice": "ear", "question": "nose"}, "question names"),
    ({"bound": 16, "voice": "ear", "question": "eyes"}, "question names"),
])
def test_compose_refuses_a_question_by_name(options, says):
    with pytest.raises(ValueError, match=says):
        Brain.compose(senses={"eyes": THINGS.widths, "asked": EAR.width, "ear": EAR.width},
                      actions=2, code=64, **options)


def test_a_brain_without_bound_records_refuses_a_question():
    with pytest.raises(ValueError, match="question"):
        Brain.compose(inputs=8, actions=2, question="asked")


def test_the_file_names_the_feature_a_reader_must_hold(tmp_path):
    """A reader without questions would answer from every question's words: it refuses the
    file by the feature's name, and a brain without a question saves without it."""
    import json

    for brain, held in ((asker(question="asked"), True), (asker(), False)):
        with np.load(brain.save(tmp_path / f"{held}.npz")) as data:
            features = json.loads(str(data["brain"]))["features"]
        assert "bound" in features and ("bound_question" in features) == held
