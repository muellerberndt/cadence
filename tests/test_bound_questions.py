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
    # paid under that question answers it: the voice says a heard sound or babbles
    lesson = Lesson()
    lesson.told(moment("red", "round", "wood", "name", "apple"), 1.0)
    assert lesson.say(moment("red", "round", "wood", "name")) == ("apple", "said")
    word, source = lesson.say(moment("red", "round", "wood", "colour"))
    assert source in ("heard", "babble")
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


def test_the_question_is_no_field_of_the_match():
    # "red" paid once on a red round wooden thing; a red round plastic thing of no size, asked
    # its colour, shares two of the three fields it holds with it (a match of 2/3, under .7);
    # the question, held alike, would lift it to 3/4
    lesson = Lesson()
    lesson.told(moment("red", "round", "wood", "colour", "red"), 1.0)
    row = moment("red", "round", "plastic", "colour")
    row[0, 12:14] = 0.0
    assert lesson.say(row)[1] != "said"
    row = moment("red", "round", "wood", "colour")
    row[0, 12:14] = 0.0
    assert lesson.say(row) == ("red", "said")


def test_a_group_that_shares_only_what_the_question_asks_little_about_matches_little():
    # "red" paid on a red and a crimson thing (cosine .6: no colour the two hold alike), both
    # round, and "yellow" on three yellow things: shape weighs little, and a blue round thing
    # asked its colour is not "red" for its shape
    red, yellow, blue = np.eye(4)[0], np.eye(4)[1], np.eye(4)[3]
    crimson = 0.6 * np.eye(4)[0] + 0.8 * np.eye(4)[2]

    def thing(colour, shape, material, word=None):
        out = moment("red", shape, material, "colour", word)
        out[0, 0:4] = colour
        return out

    lesson = Lesson()
    lesson.records.ANSWER = 0.5  # the library's own constant
    lesson.told(thing(red, "round", "wood", "red"), 1.0)
    lesson.told(thing(crimson, "round", "metal", "red"), 1.0)
    for shape, material in (("long", "plastic"), ("round", "wood"), ("long", "metal")):
        lesson.told(thing(yellow, shape, material, "yellow"), 1.0)
    weights = lesson.records._attention(ASKED["colour"], ["eyes/colour", "eyes/shape"])
    assert weights["eyes/colour"] > 0.8 > 0.2 > weights["eyes/shape"] > 0.0
    assert lesson.say(thing(blue, "round", "plastic"))[1] != "said"
    assert lesson.say(thing(yellow, "cup", "plastic")) == ("yellow", "said")


def test_a_refusal_under_another_question_leaves_the_answer():
    # "red" paid when a red thing was asked its colour and refused when it was asked its name
    lesson = Lesson()
    lesson.told(moment("red", "round", "wood", "colour", "red"), 1.0)
    lesson.told(moment("red", "round", "wood", "name", "red"), 0.0)
    assert lesson.say(moment("red", "round", "wood", "colour")) == ("red", "said")
    # the control: refused under the colour question, it no longer answers there
    control = Lesson()
    control.told(moment("red", "round", "wood", "colour", "red"), 1.0)
    control.told(moment("red", "round", "wood", "colour", "red"), 0.0)
    assert control.say(moment("red", "round", "wood", "colour"))[1] != "said"


def test_a_forgotten_record_tells_the_question_nothing():
    # "red" on a red and a crimson thing and "yellow" on a yellow one: the crimson record
    # holds the colour of "red" less alike; forgotten, colour weighs 1
    crimson = 0.6 * np.eye(4)[0] + 0.8 * np.eye(4)[2]
    lesson = Lesson()
    lesson.told(moment("red", "round", "wood", "colour", "red"), 1.0)
    other = moment("red", "round", "metal", "colour", "red")
    other[0, 0:4] = crimson
    lesson.told(other, 1.0)
    lesson.told(moment("yellow", "long", "plastic", "colour", "yellow"), 1.0)
    assert lesson.records._attention(ASKED["colour"], ["eyes/colour"])["eyes/colour"] == \
        pytest.approx(0.6)
    lesson.records.store.gone[1] = True
    assert lesson.records._attention(ASKED["colour"], ["eyes/colour"])["eyes/colour"] == \
        pytest.approx(1.0)


def test_the_weights_count_each_pair_of_records_once():
    # random fields, three sounds and refusals: each weight is the mean over the pairs of paid
    # records of one sound, less the mean over the pairs of two sounds and of a paid record
    # and a refused one of its sound, each pair once
    rng = np.random.default_rng(5)
    lesson = Lesson()
    told = []
    for k in range(14):
        word = ("red", "yellow", "green")[k % 3]
        row = moment("red", "round", "wood", "colour", word)
        row[0, 0:14] = rng.normal(size=14)
        if k % 4 == 0:
            row[0, 4:8] = 0.0  # a thing that shows no shape
        reward = 0.0 if k % 5 == 4 else 1.0
        lesson.told(row, reward)
        told.append((row[0], word, reward > 0))
    assert sum(not paid for *_, paid in told) == 2
    fields = ["eyes/colour", "eyes/shape", "eyes/material", "eyes/size"]
    weights = lesson.records._attention(ASKED["colour"], fields)
    for f in fields:
        a, b = NAMED["eyes"][f.split("/")[1]]
        unit = [(v[a:b] / np.linalg.norm(v[a:b]), w, paid) for v, w, paid in told
                if np.any(v[a:b])]
        paid = [(u, w) for u, w, ok in unit if ok]
        refused = [(u, w) for u, w, ok in unit if not ok]
        within = [u @ v for i, (u, w) in enumerate(paid) for v, x in paid[i + 1:] if w == x]
        between = [u @ v for i, (u, w) in enumerate(paid) for v, x in paid[i + 1:] if w != x]
        between += [u @ v for u, w in paid for v, x in refused if w == x]
        expected = min(1.0, max(0.0, np.mean(within) - np.mean(between)))
        assert weights[f] == pytest.approx(expected, abs=1e-12)


def test_a_field_no_paid_pair_holds_weighs_nothing():
    # the colour lessons hold nothing in the ear: a sound in the ear at the moment asked takes
    # no weight from the colour, and the green cup is still "green"
    lesson = Lesson()
    colours_taught(lesson)
    weights = lesson.records._attention(ASKED["colour"], ["eyes/colour", "ear"])
    assert weights == {"eyes/colour": 1.0, "ear": 0.0}
    row = moment("green", "cup", "plastic", "colour")
    row[0, 18:26] = np.eye(8)[3]
    assert lesson.say(row) == ("green", "said")
    # one paid record is no pair: every field weighs 1, the ear among them
    one = Lesson()
    one.told(moment("red", "round", "wood", "colour", "red"), 1.0)
    assert one.records._attention(ASKED["colour"], ["eyes/colour", "ear"]) == {
        "eyes/colour": 1.0, "ear": 1.0}


def test_only_records_asked_a_question_near_it_answer_and_weigh_it():
    # a question at cosine .6 to the colour question is another question; at .9 it is the same
    near = 0.6 * ASKED["colour"] + 0.8 * np.eye(4)[3]
    same = 0.9 * ASKED["colour"] + np.sqrt(0.19) * np.eye(4)[3]
    lesson = Lesson()
    lesson.told(moment("red", "round", "wood", "colour", "red"), 1.0)
    for code, said in ((near, False), (same, True)):
        row = moment("red", "round", "wood", "colour")
        row[0, 14:18] = code
        assert (lesson.say(row)[1] == "said") is said
    # words paid under the near question leave the colour question's weights as they were
    lesson, control = Lesson(), Lesson()
    for each in (lesson, control):
        colours_taught(each)
    for shape in ("round", "long"):
        row = moment("yellow", shape, "metal", None, shape)
        row[0, 14:18] = near
        lesson.told(row, 1.0)
    fields = ["eyes/colour", "eyes/shape", "eyes/material"]
    assert lesson.records._attention(ASKED["colour"], fields) == \
        control.records._attention(ASKED["colour"], fields)


def test_a_refusal_of_a_sound_no_paid_record_holds_weighs_nothing():
    lesson, control = Lesson(), Lesson()
    for each in (lesson, control):
        colours_taught(each)
    lesson.told(moment("red", "round", "metal", "colour", "spoon"), 0.0)
    fields = ["eyes/colour", "eyes/shape", "eyes/material"]
    assert lesson.records._attention(ASKED["colour"], fields) == \
        control.records._attention(ASKED["colour"], fields)


def test_a_refused_record_is_no_paid_one_whatever_it_was_paid_before():
    lesson, control = Lesson(), Lesson()
    for each in (lesson, control):
        colours_taught(each)
        each.records.refused[1] = True  # the long metal thing's "red", refused since
    control.records.paid[1] = 0.0
    fields = ["eyes/colour", "eyes/shape", "eyes/material"]
    assert lesson.records._attention(ASKED["colour"], fields) == \
        control.records._attention(ASKED["colour"], fields)


def test_a_refusal_pairs_with_every_group_of_its_sound_in_any_order():
    # two paid sounds at cosine .6, a refusal near both: the weights do not hang on which
    # sound was paid first
    first, second = np.eye(8)[0], 0.6 * np.eye(8)[0] + 0.8 * np.eye(8)[1]
    both = (first + second) / np.linalg.norm(first + second)

    def told(lesson, colour, shape, sound, reward):
        row = moment(colour, shape, "wood", "colour")
        row[0, 26:34] = sound
        lesson.told(row, reward)

    weights = []
    for order in ((("red", "round", first), ("yellow", "long", second)),
                  (("yellow", "long", second), ("red", "round", first))):
        lesson = Lesson()
        for colour, shape, sound in order:
            told(lesson, colour, shape, sound, 1.0)
        told(lesson, "green", "round", both, 0.0)
        weights.append(lesson.records._attention(ASKED["colour"], ["eyes/colour", "eyes/shape"]))
    assert weights[0] == pytest.approx(weights[1])
    assert weights[0]["eyes/shape"] == pytest.approx(2.0 / 3.0)


def test_a_refusal_under_another_question_leaves_the_voice_s_choice():
    # "apple" paid under the name question, "red" paid or refused there: asked the colour,
    # nothing answers, and the voice draws alike either way
    draws = []
    for reward in (1.0, 0.0):
        lesson = Lesson()
        lesson.told(moment("red", "round", "wood", "name", "apple"), 1.0)
        lesson.told(moment("red", "round", "wood", "name", "red"), reward)
        draws.append([lesson.say(moment("red", "round", "wood", "colour")) for _ in range(12)])
    assert draws[0] == draws[1]
    assert {source for _, source in draws[0]} == {"babble"}


def test_the_question_is_no_field_of_a_moment_like_this_one():
    # "red" refused when a yellow round plastic thing was asked its colour: a red round metal
    # thing asked its colour shares two of the four fields it holds with that moment (shape
    # and size), half and no more, so the refusal is not of a moment like it
    lesson = Lesson()
    lesson.told(moment("yellow", "round", "plastic", "colour", "red"), 0.0)
    row = moment("red", "round", "metal", "colour")
    assert len(lesson.records._refused_sounds(lesson.key(row)[0], row[0])) == 0
    row = moment("red", "round", "plastic", "colour")  # three of four: like it
    assert len(lesson.records._refused_sounds(lesson.key(row)[0], row[0])) == 1


def test_every_field_weighs_1_only_while_no_pair_holds_a_field_of_the_records():
    # "red" paid on a red round thing and "yellow" on a yellow wooden one: a pair holds the
    # colour, so a round metal thing with no colour seen, asked its colour, is not "red" for
    # its shape (no pair holds the shape: it weighs 0)
    lesson = Lesson()
    lesson.records.ANSWER = 0.5  # the library's own constant
    red = moment("red", "round", "wood", "colour", "red")
    red[0, 8:14] = 0.0  # no material, no size
    yellow = moment("yellow", "round", "wood", "colour", "yellow")
    yellow[0, 4:8] = yellow[0, 12:14] = 0.0  # no shape, no size
    lesson.told(red, 1.0)
    lesson.told(yellow, 1.0)
    row = moment("red", "round", "metal", "colour")
    row[0, 0:4] = row[0, 12:14] = 0.0
    assert lesson.records._attention(ASKED["colour"], ["eyes/shape", "eyes/material"]) == {
        "eyes/shape": 0.0, "eyes/material": 0.0}
    assert lesson.say(row)[1] != "said"


def test_the_question_held_alike_is_no_pair_of_a_field():
    # "red" paid on a thing seen only in its colour, "yellow" on one seen only in its shape:
    # the two share the question alone, so no pair holds a field and every field weighs 1
    lesson = Lesson()
    lesson.records.ANSWER = 0.5
    red = moment("red", "round", "wood", "colour", "red")
    red[0, 4:14] = 0.0
    yellow = moment("yellow", "long", "wood", "colour", "yellow")
    yellow[0, 0:4] = yellow[0, 8:14] = 0.0
    lesson.told(red, 1.0)
    lesson.told(yellow, 1.0)
    row = moment("red", "cup", "metal", "colour")
    row[0, 4:14] = 0.0
    assert lesson.say(row) == ("red", "said")


def test_the_voice_passes_over_no_refusal_under_a_question_near_the_one_asked():
    near = 0.6 * ASKED["colour"] + 0.8 * np.eye(4)[3]
    same = 0.9 * ASKED["colour"] + np.sqrt(0.19) * np.eye(4)[3]
    for code, counted in ((near, 0), (same, 1)):
        lesson = Lesson()
        refused = moment("red", "round", "wood", None, "red")
        refused[0, 14:18] = code
        lesson.told(refused, 0.0)
        row = moment("red", "round", "wood", "colour")
        assert len(lesson.records._refused_sounds(lesson.key(row)[0], row[0])) == counted


def test_the_sound_groups_are_those_an_answer_forms():
    # two sounds at cosine .8 exactly are one sound: "red" on a red round and a red long thing
    # holds the colour within one group
    lesson = Lesson()
    for shape, sound in (("round", np.eye(8)[0]), ("long", 0.8 * np.eye(8)[0] + 0.6 * np.eye(8)[1])):
        row = moment("red", shape, "wood", "colour")
        row[0, 26:34] = sound
        lesson.told(row, 1.0)
    assert lesson.records._attention(ASKED["colour"], ["eyes/colour", "eyes/shape"]) == {
        "eyes/colour": 1.0, "eyes/shape": 0.0}
    # a record joins the first group whose first record's sound it holds alike and stays there:
    # at 0, 30 and 60 degrees the third leads a group of its own, the second stays with the first
    angle = {k: np.cos(np.radians(k)) * np.eye(8)[0] + np.sin(np.radians(k)) * np.eye(8)[1]
             for k in (0, 30, 60)}
    lesson = Lesson()
    for colour, shape, k in (("red", "round", 0), ("red", "long", 30), ("yellow", "round", 60)):
        row = moment(colour, shape, "wood", "colour")
        row[0, 26:34] = angle[k]
        lesson.told(row, 1.0)
    weights = lesson.records._attention(ASKED["colour"], ["eyes/colour", "eyes/shape"])
    assert weights["eyes/colour"] == pytest.approx(1.0) and weights["eyes/shape"] == 0.0


def test_a_field_no_word_holds_alike_lowers_no_match_sharing_as_much_weight():
    # the question weighs colour and shape alike, and "red" was paid on things of two shapes:
    # the colour it holds alike answers a red cup alone (over the shape too, a match of .5)
    lesson = Lesson()
    lesson.told(moment("red", "round", "metal", "colour", "red"), 1.0)
    lesson.told(moment("red", "long", "plastic", "colour", "red"), 1.0)
    weights = {"eyes/colour": 0.5, "eyes/shape": 0.5, "eyes/material": 0.0, "eyes/size": 0.0}
    lesson.records._attention = lambda ask, fields: {f: weights[f] for f in fields}
    assert lesson.say(moment("red", "cup", "wood", "colour")) == ("red", "said")


def test_two_matches_equal_but_for_rounding_tie():
    # weights .1, .2, .3 and .6: one group shares the first two fields, another the third, none
    # the size the question asks about most; the two matches are equal (.1 + .2 and .3, over
    # .6) and neither answers
    lesson = Lesson()
    lesson.records.ANSWER = 0.5

    def thing(colour, shape, material, size, word=None):
        out = moment(colour, shape, material, "colour", word)
        out[0, 12:14] = size
        return out

    small, large = (1.0, 0.2), (0.2, 1.0)  # (cosine .38: no size held alike)
    lesson.told(thing("red", "round", "metal", small, "red"), 1.0)
    lesson.told(thing("red", "round", "plastic", large, "red"), 1.0)
    lesson.told(thing("yellow", "long", "wood", small, "yellow"), 1.0)
    lesson.told(thing("green", "cup", "wood", large, "yellow"), 1.0)
    weights = {"eyes/colour": 0.1, "eyes/shape": 0.2, "eyes/material": 0.3, "eyes/size": 0.6}
    lesson.records._attention = lambda ask, fields: {f: weights[f] for f in fields}
    assert lesson.say(thing("red", "round", "wood", small))[1] != "said"
    weights["eyes/material"] = 0.29  # the control: the first group's match is the higher
    assert lesson.say(thing("red", "round", "wood", small)) == ("red", "said")


def test_a_question_heard_in_the_ear_selects_its_words():
    # the ear itself holds what is asked: "red" paid when "what colour" was heard
    records = BoundRecords(NAMED, WIDTH + 16, WIDTH, 64, voice="voice", heard="ear",
                           question="ear")
    records.ANSWER = 0.7
    what_colour, what_is_this = np.eye(8)[5], np.eye(8)[6]

    def asked(heard, word=None):
        row = moment("red", "round", "wood", None, word)
        row[0, 18:26] = heard
        return row

    records.hear(asked(what_colour, "red"), np.pad(asked(what_colour, "red"), ((0, 0), (0, 16))))
    records.pay([1.0])
    said = records.say(asked(what_colour), np.pad(asked(what_colour), ((0, 0), (0, 16))))
    assert records.said_from == ["said"] and float(said[0] @ SAID["red"]) > 0.99
    records.say(asked(what_is_this), np.pad(asked(what_is_this), ((0, 0), (0, 16))))
    assert records.said_from != ["said"]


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
