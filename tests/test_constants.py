"""The settings 1.0.0rc1 made constants (``cadence._configuration.RETIRED``): refused with one
sentence wherever a setting is named, held at one value by every new brain, and kept for life by
a brain saved with another."""

from __future__ import annotations

import json
import re
from dataclasses import replace

import numpy as np
import pytest

import cadence as cd
from cadence._configuration import CONSTANTS, RETIRED, apart, removed

# each constant with a value that is not a new brain's
FIELDS = {
    "learning_scale_cap": 4.0, "arousal_decay": 0.5, "arousal_tolerance": 1.0,
    "arousal_floor": 0.2, "arousal_fast": 0.1, "arousal_slow": 0.01,
    "arousal_value_surprise": 0.0,
}
RECALL = {"recall_drive_gain": False, "recall_gain_next": 4.0, "recall_kept": 6.0,
          "recall_importance_most": 3.0}
MESSAGE = {"message_read_amplitude": 2.0, "message_read_rate": 0.02,
           "message_read_temperature": 0.5}
LONGTERM = {"longterm_amplitude": 2.0, "longterm_revise": 0.99, "longterm_rare": 0.1}
PAIRS = {"longterm_expansion": 256, "longterm_winners": 32, "longterm_candidates": 8}
OTHERS = {**FIELDS, **RECALL, **MESSAGE, **LONGTERM, **PAIRS}

INPUTS, TURN = 12, 11


def remembering(**options):
    """A brain whose recall memory holds each law a constant belongs to."""
    return cd.Brain.compose(
        INPUTS, 4, modules=(16,), seed=3, backend="cpu", arousal=True, recall_strength=True,
        recall_importance=True, recall_gain=1.0, recall_tokens=[0, 1, 2, 3], recall_gain_after=3,
        **options,
    )


def told(**options):
    """A brain with a held message, its read and long-term records filed by pairs."""
    return cd.Brain.compose(
        INPUTS, 4, modules=(16,), seed=3, backend="cpu", message=40, message_read=True,
        message_boundary=TURN, message_boundary_holds=True, longterm=64, **options,
    )


def lived(brain, moments: int = 12, seed: int = 0) -> list[list[int]]:
    """Moments of a life, a turn among every four, rewarded, and taught at every third."""
    rng = np.random.default_rng(seed)
    brain.reset()
    acts = []
    for t in range(moments):
        x = np.eye(INPUTS)[[TURN if t % 4 == 2 else int(rng.integers(TURN))]]
        reward = [float(t % 3 == 0)] if t else None
        teacher = [int(rng.integers(4))] if t % 3 == 1 else None
        acts.append(brain.step(x, reward=reward, teacher=teacher).tolist())
    return acts


def test_this_file_covers_every_constant_of_the_release():
    assert set(OTHERS) == {name for name, (release, _, _) in RETIRED.items()
                           if release == "1.0.0rc1"}


@pytest.mark.parametrize("name", sorted(OTHERS))
def test_a_constant_is_refused_by_name_wherever_a_setting_is_named(name):
    """At another value and at the constant's own, with the release, the constant and the last
    version that takes the name."""
    brain = cd.Brain.compose(INPUTS, 4, modules=(16,), seed=3, backend="cpu", arousal=True)
    doors = (
        lambda **named: cd.Brain.compose(INPUTS, 4, seed=3, arousal=True, **named),
        lambda **named: cd.Brain.compose(INPUTS, 4, seed=3, arousal=True, recall=False, **named),
        lambda **named: cd.Genome.composed(INPUTS, 4, **named),
        lambda **named: cd.Brain(brain.connectome, **named),
        lambda **named: cd.Lives(INPUTS, 4, lives=2, **named),
        brain.retune, brain.grow,
    )
    before = brain.describe()
    for value in (OTHERS[name], RETIRED[name][1]):
        for door in doors:
            with pytest.raises(ValueError, match=re.escape(removed(name))):
                door(**{name: value})
    sentence = removed(name)
    assert sentence.startswith(f"{name} was retired in 1.0.0rc1: ")
    assert sentence.endswith("cadence 0.110.1 takes it")
    assert brain.describe() == before


@pytest.mark.parametrize("name", sorted(set(FIELDS) - {"learning_scale_cap"}))
def test_an_arousal_mapping_refuses_the_constant_too(name):
    field = name[len("arousal_"):]
    with pytest.raises(ValueError, match=re.escape(removed(name))):
        cd.Brain.compose(3, 2, modules=(8,), arousal={field: FIELDS[name]})
    with pytest.raises(ValueError, match=re.escape(removed(name))):
        cd.Brain.compose(3, 2, modules=(8,), arousal=True).retune(arousal={field: FIELDS[name]})


def test_a_caller_cannot_pass_the_checkpoint_constant_mapping():
    options = {"_constants": {"recall_kept": 6.0}}
    anatomy = remembering().connectome
    with pytest.raises(TypeError, match="unknown brain setting: '_constants'"):
        cd.Brain.compose(INPUTS, 4, **options)
    with pytest.raises(TypeError, match="unknown brain setting: '_constants'"):
        cd.Genome.composed(INPUTS, 4, **options)
    with pytest.raises(TypeError, match="unknown brain setting: '_constants'"):
        cd.Brain(anatomy, **options)


def test_a_new_brain_holds_every_constant_and_describes_none():
    brain, teller = remembering(), told(longterm_pairs=16, longterm_turn=TURN - 1)
    assert brain.learner.config.scale_cap == 8.0
    arousal = brain.arousal.config
    assert (arousal.decay, arousal.tolerance, arousal.floor) == (0.9, 2.0, 0.1)
    assert (arousal.fast, arousal.slow, arousal.value_surprise) == (0.05, 0.005, 1.0)
    recall = brain.recall
    assert recall.drive_gain is True and recall.gain_next == 10.0
    assert (recall.kept, recall.importance_most) == (8.0, 6.0)
    message, kept = teller.message, teller.longterm
    assert (message.read_amplitude, message.read_rate, message.read_temperature) == (
        3.0, 0.01, 0.25)
    assert (kept.amplitude, kept.revise, kept.rare) == (3.0, 0.999, 0.03)
    assert (kept.expansion, kept.winners, kept.candidates) == (16384, 256, 4096)
    for subject in (brain, teller):
        assert not set(OTHERS) & set(subject.describe()["genes"])
    assert teller.describe()["genes"]["longterm_pairs"] == 16
    # every constant stands in the table at the value the brains hold
    for name, value in CONSTANTS["arousal"].items():
        assert RETIRED[f"arousal_{name}"][1] == value == getattr(arousal, name)
    assert RETIRED["learning_scale_cap"][1] == CONSTANTS["learning"]["scale_cap"] == 8.0


@pytest.mark.parametrize("named, start", [
    ({}, 10.0), ({"recall_founder": True}, 10.0), ({"recall_next": False}, 0.0),
    ({"recall_founder": True, "recall_next": False}, 0.0),
], ids=["new", "founder", "no next port", "founder without one"])
def test_gains_released_late_start_at_the_constant_where_the_memory_has_next_ports(named, start):
    brain = cd.Brain.compose(
        INPUTS, 4, modules=(16,), seed=3, backend="cpu", recall=True, recall_gain=1.0,
        recall_tokens=[0, 1, 2, 3], recall_gain_after=3, **named,
    )
    assert brain.recall.gain_next == start
    assert "recall_gain_next" not in brain.describe()["genes"]
    lived(brain)
    gains = brain.recall.gains
    assert len(gains) == 1 + brain.recall.next and (gains[1:] > 5.0).all()


@pytest.mark.parametrize("named", [
    {"recall_founder": True}, {"attention": True, "learned_code": 16, "recall_window": 2},
], ids=["founder", "attention"])
def test_a_memory_whose_read_is_no_route_says_so(named):
    composed = {"modules": (16,), "seed": 3, "backend": "cpu", **named}
    brain = cd.Brain.compose(INPUTS, 4, recall=True, carried_gain=0.01, **composed)
    assert "read" not in brain.hearing.gains()
    genes = brain.describe()["genes"]
    assert genes.pop("recall_drive_gain") is False
    assert not set(OTHERS) & set(genes)
    again = cd.Brain.compose(INPUTS, 4, recall=True, **{**composed, **genes})
    assert again.describe() == brain.describe()
    assert "recall_founder=True and attention=True leave it out" in removed("recall_drive_gain")
    quiet = cd.Brain.compose(INPUTS, 4, recall=True, **composed)  # no carried gains, no route
    assert quiet.hearing is None and not set(OTHERS) & set(quiet.describe()["genes"])


def test_without_pairs_a_stream_s_store_keeps_its_own_sizes():
    plain, zero = told(), told(longterm_pairs=0)
    for brain in (plain, zero):
        assert brain.longterm.address() == {}
        assert (brain.longterm.expansion, brain.longterm.winners,
                brain.longterm.candidates) == (None, None, None)
    assert plain.describe()["genes"] == zero.describe()["genes"]


def test_an_expert_configuration_moves_its_fields_and_says_so(tmp_path):
    brain = cd.Brain.compose(
        INPUTS, 4, modules=(16,), seed=3, backend="cpu",
        arousal=cd.ArousalConfig(**{name[len("arousal_"):]: value
                                    for name, value in FIELDS.items()
                                    if name.startswith("arousal_")}),
    )
    brain.retune(learning=replace(brain.learner.config, scale_cap=4.0))
    genes = brain.describe()["genes"]
    assert {name: genes[name] for name in FIELDS} == FIELDS
    lived(brain)
    twin = cd.Brain.load(brain.save(tmp_path / "expert.npz"))
    assert twin.describe() == brain.describe() and lived(twin) == lived(brain)


@pytest.mark.parametrize("compose, own", [
    (remembering, RECALL),
    (told, MESSAGE),
    (lambda **o: told(longterm_turn=TURN - 1, **o), LONGTERM),
    (lambda **o: told(longterm_pairs=8, **o), PAIRS),
], ids=["recall", "message", "longterm", "pairs"])
def test_a_brain_saved_with_another_value_keeps_it(compose, own, tmp_path):
    """0.110.1 took these as settings: such a brain loads, goes on as it was, names each by its
    old name in its description and refuses to have it moved."""
    brain = compose(**apart(own))
    lived(brain)
    genes = brain.describe()["genes"]
    assert {name: genes.get(name) for name in own} == own
    assert not (set(OTHERS) - set(own)) & set(genes)
    twin = cd.Brain.load(brain.save(tmp_path / "older.npz"))
    assert twin.describe() == brain.describe()
    for name, value in own.items():
        part, field = name.split("_", 1)
        assert getattr(getattr(twin, part), field) == value
        with pytest.raises(ValueError, match=re.escape(removed(name))):
            twin.retune(**{name: RETIRED[name][1]})
    assert lived(twin, seed=1) == lived(brain, seed=1)
    np.testing.assert_array_equal(twin.brain.efficacy, brain.brain.efficacy)


def test_a_grown_brain_keeps_its_own_values():
    brain = remembering(**apart(RECALL))
    lived(brain)
    grown = brain.grow(history_decays=(0.0, 0.5))
    genes = grown.describe()["genes"]
    assert {name: genes.get(name) for name in RECALL} == RECALL
    assert grown.parameters() > brain.parameters()


def test_a_file_that_leaves_a_constant_out_keeps_what_it_meant(tmp_path):
    """An option at its founder is left out of a file: gains released late then start where 0.110.1
    started them, at zero, and pairs read through the store's own sizes."""
    brain = remembering(**apart({"recall_gain_next": 0.0}))
    path = brain.save(tmp_path / "late.npz")
    with np.load(path, allow_pickle=False) as archive:
        saved = json.loads(str(archive["brain"]))["memories"]["recall"]
    assert saved["gain_after"] == 3 and "gain_next" not in saved
    twin = cd.Brain.load(path)
    assert twin.recall.gain_next == 0.0
    assert twin.describe()["genes"]["recall_gain_next"] == 0.0
    own = dict.fromkeys(PAIRS)
    teller = told(longterm_pairs=8, **apart(own))
    path = teller.save(tmp_path / "pairs.npz")
    with np.load(path, allow_pickle=False) as archive:
        saved = json.loads(str(archive["brain"]))["memories"]["longterm"]
    assert saved["pairs"] == 8 and not {"expansion", "winners", "candidates"} & set(saved)
    twin = cd.Brain.load(path)
    assert twin.longterm.address() == {"pairs": 8}
    store, genes = twin.longterm._store(), twin.describe()["genes"]
    for name in PAIRS:  # described at the sizes its stores hold
        assert genes[name] == getattr(store, name[len("longterm_"):]) != RETIRED[name][1]
    assert [genes[name] for name in PAIRS] == [8192, 64, 256]
