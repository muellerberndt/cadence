"""Held returns (#394): one-way synapses from the motor slots to the cortices below the one that
answers them, on the apical compartment, centred per slot and never taught."""

import numpy as np
import pytest

from cadence import Brain
from cadence.genome import Genome, Projection, develop

DEEP = {"modules": (12, 8, 6), "slots": (3, 2), "apical": 0.25, "teaching": "deep", "recall": False,
        "backend": "cpu", "seed": 3}


def held(**options):
    return Brain.compose(10, 5, **{**DEEP, "returns": 1.0, **options})


def region_of(brain, name):
    return np.isin(brain.connectome.post, np.asarray(brain.connectome.populations[name]))


def test_the_returns_reach_every_module_below_the_association_from_the_motor():
    brain = held()
    c = brain.connectome
    returns = brain.returns
    assert returns is not None and returns.any()
    assert np.isin(c.pre[returns], np.asarray(c.populations["motor"])).all()
    for name, width in (("module_0", 12), ("module_1", 8)):
        assert int((returns & region_of(brain, name)).sum()) == 5 * width  # every motor neuron to every unit
    assert not (returns & region_of(brain, "association")).any()


def test_the_returns_land_apically_and_no_lesson_changes_them():
    brain = held()
    returns = brain.returns
    assert brain.brain.apical.synapses[returns].all()
    assert not brain.learner.plastic_synapses[returns].any()
    rng = np.random.default_rng(0)
    x = rng.random((6, 10))
    labels = np.stack([rng.integers(0, 3, 6), rng.integers(0, 2, 6)], axis=1)
    before = brain.brain.efficacy.copy()
    for _ in range(4):
        brain.lesson(x, labels)
    after = brain.brain.efficacy
    assert np.array_equal(before[returns], after[returns])
    assert not np.array_equal(before[~returns], after[~returns])


def test_onto_each_receiver_a_slots_returns_sum_to_zero():
    brain = held()
    c = brain.connectome
    weight = brain.brain.efficacy * c.count
    motor = np.sort(np.asarray(c.populations["motor"]))
    for group in np.split(motor, [3]):
        mine = np.flatnonzero(brain.returns & np.isin(c.pre, group))
        for receiver in np.unique(c.post[mine]):
            onto = mine[c.post[mine] == receiver]
            assert abs(weight[onto].sum()) < 1e-12
            assert np.linalg.norm(weight[onto]) > 0


def test_a_brain_without_returns_is_the_brain_it_was():
    rng = np.random.default_rng(1)
    x = rng.random((4, 10))
    plain = Brain.compose(10, 5, **DEEP)
    zero = Brain.compose(10, 5, **DEEP, returns=0.0)
    assert plain.returns is None and zero.returns is None
    assert np.array_equal(plain.brain.efficacy, zero.brain.efficacy)
    assert np.array_equal(plain.brain.apical.synapses, zero.brain.apical.synapses)
    assert np.array_equal(np.asarray(plain.act(x, greedy=True)), np.asarray(zero.act(x, greedy=True)))
    with_returns = held()
    # appended last: every synapse of the plain brain is there, with its efficacy
    keep = ~with_returns.returns
    assert np.array_equal(with_returns.connectome.pre[keep], plain.connectome.pre)
    assert np.array_equal(with_returns.connectome.post[keep], plain.connectome.post)


def test_returns_save_and_load_with_the_brain(tmp_path):
    brain = held()
    rng = np.random.default_rng(2)
    x = rng.random((3, 10))
    brain.lesson(x, np.array([[0, 1], [2, 0], [1, 1]]))
    loaded = Brain.load(brain.save(tmp_path / "held"))
    assert np.array_equal(loaded.returns, brain.returns)
    assert loaded.describe()["genes"]["returns"] == 1.0
    assert np.array_equal(np.asarray(loaded.act(x, greedy=True)), np.asarray(brain.act(x, greedy=True)))


def test_a_grown_slot_returns_centred_and_the_grown_brain_answers_as_before():
    brain = held()
    rng = np.random.default_rng(5)
    x = rng.random((4, 10))
    brain.lesson(x, np.array([[0, 1], [2, 0], [1, 1], [0, 0]]))
    grown = brain.grow(slots=(3, 2, 2))
    c = grown.connectome
    assert brain.returns is not None and grown.returns is not None
    assert int(grown.returns.sum()) == int(brain.returns.sum()) + 2 * (12 + 8)
    assert grown.brain.apical.synapses[grown.returns].all()
    assert not grown.learner.plastic_synapses[grown.returns].any()
    weight = grown.brain.efficacy * c.count
    new = np.sort(np.asarray(c.populations["motor"]))[5:]
    mine = np.flatnonzero(grown.returns & np.isin(c.pre, new))
    assert np.linalg.norm(weight[mine]) > 0
    for receiver in np.unique(c.post[mine]):
        assert abs(weight[mine[c.post[mine] == receiver]].sum()) < 1e-12
    old = np.asarray(brain.act(x, greedy=True))
    assert np.array_equal(np.asarray(grown.act(x, greedy=True))[:, :2], old)


def test_an_anatomy_of_its_own_names_its_returns_by_its_projections():
    base = Genome.composed(10, 5, modules=(12, 8), slots=(3, 2), seed=4)
    genome = Genome(base.regions, (*base.projections, Projection("motor", "module_0", reciprocal=False)),
                    "own")
    graph = develop(genome, seed=4)
    brain = Brain.compose(10, 5, connectome=graph, slots=(3, 2), apical=0.25, teaching="deep",
                          recall=False, backend="cpu", seed=4, returns=1.0)
    assert int(brain.returns.sum()) == 5 * 12
    assert (brain.returns == region_of(brain, "module_0") & np.isin(
        brain.connectome.pre, np.asarray(brain.connectome.populations["motor"]))).all()


def test_returns_are_refused_without_their_compartment_or_a_cortex_below():
    with pytest.raises(ValueError, match="apical compartment"):
        held(apical=0.0)
    with pytest.raises(ValueError, match="one-way synapses from the motor region"):
        held(modules=(6,))
    with pytest.raises(ValueError):
        held(returns=-1.0)


@pytest.mark.parametrize("joints", ["zero", "kept"])
@pytest.mark.parametrize("regions", [["module_0", "module_1", "motor"], ["module_0", "module_1"]])
def test_a_graft_from_a_donor_without_returns_keeps_the_held_returns(joints, regions, tmp_path):
    # a held return learns nothing: zeroed by the graft it would stay dead
    rng = np.random.default_rng(0)
    x = rng.random((6, 10))
    labels = np.stack([rng.integers(0, 3, 6), rng.integers(0, 2, 6)], axis=1)
    donor = Brain.compose(10, 5, **DEEP)
    donor.lesson(x, labels)
    host = held(seed=4)
    grafted = host.graft(donor, regions, joints=joints)
    assert np.array_equal(grafted.returns, host.returns)
    returns = grafted.returns
    assert np.array_equal(grafted.brain.efficacy[returns], host.brain.efficacy[returns])
    assert np.abs(grafted.brain.efficacy[returns]).min() > 0
    assert not grafted.learner.plastic_synapses[returns].any()
    loaded = Brain.load(grafted.save(tmp_path / "grafted"))
    assert np.array_equal(loaded.brain.efficacy, grafted.brain.efficacy)

