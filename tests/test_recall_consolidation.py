"""Consolidation from the recall memory into the synapses (#420): what the memory is used for
often becomes the cortex's own, and the read it no longer needs is released.

``Brain.compose(recall_strength=True, recall_importance=True, recall_consolidation=rate)``. At an
outcome that paid a sampled act, the act is judged against the brain without its recall memory's
read: the settle of the act's own moment with the read at zero (``Recall.silenced``), the working
trace and the heard history as the act had them. The need of the read is how much more often the
brain gives the paid act with the read than without it: the probability its policy gave the act
on the act's own settle less the probability it gives the act there, at the temperature the act
was drawn at, never below zero; with several motor slots the most any slot's share of its choice
rises. The read is paid that share of what importance pays
it. Where the need is ``Recall.USED`` or more, the act joins the brain's journal of paid acts, and
from the second time it pays on that moment (one at the memory's ``again`` or above to it) the
cortex takes one lesson of it on that moment,
at ``rate`` times a lesson's step times the need (a first paid use teaches nothing). Where the need
is below, the brain gives the act without the read, and the slots the read attended give up their
depth by their share of it. At a rate of zero the brain is the brain with importance alone, to the
bit.

The brains here take no reward step (``actor_eta=0``, ``actor_eta_bias=0``) and read by content
(``recall_position_reward=0``), so that nothing but the consolidation lesson moves the cortex."""

from __future__ import annotations

import copy
import json
import warnings

import numpy as np
import pytest

import cadence as cd
from cadence.stream import Recall

NAME, VALUES, CONTEXTS = 12, 4, 3
WIDTH = NAME + VALUES + CONTEXTS


def compose(consolidation: float = 0.25, capacity: int = 16, **options):
    for name in ("recall_position_reward", "actor_eta", "actor_eta_bias"):
        options.setdefault(name, 0.0)
    return cd.Brain.compose(WIDTH, VALUES, modules=(8,), seed=5, backend="cpu", episodic=False,
                            recall_capacity=capacity, recall_strength=True,
                            recall_importance=True, recall_consolidation=consolidation, **options)


def fact(rng, context: int, value: int | None = None) -> np.ndarray:
    x = np.zeros((1, WIDTH))
    x[0, rng.choice(NAME, size=3, replace=False)] = 1.0
    x[0, NAME + (int(rng.integers(VALUES)) if value is None else value)] = 1.0
    x[0, NAME + VALUES + context] = 1.0
    return x


def cue(x: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x)
    out[0, :NAME] = x[0, :NAME]
    return out


def synapses(brain) -> np.ndarray:
    return np.asarray(brain.brain.efficacy).copy()


LESSONS = 120
_TAUGHT: dict[tuple, cd.Brain] = {}


def taught(capacity: int = 16, **options):
    """A copy of a small brain taught by lessons to answer a fact's value from its name, which
    its read supplies: a brain whose acts need the read. Consolidation is off; a test retunes
    it."""
    key = (capacity, tuple(sorted(options.items())))
    if key not in _TAUGHT:
        brain = compose(consolidation=0.0, capacity=capacity, **options)
        rng = np.random.default_rng(100)
        for _ in range(LESSONS):
            x = fact(rng, 0)
            brain.act(x, greedy=True)
            brain.lesson(cue(x), [int(np.argmax(x[0, NAME:NAME + VALUES]))])
            brain.act(cue(x), greedy=True)
        _TAUGHT[key] = brain
    return copy.deepcopy(_TAUGHT[key])


def need(brain) -> float:
    """How far the brain's latest sampled act needs its recall memory's read, as its outcome
    judges it: how much more often the brain gives the act on the act's own settle than on that
    moment without the read, read here from the policy itself."""
    quiet, agent = brain._quiet, brain.basal_ganglia
    assert quiet is not None
    act = int(brain._moment[1][0])
    with_read = np.asarray(agent.probabilities(agent.state, brain._heat))[0, act]
    state = brain._qualified(quiet, operation="predict")
    without = np.asarray(agent.probabilities(state, brain._heat))[0, act]
    return float(max(with_read - without, 0.0))


def acted(brain, rng, *, needed: bool | None = None):
    """Tell a fact and ask for it by name; the brain is left with that sampled act awaiting its
    outcome. With ``needed``, facts are told and asked until the act needs the read (a need of
    ``Recall.USED`` or more), or does not."""
    for _ in range(200):
        told = fact(rng, 0)
        brain.act(told, greedy=True)
        action = int(brain.step(cue(told))[0])
        if needed is None or (need(brain) >= Recall.USED) == needed:
            return cue(told), action
        brain.act(fact(rng, 2), greedy=True)  # gives the pending outcome up
    raise AssertionError("no such act in 200 questions")


def used_before(brain, rng, *, needed: bool | None = None):
    """A fact told, asked for by name and paid once, then asked for again: the brain is left
    with the second act awaiting its outcome. With ``needed`` both acts need the read and the
    second is the first again, an act that paid before on its observation; without, neither
    needs it."""
    question, action = acted(brain, rng, needed=needed)
    owed = 1.0  # the first use pays, and teaches the cortex nothing
    for _ in range(400):
        again = int(brain.step(question, reward=np.array([owed]))[0])
        if needed is None or (
            (need(brain) >= Recall.USED) == needed and (again == action or not needed)
        ):
            return question, again
        owed = 0.0
    raise AssertionError("no such second act in 400 questions")


def importance_alone(brain):
    """The brain as it is, with consolidation off: what its next outcome does without it."""
    twin = copy.deepcopy(brain)
    twin.retune(recall_consolidation=0.0)
    return twin


def test_it_needs_importance():
    with pytest.raises(ValueError, match="it needs importance"):
        cd.Brain.compose(WIDTH, VALUES, modules=(8,), seed=5, backend="cpu", episodic=False,
                         recall_strength=True, recall_consolidation=0.25)
    with pytest.raises(ValueError, match="consolidation"):
        compose(consolidation=-0.1)
    brain = compose(consolidation=0.0)
    brain.retune(recall_consolidation=0.1)
    assert brain.recall.consolidation == 0.1


def test_at_zero_it_is_the_brain_with_importance_alone():
    lives = []
    for options in ({}, {"recall_consolidation": 0.0}):
        rng = np.random.default_rng(0)
        brain = cd.Brain.compose(WIDTH, VALUES, modules=(8,), seed=5, backend="cpu",
                                 episodic=False, recall_capacity=8, recall_strength=True,
                                 recall_importance=True, recall_position_reward=0.0,
                                 actor_eta=0.0, actor_eta_bias=0.0, **options)
        brain.step(fact(rng, 0))
        for t in range(40):
            brain.step(fact(rng, int(rng.integers(CONTEXTS))), reward=np.array([float(t % 3 == 0)]))
        lives.append((synapses(brain), brain.recall.depth.copy(), brain.recall.worth.copy()))
    for plain, zero in zip(*lives, strict=True):
        assert np.array_equal(plain, zero)


def test_a_first_paid_use_joins_the_journal_and_teaches_nothing():
    rng = np.random.default_rng(1)
    brain = compose()
    question, action = acted(brain, rng, needed=True)
    share = need(brain)
    before = synapses(brain)
    assert len(brain.paid_counts) == 0
    brain.step(fact(rng, 1), reward=np.array([1.0]))
    report = brain.last_learning
    assert report["consolidation_needed"] == pytest.approx(share)
    assert report["consolidation_taught"] == 0.0
    assert np.array_equal(synapses(brain), before)
    assert np.array_equal(brain.paid_moments, question)
    assert brain.paid_actions.tolist() == [action] and brain.paid_counts.tolist() == [1]


def test_a_paid_act_the_brain_does_not_give_without_its_read_is_taught_from_its_second_payment():
    rng = np.random.default_rng(1)
    brain = compose()
    question, action = used_before(brain, rng, needed=True)
    share = need(brain)
    assert share >= Recall.USED
    assert brain._paid_before(question, np.array([action])).tolist() == [1.0]
    assert brain._paid_before(question, np.array([(action + 1) % VALUES])).tolist() == [0.0]
    assert brain._paid_before(fact(rng, 1), np.array([action])).tolist() == [0.0]
    plain = importance_alone(brain)
    worth = brain.recall.worth.copy()
    credit = brain.recall._acted_credit[0].copy()
    nxt = fact(rng, 1)
    brain.step(nxt, reward=np.array([1.0]))
    plain.step(nxt, reward=np.array([1.0]))
    report = brain.last_learning
    assert report["consolidation_paid"] == 1.0
    assert report["consolidation_needed"] == pytest.approx(share)
    assert report["consolidation_taught"] == 1.0
    assert not np.array_equal(synapses(brain), synapses(plain))
    assert brain.paid_counts.tolist() == [2]
    # the read is paid the share of the brain's acts that needed it
    stay = 1.0 - 1.0 / (Recall.HOLD * brain.recall.capacity)
    assert np.allclose(brain.recall.worth, (worth + share * credit) * stay)
    assert np.allclose(plain.recall.worth, (worth + credit) * stay)


@pytest.mark.parametrize("option", ["learning_surprise_share", "learning_surprise_slots"])
def test_the_lesson_of_a_paid_act_takes_no_option_of_a_surprise_lesson(option):
    """The lesson teaches its row whatever the brain's best guess, so the two options of a
    surprise lesson leave it as it is, without a warning and without a refusal."""
    taught = []
    for named in ({}, {option: True}):
        rng = np.random.default_rng(1)
        brain = compose(**named)
        used_before(brain, rng, needed=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            brain.step(fact(rng, 1), reward=np.array([1.0]))
        assert brain.last_learning["consolidation_taught"] == 1.0
        taught.append(synapses(brain))
    assert np.array_equal(*taught)


def test_two_heads_teach_one_lesson_when_the_same_act_needs_the_bank_again():
    brain = compose(recall_heads=2, recall_match=0.25)
    rng = np.random.default_rng(1)
    for _ in range(20):
        told = fact(rng, 0)
        brain.act(told, greedy=True)
        question = cue(told)
        first = brain.step(question)
        used = need(brain) >= Recall.USED
        again = brain.step(question, reward=[float(used)])
        if used and need(brain) >= Recall.USED and np.array_equal(first, again):
            break
    else:
        pytest.fail("no repeated paid use of the recall bank")
    assert not brain._quiet[:, brain.recall.port_neurons].any()
    plain = importance_alone(brain)
    following = fact(rng, 1)
    for held in (brain, plain):
        held.step(following, reward=[1.0])
    assert brain.last_learning["consolidation_taught"] == 1.0
    assert not np.array_equal(synapses(brain), synapses(plain))


@pytest.mark.parametrize("heads", [2, 5])
def test_competing_heads_renew_credit_and_release_their_combined_slot_shares(heads):
    brain = compose(recall_heads=heads, recall_position=0, recall_boundary=False)
    recall = brain.recall
    events = np.eye(WIDTH)
    for event in events[:3]:
        brain.act(event[None], greedy=True)
    recall.depth[:] = 0.4
    keys = recall.keys.copy()
    question = events[3:4]
    probe = recall.attention_of(question)
    brain.step(question)
    shares = np.sum(recall.attended_heads, axis=0)
    assert shares.sum() == pytest.approx(min(heads, 3))
    np.testing.assert_allclose(probe, shares)
    faded = 0.4 * (1 - 1 / (recall.HOLD * recall.capacity))
    np.testing.assert_allclose(recall.depth[:, :3], faded + shares * (1 - faded))
    unit = keys / np.linalg.norm(keys, axis=2, keepdims=True)
    np.testing.assert_allclose(recall._acted_credit, (shares[:, :, None] * unit).sum(axis=1))
    marked = np.pad(shares, ((0, 0), (0, 1)))
    np.testing.assert_allclose(recall._acted_attention, marked)
    before = recall.depth.copy()
    recall.paid(np.ones(1), released=np.ones(1, dtype=bool))
    np.testing.assert_allclose(recall.depth, before * (1 - marked), atol=1e-15)
    assert (recall.depth >= 0).all()


def test_the_need_is_how_much_more_often_the_brain_gives_the_act_with_the_read():
    rng = np.random.default_rng(8)
    brain = compose()
    _, action = acted(brain, rng)
    agent = brain.basal_ganglia
    with_read = np.asarray(agent.probabilities(agent.state))[0, action]
    assert brain._gave.tolist() == [pytest.approx(with_read)]
    judged = brain._judged_alone(np.array([1.0]))
    assert judged[2].tolist() == [pytest.approx(need(brain))]
    brain._gave = np.zeros(1)  # an act the brain never gives with the read needs no read
    assert brain._judged_alone(np.array([1.0]))[2].tolist() == [0.0]
    brain._gave = np.array([with_read])
    state = brain._qualified(brain._quiet, operation="predict")
    p = np.asarray(brain.basal_ganglia.probabilities(state))[0]
    best = int(np.argmax(p))
    assert brain._heat.tolist() == [brain.learner.config.temperature]
    for act in range(VALUES):
        chosen = np.array([act])
        assert brain._given(state, chosen, brain._heat)[0] == pytest.approx(p[act])
        # a best guess is the act or another: a calm act's heat is zero
        assert brain._given(state, chosen, np.zeros(1))[0] == float(act == best)
    assert brain._given(state, np.array([best]), np.array([0.001]))[0] > p[best]
    brain.act(fact(rng, 2), greedy=True)
    assert brain._heat.tolist() == [0.0] and brain._gave.tolist() == [1.0]  # its best guess


def test_over_motor_slots_each_slot_keeps_its_share():
    rng = np.random.default_rng(8)
    brain = cd.Brain.compose(WIDTH, 6, slots=(4, 2), modules=(8,), seed=5, backend="cpu",
                             episodic=False, recall_capacity=8, recall_strength=True,
                             recall_importance=True, recall_consolidation=0.25)
    brain.step(fact(rng, 0))
    assert brain._heat.tolist() == [brain.learner.config.temperature] * 2
    state = brain._qualified(brain._quiet, operation="predict")
    heat = np.array([0.05, 0.5])
    p = np.asarray(brain.basal_ganglia.probabilities(state, heat))[0]
    for first in range(4):
        for second in range(2):
            share = brain._given(state, np.array([[first, second]]), heat)[0]
            assert share == pytest.approx([p[0, first], p[1, second]])  # the act's: product


def test_a_paid_act_is_judged_on_its_moment_without_the_read():
    rng = np.random.default_rng(9)
    brain = compose()
    acted(brain, rng)
    recall = brain.recall
    drive = np.asarray(brain.basal_ganglia._drive)  # the act's drive, the read in it
    ports = np.concatenate([np.asarray(recall.recall_neurons), np.asarray(recall.next_neurons)])
    beside = np.setdiff1d(np.arange(brain.connectome.n), ports)
    history = np.asarray(brain.connectome.populations["history"])
    assert np.array_equal(brain._quiet, recall.silenced(drive))
    assert drive[:, ports].any() and not brain._quiet[:, ports].any()  # the read is cut
    assert np.array_equal(brain._quiet[:, beside], drive[:, beside])  # the rest as the act had it
    assert brain._quiet[:, history].any()  # the heard history among it
    assert compose(consolidation=0.0)._quiet is None


def test_an_unpaid_or_hurt_act_is_not_consolidated():
    for reward in (0.0, -1.0):
        rng = np.random.default_rng(1)
        brain = compose()
        used_before(brain, rng)
        plain = importance_alone(brain)
        nxt = fact(rng, 1)
        brain.step(nxt, reward=np.array([reward]))
        plain.step(nxt, reward=np.array([reward]))
        assert "consolidation_taught" not in brain.last_learning
        assert np.array_equal(synapses(brain), synapses(plain))
        assert np.array_equal(brain.recall.worth, plain.recall.worth)
        assert np.array_equal(brain.recall.depth, plain.recall.depth)


def test_harm_keeps_its_importance_when_another_stream_gets_paid():
    rng = np.random.default_rng(81)
    brain = compose()
    told = np.concatenate([fact(rng, 0), fact(rng, 1)])
    for _ in range(3):
        brain.act(told, greedy=True)
    brain.step(told)
    assert np.any(brain.recall._acted_credit[1])
    negative_only = copy.deepcopy(brain)
    # The positive outcome has no salience. Its consolidation judgment must not
    # change how the other stream's marked read is credited for harm.
    options = dict(bootstrap=np.zeros(2), salience=np.array([0.0, 2.0]))
    brain.learn(np.array([1.0, -1.0]), np.zeros(2, bool), told, **options)
    negative_only.learn(np.array([0.0, -1.0]), np.zeros(2, bool), told, **options)
    np.testing.assert_array_equal(brain.recall.worth, negative_only.recall.worth)


def test_sampled_consolidation_holds_the_episodic_vote_in_both_reads(tmp_path):
    brain = cd.Brain.compose(
        WIDTH, VALUES, modules=(8,), seed=5, backend="cpu", memory_choice=True,
        memory_context=0.0, recall_capacity=16, recall_strength=True, recall_importance=True,
        recall_consolidation=2.0,
    )
    x = fact(np.random.default_rng(82), 0)
    episodic = brain.memories["episodic"]
    episodic.remember(x, None, np.array([1]), np.array([2.0]), np.ones(1, bool))
    vote = episodic.vote(x, None)
    chosen = int(brain.step(x)[0])
    state, agent = brain.basal_ganglia.state, brain.basal_ganglia
    issued = agent.probabilities(state, brain._heat, bias=vote)[0, chosen]
    unvoted = agent.probabilities(state, brain._heat)[0, chosen]
    assert abs(issued - unvoted) > 0.05
    assert brain._gave[0] == pytest.approx(issued)
    loaded = cd.Brain.load(brain.save(tmp_path / "decision.npz"))
    for twin in (brain, loaded):
        judged = twin._judged_alone(np.ones(1))
        assert judged is not None and judged[2][0] < 1e-5  # no recall slots at issue time
        assert twin.learn(np.ones(1), np.zeros(1, bool), x)["consolidation_taught"] == 0
        assert len(twin.paid_counts) == 0


def test_a_paid_read_the_act_needed_keeps_its_depth():
    rng = np.random.default_rng(2)
    brain = compose()
    acted(brain, rng, needed=True)  # needed for a share of its acts
    depth = brain.recall.depth[0].copy()
    brain.step(fact(rng, 1), reward=np.array([1.0]))
    # the next written moment acts on the depths as they were: the fade, then its read
    stay = 1.0 - 1.0 / (Recall.HOLD * brain.recall.capacity)
    kept = np.where(depth >= brain.recall.kept, depth, depth * stay)
    later = brain.recall._attended[0]
    expected = kept + later[: len(kept)] * np.maximum(1.0 - kept, 0.0)
    assert np.allclose(brain.recall.depth[0, : len(depth)], expected)


def test_a_paid_act_the_brain_gives_without_its_read_releases_the_read():
    """Its read earns next to no worth, the slots it attended give up their depth by their
    share of it, and the cortex takes no lesson."""
    rng = np.random.default_rng(2)
    brain = compose()
    brain.retune(temperature=0.02)
    used_before(brain, rng, needed=False)
    share = need(brain)
    assert share < Recall.USED
    plain = importance_alone(brain)
    worth = brain.recall.worth.copy()
    credit = brain.recall._acted_credit[0].copy()
    attention = brain.recall._acted_attention[0].copy()
    # a slot that left the bank since took its share of the read along
    assert attention.sum() == pytest.approx(1.0, abs=1e-3) and attention.max() > 0.2
    depth = brain.recall.depth[0].copy()
    nxt = fact(rng, 1)
    brain.step(nxt, reward=np.array([1.0]))
    plain.step(nxt, reward=np.array([1.0]))
    report = brain.last_learning
    assert report["consolidation_paid"] == 1.0 and report["consolidation_taught"] == 0.0
    assert report["consolidation_needed"] == pytest.approx(share)
    assert np.array_equal(synapses(brain), synapses(plain))
    stay = 1.0 - 1.0 / (Recall.HOLD * brain.recall.capacity)
    assert np.allclose(brain.recall.worth, (worth + share * credit) * stay)
    # the next written moment acts on the depths after the release: the fade, then its read
    released = depth * (1.0 - attention)
    kept = np.where(released >= brain.recall.kept, released, released * stay)
    later = brain.recall._attended[0]
    expected = kept + later[: len(kept)] * np.maximum(1.0 - kept, 0.0)
    assert np.allclose(brain.recall.depth[0, : len(depth)], expected)
    assert (released < depth).any()
    assert len(brain.paid_counts) == 0  # and no rest replays it


def test_the_lesson_is_a_share_of_a_lessons_step():
    moved = {}
    for rate in (0.1, 0.5):
        rng = np.random.default_rng(3)
        brain = compose(consolidation=rate)
        used_before(brain, rng, needed=True)
        plain = importance_alone(brain)
        nxt = fact(rng, 1)
        brain.step(nxt, reward=np.array([1.0]))
        plain.step(nxt, reward=np.array([1.0]))
        moved[rate] = float(np.abs(synapses(brain) - synapses(plain)).sum())
    assert moved[0.1] > 0
    assert moved[0.5] == pytest.approx(5.0 * moved[0.1], rel=0.2)


def test_the_lessons_step_is_the_need_of_an_act_that_paid_before():
    rng = np.random.default_rng(3)
    brain = compose()
    used_before(brain, rng, needed=True)
    x, action = brain._moment
    quiet, paid = brain._quiet.copy(), np.array([1.0])
    moved = {}
    for share in (1.0, 0.2):
        twin = copy.deepcopy(brain)
        before = synapses(twin)
        report = twin._consolidate(x, action, np.array([share]), quiet, np.array([[True]]),
                                   reward=paid)
        assert report["consolidation_taught"] == 1.0
        assert report["consolidation_needed"] == pytest.approx(share)
        moved[share] = float(np.abs(synapses(twin) - before).sum())
    assert moved[1.0] == pytest.approx(5.0 * moved[0.2], rel=0.2)
    other = (np.asarray(action) + 1) % VALUES  # an act that did not pay on this observation
    for share, act, reward in ((Recall.USED / 2, action, paid), (1.0, other, paid),
                               (1.0, action, np.array([0.0]))):
        twin = copy.deepcopy(brain)
        before = synapses(twin)
        decided = np.array([[share >= Recall.USED]])
        report = twin._consolidate(x, act, np.array([share]), quiet, decided, reward=reward)
        assert report["consolidation_taught"] == 0.0
        assert np.array_equal(synapses(twin), before)


@pytest.mark.parametrize("heads", [1, 2, 3])
def test_what_is_used_often_the_cortex_comes_to_answer_alone(heads):
    """One fact told and asked for again and again, paid where the answer is right, on a brain
    taught to answer from its read: with consolidation the cortex alone comes to give the
    fact's value; without, it does not."""
    alone = {}
    for rate in (0.0, 2.0):
        rng = np.random.default_rng(4)
        brain = taught(capacity=16, recall_heads=heads)
        brain.retune(recall_consolidation=rate, temperature=0.05)
        told = fact(rng, 0)
        value = (int(brain.predict(cue(told))[0]) + 1) % VALUES  # not what the cortex gives
        told[0, NAME:NAME + VALUES] = 0.0
        told[0, NAME + value] = 1.0
        pending, owed = False, 0.0
        for _ in range(240):
            for x, asks in ((told, False), (fact(rng, 2), False), (cue(told), True)):
                action = int((brain.step(x, reward=np.array([owed])) if pending
                              else brain.step(x))[0])
                pending, owed = True, 0.0
                if asks:
                    owed = float(action == value)
        alone[rate] = int(brain.predict(cue(told))[0]) == value
    assert alone[2.0] and not alone[0.0]


def test_with_rehearsal_a_replay_follows_and_the_streams_go_on_as_they_were():
    banks = {}
    for rehearsal in (0.0, 1.0):
        rng = np.random.default_rng(5)
        brain = compose(learning_rehearsal=rehearsal)
        for _ in range(6):  # lessons whose rows the reservoir keeps
            x = fact(rng, 2)
            brain.act(x, greedy=True)
            brain.lesson(cue(x), [int(np.argmax(x[0, NAME:NAME + VALUES]))])
            brain.act(cue(x), greedy=True)
        used_before(brain, rng, needed=True)
        brain.step(fact(rng, 1), reward=np.array([1.0]))
        banks[rehearsal] = brain.recall.keys.copy()
        if rehearsal:
            assert brain.last_learning["consolidation_rehearsed"] >= 1.0
        else:
            assert "consolidation_rehearsed" not in brain.last_learning
    assert banks[0.0].shape == banks[1.0].shape


@pytest.mark.parametrize("heads", [1, 3])
def test_a_brain_saved_while_an_outcome_is_pending_continues(tmp_path, heads):
    rng = np.random.default_rng(6)
    brain = compose(capacity=8, recall_heads=heads)
    used_before(brain, rng)
    path = tmp_path / "brain.npz"
    brain.save(path)
    loaded = cd.Brain.load(path)
    assert loaded.recall.consolidation == 0.25
    assert np.array_equal(loaded.recall._acted_attention, brain.recall._acted_attention)
    assert brain._quiet is not None and np.array_equal(loaded._quiet, brain._quiet)
    assert brain._heat is not None and np.array_equal(loaded._heat, brain._heat)
    assert brain._gave is not None and np.array_equal(loaded._gave, brain._gave)
    for t in range(30):
        x = fact(rng, int(rng.integers(CONTEXTS)))
        reward = np.array([float(t % 3 == 0)])
        assert np.array_equal(brain.step(x, reward=reward), loaded.step(x, reward=reward))
    assert np.array_equal(synapses(loaded), synapses(brain))
    assert np.array_equal(loaded.recall.depth, brain.recall.depth)
    assert np.array_equal(loaded.recall.worth, brain.recall.worth)
    assert np.array_equal(loaded.paid_counts, brain.paid_counts)


def _slotted(**options):
    """A brain that answers in four motor slots of nine choices each."""
    for name in ("recall_position_reward", "actor_eta", "actor_eta_bias"):
        options.setdefault(name, 0.0)
    return cd.Brain.compose(WIDTH, 36, slots=(9, 9, 9, 9), modules=(8,), seed=5,
                            backend="cpu", episodic=False, recall_capacity=16,
                            recall_strength=True, recall_importance=True,
                            recall_consolidation=0.25, **options)


def test_a_read_that_decides_one_slot_of_several_is_needed():
    """Over several motor slots the share of the whole act is the product of its slots'
    shares, which a read that decides one slot of four moves by far less than ``Recall.USED``;
    the need is the most a slot's share rises, and the lesson teaches the slots the read
    decided and leaves the others open (cadence#420, a body of four slots of 27 choices)."""
    from cadence.learning import OPEN

    brain = _slotted()
    gave, without = np.array([[0.6, 0.11, 0.11, 0.11]]), np.full((1, 4), 0.11)
    assert np.prod(gave) - np.prod(without) < Recall.USED / 50  # the whole act barely moves
    rise = brain._rise(gave, without)
    assert rise.max(axis=1) == pytest.approx([0.49])
    decided = rise >= Recall.USED
    assert decided.tolist() == [[True, False, False, False]]
    act = np.array([[3, 5, 1, 8]])
    assert brain._decided(act, decided).tolist() == [[3, OPEN, OPEN, OPEN]]
    assert brain._same_act(np.array([3, 0, 0, 0]), act[0], decided[0])  # the decided slot
    assert not brain._same_act(np.array([3, 0, 0, 0]), act[0])  # the whole act
    rng = np.random.default_rng(12)
    brain.step(fact(rng, 0))
    judged = brain._judged_alone(np.array([1.0]))
    assert judged is not None and judged[4].shape == (1, 4)
    assert judged[2] == pytest.approx(
        brain._rise(brain._gave, brain._given(
            brain._qualified(brain._quiet, operation="predict"), judged[1], brain._heat
        )).max(axis=1)
    )
    # a lesson of the decided slot alone moves the cortex toward its choice there
    quiet = brain._quiet.copy()
    first = np.asarray(brain.basal_ganglia.probabilities(
        brain._qualified(quiet, operation="predict"), brain._heat))[0, 0, 3]
    before = synapses(brain)
    report = brain._consolidation_lesson(quiet, brain._decided(act, decided), 1.0)
    assert report["consolidation_taught"] == 1.0 and not np.array_equal(synapses(brain), before)
    after = np.asarray(brain.basal_ganglia.probabilities(
        brain._qualified(quiet, operation="predict"), brain._heat))[0, 0, 3]
    assert after > first


def test_the_journal_counts_a_moment_told_again():
    """The journal of paid acts matches a paid moment to the row whose key lies most alike
    it at the recall memory's ``again`` or above, the strength law's reading of a moment told
    again: a body whose senses never repeat bit for bit counts the act that pays there again.
    A moment less alike begins a row of its own; moments of no length are one moment, like no
    other, so blank moments paid again count on one row and leave the others in the bank; in a
    batch a later moment pays again the row an earlier one wrote."""
    brain = compose()
    n, heat = brain.connectome.n, np.array([0.5])
    rng = np.random.default_rng(13)

    def note(x, act=1):
        rows = len(x)
        brain._noted(x, np.full(rows, act), np.zeros((rows, n)), heat, np.full(rows, 0.5))

    def alike(a, b):
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

    told = rng.random((1, WIDTH)) + 0.5
    again = told * (1.0 + 0.01 * rng.standard_normal(told.shape))  # never the same bits
    assert not np.array_equal(again, told) and alike(told[0], again[0]) >= brain.recall.again
    note(told)
    note(again)
    assert brain.paid_counts.tolist() == [2] and np.array_equal(brain.paid_moments, again)
    assert brain._paid_before(told, np.array([1])).tolist() == [2.0]
    assert brain._paid_before(told, np.array([2])).tolist() == [0.0]  # another act
    other = np.zeros((1, WIDTH))
    other[0, :3] = 1.0
    assert alike(other[0], told[0]) < brain.recall.again
    note(other)
    assert brain.paid_counts.tolist() == [2, 1]
    note(np.zeros((1, WIDTH)))
    note(np.zeros((1, WIDTH)))
    assert brain.paid_counts.tolist() == [2, 1, 2]  # a blank moment told again
    pair = np.concatenate([other, other * 1.001])  # the second tells the first again
    note(pair)
    assert brain.paid_counts.tolist() == [2, 2, 3]
    assert np.array_equal(brain.paid_moments[-1], pair[1])


def test_a_whole_act_share_saved_earlier_loads_per_slot(tmp_path):
    """A brain of several motor slots saved by 0.108.1 or earlier kept one share of each paid
    act, the product over its slots; it loads with each slot at the geometric mean."""
    brain = _slotted()
    n = brain.connectome.n
    brain._noted(np.ones((1, WIDTH)), np.array([[1, 2, 3, 4]]), np.zeros((1, n)),
                 np.full(4, 0.5), np.array([[0.2, 0.5, 0.4, 0.5]]))
    path = brain.save(tmp_path / "slots.npz")
    arrays = dict(np.load(path, allow_pickle=False))
    assert arrays["rest/shares"].shape == (1, 4)
    loaded = cd.Brain.load(path)
    assert np.array_equal(loaded.paid_shares, brain.paid_shares)
    arrays["rest/shares"] = np.prod(arrays["rest/shares"], axis=1)  # the earlier save
    np.savez(tmp_path / "earlier.npz", **arrays)
    earlier = cd.Brain.load(tmp_path / "earlier.npz")
    assert earlier.paid_shares == pytest.approx(np.full((1, 4), 0.02 ** 0.25))


@pytest.mark.parametrize("keyed", [True, False], ids=["saved keys", "an earlier save"])
def test_loading_the_journal_counts_no_settle_of_the_learned_code(tmp_path, keyed):
    """A load reads a key of the journal's moments through the learned code, or every key of a
    file from before they were saved. The code's count of its work stays the saved one."""
    brain = compose(learned_code=16, learning_damping=1)
    x, n = fact(np.random.default_rng(3), 1), brain.connectome.n
    brain.step(x)
    brain._noted(x, np.array([2]), np.zeros((1, n)), np.array([0.5]), np.array([0.5]))
    path = brain.save(tmp_path / "coded.npz")
    if not keyed:
        arrays = dict(np.load(path, allow_pickle=False))
        record = json.loads(str(arrays["brain"]))
        record.pop("rest_keyed")
        record["features"].remove("paid_keys")
        arrays["brain"] = np.array(json.dumps(record))
        del arrays["rest/keys"]
        np.savez(path, **arrays)
    loaded = cd.Brain.load(path)
    assert loaded.learned_code.work == brain.learned_code.work
    assert np.array_equal(loaded.paid_keys, brain.paid_keys)


def test_the_journal_reads_a_moment_by_the_memorys_key():
    """The journal matches a moment told again on the recall memory's key, the brain's code of
    its senses (``observation_code``), and not on their raw values. A fixed code reads each
    named sense at unit length, so the same sight with a sound ten times as loud is the moment
    told again, though the raw values lie far apart; another sight is another moment though
    its raw values lie close. Each row keeps the key the memory wrote, and the act's own key
    reaches the journal (cadence#420: senses that never repeat, read through a code)."""
    brain = cd.Brain.compose(
        senses={"eyes": 16, "ear": 16}, actions=2, modules=(8,), code=64, seed=5,
        backend="cpu", episodic=False, recall_capacity=16, recall_strength=True,
        recall_importance=True, recall_consolidation=0.25, recall_position_reward=0.0,
        actor_eta=0.0, actor_eta_bias=0.0,
    )
    n, heat = brain.connectome.n, np.array([0.5])
    rng = np.random.default_rng(21)

    def note(x):
        brain._noted(x, np.ones(len(x), dtype=np.int64), np.zeros((len(x), n)), heat,
                     np.full(len(x), 0.5))

    def alike(a, b):
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

    sight, sound = rng.random(16) + 0.1, rng.random(16) + 0.1
    soft = np.concatenate([sight, 0.1 * sound])[None]
    loud = np.concatenate([sight, 10.0 * sound])[None]
    assert alike(soft[0], loud[0]) < brain.recall.again  # far apart as given
    keys = brain.observation_code(np.vstack([soft, loud]))
    assert alike(keys[0], keys[1]) >= brain.recall.again  # one moment to the brain
    note(soft)
    note(loud)
    assert brain.paid_counts.tolist() == [2] and np.array_equal(brain.paid_moments, loud)
    assert np.allclose(brain.paid_keys, brain.observation_code(loud))
    other = np.concatenate([rng.random(16) + 0.1, 10.0 * sound])[None]
    other_key = brain.observation_code(other)[0]
    assert alike(other[0], loud[0]) >= brain.recall.again  # close as given
    assert alike(other_key, keys[1]) < brain.recall.again  # another sight
    note(other)
    assert brain.paid_counts.tolist() == [2, 1] and len(brain.paid_keys) == 2
    # the act's key, as the memory wrote it, travels with the paid outcome
    brain.step(soft)
    judged = brain._judged_alone(np.array([1.0]))
    assert judged is not None and np.allclose(judged[5], brain.observation_code(soft))
