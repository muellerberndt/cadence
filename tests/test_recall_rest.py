"""Consolidation at rest (#420): the paid acts of the day are taught to the cortex in a rest.

``Brain.compose(recall_strength=True, recall_importance=True, recall_consolidation=rate)``. The
brain keeps the acts that paid, one row per observation with how often it paid, the drive of its
latest paid moment without the recall memory's read, how that act was drawn and how often the
brain gave it there (``paid_moments``, ``paid_actions``, ``paid_counts``, ``paid_drives``,
``paid_heats``, ``paid_shares``): a sampled act that paid and that the brain does not give without
its read, and under ``live`` a calm act that paid. ``rest()`` judges every row on that drive, as a
paid outcome is judged: a row's need is how much more often the brain gave the act at its paid
moment than it gives it there, for acts drawn as the paid one was. An act the brain
gives there (a need below ``Recall.USED``) leaves, and where the brain follows one stream its read
is released. An act the brain does not give there and that paid more than once is taught to the
cortex, one consolidation lesson a row. ``step(..., rest=...)`` and ``live(..., rest=...)`` rest
at their place in a moment, after the preceding outcome is taken and before the act.

The brains here take no reward step (``actor_eta=0``, ``actor_eta_bias=0``) and read by content
(``recall_position_reward=0``), so that nothing but the consolidation lesson moves the cortex.
Their read is a cache's (``recall_match``): it leaves out the slots a moment tells again, so a
question asked again and again keeps reading its fact."""

from __future__ import annotations

import copy

import numpy as np
import pytest

import cadence as cd
from cadence.stream import Recall

NAME, VALUES, CONTEXTS = 12, 4, 3
WIDTH = NAME + VALUES + CONTEXTS


HEAT = 0.05


def newborn(consolidation: float = 2.0, capacity: int = 16, heat: float | None = None,
            **options):
    for name in ("recall_position_reward", "actor_eta", "actor_eta_bias"):
        options.setdefault(name, 0.0)
    brain = cd.Brain.compose(WIDTH, VALUES, modules=(8,), seed=5, backend="cpu", episodic=False,
                             recall_capacity=capacity, recall_strength=True,
                             recall_importance=True, recall_consolidation=consolidation, **options)
    if heat is not None:
        brain.retune(temperature=heat)
    return brain


def compose(consolidation: float = 2.0, capacity: int = 16, **options):
    """A newborn whose read leaves out the slots the moment tells again."""
    options.setdefault("recall_match", 1e-6)  # every slot that shares a cell with the moment
    return newborn(consolidation, capacity, **options)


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


def shares(brain, drive: np.ndarray, heat: np.ndarray) -> np.ndarray:
    """The brain's policy on each row of ``drive`` for acts drawn at ``heat``, ``(rows, acts)``,
    read here from the policy itself."""
    state = brain._qualified(drive, operation="predict")
    return np.asarray(brain.basal_ganglia.probabilities(state, np.asarray(heat, dtype=float)))


def need(brain) -> float:
    """How far the brain's latest sampled act needs its recall memory's read, as its outcome
    judges it: how much more often the brain gives the act on the act's own settle than on that
    moment without the read."""
    agent, act = brain.basal_ganglia, int(brain._moment[1][0])
    with_read = np.asarray(agent.probabilities(agent.state, brain._heat))[0, act]
    return float(max(with_read - shares(brain, brain._quiet, brain._heat)[0, act], 0.0))


def needs(brain) -> list[float]:
    """The need of every paid act the brain keeps, as a rest judges it."""
    out = []
    for row in range(len(brain.paid_counts)):
        heat = brain.paid_heats[row]
        p = shares(brain, brain.paid_drives[row : row + 1], heat if heat.all() else [1.0])[0]
        act = int(brain.paid_actions[row])
        given = float(p[act]) if heat.all() else float(int(np.argmax(p)) == act)
        out.append(max(float(brain.paid_shares[row]) - given, 0.0))
    return out


def paid_for(brain, rng, times: int = 2):
    """A fact told and asked for by name, again and again, until one sampled act that the brain
    does not give without its read has paid ``times`` times; every other act goes unpaid. The
    brain is left with no action awaiting an outcome. Returns the question and the paid act."""
    for _ in range(200):
        told = fact(rng, 0)
        question, action, paid = cue(told), None, 0
        for _ in range(400):
            brain.act(told, greedy=True)  # told, and told again: the read finds its slot
            again = int(brain.step(question)[0])
            pays = need(brain) >= Recall.USED and action in (None, again)
            if action is None and not pays:  # its first act does not need the read
                brain.act(fact(rng, 2), greedy=True)  # gives the pending outcome up
                break
            action = again if action is None else action
            brain.step(fact(rng, 2), reward=np.array([float(pays)]))
            brain.act(fact(rng, 2), greedy=True)
            paid += int(pays)
            if paid == times:
                return question, action
        else:
            raise AssertionError("the act did not pay again in 400 questions")
    raise AssertionError("no act the brain does not give without its read in 200 facts")


def test_it_needs_consolidation_and_checks_its_arguments():
    plain = newborn(consolidation=0.0)
    with pytest.raises(ValueError, match="recall_consolidation"):
        plain.rest()
    with pytest.raises(ValueError, match="recall_consolidation"):
        plain.step(np.zeros((1, WIDTH)), rest=True)
    brain = newborn()
    for wrong in (-1, 1.5, True):
        with pytest.raises(ValueError, match="lessons"):
            brain.rest(lessons=wrong)
    with pytest.raises(ValueError, match="lessons"):
        brain.step(np.zeros((1, WIDTH)), rest=-2)
    assert brain.basal_ganglia.state is None  # the refused moment changed nothing
    assert brain.rest() == {
        "rest_acts": 0.0, "rest_needed": 0.0, "rest_taught": 0.0, "rest_rehearsed": 0.0,
        "rest_moved": 0.0,
    }


def test_it_is_refused_while_a_sampled_action_awaits_its_outcome():
    brain = compose()
    brain.step(fact(np.random.default_rng(0), 0))
    with pytest.raises(RuntimeError, match="awaits its outcome"):
        brain.rest()


def test_a_paid_act_the_brain_does_not_give_without_its_read_is_kept_with_its_count():
    rng = np.random.default_rng(1)
    brain = compose(consolidation=1e-9)  # kept, and the lessons move next to nothing
    question, action = paid_for(brain, rng, times=1)
    assert np.array_equal(brain.paid_moments, question)
    assert brain.paid_actions.tolist() == [action] and brain.paid_counts.tolist() == [1]
    # a sampled act, drawn at the brain's temperature, and how often the brain gave it
    assert brain.paid_heats.tolist() == [[brain.learner.config.temperature]]
    assert 0.0 < brain.paid_shares[0] <= 1.0
    again, same = paid_for(brain, rng, times=3)
    assert brain.paid_counts.tolist() == [1, 3]
    assert np.array_equal(brain.paid_moments[1], again[0]) and brain.paid_actions[1] == same


def test_an_unpaid_act_and_an_act_the_brain_gives_without_its_read_are_not_kept():
    rng = np.random.default_rng(2)
    brain = newborn(heat=0.02)
    for reward in (0.0, -1.0, 1.0):
        for _ in range(200):  # an act the brain gives without its read, paid; any act otherwise
            told = fact(rng, 0)
            brain.act(told, greedy=True)
            brain.step(cue(told))
            if reward <= 0 or need(brain) < Recall.USED:
                break
            brain.act(fact(rng, 2), greedy=True)
        else:
            raise AssertionError("no act the brain gives without its read in 200 facts")
        brain.step(fact(rng, 1), reward=np.array([reward]))
        brain.act(fact(rng, 2), greedy=True)
    assert len(brain.paid_counts) == 0


def quiet(brain: cd.Brain, x: np.ndarray) -> np.ndarray:
    """The drive of ``x`` without the recall memory's read, as a paid act keeps it."""
    return brain.recall.silenced(brain.stimulus(x))


CALM, DRAWN = np.zeros(1), np.array([HEAT])  # how an act is drawn: a best guess, a sample
ALWAYS = np.ones(1)  # an act the brain gave every time on its paid moment


def test_paid_for_another_act_an_observation_begins_anew():
    brain = compose()
    x = fact(np.random.default_rng(3), 0)
    brain._noted(x, np.array([1]), quiet(brain, x), DRAWN, np.array([0.7]))
    brain._noted(x, np.array([1]), quiet(brain, x), CALM, ALWAYS)
    assert brain.paid_counts.tolist() == [2]
    assert brain.paid_heats.tolist() == [[0.0]]  # the latest paid act's
    assert brain.paid_shares.tolist() == [1.0]
    brain._noted(x, np.array([2]), quiet(brain, x), DRAWN, np.array([0.7]))
    assert brain.paid_counts.tolist() == [1] and brain.paid_actions.tolist() == [2]
    assert brain.paid_drives.shape == (1, brain.connectome.n)
    assert brain.paid_heats.tolist() == [[HEAT]] and brain.paid_shares.tolist() == [0.7]


def test_a_paid_act_keeps_its_moment_without_the_read():
    rng = np.random.default_rng(31)
    brain = compose(consolidation=1e-9)
    paid_for(brain, rng, times=2)
    recall = brain.recall
    ports = np.concatenate([np.asarray(recall.recall_neurons), np.asarray(recall.next_neurons)])
    assert brain.paid_drives.shape == (1, brain.connectome.n)
    assert not brain.paid_drives[:, ports].any()  # the read is cut
    sensory = np.asarray(brain.connectome.populations["sensory"])
    assert brain.paid_drives[:, sensory].any()  # the moment itself is there


def test_beyond_the_banks_capacity_the_least_recent_leaves():
    rng = np.random.default_rng(4)
    brain = compose(capacity=4)
    rows = [fact(rng, 0) for _ in range(6)]
    for x in rows:
        brain._noted(x, np.array([0]), quiet(brain, x), CALM, ALWAYS)
    assert len(brain.paid_counts) == 4 and len(brain.paid_drives) == 4
    assert brain.paid_heats.shape == (4, 1) and brain.paid_shares.shape == (4,)
    assert np.array_equal(brain.paid_moments, np.concatenate(rows[2:]))
    brain._noted(rows[2], np.array([0]), quiet(brain, rows[2]), CALM, ALWAYS)  # paid again
    assert np.array_equal(brain.paid_moments[-1], rows[2][0])
    assert brain.paid_counts.tolist() == [1, 1, 1, 2]


def test_a_first_paid_use_teaches_nothing_at_rest_and_stays():
    rng = np.random.default_rng(5)
    brain = compose(consolidation=1e-9)
    paid_for(brain, rng, times=1)
    brain.retune(recall_consolidation=2.0)
    before = synapses(brain)
    report = brain.rest()
    assert report["rest_needed"] == 1.0 and report["rest_taught"] == 0.0
    assert np.array_equal(synapses(brain), before) and brain.paid_counts.tolist() == [1]


def test_a_rest_teaches_the_cortex_an_act_that_paid_more_than_once():
    rng = np.random.default_rng(6)
    brain = compose(consolidation=1e-9)
    question, action = paid_for(brain, rng, times=2)
    brain.retune(recall_consolidation=2.0)
    moment = brain.paid_drives.copy()  # the paid moment without the read
    first = needs(brain)[0]
    assert first >= Recall.USED
    before, bank = synapses(brain), brain.recall.keys.copy()
    report = brain.rest()
    assert report == {"rest_acts": 1.0, "rest_needed": 1.0, "rest_taught": 1.0,
                      "rest_rehearsed": 0.0, "rest_moved": 0.0}
    assert not np.array_equal(synapses(brain), before)
    assert np.array_equal(brain.recall.keys, bank)  # no moment is written
    heat, gave = brain.paid_heats[0].copy(), float(brain.paid_shares[0])
    for _ in range(200):
        if not len(brain.paid_counts):
            break
        brain.rest()
    # the brain gives it without the read as often as it did with it, to a twentieth
    assert shares(brain, moment, heat)[0, action] > gave - Recall.USED > gave - first


def test_a_rests_lesson_is_a_share_by_the_need():
    rng = np.random.default_rng(6)
    brain = compose()
    x = fact(rng, 0)
    drive = quiet(brain, x)
    p = shares(brain, drive, [0.2])[0]
    act = int(np.argmin(p))
    moved = {}
    for gave in (1.0, float(p[act]) + 0.2 * (1.0 - float(p[act]))):  # a fifth of the need
        twin = copy.deepcopy(brain)
        for _ in range(2):  # paid twice, drawn at a temperature of 0.2
            twin._noted(x, np.array([act]), drive, np.array([0.2]), np.array([gave]))
        before = synapses(twin)
        assert twin.rest()["rest_taught"] == 1.0
        moved[gave] = float(np.abs(synapses(twin) - before).sum())
    whole, fifth = moved.values()
    assert whole == pytest.approx(5.0 * fifth, rel=0.2)
    twin = copy.deepcopy(brain)  # an act the brain gives there as often as when it paid
    for _ in range(2):
        twin._noted(x, np.array([act]), drive, np.array([0.2]), np.array([float(p[act])]))
    assert twin.rest() == {"rest_acts": 1.0, "rest_needed": 0.0, "rest_taught": 0.0,
                           "rest_rehearsed": 0.0, "rest_moved": 1.0}


def test_an_act_the_cortex_gives_alone_leaves_and_its_read_is_released():
    rng = np.random.default_rng(6)
    brain = compose(consolidation=1e-9)
    question, action = paid_for(brain, rng, times=2)
    brain.retune(recall_consolidation=2.0)
    for _ in range(200):
        if needs(brain)[0] < Recall.USED:
            break
        brain.rest()
    assert needs(brain)[0] < Recall.USED
    attention = brain.recall.attention_of(question)
    depth = brain.recall.depth.copy()
    before = synapses(brain)
    report = brain.rest()
    assert report["rest_moved"] == 1.0 and report["rest_taught"] == 0.0
    assert len(brain.paid_counts) == 0 and brain.paid_moments.shape == (0, WIDTH)
    assert np.array_equal(synapses(brain), before)
    assert np.allclose(brain.recall.depth, depth * (1.0 - attention))
    assert (brain.recall.depth < depth).any()


@pytest.mark.parametrize("encoding", [
    {"code": 24}, {"learned_code": 8}, {"learned_code": 8, "recall_heads": 2},
])
def test_a_rest_releases_using_the_observations_recall_code(encoding):
    rng = np.random.default_rng(61)
    brain = cd.Brain.compose(
        32, VALUES, modules=(8,), seed=5, backend="cpu", episodic=False,
        recall_capacity=16, recall_strength=True, recall_importance=True,
        recall_consolidation=2.0, arousal=cd.ArousalConfig(need=0.0, youth=0), **encoding,
    )
    x = np.pad(fact(rng, 0), ((0, 0), (0, 32 - WIDTH)))
    next_x = np.pad(fact(rng, 1), ((0, 0), (0, 32 - WIDTH)))
    brain.live(x)  # no recall slots can contribute to the paid action
    brain.live(next_x, reward=np.ones(1))
    assert brain.paid_counts.tolist() == [1]
    recall = brain.recall
    encoded = brain.observation_code(x)
    assert encoded.shape[1] != x.shape[1]
    attention = recall.attention_of(encoded)
    assert attention is not None and attention.any()
    if recall.heads > 1:
        assert attention.sum() == pytest.approx(2.0)
    depth = recall.depth.copy()
    report = brain.rest()
    assert brain.last_rest == report
    assert report["rest_moved"] == 1.0 and report["rest_taught"] == 0.0
    np.testing.assert_allclose(recall.depth, depth * (1.0 - attention))


def test_a_saved_rest_keeps_the_episodic_vote_of_a_paid_greedy_act(tmp_path):
    brain = cd.Brain.compose(
        WIDTH, VALUES, modules=(8,), seed=5, backend="cpu", memory_choice=True,
        memory_context=0.0, recall_capacity=16, recall_strength=True, recall_importance=True,
        recall_consolidation=2.0, arousal=cd.ArousalConfig(need=0.0, youth=0),
    )
    rng = np.random.default_rng(62)
    x = fact(rng, 0)
    action = (brain.predict(x) + 1) % VALUES
    brain.memories["episodic"].remember(x, None, action, np.array([3.0]), np.ones(1, bool))
    np.testing.assert_array_equal(brain.live(x), action)
    brain.live(fact(rng, 1), reward=np.ones(1))
    assert brain.paid_counts.tolist() == [1] and brain.paid_shares.tolist() == [1.0]
    loaded = cd.Brain.load(brain.save(tmp_path / "journal.npz"))
    report = brain.rest()
    assert report["rest_moved"] == 1.0 and report["rest_taught"] == 0.0
    assert loaded.rest() == report
    np.testing.assert_array_equal(loaded.recall.depth, brain.recall.depth)


def test_lessons_bounds_a_rest_and_the_rows_most_paid_and_needed_take_them():
    rng = np.random.default_rng(7)
    brain = compose(consolidation=1e-9)
    first, _ = paid_for(brain, rng, times=2)
    second, _ = paid_for(brain, rng, times=4)
    third, _ = paid_for(brain, rng, times=3)
    assert brain.paid_counts.tolist() == [2, 4, 3]
    assert np.array_equal(brain.paid_moments, np.concatenate([first, second, third]))
    first, second, third = (row[None] for row in brain.paid_drives.copy())  # each row's drive
    taught: list[np.ndarray] = []
    lesson = brain._consolidation_lesson

    def recorded(drive, *rest):
        taught.append(drive.copy())
        return lesson(drive, *rest)

    brain._consolidation_lesson = recorded
    assert brain.rest(lessons=0)["rest_taught"] == 0.0 and not taught
    # by need: how often each paid times how far the brain is from giving it
    weight = brain.paid_counts * np.asarray(needs(brain))
    by_need = [(first, second, third)[row] for row in np.argsort(-weight)[:2]]
    report = brain.rest(lessons=2)
    assert report["rest_needed"] == 3.0 and len(taught) == 2
    assert all(np.array_equal(x, row) for x, row in zip(taught, by_need, strict=True))
    taught.clear()
    brain.rest()  # without a bound every row takes its lesson
    assert sorted(x.tobytes() for x in taught) == sorted(
        x.tobytes() for x in (first, second, third)
    )


def test_by_need_the_acts_the_brain_gives_least_come_first():
    rng = np.random.default_rng(7)
    brain = compose()
    rows = [fact(rng, 0) for _ in range(3)]
    drives = [quiet(brain, x) for x in rows]
    policy = [shares(brain, drive, [0.2])[0] for drive in drives]
    # each paid twice, drawn at a temperature of 0.2, for an act the brain gave every time on
    # its paid moment: the first row for the act the brain gives most without the read, the
    # second for the act it gives least, the third paid for that a third time
    acts = [int(np.argmax(policy[0])), int(np.argmin(policy[1])), int(np.argmin(policy[2]))]
    for x, drive, act in zip(rows, drives, acts, strict=True):
        for _ in range(2):
            brain._noted(x, np.array([act]), drive, np.array([0.2]), ALWAYS)
    brain._noted(rows[2], np.array([acts[2]]), drives[2], np.array([0.2]), ALWAYS)
    brain._noted(rows[0], np.array([acts[0]]), drives[0], np.array([0.2]), ALWAYS)  # the latest
    order = [1, 2, 0]  # as the rows lie: by how lately each paid
    assert brain.paid_counts.tolist() == [2, 3, 3]
    need_of = [float(1.0 - policy[row][acts[row]]) for row in order]
    weight = [count * share for count, share in zip(brain.paid_counts, need_of, strict=True)]
    assert weight[1] > weight[0] > weight[2] > 0
    taught: list[np.ndarray] = []
    lesson = brain._consolidation_lesson

    def recorded(drive, *rest):
        taught.append(drive.copy())
        return lesson(drive, *rest)

    brain._consolidation_lesson = recorded
    brain.rest(lessons=2)
    assert np.array_equal(taught[0], drives[2]) and np.array_equal(taught[1], drives[1])


def test_the_streams_go_on_as_they_were():
    rng = np.random.default_rng(8)
    brain = compose(consolidation=1e-9)
    paid_for(brain, rng, times=2)
    twin = compose(consolidation=1e-9)
    twin_rng = np.random.default_rng(8)
    paid_for(twin, twin_rng, times=2)
    report = brain.rest(lessons=0)  # judged, nothing taught: the brain is the twin
    assert report["rest_needed"] == 1.0
    for _ in range(12):
        x = fact(rng, int(rng.integers(CONTEXTS)))
        assert np.array_equal(brain.act(x, greedy=True), twin.act(x, greedy=True))
    assert np.array_equal(brain.recall.keys, twin.recall.keys)
    assert np.array_equal(brain.recall.depth, twin.recall.depth)


def test_with_rehearsal_a_replay_follows_each_lesson():
    rng = np.random.default_rng(9)
    brain = compose(consolidation=1e-9, learning_rehearsal=1.0)
    for _ in range(6):  # lessons whose rows the reservoir keeps
        x = fact(rng, 2)
        brain.act(x, greedy=True)
        brain.lesson(cue(x), [int(np.argmax(x[0, NAME:NAME + VALUES]))])
        brain.act(cue(x), greedy=True)
    paid_for(brain, rng, times=2)
    brain.retune(recall_consolidation=2.0)
    bank = brain.recall.keys.copy()
    report = brain.rest()
    assert report["rest_taught"] == 1.0 and report["rest_rehearsed"] >= 1.0
    assert np.array_equal(brain.recall.keys, bank)  # the replay leaves the streams as they were


def test_step_rests_after_the_outcome_and_before_the_act():
    rng = np.random.default_rng(10)
    brain = compose(consolidation=1e-9)
    paid_for(brain, rng, times=2)
    brain.retune(recall_consolidation=2.0)
    brain.step(fact(rng, 1))  # a sampled action awaits its outcome
    before = synapses(brain)
    brain.step(fact(rng, 1), reward=np.array([0.0]), rest={"lessons": 1})
    assert brain.last_rest["rest_taught"] == 1.0 and brain.pending_feedback
    assert not np.array_equal(synapses(brain), before)
    brain.step(fact(rng, 1), reward=np.array([0.0]), rest=0)
    assert brain.last_rest["rest_taught"] == 0.0


def test_a_calm_act_that_paid_is_kept_and_live_rests():
    rng = np.random.default_rng(11)
    brain = newborn(arousal=cd.ArousalConfig(need=0.0, youth=0))
    brain.retune(arousal_heat=0.0, temperature=0.02)
    told = fact(rng, 0)
    brain.live(told)
    question = cue(told)
    action = int(brain.live(question)[0])
    assert brain.last_arousal["mode"] == "routine"
    brain.live(fact(rng, 2), reward=np.array([1.0]))  # the calm act paid
    assert np.array_equal(brain.paid_moments, question)
    assert brain.paid_actions.tolist() == [action] and brain.paid_counts.tolist() == [1]
    # a calm act: the brain's best guess, given every time
    assert brain.paid_heats.tolist() == [[0.0]] and brain.paid_shares.tolist() == [1.0]
    brain.live(fact(rng, 2), rest=True)
    assert brain.last_rest["rest_acts"] == 1.0
    unpaid = newborn(arousal=cd.ArousalConfig(need=0.0, youth=0))
    unpaid.live(told)
    unpaid.live(question)
    unpaid.live(fact(rng, 2))
    assert len(unpaid.paid_counts) == 0


def _arrays(path):
    with np.load(path) as data:
        return {name: data[name] for name in data}


def _earlier(arrays):
    """A save's arrays as 0.108.1 or earlier wrote its journal: no keys, and neither the
    feature ``paid_keys`` nor ``rest_keyed`` in its record."""
    import json

    record = json.loads(str(arrays["brain"]))
    record.pop("rest_keyed")
    record["features"] = [name for name in record["features"] if name != "paid_keys"]
    return {**{name: value for name, value in arrays.items() if name != "rest/keys"},
            "brain": np.array(json.dumps(record))}


def test_a_saved_brain_rests_as_the_brain_that_went_on(tmp_path):
    rng = np.random.default_rng(12)
    brain = compose(consolidation=1e-9)
    paid_for(brain, rng, times=2)
    paid_for(brain, rng, times=3)
    brain.retune(recall_consolidation=2.0)
    loaded = cd.Brain.load(brain.save(tmp_path / "brain.npz"))
    assert np.array_equal(loaded.paid_moments, brain.paid_moments)
    assert np.array_equal(loaded.paid_actions, brain.paid_actions)
    assert loaded.paid_counts.tolist() == [2, 3]
    assert np.array_equal(loaded.paid_drives, brain.paid_drives)
    assert np.array_equal(loaded.paid_heats, brain.paid_heats) and loaded.paid_heats.all()
    assert np.array_equal(loaded.paid_shares, brain.paid_shares) and loaded.paid_shares.all()
    assert np.array_equal(loaded.paid_keys, brain.paid_keys)
    # the journal's keys name their feature, which 0.108.1 refuses by name
    arrays = _arrays(tmp_path / "brain.npz")
    import json

    record = json.loads(str(arrays["brain"]))
    assert "paid_keys" in record["features"] and record["rest_keyed"] is True
    # a save of 0.108.1 or earlier holds no keys: its rows are keyed from their moments
    np.savez(tmp_path / "keyless.npz", **_earlier(arrays))
    keyless = cd.Brain.load(tmp_path / "keyless.npz")
    assert np.array_equal(keyless.paid_keys, keyless.observation_code(keyless.paid_moments))
    # a keyed save without its keys, and a keyless one that names them, are refused
    np.savez(tmp_path / "unkeyed.npz",
             **{name: value for name, value in arrays.items() if name != "rest/keys"})
    with pytest.raises(ValueError, match="paid acts"):
        cd.Brain.load(tmp_path / "unkeyed.npz")
    np.savez(tmp_path / "claimed.npz", **{**_earlier(arrays), "rest/keys": arrays["rest/keys"]})
    with pytest.raises(ValueError, match="paid acts"):
        cd.Brain.load(tmp_path / "claimed.npz")
    assert loaded.rest() == brain.rest()
    assert np.array_equal(synapses(loaded), synapses(brain))
    empty = cd.Brain.load(newborn().save(tmp_path / "empty.npz"))
    assert len(empty.paid_counts) == 0
    assert not any(name.startswith("rest/") for name in _arrays(tmp_path / "empty.npz"))


def test_batched_payments_keep_the_latest_act_and_vote_in_order():
    brain = newborn(capacity=3, recall_heads=2)
    rows = np.eye(WIDTH)[[0, 1, 2, 3, 0, 2, 1, 1, 0]]
    rows[-1, 1] = -0.0
    actions = np.array([1, 2, 3, 1, 1, 0, 3, 3, 1])
    drives = np.arange(len(rows) * brain.connectome.n).reshape(len(rows), -1)
    votes = drives[:, :VALUES]
    shares = np.arange(len(rows)) / len(rows)
    for part in (slice(3), slice(3, None)):
        brain._noted(rows[part], actions[part], drives[part], np.array([HEAT]), shares[part],
                     vote=votes[part])
    latest = [5, 7, 8]
    np.testing.assert_array_equal(brain.paid_moments, rows[latest])
    np.testing.assert_array_equal(brain.paid_actions, actions[latest])
    np.testing.assert_array_equal(brain.paid_counts, [1, 2, 3])
    np.testing.assert_array_equal(brain.paid_drives, drives[latest])
    np.testing.assert_array_equal(brain.paid_shares, shares[latest])
    np.testing.assert_array_equal(brain._paid_votes, votes[latest])
    np.testing.assert_array_equal(brain._paid_before(rows, actions), [3, 0, 0, 0, 3, 1, 2, 2, 3])
    assert brain.paid_drives.flags.owndata
    brain.paid_counts[-1] = np.iinfo(np.int64).max
    brain._noted(rows[-1:], actions[-1:], drives[-1:], np.array([HEAT]), shares[-1:])
    assert brain.paid_counts[-1] == np.iinfo(np.int64).max


def test_saved_paid_acts_are_checked(tmp_path):
    rng = np.random.default_rng(13)
    brain = compose(consolidation=1e-9)
    paid_for(brain, rng, times=2)
    paid_for(brain, rng, times=2)
    arrays = _arrays(brain.save(tmp_path / "brain.npz"))
    wrong = {
        "counts": np.full(2, 2**63, dtype=np.uint64),
        "actions": np.full(2, VALUES, dtype=np.int64),  # no such act
        "moments": np.full_like(arrays["rest/moments"], np.nan),
        "drives": arrays["rest/drives"][:, :-1],  # not the brain's neurons
        "heats": -arrays["rest/heats"],  # no temperature
        "shares": 1.0 + arrays["rest/shares"],  # no share
        "keys": arrays["rest/keys"][:, :-1],  # not the memory's keys
    }
    for keys in (arrays["rest/keys"][:1], np.full_like(arrays["rest/keys"], np.nan)):
        np.savez(tmp_path / "keys.npz", **{**arrays, "rest/keys": keys})
        with pytest.raises(ValueError, match="paid acts"):
            cd.Brain.load(tmp_path / "keys.npz")
    np.savez(tmp_path / "zero.npz", **{**arrays, "rest/counts": np.zeros(2, dtype=np.int64)})
    with pytest.raises(ValueError, match="paid acts"):
        cd.Brain.load(tmp_path / "zero.npz")
    for name, value in wrong.items():
        np.savez(tmp_path / "wrong.npz", **{**arrays, "rest/" + name: value})
        with pytest.raises(ValueError, match="paid acts"):
            cd.Brain.load(tmp_path / "wrong.npz")
    np.savez(tmp_path / "stray.npz", **arrays, **{"rest/extra": np.zeros(1)})
    with pytest.raises(ValueError, match="paid acts"):
        cd.Brain.load(tmp_path / "stray.npz")
    np.savez(tmp_path / "short.npz",
             **{name: value for name, value in arrays.items() if name != "rest/heats"})
    with pytest.raises(ValueError, match="paid acts"):
        cd.Brain.load(tmp_path / "short.npz")
    plain = _arrays(newborn().save(tmp_path / "plain.npz"))  # no paid act in its metadata
    np.savez(tmp_path / "unnamed.npz", **plain,
             **{name: arrays[name] for name in arrays if name.startswith("rest/")})
    with pytest.raises(ValueError, match="paid acts"):
        cd.Brain.load(tmp_path / "unnamed.npz")


def _share_over_slots(brain, drive: np.ndarray, heat: np.ndarray, act: np.ndarray) -> float:
    """How often the brain gives ``act`` on ``drive`` at ``heat``, read here from the policy:
    the product over the motor slots of each slot's probability of its choice."""
    state = brain._qualified(drive, operation="predict")
    p = np.asarray(brain.basal_ganglia.probabilities(state, np.asarray(heat, dtype=float)))[0]
    return float(np.prod([p[slot, choice] for slot, choice in enumerate(act)]))


def _shares_of_slots(brain, drive: np.ndarray, heat: np.ndarray, act: np.ndarray) -> np.ndarray:
    """Each motor slot's share of its choice in ``act`` on ``drive`` at the slots' ``heat``."""
    p = np.asarray(brain.basal_ganglia.probabilities(
        brain._qualified(drive, operation="predict"), heat))[0]
    return np.array([p[slot, choice] for slot, choice in enumerate(act)])


def test_a_rest_teaches_a_brain_of_several_motor_slots(tmp_path):
    """A brain that answers in two motor slots keeps a paid act as a row of the slots' choices
    with a temperature for each slot, saves and loads it, and a rest teaches it as it teaches
    a single choice."""
    rng = np.random.default_rng(3)
    brain = cd.Brain.compose(WIDTH, 6, slots=(4, 2), modules=(8,), seed=5, backend="cpu",
                             episodic=False, recall_capacity=16, recall_strength=True,
                             recall_importance=True, recall_consolidation=1e-9,
                             recall_match=1e-6, recall_position_reward=0.0, actor_eta=0.0,
                             actor_eta_bias=0.0)
    brain.retune(temperature=HEAT)
    act: list[int] | None = None
    for _ in range(200):  # a fact told and asked for until one act that needs the read paid twice
        told = fact(rng, 0)
        question, act, paid = cue(told), None, 0
        for _ in range(100):
            brain.act(told, greedy=True)
            again = np.asarray(brain.step(question)).reshape(-1).tolist()
            agent = brain.basal_ganglia
            with_read = np.asarray(agent.probabilities(agent.state, brain._heat))[0]
            given = np.array([with_read[slot, choice] for slot, choice in enumerate(again)])
            alone = _shares_of_slots(brain, brain._quiet, brain._heat, np.array(again))
            pays = (given - alone).max() >= Recall.USED and act in (None, again)
            if act is None and not pays:
                brain.act(fact(rng, 2), greedy=True)  # gives the pending outcome up
                break
            act = again if act is None else act
            brain.step(fact(rng, 2), reward=np.array([float(pays)]))
            brain.act(fact(rng, 2), greedy=True)
            paid += int(pays)
            if paid == 2:
                break
        if paid == 2:
            break
    # the latest row is the act that paid twice: the two slots' choices, a temperature for each
    assert act is not None and brain.paid_counts[-1] == 2
    assert brain.paid_actions.shape == (len(brain.paid_counts), 2)
    assert brain.paid_actions[-1].tolist() == act
    assert brain.paid_heats[-1].tolist() == [HEAT, HEAT]
    brain.retune(recall_consolidation=2.0)
    loaded = cd.Brain.load(brain.save(tmp_path / "brain.npz"))
    for name in ("paid_moments", "paid_actions", "paid_counts", "paid_drives", "paid_heats",
                 "paid_shares"):
        assert np.array_equal(getattr(loaded, name), getattr(brain, name))
    drive, heat = brain.paid_drives[-1:].copy(), brain.paid_heats[-1].copy()
    before, alone = synapses(brain), _share_over_slots(brain, drive, heat, np.array(act))
    report = brain.rest()
    assert report["rest_needed"] >= 1.0 and report["rest_taught"] == 1.0  # the row paid twice
    assert not np.array_equal(synapses(brain), before)
    # the cortex gives the act more often on the moment without the read
    assert _share_over_slots(brain, drive, heat, np.array(act)) > alone
    assert loaded.rest() == report  # the saved brain rests as the brain that went on
    assert np.array_equal(synapses(loaded), synapses(brain))


def test_a_refused_settle_of_a_moments_key_journals_nothing_and_learns_on(tmp_path, monkeypatch):
    """The journal keys a paid moment by its learned code settled from rest on the moment
    alone, a settle of its own that can be refused where the act's settle qualified. The
    outcome is then learned as without the option: no row joins and nothing is refused. An
    earlier release's journal keyed on load where that settle is refused: the brain loads
    without it and warns."""
    rng = np.random.default_rng(12)
    brain = compose(consolidation=1e-9)
    paid_for(brain, rng, times=2)
    before = (brain.paid_counts.copy(), brain.paid_keys.copy())
    path = brain.save(tmp_path / "brain.npz")
    np.savez(tmp_path / "earlier.npz", **_earlier(_arrays(path)))

    def refused(self, x):
        raise RuntimeError("the code region did not settle")

    monkeypatch.setattr(cd.Brain, "_journal_keys", refused)
    n = brain.connectome.n
    brain._noted(fact(rng, 0), np.array([1]), np.zeros((1, n)), np.array([HEAT]),
                 np.array([0.5]))
    assert brain.paid_counts.tolist() == before[0].tolist()
    assert np.array_equal(brain.paid_keys, before[1])
    assert cd.Brain.load(path).paid_counts.tolist() == before[0].tolist()  # its keys stand
    with pytest.warns(RuntimeWarning, match="loads without it"):
        earlier = cd.Brain.load(tmp_path / "earlier.npz")
    assert len(earlier.paid_counts) == 0


def test_a_grown_brain_begins_with_an_empty_journal():
    """``grow`` lays the brain out again and begins it with no paid acts, whatever its journal
    held, and its file names no keyed journal."""
    brain = compose(consolidation=0.25)
    n = brain.connectome.n
    for k in range(3):
        brain._noted(np.eye(WIDTH)[[k]], np.array([k]), np.zeros((1, n)), np.array([HEAT]),
                     np.array([0.5]))
    assert len(brain.paid_counts) == 3
    grown = brain.grow(efference_amplitude=0.5)
    assert len(grown.paid_counts) == 0 and len(grown.paid_keys) == 0
