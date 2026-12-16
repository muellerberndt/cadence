"""A slot's importance on the recall memory (#391): the memory learns which moments matter from
what its reads were paid, and writes such moments deeper, so a full bank gives up what did not
matter first.

``Brain.compose(recall_strength=True, recall_importance=True)``. The read of an act that awaits its
outcome is marked; the outcome's salience (its absolute reward unless one is given) credits the
marked read's attention over the held slots' unit keys into the memory's worth; each written
moment first keeps the worth at ``1 - 1 / (HOLD * capacity)``, then scores its key against it and
is written as many tellings deeper as its score stands above the written moments' mean in
standard deviations, at most ``importance_most``, a constant of a new brain. Unpaid, a brain with the option writes every
moment as ``recall_strength`` alone writes it.

The brains here read by content: their position maps take no step from the reward
(``recall_position_reward=0``), so that a paid read attends the fact its name asks for, as a
taught brain's does, and the law is read alone."""

from __future__ import annotations

import numpy as np
import pytest

import cadence as cd
from cadence._configuration import apart
from cadence.stream import Recall

NAME, VALUES, CONTEXTS = 12, 4, 3
WIDTH = NAME + VALUES + CONTEXTS


def compose(importance: bool = True, capacity: int = 16, **options):
    """The brain of these tests; a constant among ``options`` as a saved brain holds it."""
    options.setdefault("recall_position_reward", 0.0)
    return cd.Brain.compose(WIDTH, VALUES, modules=(8,), seed=5, backend="cpu", episodic=False,
                            recall_capacity=capacity, recall_strength=True,
                            recall_importance=importance, **apart(options))


def fact(rng, context: int, value: int | None = None) -> np.ndarray:
    """A name of 3 of ``NAME`` cells, a value and one context cell."""
    x = np.zeros((1, WIDTH))
    x[0, rng.choice(NAME, size=3, replace=False)] = 1.0
    x[0, NAME + (int(rng.integers(VALUES)) if value is None else value)] = 1.0
    x[0, NAME + VALUES + context] = 1.0
    return x


def cue(x: np.ndarray) -> np.ndarray:
    """A fact's name alone, which asks for it again: the whole fact again would be a moment told
    again, which the strength law deepens by itself."""
    out = np.zeros_like(x)
    out[0, :NAME] = x[0, :NAME]
    return out


def test_needs_strength():
    with pytest.raises(ValueError, match="it needs strength"):
        cd.Brain.compose(WIDTH, VALUES, modules=(8,), seed=5, backend="cpu", episodic=False,
                         recall_importance=True)


def test_its_number_needs_it_and_is_checked():
    with pytest.raises(ValueError, match="it needs importance"):
        compose(importance=False, recall_importance_most=3.0)
    with pytest.raises(ValueError, match="importance_most"):
        compose(recall_importance_most=-1.0)
    brain = compose()
    assert brain.recall.importance_most == 6.0
    with pytest.raises(ValueError, match="recall_importance_most was retired in 1.0.0rc1"):
        brain.retune(recall_importance_most=2.0)


def test_unpaid_it_writes_as_strength_alone():
    """Greedy acts await no outcome: the worth stays zero and every depth is the strength law's,
    to the bit."""
    lives = []
    for importance in (False, True):
        rng = np.random.default_rng(0)
        brain = compose(importance=importance, capacity=8)
        for _ in range(40):
            brain.act(fact(rng, int(rng.integers(CONTEXTS))), greedy=True)
        lives.append(brain.recall)
    plain, marked = lives
    assert np.array_equal(plain.depth, marked.depth)
    assert np.array_equal(plain.keys, marked.keys)
    assert not marked.worth.any()
    assert marked._acted_credit is None


def test_a_paid_read_credits_the_keys_it_attended():
    rng = np.random.default_rng(1)
    brain = compose()
    told = fact(rng, 0)
    brain.act(told, greedy=True)
    keys, held = brain.recall.keys[0].copy(), brain.recall.held[0].copy()  # the bank it reads
    brain.step(told)  # an act on a read that finds the moment just told
    attended = brain.recall._attended[0].copy()
    credit = brain.recall._acted_credit[0].copy()
    lengths = np.linalg.norm(keys, axis=1, keepdims=True)
    expected = (attended * held) @ (keys / np.where(lengths > 0, lengths, 1.0))
    assert attended[held].argmax() == int(np.flatnonzero((keys == told[0]).all(axis=1))[-1])
    assert np.allclose(credit, expected)
    before = brain.recall.worth.copy()
    brain.step(fact(rng, 1), reward=np.array([2.0]))
    stay = 1.0 - 1.0 / (Recall.HOLD * brain.recall.capacity)
    # the outcome credits the marked read; the moment written after it keeps the worth at stay
    assert np.allclose(brain.recall.worth, (before + 2.0 * credit) * stay)


def test_invalid_credit_and_release_leave_the_pending_read_available():
    brain = compose(recall_heads=3, recall_consolidation=0.25)
    told = fact(np.random.default_rng(4), 0)
    brain.act(told, greedy=True)
    brain.step(cue(told))
    recall = brain.recall
    credit = recall._acted_credit.copy()
    depth, worth = recall.depth.copy(), recall.worth.copy()
    for invalid in (np.nan, np.inf, -1.0):
        with pytest.raises(ValueError, match="salience"):
            recall.paid(np.array([invalid]))
        with pytest.raises(ValueError, match="attention"):
            recall.release(np.full_like(depth, invalid))
    with pytest.raises(ValueError, match="attention"):
        recall.release(np.full_like(depth, 1.01))
    with pytest.raises(ValueError, match="boolean"):
        recall.paid(np.ones(1), released=np.ones(2, dtype=bool))
    np.testing.assert_array_equal(recall.depth, depth)
    np.testing.assert_array_equal(recall.worth, worth)
    np.testing.assert_array_equal(recall._acted_credit, credit)
    recall.paid(np.ones(1))
    np.testing.assert_array_equal(recall.worth, worth + credit[0])
    assert recall._acted_credit is None


def test_harm_credits_as_pay_does_and_zero_credits_nothing():
    worths = {}
    for reward in (1.0, -1.0, 0.0):
        rng = np.random.default_rng(2)
        brain = compose()
        told = fact(rng, 0)
        brain.act(told, greedy=True)
        brain.step(told)
        brain.step(fact(rng, 1), reward=np.array([reward]))
        worths[reward] = brain.recall.worth.copy()
    assert np.allclose(worths[1.0], worths[-1.0])
    assert worths[1.0].any()
    assert not worths[0.0].any()


def test_a_given_salience_replaces_the_absolute_reward():
    rng = np.random.default_rng(3)
    brain = compose()
    told = fact(rng, 0)
    brain.act(told, greedy=True)
    brain.step(told)
    brain.step(fact(rng, 1), reward=np.array([1.0]), salience=np.array([0.0]))
    assert not brain.recall.worth.any()


def test_a_greedy_act_marks_no_read():
    rng = np.random.default_rng(4)
    brain = compose()
    brain.act(fact(rng, 0), greedy=True)
    assert brain.recall._acted_credit is None
    brain.step(fact(rng, 0))
    assert brain.recall._acted_credit is not None
    brain.act(fact(rng, 0), greedy=True)  # a greedy act gives the outcome up: the mark goes
    assert brain.recall._acted_credit is None


def test_a_moment_like_a_paid_one_is_written_deeper():
    """Credits on facts of context 0 make the next fact of context 0 deeper than one of
    context 1."""
    rng = np.random.default_rng(5)
    brain = compose(capacity=32)
    for _ in range(12):
        told = fact(rng, 0)
        brain.act(told, greedy=True)
        brain.step(cue(told))  # asked again by name
        brain.step(fact(rng, 2), reward=np.array([1.0]))
        brain.act(fact(rng, 1), greedy=True)
    depths = {}
    for context in (0, 1):
        brain.act(fact(rng, context), greedy=True)
        depths[context] = float(brain.recall.depth[0, -1])
    assert depths[0] > depths[1] + 1.0
    assert depths[0] <= 1.0 + brain.recall.importance_most + 1e-9


def test_the_worth_fades_with_every_written_moment():
    rng = np.random.default_rng(6)
    brain = compose(capacity=8)
    told = fact(rng, 0)
    brain.act(told, greedy=True)
    brain.step(told)
    brain.step(fact(rng, 1), reward=np.array([1.0]))
    worth = brain.recall.worth.copy()
    for _ in range(10):
        brain.act(fact(rng, 2), greedy=True)
    stay = 1.0 - 1.0 / (Recall.HOLD * 8)
    assert np.allclose(brain.recall.worth, worth * stay**10)


def test_most_bounds_the_tellings():
    rng = np.random.default_rng(7)
    brain = compose(capacity=32, recall_importance_most=1.5)
    for _ in range(20):
        told = fact(rng, 0)
        brain.act(told, greedy=True)
        brain.step(cue(told))
        brain.step(fact(rng, 2), reward=np.array([5.0]))
        brain.act(fact(rng, 1), greedy=True)
    brain.act(fact(rng, 0), greedy=True)
    assert brain.recall.depth[0, -1] <= 2.5 + 1e-9


def test_a_refused_outcome_leaves_the_worth_and_the_mark():
    rng = np.random.default_rng(8)
    brain = compose()
    told = fact(rng, 0)
    brain.act(told, greedy=True)
    brain.step(told)
    worth = brain.recall.worth.copy()
    stats = brain.recall.worth_stats.copy()
    mark = brain.recall._acted_credit.copy()

    def refuse(*args, **kwargs):
        raise RuntimeError("refused")

    learn = brain.basal_ganglia.learn
    brain.basal_ganglia.learn = refuse
    with pytest.raises(RuntimeError, match="refused"):
        brain.step(fact(rng, 1), reward=np.array([1.0]))
    brain.basal_ganglia.learn = learn
    assert np.array_equal(brain.recall.worth, worth)
    assert np.array_equal(brain.recall.worth_stats, stats)
    assert np.array_equal(brain.recall._acted_credit, mark)


def test_snapshot_and_restore_hold_the_worth():
    rng = np.random.default_rng(9)
    brain = compose()
    told = fact(rng, 0)
    brain.act(told, greedy=True)
    brain.step(told)
    snapshot = brain.recall.snapshot()
    worth, stats = brain.recall.worth.copy(), brain.recall.worth_stats.copy()
    brain.step(fact(rng, 1), reward=np.array([1.0]))
    assert not np.array_equal(brain.recall.worth, worth)
    brain.recall.restore(snapshot)
    assert np.array_equal(brain.recall.worth, worth)
    assert np.array_equal(brain.recall.worth_stats, stats)
    assert brain.recall._acted_credit is not None


def test_a_saved_brain_continues_with_the_same_worth(tmp_path):
    rng = np.random.default_rng(10)
    brain = compose(capacity=8)
    for _ in range(6):
        told = fact(rng, 0)
        brain.act(told, greedy=True)
        brain.step(told)
        brain.step(fact(rng, 1), reward=np.array([1.0]))
        brain.act(fact(rng, 2), greedy=True)
    path = tmp_path / "brain.npz"
    brain.save(path)
    loaded = cd.Brain.load(path)
    assert loaded.recall.importance and loaded.recall.importance_most == 6.0
    assert np.array_equal(loaded.recall.worth, brain.recall.worth)
    assert np.array_equal(loaded.recall.worth_stats, brain.recall.worth_stats)
    later = [fact(rng, int(c)) for c in rng.integers(CONTEXTS, size=12)]
    for x in later:
        brain.act(x, greedy=True)
        loaded.act(x, greedy=True)
    assert np.array_equal(loaded.recall.depth, brain.recall.depth)
    assert np.array_equal(loaded.recall.worth, brain.recall.worth)


def test_a_brain_without_the_option_saves_no_worth(tmp_path):
    rng = np.random.default_rng(11)
    brain = compose(importance=False, capacity=8)
    brain.act(fact(rng, 0), greedy=True)
    path = tmp_path / "brain.npz"
    brain.save(path)
    with np.load(path) as data:
        assert not any(name.endswith("worth") or name.endswith("worth_stats") for name in data)
    assert cd.Brain.load(path).recall.worth is None


def test_what_paid_outlasts_what_did_not_in_a_full_bank():
    """Facts of a paid context, facts of an unpaid one and chatter, each told once into a bank
    of 16 slots; the paid facts are asked again soon after they are told, and the answer pays.
    With importance the bank comes to hold more of the paid context than strength alone does."""
    held = {}
    for importance in (False, True):
        rng = np.random.default_rng(12)
        brain = compose(importance=importance, capacity=16)
        for _ in range(120):
            told = fact(rng, 0)
            brain.act(told, greedy=True)
            brain.act(fact(rng, 2), greedy=True)
            brain.step(cue(told))  # asked again by name: an act on a read of what was told
            brain.step(fact(rng, 1), reward=np.array([1.0]))
            for _ in range(2):
                brain.act(fact(rng, 2), greedy=True)
        contexts = brain.recall.keys[0][brain.recall.held[0]][:, NAME + VALUES:]
        held[importance] = int((contexts[:, 0] > 0).sum())
    assert held[True] >= held[False] + 3


def test_a_brain_saved_while_an_outcome_is_pending_continues(tmp_path):
    """The read an awaited outcome will pay is saved with the pending action: the loaded brain
    credits the outcome as the brain that went on does, act for act."""
    rng = np.random.default_rng(13)
    brain = compose(capacity=8)
    told = fact(rng, 0)
    brain.act(told, greedy=True)
    brain.step(cue(told))  # a sampled act awaits its outcome
    assert brain.pending_feedback and brain.recall._acted_credit is not None
    path = tmp_path / "brain.npz"
    brain.save(path)
    loaded = cd.Brain.load(path)
    assert np.array_equal(loaded.recall._acted_credit, brain.recall._acted_credit)
    for t in range(30):
        x = fact(rng, int(rng.integers(CONTEXTS)))
        reward = np.array([float(t % 4 == 0)])
        assert np.array_equal(brain.step(x, reward=reward), loaded.step(x, reward=reward))
    assert brain.recall.worth.any()
    assert np.array_equal(loaded.recall.worth, brain.recall.worth)
    assert np.array_equal(loaded.recall.depth, brain.recall.depth)


def _arrays(path):
    with np.load(path) as data:
        return {name: data[name] for name in data}


def test_a_saved_mark_is_refused_without_its_option_or_its_pending_action(tmp_path):
    rng = np.random.default_rng(14)
    brain = compose(capacity=8)
    told = fact(rng, 0)
    brain.act(told, greedy=True)
    brain.step(cue(told))
    path = tmp_path / "pending.npz"
    brain.save(path)
    arrays = _arrays(path)
    mark = next(name for name in arrays if name.endswith("recall/mark"))
    settled = compose(capacity=8)
    settled.act(told, greedy=True)  # no action awaits an outcome
    quiet = tmp_path / "settled.npz"
    settled.save(quiet)
    stray = _arrays(quiet)
    stray[mark] = arrays[mark]
    np.savez(tmp_path / "stray.npz", **stray)
    with pytest.raises(ValueError, match="pending action"):
        cd.Brain.load(tmp_path / "stray.npz")
    wrong = dict(arrays)
    wrong[mark] = arrays[mark][:, :-1]
    np.savez(tmp_path / "wrong.npz", **wrong)
    with pytest.raises(ValueError, match="mark"):
        cd.Brain.load(tmp_path / "wrong.npz")
    attention = next(name for name in arrays if name.endswith("recall/mark_attention"))
    arrays[attention][0, 0] = 1.1
    np.savez(tmp_path / "overpaid.npz", **arrays)
    with pytest.raises(ValueError, match="mark_attention"):
        cd.Brain.load(tmp_path / "overpaid.npz")
