"""The episodic hippocampus of the composed brain (0.83.0): records vote in the choice."""

from __future__ import annotations

import json

import numpy as np
import pytest
from checkpoints import flat, metadata, write

import cadence as cd


def episodic(*args, **options) -> cd.Brain:
    """``Brain.compose`` with the episodic memory, unless ``memory_choice`` is named."""
    return cd.Brain.compose(*args, **{"recall": False, **{"memory_choice": True, **options}})


def one_hot(index: int, width: int, rows: int = 1) -> np.ndarray:
    x = np.zeros((rows, width))
    x[:, index] = 1.0
    return x


def place(brain: cd.Brain, x: np.ndarray, action: int) -> float:
    """The place record of an action: the hippocampus keyed by the observation."""
    return float(brain.hippocampus.recall(x)[0, action])


def vote(brain: cd.Brain, x: np.ndarray, key: np.ndarray | None = None) -> np.ndarray:
    """The records' vote on the observations, for the stream's present context."""
    if key is None and brain.context_memory is not None:
        key = brain.memories["episodic"].key(x)
    return brain.memories["episodic"].vote(x, key)


def consolidated(brain: cd.Brain, x: np.ndarray, action: int) -> float:
    """The shared, consolidated place record: a read in another batch size than the stream's."""
    return float(brain.hippocampus.recall(np.repeat(x, 3, axis=0))[0, action])


def test_the_episodic_memory_is_an_opt_in_preset_of_the_composed_brain():
    assert cd.Brain.compose(3, 2, seed=1, recall=False).describe()["memories"].get("episodic") is None
    brain = episodic(3, 2, seed=1)
    for memory in (brain.hippocampus, brain.context_memory):
        # the stream's record moves halfway at once and fades; the shared record consolidates
        assert memory.rate == 0.5 and memory.decay == 0.9 and memory.consolidation == 0.05
    described = brain.describe()["memories"].get("episodic")
    names = ("choice", "context", "replay", "demonstrations")
    assert {key: described[key] for key in names} == {
        "choice": True,
        "context": 0.5,
        "replay": 8,
        "demonstrations": 1.0,
    }
    np.testing.assert_array_equal(brain.hippocampus.pre, brain.sensory_index)
    np.testing.assert_array_equal(
        brain.context_memory.pre, np.concatenate([brain.sensory_index, brain.motor_index])
    )
    for memory in (brain.hippocampus, brain.context_memory):
        assert memory.separator.expansion == 1024 and memory.separator.winners == 24
    assert episodic(3, 2, seed=1, memory_context=0.0).context_memory is None
    released = cd.Brain.compose(3, 2, seed=1, recall=False)
    assert released.describe()["memories"].get("episodic") is None and released.context_memory is None
    np.testing.assert_array_equal(released.hippocampus.pre, released.sensory_index)
    assert released.hippocampus.separator is None and released.hippocampus.rate == 1.0
    for field in ("pre", "post", "sign"):
        np.testing.assert_array_equal(
            getattr(brain.connectome, field), getattr(released.connectome, field)
        )
    assert cd.Brain.compose(3, 2, seed=1, episodic=False, recall=False).hippocampus is None


def test_the_episodic_settings_are_validated_construction_settings():
    with pytest.raises(ValueError, match="memory_context"):
        episodic(3, 2, memory_context=1.0)
    with pytest.raises(ValueError, match="memory_replay"):
        episodic(3, 2, memory_replay=-1)
    with pytest.raises(ValueError, match="memory_replay"):
        episodic(3, 2, memory_replay=True)
    with pytest.raises(ValueError, match="memory_choice must be boolean"):
        episodic(3, 2, memory_choice=1)
    with pytest.raises(ValueError, match="need memory_choice"):
        cd.Brain.compose(3, 2, memory_context=0.5, recall=False)
    for name, value in (("memory_expansion", 1024), ("memory_fan_in", 16)):
        with pytest.raises(ValueError, match=f"{name} was retired in 0.95.0"):
            cd.Brain.compose(3, 2, memory_choice=True, **{"recall": False, **{name: value}})
    connectome = episodic(3, 2, seed=2).connectome
    with pytest.raises(ValueError, match="needs the episodic memory"):
        cd.Brain(connectome, episodic=False, memory_choice=True)
    with pytest.raises(ValueError, match="construction setting"):
        episodic(3, 2).retune(memory_context=0.2)
    brain = episodic(3, 2, seed=2)
    brain.retune(memory_rate=0.3, consolidation=0.1)
    assert brain.hippocampus.rate == brain.context_memory.rate == 0.3
    assert brain.hippocampus.consolidation == brain.context_memory.consolidation == 0.1


def test_a_record_votes_in_greedy_and_sampled_choices():
    brain = episodic(3, 2, seed=3)
    x = one_hot(0, 3)
    for _ in range(3):
        brain.reset()
        brain.step(x, teacher=[1])
    brain.reset()
    votes = vote(brain, x)
    assert votes[0, 1] > votes[0, 0]
    assert int(brain.act(x, greedy=True)[0]) == 1
    state = brain.basal_ganglia.state
    plain = brain.basal_ganglia.probabilities(state)
    voted = brain.basal_ganglia.probabilities(state, bias=votes)
    assert voted[0, 1] > plain[0, 1]


def test_a_newborns_vote_is_the_mean_of_the_place_and_the_context_records():
    brain = episodic(3, 2, seed=3)
    x = one_hot(0, 3)
    brain.step(x, teacher=[1])
    records = brain.memories["episodic"]
    key = records.key(x)
    place_read, context_read = brain.hippocampus.recall(x), brain.context_memory.recall(key)
    np.testing.assert_array_equal(records.trust, [0.5, 0.5])
    np.testing.assert_allclose(records.vote(x, key), 0.5 * (place_read + context_read))
    records.trust = np.array([0.5, 0.125])  # what the brain learned of each read weighs its vote
    np.testing.assert_allclose(records.vote(x, key), 0.5 * place_read + 0.125 * context_read)
    # what the memory expects stays in the units of one read
    np.testing.assert_allclose(
        records.expected(records.reads(x, key)), 0.8 * place_read + 0.2 * context_read
    )
    places = episodic(3, 2, seed=3, memory_context=0.0)
    places.step(x, teacher=[1])
    np.testing.assert_array_equal(places.memories["episodic"].trust, [1.0])
    np.testing.assert_array_equal(
        places.memories["episodic"].vote(x, None), places.hippocampus.recall(x)
    )


def test_an_outcome_moves_the_trust_in_the_read_that_spoke_for_the_act():
    """The trust in each read steps as the actor's synapses do: the dopamine on the read's own
    eligibility, what it held for the chosen action beyond the policy's choices on average."""
    brain = episodic(2, 3, seed=4)
    records = brain.memories["episodic"]
    x = one_hot(0, 2)
    for _ in range(3):  # the place records hold something to tell the actions apart
        brain.step(x, teacher=[1])
    brain.reset()
    action = int(brain.act(x)[0])
    key = records.decision
    reads = records.reads(x, key)
    p = brain.basal_ganglia.probabilities(brain.basal_ganglia.state, bias=records.vote(x, key))
    score = np.array([read[0, action] - float(p[0] @ read[0]) for read in reads])
    np.testing.assert_allclose(records.pending, score[None])
    brain.learn(np.ones(1), np.zeros(1, bool), x)
    config = brain.basal_ganglia.config
    delta = brain.basal_ganglia.dopamine
    expected = 0.5 + config.eta * delta[0] * score / (1.0 + score @ score)
    np.testing.assert_allclose(records.trust, expected - max(expected.sum() - 1.0, 0.0) / 2)
    assert records.pending is None
    np.testing.assert_allclose(records.trace, score[None])  # the eligibility of the next outcomes
    brain.act(x)
    later = records.pending.copy()
    brain.learn(np.zeros(1), np.ones(1, bool), x)
    assert not records.trace.any() and later.shape == (1, 2)  # a finished stream forgets it
    trust = records.trust.copy()
    brain.act(x, greedy=True)  # a best guess explores nothing
    assert records.pending is None
    np.testing.assert_array_equal(records.trust, trust)
    for dopamine, total in ((-9.0, 0.0), (9.0, 1.0)):  # it falls to nothing and adds up to one
        for _ in range(200):
            records.chose(reads, np.array([1]), np.array([[0.5, 0.0, 0.5]]))
            records.learn_trust(np.array([dopamine]), np.array([False]), rate=1.0, decay=0.0)
            assert (records.trust >= 0.0).all() and records.trust.sum() <= 1.0 + 1e-12
        assert records.trust.sum() == pytest.approx(total)


def test_the_trust_of_several_slots_and_streams_is_one_mean_step():
    records = episodic(2, 4, slots=2, seed=5).memories["episodic"]
    reads = [np.array([[1.0, 0.0, 0.0, 2.0], [0.0, 0.0, 0.0, 0.0]]), np.zeros((2, 4))]
    p = np.full((2, 2, 2), 0.5)
    # two slots of two actions; the second is drawn at twice the temperature of the first
    records.chose(reads, np.array([[0, 1], [1, 0]]), p, np.array([1.0, 0.5]))
    np.testing.assert_allclose(records.pending, [[0.5 + 0.5 * 1.0, 0.0], [0.0, 0.0]])
    records.learn_trust(np.array([2.0, 5.0]), np.zeros(2, bool), rate=0.1, decay=0.5)
    step = 0.1 * (2.0 * 1.0 / 2.0) / 2  # the second stream's reads told it nothing
    # a step past one in all ends at the nearest trust that adds up to one
    np.testing.assert_allclose(records.trust, [0.5 + step / 2, 0.5 - step / 2])
    records.fade(0.5, np.array([False, True]))
    np.testing.assert_allclose(records.trace, [[0.5, 0.0], [0.0, 0.0]])


def test_the_trust_steps_at_the_pace_the_actors_synapses_took(monkeypatch):
    """With ``maturity`` every step shrinks with use: an outcome moves the trust at the pace it
    moved the synapses at, not at the pace it leaves for the next one."""
    brain = episodic(3, 2, seed=12, maturity=True, maturity_scale=1e-4)
    agent, records, x = brain.basal_ganglia, brain.memories["episodic"], one_hot(0, 3)
    actor_rates, learn_trust, taken, pairs = agent._rates, records.learn_trust, [], []

    def rates():
        taken.append(actor_rates())
        return taken[-1]

    def seen(*args, rate, decay):
        pairs.append((rate, taken[-1][0]))
        learn_trust(*args, rate=rate, decay=decay)

    monkeypatch.setattr(agent, "_rates", rates)
    monkeypatch.setattr(records, "learn_trust", seen)
    brain.step(x)
    for t in range(4):
        brain.step(x, reward=[float(t % 2 == 0)])
    assert len(pairs) == 4 and pairs[-1][0] < 0.5 * pairs[0][0]  # the brain matured
    for of_the_trust, of_the_synapses in pairs:
        assert of_the_trust == of_the_synapses


def test_a_trust_set_by_hand_is_checked(tmp_path):
    """The trust of a living brain can be set. Numbers a saved file could not hold are refused
    and the old ones stay; None is the plain mean, with no eligibility left to save."""
    brain, x = episodic(3, 2, seed=12), one_hot(0, 3)
    brain.step(x)
    brain.step(x, reward=[1.0])
    records = brain.memories["episodic"]
    kept = records.trust
    for wrong in ([1.0], [0.5, 0.5, 0.0], [[0.5, 0.5]], 0.5, [0.75, 0.75], [1.5, -0.5],
                  [np.nan, 0.5]):
        with pytest.raises(ValueError, match="2 here"):
            records.trust = wrong
        assert records.trust is kept
    with pytest.raises(ValueError, match="1 here"):
        episodic(3, 2, seed=12, memory_context=0.0).memories["episodic"].trust = [0.5, 0.5]
    records.trust = [0.25, 0.5]
    np.testing.assert_array_equal(records.trust, [0.25, 0.5])
    assert records.trace is not None and records.pending is not None
    records.trust = None
    assert records.trace is None and records.pending is None
    resumed = cd.Brain.load(brain.save(tmp_path / "mean.npz"))
    assert resumed.memories["episodic"].trust is None


def test_a_brain_whose_moments_stand_alone_comes_to_read_the_place():
    """cadence#432: in a world of independent moments the context records and the replay into
    them speak for no action in particular. The plain mean of the two reads kept the brain below
    one without a vote; a learned trust leaves the context and follows the place."""
    actions = 6

    def lived(trusted: bool) -> tuple[float, cd.Brain]:
        brain = cd.Brain.compose(8, actions, modules=(16,), seed=1, recall=False,
                                 memory_choice=True)
        if not trusted:
            brain.memories["episodic"].trust = None
        rng = np.random.default_rng(1)
        reward, hits = None, []
        for _ in range(1200):
            right = int(rng.integers(actions))
            x = rng.uniform(0, 0.2, (1, 8))
            x[0, right] = 1.0
            action = brain.step(x) if reward is None else brain.step(x, reward=reward, done=[False])
            hits.append(int(action[0]) == right)
            reward = [float(hits[-1])]
        return float(np.mean(hits[-400:])), brain

    learned, brain = lived(True)
    plain, _ = lived(False)
    place_trust, context_trust = brain.memories["episodic"].trust
    assert place_trust > 0.8 and context_trust < 0.2, (place_trust, context_trust)
    assert learned > plain + 0.15, (learned, plain)


def test_a_demonstration_outlives_a_zero_outcome_in_the_middle_of_an_attempt():
    brain = episodic(3, 3, seed=4, memory_context=0.0)
    start, middle = one_hot(0, 3), one_hot(1, 3)
    brain.step(start, teacher=[2])
    shown = place(brain, start, 2)
    assert shown > 0
    brain._moment = (start.copy(), np.array([2]))  # the shown action was the one executed
    brain.learn(np.zeros(1), np.zeros(1, bool), middle)
    assert place(brain, start, 2) == pytest.approx(shown)
    brain.step(start)  # decide again in the same situation
    brain._moment = (start.copy(), np.array([2]))
    brain.learn(np.zeros(1), np.ones(1, bool), middle)  # the attempt ended with nothing
    assert place(brain, start, 2) < shown


def test_only_known_outcomes_write_and_a_calm_moment_writes_nothing():
    brain = episodic(2, 2, seed=5)
    x = np.array([[1.0, 0.0], [0.0, 1.0]])
    brain.act(x)
    writes = brain.hippocampus.writes, brain.context_memory.writes
    brain.learn(np.zeros(2), np.zeros(2, bool), x[::-1])  # nothing paid, nothing ended
    assert (brain.hippocampus.writes, brain.context_memory.writes) == writes
    brain.act(x)
    brain.learn(np.array([0.0, -1.0]), np.zeros(2, bool), x)  # one stream punished
    assert (brain.hippocampus.writes, brain.context_memory.writes) == (writes[0] + 1, writes[1] + 1)
    brain.act(x)
    brain.learn(np.zeros(2), np.array([False, True]), x)  # one attempt ended with nothing
    assert brain.hippocampus.writes == writes[0] + 2
    calm = episodic(2, 2, seed=5, arousal={"youth": 0})
    calm.live(one_hot(0, 2))
    held = calm.hippocampus.writes
    calm.live(one_hot(1, 2), reward=[0.0])  # as forecast: routine, nothing learned
    assert calm.last_arousal["mode"] == "routine" and calm.hippocampus.writes == held


def context(brain: cd.Brain, key: np.ndarray, action: int) -> float:
    """The context record of an action under a decision key, in reward units."""
    return float(brain.memories["episodic"].held(None, key[None, :], np.array([action]), brain.context_memory)[0])


def test_an_attempt_that_ends_in_reward_is_replayed_whole_into_both_records():
    brain = episodic(4, 3, seed=6, actor_gamma=0.9)
    plan = [(0, 1), (0, 0), (1, 2), (2, 2)]  # a stall at situation 0, then onwards
    for situation, action in plan:
        x = one_hot(situation, 4)
        brain.act(x)
        entry = brain.memories["episodic"].paths[0][-1]
        brain.memories["episodic"].paths[0][-1] = (entry[0], np.array(action), x[0], 0.0, True, 0.5)  # came to nothing
        brain._moment = (x, np.array([action]))
    assert [int(np.argmax(entry[2])) for entry in brain.memories["episodic"].paths[0]] == [0, 1, 2]
    assert [int(entry[1]) for entry in brain.memories["episodic"].paths[0]] == [0, 2, 2]
    stalled = place(brain, one_hot(0, 4), 1)
    writes = brain.hippocampus.writes, brain.context_memory.writes
    brain.learn(np.ones(1), np.ones(1, bool), one_hot(3, 4))  # paid, and the attempt ended
    # the paid decision and the two on its path, in both kinds of record
    assert (brain.hippocampus.writes, brain.context_memory.writes) == (
        writes[0] + 3,
        writes[1] + 3,
    )
    assert place(brain, one_hot(0, 4), 1) == pytest.approx(stalled)  # nothing wrote action 1
    # discounted per step of the path: one step back holds more than two
    assert consolidated(brain, one_hot(1, 4), 2) > consolidated(brain, one_hot(0, 4), 0) > 0
    assert brain.memories["episodic"].paths[0] == []


def test_a_supplied_salience_marks_an_outcome_known_and_consolidates_it_faster():
    def written(salience: list[float] | None) -> tuple[int, float]:
        brain = episodic(3, 2, seed=16, memory_context=0.0)
        x = one_hot(0, 3)
        brain.step(x)
        action = int(brain._moment[1][0])
        brain.step(one_hot(1, 3), reward=[0.5], salience=salience)
        return brain.hippocampus.writes, consolidated(brain, x, action)

    plain, sized = written(None), written([4.0])
    assert plain[0] == sized[0] == 1
    assert sized[1] > plain[1] > 0  # the supplied salience consolidates faster
    brain = episodic(3, 2, seed=16, memory_context=0.0)
    brain.step(one_hot(0, 3))
    brain.step(one_hot(1, 3), reward=[0.0], salience=[1.0])  # nothing paid, but marked
    assert brain.hippocampus.writes == 1


def continuing(seed: int, expected: dict[tuple[int, int], float]):
    """A brain and a ``decide`` that makes a given decision in a continuing life, the decision
    as much the brain's best guess as ``expected`` says (1.0 unless named)."""
    brain = episodic(4, 3, seed=seed, actor_gamma=0.9)
    keys = {}

    def decide(situation: int, action: int, reward: float, following: int) -> None:
        x = one_hot(situation, 4)
        brain.act(x)
        entry = brain.memories["episodic"].paths[0][-1]
        guess = expected.get((situation, action), 1.0)
        brain.memories["episodic"].paths[0][-1] = (entry[0], np.array(action), entry[2], 0.0, False, guess)
        keys[situation, action] = entry[0]
        brain._moment = (x, np.array([action]))
        brain.learn(np.array([reward]), np.zeros(1, bool), one_hot(following, 4))

    return brain, keys, decide


def test_a_reward_in_a_continuing_life_credits_the_context_back_to_the_last_known_outcome():
    brain, keys, decide = continuing(6, {})
    plan = [(0, 1), (0, 0), (1, 2), (2, 2)]  # a stall at situation 0, then onwards
    for index, (situation, action) in enumerate(plan[:-1]):
        decide(situation, action, 0.0, plan[index + 1][0])
    assert [int(np.argmax(entry[2])) for entry in brain.memories["episodic"].paths[0]] == [0, 1]
    assert [int(entry[1]) for entry in brain.memories["episodic"].paths[0]] == [0, 2]
    stalled = context(brain, keys[0, 1], 1)
    writes = brain.hippocampus.writes, brain.context_memory.writes
    decide(2, 2, 1.0, 3)  # paid; nothing ended
    # the paid decision in both kinds of record; the two best guesses on its path in their
    # context records
    assert (brain.hippocampus.writes, brain.context_memory.writes) == (
        writes[0] + 1,
        writes[1] + 3,
    )
    assert context(brain, keys[0, 1], 1) == pytest.approx(stalled)  # the stall is not replayed
    # discounted per step of the path: one step back holds more than two
    assert context(brain, keys[1, 2], 2) > context(brain, keys[0, 0], 0) > 0
    assert place(brain, one_hot(1, 4), 2) == 0.0  # a best guess gains no place record
    writes = brain.context_memory.writes
    decide(3, 1, 0.0, 1)
    decide(1, 0, 1.0, 0)  # paid again: the replay stops at the earlier reward
    assert brain.context_memory.writes == writes + 2
    assert len(brain.memories["episodic"].paths[0]) == 5  # nothing ended: the path goes on


def test_an_exploration_that_led_to_a_surprising_reward_also_gains_its_place_record():
    brain, keys, decide = continuing(6, {(1, 2): 0.25})  # explored: far below the best guess
    for situation, action, following in ((0, 0, 1), (1, 2, 2)):
        decide(situation, action, 0.0, following)
    decide(2, 2, 1.0, 3)
    explored = place(brain, one_hot(1, 4), 2)
    assert explored > 0  # the exploration, in place too
    assert explored < context(brain, keys[1, 2], 2)  # in proportion to how unexpected it was
    assert place(brain, one_hot(0, 4), 0) == 0.0  # the best guess before it: context only


def test_replay_credits_the_surprise_of_a_reward_and_an_expected_one_replays_nothing():
    def replayed(surprise: float) -> float:
        brain = episodic(3, 2, seed=7, actor_gamma=0.9)
        brain.act(one_hot(0, 3))
        entry = brain.memories["episodic"].paths[0][-1]
        brain.memories["episodic"].paths[0][-1] = (entry[0], np.array(0), entry[2], 0.0, True, 1.0)  # came to nothing
        brain.act(one_hot(1, 3))  # the paid decision, in a continuing life
        brain.memories["episodic"].replay(np.ones(1), np.array([surprise]), np.zeros(1, bool), np.ones(1, bool), gamma=brain.basal_ganglia.config.gamma)
        assert place(brain, one_hot(0, 3), 0) == 0.0  # a best guess: context only
        return context(brain, entry[0], 0)

    credit = replayed(1.0)  # nothing expected: the whole reward
    assert 0 < credit < 0.9  # toward the discounted reward
    assert replayed(0.5) == pytest.approx(0.5 * credit, rel=0.05)
    assert replayed(0.0) == 0.0  # an expected reward replays nothing
    places = episodic(3, 2, seed=7, memory_context=0.0)
    assert places.context_memory is None  # without context records nothing is replayed


def test_the_temporal_context_recalls_a_cue_that_is_gone():
    brain = episodic(3, 2, seed=8)
    cues = {0: one_hot(0, 3), 1: one_hot(1, 3)}
    go = one_hot(2, 3)
    for cue, shown in cues.items():  # one demonstration of each cue's answer
        brain.reset()
        brain.step(shown, teacher=[cue])
        brain.step(go, reward=[0.0], teacher=[cue])
    for cue, shown in cues.items():
        brain.reset()
        brain.act(shown, greedy=True)
        assert int(brain.act(go, greedy=True)[0]) == cue
    # the place records alone cannot tell the two moments at go apart
    places = episodic(3, 2, seed=8, memory_context=0.0)
    assert places.context_memory is None and places.memories["episodic"].context is None


def test_what_the_stream_did_enters_its_context():
    brain = episodic(2, 3, seed=9)
    x = one_hot(0, 2)
    action = int(brain.act(x)[0])
    context = brain.memories["episodic"].context[0]
    assert context[2 + action] == pytest.approx(0.5)
    assert context[0] == pytest.approx(0.5)
    brain.learn(np.zeros(1), np.ones(1, bool), x)
    assert not brain.memories["episodic"].context.any() and brain.memories["episodic"].paths == [[]]


def test_a_saved_episodic_brain_continues_exactly(tmp_path):
    brain = episodic(3, 2, seed=10, arousal=True)
    for t in range(4):
        brain.step(one_hot(t % 3, 3), reward=None if t == 0 else [0.0])
    path = brain.save(tmp_path / "brain.npz")
    copy = cd.Brain.load(path)
    assert copy.describe()["memories"].get("episodic") == brain.describe()["memories"].get("episodic")
    np.testing.assert_array_equal(copy.memories["episodic"].context, brain.memories["episodic"].context)
    np.testing.assert_array_equal(copy.memories["episodic"].decision, brain.memories["episodic"].decision)
    assert len(copy.memories["episodic"].paths[0]) == len(brain.memories["episodic"].paths[0])
    for t in range(12):
        reward, done = [float(t % 3 == 2)], [t == 5]
        np.testing.assert_array_equal(
            brain.step(one_hot(t % 2, 3), reward=reward, done=done),
            copy.step(one_hot(t % 2, 3), reward=reward, done=done),
        )
    for name in ("hippocampus", "context_memory"):
        np.testing.assert_allclose(
            getattr(copy, name).consolidated, getattr(brain, name).consolidated
        )
    for name in ("trust", "trace"):
        np.testing.assert_array_equal(
            getattr(copy.memories["episodic"], name), getattr(brain.memories["episodic"], name)
        )
    assert (brain.memories["episodic"].trust != 0.5).any()
    assert brain.describe()["memories"]["episodic"]["trust"] == "learned"  # the rule, no number
    meta = metadata(np.load(path))
    assert meta["format"] == "cadence-brain/5" and meta["features"] == ["memory_trust"]
    places = episodic(3, 2, seed=10, memory_context=0.0)
    places.step(one_hot(0, 3))
    resumed = cd.Brain.load(places.save(tmp_path / "places.npz"))
    assert resumed.context_memory is None and resumed.memory_choice
    np.testing.assert_array_equal(resumed.memories["episodic"].trust, [1.0])
    np.testing.assert_array_equal(
        resumed.memories["episodic"].pending, places.memories["episodic"].pending
    )
    released = cd.Brain.compose(3, 2, seed=10, recall=False)
    released.act(one_hot(0, 3))
    meta = metadata(np.load(released.save(tmp_path / "released.npz")))
    assert meta["format"] == "cadence-brain/1" and "episodic" not in meta


def test_a_brain_saved_before_the_trust_keeps_the_plain_mean(tmp_path):
    """A file of 0.110.0 or earlier names no trust: the brain it holds goes on voting by the mean
    of its two reads, no outcome moves that, and it saves the file those releases read."""
    brain = episodic(3, 2, seed=12)
    brain.memories["episodic"].trust = None
    x = one_hot(0, 3)
    for t in range(6):
        brain.step(x, reward=None if t == 0 else [1.0])
    path = brain.save(tmp_path / "before.npz")
    meta = metadata(np.load(path))
    assert meta["format"] == "cadence-brain/1" and "features" not in meta
    for later in (cd.Brain.load(path), brain.grow(recall=True)):
        records = later.memories["episodic"]
        assert records.trust is None and records.trace is None and records.pending is None
        key = records.key(x)
        mean = 0.5 * (later.hippocampus.recall(x) + later.context_memory.recall(key))
        np.testing.assert_array_equal(records.vote(x, key), mean)
    assert "trust" not in metadata(np.load(path))["episodic"]
    assert not any(name.endswith("/trust") for name in np.load(path).files)
    adopted = cd.Brain.load(path)  # given the newborn's trust, it learns from then on
    adopted.memories["episodic"].trust = np.array([0.5, 0.5])
    for t in range(6):
        adopted.step(x, reward=[float(t % 2)])
    learned = adopted.memories["episodic"].trust
    assert (learned != 0.5).any()
    again = cd.Brain.load(adopted.save(tmp_path / "adopted.npz"))
    np.testing.assert_array_equal(again.memories["episodic"].trust, learned)


def test_a_brain_that_grows_keeps_what_it_learned_of_its_reads():
    brain = episodic(3, 2, seed=12)
    brain.memories["episodic"].trust = np.array([0.75, 0.125])
    grown = brain.grow(recall=True)
    np.testing.assert_array_equal(grown.memories["episodic"].trust, [0.75, 0.125])


def test_a_calm_brain_records_the_outcome_that_woke_it():
    brain = episodic(2, 2, seed=11, arousal={"youth": 0})
    x = one_hot(0, 2)
    brain.live(x)
    for _ in range(5):  # outcomes as forecast: routine
        brain.live(x, reward=[0.0])
    assert brain.last_arousal["mode"] == "routine"
    action, key = int(brain._lived[1][0]), brain.memories["episodic"].decision.copy()
    before = vote(brain, x, key)[0, action]
    brain.live(x, reward=[5.0])  # far beyond the forecast: it wakes the calm brain
    assert brain.last_arousal["recorded"]
    assert vote(brain, x, key)[0, action] > before


def test_waiting_drifts_the_context():
    brain = episodic(3, 2, seed=12, arousal=True)
    brain.live(one_hot(0, 3))
    before = brain.memories["episodic"].context.copy()
    brain.wait(one_hot(1, 3))
    np.testing.assert_allclose(brain.memories["episodic"].context, 0.5 * before + 0.5 * np.r_[one_hot(1, 3)[0], 0, 0])


def test_slots_take_the_records_vote_per_slot():
    brain = episodic(2, 4, slots=2, seed=13)
    x = one_hot(0, 2)
    for _ in range(3):
        brain.reset()
        brain.step(x, teacher=[[1, 0]])
    brain.reset()
    np.testing.assert_array_equal(brain.act(x, greedy=True)[0], [1, 0])


def test_a_choosing_memory_is_not_read_into_the_drive(monkeypatch):
    brain = episodic(3, 2, seed=14)
    brain.step(one_hot(0, 3), teacher=[1])

    def refused(*args, **kwargs):
        raise AssertionError("the records were read into the drive")

    for memory in (brain.hippocampus, brain.context_memory):
        monkeypatch.setattr(memory, "stimulate", refused)
    brain.stimulus(one_hot(0, 3))
    brain.imagine([one_hot(0, 3), one_hot(1, 3)])
    brain.act(one_hot(0, 3))


@pytest.mark.parametrize(
    "tamper",
    ["no_context_store", "wide_place_key", "long_path", "no_guess", "odd_guess", "wide_trust",
     "heavy_trust", "one_trust", "lost_trust", "unnamed_trust", "eligibility_without_trust",
     "narrow_eligibility", "eligibility_of_two", "scores_of_two", "wrapping_trust"],
)
def test_a_corrupt_episodic_checkpoint_is_refused(tmp_path, tamper):
    brain = episodic(3, 2, seed=15)
    for t in range(3):
        brain.step(one_hot(t, 3), reward=None if t == 0 else [0.0])
    path = brain.save(tmp_path / "brain.npz")
    with np.load(path) as saved:
        data = flat({name: saved[name].copy() for name in saved.files})
    meta = metadata(data)
    if tamper == "no_context_store":
        meta["episodic"]["context_memory"] = None
    elif tamper == "wide_place_key":
        meta["hippocampus"]["pre"] = 5
    elif tamper == "no_guess":
        del data["episode/path/guess"]
    elif tamper == "odd_guess":
        data["episode/path/guess"] = data["episode/path/guess"] + 2.0
    elif tamper == "wide_trust":
        data["episode/trust"] = np.array([1.5, -0.5])
    elif tamper == "heavy_trust":
        data["episode/trust"] = np.array([0.75, 0.75])
    elif tamper == "wrapping_trust":  # whole numbers whose sum passes the largest one
        data["episode/trust"] = np.full(2, np.iinfo(np.int64).max)
    elif tamper == "one_trust":
        data["episode/trust"] = data["episode/trust"][:1]
    elif tamper == "lost_trust":
        del data["episode/trust"]
    elif tamper in ("unnamed_trust", "eligibility_without_trust"):
        del meta["episodic"]["trust"], meta["features"]
        meta["format"] = "cadence-brain/1"
        if tamper == "eligibility_without_trust":
            del data["episode/trust"]
    elif tamper == "narrow_eligibility":
        data["episode/trace"] = data["episode/trace"][:, :1]
    elif tamper in ("eligibility_of_two", "scores_of_two"):  # the brain lived one stream
        name = "episode/trace" if tamper == "eligibility_of_two" else "episode/pending"
        data[name] = np.repeat(data[name], 2, axis=0)
    else:
        data["episode/path/lengths"] = data["episode/path/lengths"] + 20
    data["generic"] = np.array(json.dumps(meta))
    corrupt = tmp_path / "corrupt.npz"
    write(corrupt, data)
    with pytest.raises(ValueError):
        cd.Brain.load(corrupt)


def test_a_written_outcome_broadcasts_as_given():
    """The records take one outcome for every stream (a number) as they take the same outcome
    per stream, and refuse an outcome of another shape, as 0.93.0 did."""
    stores = []
    for value in (np.array([0.5, 0.5]), 0.5, np.float64(0.5), np.array([0.5])):
        brain = cd.Brain.compose(8, 4, modules=(16,), seed=1, memory_choice=True, recall=False)
        records = brain._episodic
        obs = np.random.default_rng(0).random((2, len(records.place.pre)))
        keys = np.random.default_rng(1).random((2, len(records.temporal.pre)))
        records.remember(obs, keys, np.array([1, 3]), value, np.array([True, True]))
        stores.append(records.place.arrays())
    for arrays in stores[1:]:
        assert all(np.array_equal(arrays[k], stores[0][k]) for k in stores[0])
    brain = cd.Brain.compose(8, 4, modules=(16,), seed=1, memory_choice=True, recall=False)
    records = brain._episodic
    obs = np.random.default_rng(0).random((2, len(records.place.pre)))
    with pytest.raises(ValueError, match="shape mismatch"):
        records.remember(obs, None, np.array([1, 3]), np.array([[0.5], [0.5]]),
                         np.array([True, True]))
