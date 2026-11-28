"""A complete action can be recorded while a partial lesson trains the same continuing cortex."""

from dataclasses import replace

import numpy as np
import pytest

import cadence as cd

PRIOR = np.array([[0., 1., 0., .5, 0., 0.]])
MARKET = np.array([[1., 0., .3, 0., .5, .1]])


def policy(**changes):
    settings = dict(slots=(2, 2, 2), modules=(8,), learned_code=4, recall=True, recall_heads=2,
                    recall_capacity=16, episodic=True, memory_choice=True, memory_context=.5,
                    history_decays=(), arousal=True, seed=3)
    return cd.Brain.compose(6, 6, **(settings | changes))


def before_decision(brain):
    brain.reset()
    return brain.act(PRIOR, greedy=True)


def decisions(brain):
    before_decision(brain)
    return brain.act(MARKET, greedy=True)


def writes(brain):
    return (brain.hippocampus.writes, brain.context_memory.writes)


def settled_policy(tmp_path):
    brain = policy()
    for _ in range(5):
        brain.act(PRIOR, greedy=True)
        brain.act(MARKET, greedy=True)
    original = decisions(brain)
    rates = brain.learner.config
    brain.retune(learning=replace(rates, eta=0., eta_bias=0.))
    brain.reset()
    original_checkpoint = brain.save(tmp_path / 'pristine.npz')
    return original_checkpoint, original, rates


def test_native_vote_survives_a_partial_admission_lesson_and_both_heads_get_the_correction(tmp_path):
    initial, original, rates = settled_policy(tmp_path)
    known = 1 - original
    recorded, cortical = cd.Brain.load(initial), cd.Brain.load(initial)
    for brain, record in ((recorded, True), (cortical, False)):
        before_decision(brain)
        assert brain.lesson(MARKET, known, record_demo=record)['accepted_presentations'] == 1.
    np.testing.assert_array_equal(cortical.brain.efficacy, recorded.brain.efficacy)
    np.testing.assert_array_equal(cortical.brain.bias, recorded.brain.bias)
    assert writes(recorded) == (1, 1) and writes(cortical) == (0, 0)
    np.testing.assert_array_equal(decisions(recorded), known)
    np.testing.assert_array_equal(decisions(cortical), original)
    recorded.retune(learning=rates)
    before_decision(recorded)
    right = [[int(known[0, 0]), -1, -1]]
    agreed = recorded.lesson(MARKET, right, record_demo=False)
    assert agreed['agreed_slots'] == 1. and agreed['accepted_presentations'] == 0.
    before_decision(recorded)
    wrong = [[int(original[0, 0]), -1, -1]]
    changed = recorded.lesson(MARKET, wrong, record_demo=False)
    assert changed['accepted_presentations'] == 1. and changed['agreed_slots'] == 0.
    assert recorded.recall.heads == 2 and changed['address_rows'] == 2. and changed['address_refused'] == 0.
    assert changed['scale_step'] > 0. and writes(recorded) == (1, 1)
    resumed = cd.Brain.load(recorded.save(tmp_path / 'native-partial.npz'))
    np.testing.assert_array_equal(decisions(recorded), decisions(resumed))
    np.testing.assert_array_equal(decisions(resumed), known)
    before_decision(recorded)
    before_decision(resumed)
    chosen = recorded.act(MARKET)
    np.testing.assert_array_equal(chosen, resumed.act(MARKET))
    for brain in (recorded, resumed):
        brain.learn(np.array([1.]), np.array([False]), PRIOR, bootstrap=np.zeros(1))
        assert writes(brain)[0] > 1 and writes(brain)[1] > 1
        paid = brain.memories['episodic'].paths[0][-1]
        np.testing.assert_array_equal(paid[1], chosen[0])
        assert paid[4] and paid[3] == 1.
    np.testing.assert_array_equal(recorded.hippocampus.consolidated, resumed.hippocampus.consolidated)


@pytest.mark.parametrize('slot', [0, 1, 2], ids=['admission', 'direction', 'bracket'])
def test_only_a_complete_row_writes_every_slot_of_its_own_stream(slot, monkeypatch):
    brain = policy(learning_surprise=False)
    row = [-1] * 3
    row[slot] = 0
    labels = np.array([row, [1, 0, 1], row])
    observations = np.eye(6)[:3]
    expected = np.array([False, True, False])
    observed = []
    store = brain.hippocampus
    original = store.observe
    def capture(keys, targets, write, *, salience, value_mask):
        observed.append((write.copy(), value_mask.copy(), targets.copy()))
        original(keys, targets, write, salience=salience, value_mask=value_mask)
    monkeypatch.setattr(store, 'observe', capture)
    report = brain.lesson(observations, labels, record_demo=expected)
    assert report['accepted_presentations'] == 3. and writes(brain) == (1, 1)
    flags, mask, target = observed[0]
    np.testing.assert_array_equal(flags, expected)
    np.testing.assert_array_equal(mask[1], [False, True, True, False, False, True])
    assert not mask[~expected].any() and not target[~expected].any()


def test_recording_masks_and_pending_credit_are_validated_before_any_partial_update(tmp_path):
    brain = policy()
    x = np.concatenate([MARKET, PRIOR])
    labels = np.array([[0, -1, -1], [1, 1, 0]])
    brain.act(x)
    initial = brain.save(tmp_path / 'pending.npz')
    for invalid in (True, [True, True], [False], [0, 1]):
        with pytest.raises(ValueError, match='record_demo|episodic'):
            brain.lesson(x, labels, record_demo=invalid)
    with pytest.raises(RuntimeError, match='awaits its outcome'):
        brain.lesson(x, labels, record_demo=[False, True])
    assert brain.pending_feedback
    with np.load(initial) as before, np.load(brain.save(tmp_path / 'after.npz')) as after:
        assert set(before.files) == set(after.files)
        for k in before.files:
            np.testing.assert_array_equal(before[k], after[k], err_msg=k)


def test_declared_recall_tokens_still_require_all_labels_even_when_no_demo_writes():
    brain = cd.Brain.compose(6, 6, slots=(2, 2, 2), modules=(8,), seed=3, memory_choice=True,
                             recall_tokens=range(6))
    with pytest.raises(ValueError, match='recall_tokens'):
        brain.lesson(MARKET, [[0, -1, -1]], record_demo=False)


def test_ordinary_lessons_keep_original_teaching_hook_arguments(monkeypatch):
    brain = policy(learning_surprise=False)
    open_labels, teach = brain._open_labels, brain._teach
    monkeypatch.setattr(brain, '_open_labels', lambda labels: open_labels(labels))
    def previous_teach(x, labels, *, replayed=False, targets=None, weights=None):
        return teach(x, labels, replayed=replayed, targets=targets, weights=weights)
    monkeypatch.setattr(brain, '_teach', previous_teach)
    assert brain.lesson(MARKET, [[0, 0, 1]])['accepted_presentations'] == 1.
    with pytest.raises(ValueError, match='episodic'):
        brain.lesson(MARKET, [[1, -1, -1]])


@pytest.mark.parametrize('native', [False, True])
def test_legitimate_open_rehearsal_labels_reload_and_invalid_saved_rows_fail(tmp_path, native):
    brain = policy(learning_surprise=False, learning_rehearsal=1.) if native else cd.Brain.compose(
        6, 6, slots=(2, 2, 2), seed=3, modules=(8,), learning_surprise=False, learning_rehearsal=1.)
    shown = [[0, -1, -1]]
    options = {'record_demo': False} if native else {}
    brain.lesson(MARKET, shown, **options)
    saved = brain.save(tmp_path / 'rehearsed.npz')
    restored = cd.Brain.load(saved)
    np.testing.assert_array_equal(restored.rehearsal_labels, shown)
    before = writes(restored) if native else None
    assert brain.lesson(PRIOR, shown, **options) == restored.lesson(PRIOR, shown, **options)
    np.testing.assert_array_equal(brain.brain.efficacy, restored.brain.efficacy)
    if native:
        assert writes(restored) == before
    with np.load(saved) as data:
        payload = {k: data[k] for k in data.files}
    for invalid in ([-1, -1, -1], [-2, 0, -1], [0, 2, -1]):
        np.savez(tmp_path / 'invalid.npz', **(payload | {'rehearsal/labels': np.array([invalid])}))
        with pytest.raises(ValueError, match='invalid saved rehearsal'):
            cd.Brain.load(tmp_path / 'invalid.npz')
