"""``Brain.compose(longterm=records)`` (cadence#288): the brain keys its records on its own held
message at a turn, writes the moment after the turn only where it says more than the record the
key finds, reads its records before the settle onto regions the association reads, and keeps
them across episodes. Without it a brain is the brain without the option."""

from __future__ import annotations

import copy

import numpy as np
import pytest

import cadence as cd
from cadence._configuration import apart
from cadence.longterm import LongTermMemory, LongTermRecords

INPUTS = 15  # agents 0-5, verbs 6-9, patients 10-13, the turn 14
TURN = 14


def moment(*on: int, streams: int = 1) -> np.ndarray:
    x = np.zeros((streams, INPUTS))
    x[:, list(on)] = 1.0
    return x


def brain(**settings):
    """The brain of these tests; a constant among ``settings`` as a saved brain holds it."""
    return cd.Brain.compose(
        INPUTS, 4, modules=(32,), seed=0, backend="cpu", message=70, message_boundary=TURN,
        message_boundary_holds=True, **apart(settings),
    )


def tell(b, agent: int, verb: int, patient: int) -> None:
    b.reset()
    for x in (moment(agent), moment(6 + verb), moment(TURN), moment(10 + patient)):
        b.act(x, greedy=True)


def ask(b, agent: int, verb: int) -> int:
    b.reset()
    for x in (moment(agent), moment(6 + verb), moment(TURN)):
        b.act(x, greedy=True)
    return int(np.asarray(b.act(np.zeros((1, INPUTS)), greedy=True)).ravel()[0])


def test_without_the_option_the_brain_is_the_brain_without_it():
    plain = brain()
    named = brain(longterm=None)
    assert plain.longterm is None and named.longterm is None
    assert "longterm" not in plain.memories and "longterm" not in plain.connectome.populations
    assert plain.connectome.n == named.connectome.n
    np.testing.assert_array_equal(plain.connectome.pre, named.connectome.pre)
    for b in (plain, named):
        b.reset()
    for x in (moment(0), moment(6), moment(TURN), moment(10), np.zeros((1, INPUTS))):
        a, c = plain.act(x, greedy=True), named.act(x, greedy=True)
        np.testing.assert_array_equal(a, c)
    np.testing.assert_array_equal(plain.basal_ganglia.state.activation,
                                  named.basal_ganglia.state.activation)


def test_the_option_adds_one_region_per_head_and_its_projection_last():
    plain, held = brain(), brain(longterm=32, longterm_heads=2)
    populations = held.connectome.populations
    width = held.message.inputs
    assert list(populations)[-2:] == ["longterm", "longterm_1"]
    assert len(populations["longterm"]) == len(populations["longterm_1"]) == width
    assert held.connectome.n == plain.connectome.n + 2 * width
    names = list(held.memories)
    assert names.index("longterm") == names.index("message") + 1  # read after the message
    kept = held.longterm
    assert isinstance(kept, LongTermRecords) and kept.capacity == 32 and kept.heads == 2
    assert (kept.match, kept.revise, kept.amplitude) == (0.75, 0.999, 3.0)


def test_the_option_is_refused_without_a_held_message_from_a_turn():
    with pytest.raises(ValueError, match="message=units"):
        cd.Brain.compose(INPUTS, 4, seed=0, backend="cpu", longterm=16)
    with pytest.raises(ValueError, match="message_boundary"):
        cd.Brain.compose(INPUTS, 4, seed=0, backend="cpu", message=70, longterm=16)
    with pytest.raises(ValueError, match="needs long-term records"):
        cd.Brain.compose(INPUTS, 4, seed=0, backend="cpu", longterm_heads=2)
    with pytest.raises(TypeError, match="unknown longterm setting"):
        brain(longterm=8, longterm_width=3)
    with pytest.raises(ValueError, match="cosine"):
        brain(longterm=8, longterm_match=1.5)
    b = brain(longterm=8)
    with pytest.raises(ValueError):
        b.retune(longterm_match=0.5)


def test_a_fact_is_written_once_told_again_agreed_and_a_change_revised():
    b = brain(longterm=16)
    kept = b.longterm
    tell(b, 0, 0, 2)
    store = kept.stores[0]
    assert store.count == 1 and kept.counts["writes"] == 1
    key = b.message.key()[0]
    np.testing.assert_array_equal(store.keys[0], key)  # the message at the turn
    np.testing.assert_array_equal(store.values[0], moment(12)[0])  # the moment after it
    tell(b, 0, 0, 2)
    assert store.count == 1 and kept.counts["agreed"] == 1 and kept.counts["writes"] == 1
    tell(b, 0, 0, 3)
    assert store.count == 1 and kept.counts["revisions"] == 1
    np.testing.assert_array_equal(store.values[0], moment(13)[0])
    tell(b, 1, 0, 3)  # another agent: another key, another record
    assert store.count == 2
    ask(b, 0, 0)  # a question writes nothing: the moment after its turn is silent
    assert store.count == 2 and kept.counts["writes"] == 3


def test_the_read_holds_the_record_its_key_finds_after_the_turn_and_silence_before():
    b = brain(longterm=16)
    tell(b, 0, 1, 2)
    tell(b, 3, 2, 1)
    b.reset()
    columns = b.connectome.populations["longterm"]
    for x in (moment(3), moment(8)):
        drive = b.stimulus(x)
        assert not drive[0, columns].any()  # no turn yet: the region is silent
        b.act(x, greedy=True)
    b.act(moment(TURN), greedy=True)
    drive = b.stimulus(np.zeros((1, INPUTS)))
    np.testing.assert_allclose(drive[0, columns], 3.0 * moment(11)[0])
    assert b.longterm.read_slots[0, 0] == 1
    b.reset()
    for x in (moment(5), moment(9), moment(TURN)):  # a key no record holds
        b.act(x, greedy=True)
    assert not b.stimulus(np.zeros((1, INPUTS)))[0, columns].any()


def test_records_survive_reset_and_each_stream_keeps_its_own():
    b = brain(longterm=16)
    b.reset()
    tells = [moment(0, streams=2), moment(6, streams=2), moment(TURN, streams=2)]
    patient = np.zeros((2, INPUTS))
    patient[0, 10] = patient[1, 13] = 1.0
    for x in (*tells, patient):
        b.act(x, greedy=True)
    stores = b.longterm.stores
    assert [s.count for s in stores] == [1, 1]
    np.testing.assert_array_equal(stores[0].values[0], patient[0])
    np.testing.assert_array_equal(stores[1].values[0], patient[1])
    b.reset()
    assert [s.count for s in b.longterm.stores] == [1, 1]
    b.longterm.clear()
    assert b.longterm.stores == []


def test_heads_read_in_turn_onto_their_own_regions():
    b = brain(longterm=16, longterm_heads=2, longterm_match=0.0)
    tell(b, 0, 0, 1)
    tell(b, 0, 1, 2)
    b.reset()
    for x in (moment(0), moment(6), moment(TURN)):
        b.act(x, greedy=True)
    drive = b.stimulus(np.zeros((1, INPUTS)))
    first = drive[0, b.connectome.populations["longterm"]]
    second = drive[0, b.connectome.populations["longterm_1"]]
    np.testing.assert_allclose(first, 3.0 * moment(11)[0])  # the fact itself
    np.testing.assert_allclose(second, 3.0 * moment(12)[0])  # the next record, the other
    assert len(set(b.longterm.read_slots[0].tolist())) == 2


@pytest.mark.parametrize("operation", ["value", "imagine"])
def test_a_private_read_before_the_first_turn_creates_no_live_stores(operation):
    animal = brain(longterm=16)
    event = moment(1, streams=3)
    if operation == "value":
        animal.value(event)
    else:
        animal.imagine([event, moment(TURN, streams=3), event])
    assert not animal.longterm.stores
    tell(animal, 0, 0, 1)
    assert len(animal.longterm.stores) == 1
    np.testing.assert_array_equal(animal.longterm.stores[0].values[0], moment(11)[0])


def test_an_imagined_branch_reads_the_records_and_writes_none():
    b = brain(longterm=16)
    tell(b, 0, 0, 1)
    before = (b.longterm.stores[0].count, dict(b.longterm.counts),
              b.longterm.stores[0].deep.copy())
    b.reset()
    b.imagine([moment(2), moment(7), moment(TURN), moment(12)])
    assert b.longterm.stores[0].count == before[0] and b.longterm.counts == before[1]
    np.testing.assert_array_equal(b.longterm.stores[0].deep, before[2])


def nursery(b, rng: np.random.Generator, rounds: int) -> None:
    """Facts about the pairs of an even sum, each told and then a told one asked and taught."""
    pairs = [(a, v) for a in range(6) for v in range(4) if (a + v) % 2 == 0]
    truth: dict[tuple[int, int], int] = {}
    for _ in range(rounds):
        a, v = pairs[int(rng.integers(len(pairs)))]
        truth[(a, v)] = int(rng.integers(4))
        tell(b, a, v, truth[(a, v)])
        a, v = list(truth)[int(rng.integers(len(truth)))]
        b.reset()
        for x in (moment(a), moment(6 + v), moment(TURN)):
            b.act(x, greedy=True)
        b.lesson(np.zeros((1, INPUTS)), [truth[(a, v)]])
        b.act(np.zeros((1, INPUTS)), greedy=True)


def fresh(b, rng: np.random.Generator) -> float:
    """Facts about the pairs no lesson asked (an odd sum), told once, then asked."""
    truth = {(a, v): int(rng.integers(4)) for a in range(6) for v in range(4) if (a + v) % 2}
    for (a, v), p in truth.items():
        tell(b, a, v, p)
    return float(np.mean([ask(b, a, v) == p for (a, v), p in truth.items()]))


def test_a_brain_answers_from_its_own_records_on_facts_no_lesson_asked():
    held, plain = brain(longterm=64), brain()
    for b in (held, plain):
        nursery(b, np.random.default_rng(0), 300)
    right = fresh(held, np.random.default_rng(1))
    assert right >= 0.85
    assert fresh(plain, np.random.default_rng(1)) <= 0.5  # the answer is nowhere to be read


def _format(path) -> str:
    import json

    with np.load(path, allow_pickle=False) as archive:
        return str(json.loads(str(archive["brain"]))["format"])


def test_a_saved_brain_with_records_continues_as_the_one_it_was_saved_from(tmp_path):
    first = brain(longterm=32, longterm_heads=2)
    rng = np.random.default_rng(3)
    for _ in range(6):
        tell(first, int(rng.integers(6)), int(rng.integers(4)), int(rng.integers(4)))
    first.reset()
    for x in (moment(1), moment(7), moment(TURN)):  # saved in the middle of a question
        first.act(x, greedy=True)
    path = first.save(tmp_path / "records.npz")
    assert _format(path) == "cadence-brain/4"
    second = cd.Brain.load(path)
    kept, taken = first.longterm, second.longterm
    assert taken is not None and taken.message is second.message
    assert taken.to_dict() == kept.to_dict()
    np.testing.assert_array_equal(taken.since, kept.since)
    for a, b in zip(kept.stores, taken.stores, strict=True):
        for name, value in a.arrays().items():
            np.testing.assert_array_equal(value, b.arrays()[name], err_msg=name)
    for x in (np.zeros((1, INPUTS)), moment(2), moment(8), moment(TURN), moment(11)):
        np.testing.assert_array_equal(first.act(x, greedy=True), second.act(x, greedy=True))
        np.testing.assert_array_equal(first.longterm.read_slots, second.longterm.read_slots)
    assert first.longterm.counts == second.longterm.counts
    for a, b in zip(first.longterm.stores, second.longterm.stores, strict=True):
        for name, value in a.arrays().items():
            np.testing.assert_array_equal(value, b.arrays()[name], err_msg=name)


@pytest.mark.parametrize("options", [
    {}, {"longterm_fade": False}, {"longterm_strength": True}, {"longterm_heads": 2},
    {"longterm_pairs": 4, "longterm_fade": False},
], ids=["fading", "written once", "strength", "two heads", "pairs"])
def test_a_deep_copy_lives_on_as_its_original_and_as_the_loaded_brain(options, tmp_path):
    """Full stores that go on replacing records: the copy's fading and reads reach its own stores,
    which pick the record to replace, and the original's none of them."""
    b = brain(longterm=4, **options)
    rng = np.random.default_rng(0)
    facts = rng.integers([6, 4, 4], size=(24, 3)).tolist()
    for fact in facts[:8]:
        tell(b, *fact)
    twin, loaded = copy.deepcopy(b), cd.Brain.load(b.save(tmp_path / "told.npz"))
    ours, theirs = b.longterm, twin.longterm
    for name in ("deep", "recent", "faded"):
        assert np.shares_memory(getattr(theirs.stores[0], name), getattr(theirs, f"_{name}"))
        assert not np.shares_memory(getattr(theirs, f"_{name}"), getattr(ours, f"_{name}"))
    for fact in facts[8:]:
        for one in (b, twin, loaded):
            tell(one, *fact)
    for other in (twin.longterm, loaded.longterm):
        assert other.counts == ours.counts and ours.counts["writes"] > 8
        for name in LongTermMemory.ARRAYS:
            np.testing.assert_array_equal(getattr(other.stores[0], name),
                                          getattr(ours.stores[0], name), err_msg=name)


def test_a_brain_without_records_keeps_its_format_and_a_named_file_needs_its_records(tmp_path):
    import json

    plain = brain()
    for x in (moment(0), moment(6), moment(TURN), moment(10)):
        plain.act(x, greedy=True)
    assert _format(plain.save(tmp_path / "plain.npz")) == "cadence-brain/1"
    held = brain(longterm=8)
    tell(held, 0, 0, 1)
    path = held.save(tmp_path / "held.npz", compressed=False)
    with np.load(path, allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive}
    saved = json.loads(str(data["brain"]))
    saved["format"] = "cadence-brain/1"  # a records file under another name is refused
    data["brain"] = np.array(json.dumps(saved))
    np.savez(tmp_path / "renamed.npz", **data)
    with pytest.raises(ValueError, match="cadence-brain/4"):
        cd.Brain.load(tmp_path / "renamed.npz")
    saved["format"] = "cadence-brain/4"
    del data["memories/longterm/store/0/keys"]
    data["brain"] = np.array(json.dumps(saved))
    np.savez(tmp_path / "torn.npz", **data)
    with pytest.raises(ValueError, match="missing saved long-term records"):
        cd.Brain.load(tmp_path / "torn.npz")


def _lived(batched: bool, streams: int, capacity: int, heads: int):
    """A brain of ``streams`` streams that tells, revises and asks facts past its capacity, its
    records read, written and faded as one bank or store by store."""
    b = brain(longterm=capacity, longterm_heads=heads)
    b.longterm.BATCHED = batched  # this brain's records alone
    rng = np.random.default_rng(7)
    acts, reads = [], []
    for episode in range(40):
        b.reset()
        agent, verb = rng.integers(6, size=streams), rng.integers(4, size=streams)
        patient = rng.integers(4, size=streams)
        asking = episode % 3 == 2
        for t in range(4):
            x = np.zeros((streams, INPUTS))
            rows = np.arange(streams)
            if t == 0:
                x[rows, agent] = 1.0
            elif t == 1:
                x[rows, 6 + verb] = 1.0
            elif t == 2:
                x[:, TURN] = 1.0
            elif not asking:
                x[rows, 10 + patient] = 1.0
            acts.append(np.asarray(b.act(x, greedy=True)))
            reads.append(b.longterm.read_slots.copy())
    return b, acts, reads


def test_the_bank_reads_writes_and_fades_as_the_stores_one_by_one():
    one, acts_one, reads_one = _lived(False, 3, 6, 2)
    bank, acts_bank, reads_bank = _lived(True, 3, 6, 2)
    assert bank.longterm.batched and not one.longterm.batched
    for a, b in zip(acts_one, acts_bank, strict=True):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(reads_one, reads_bank, strict=True):
        np.testing.assert_array_equal(a, b)
    assert one.longterm.counts == bank.longterm.counts
    assert one.longterm.counts["revisions"] > 0 and all(
        s.count == 6 for s in bank.longterm.stores)  # past the capacity: slots replaced
    for a, b in zip(one.longterm.stores, bank.longterm.stores, strict=True):
        n = a.count
        assert n == b.count and a.writes == b.writes
        for name in ("keys", "values", "deep", "recent", "faded"):
            np.testing.assert_array_equal(getattr(a, name)[:n], getattr(b, name)[:n],
                                          err_msg=name)


def test_the_bank_follows_the_stores_through_save_load_keep_and_clear(tmp_path):
    first, _, _ = _lived(True, 2, 8, 1)
    path = first.save(tmp_path / "bank.npz")
    second = cd.Brain.load(path)
    kept = second.longterm
    assert kept.batched
    for s, store in enumerate(kept.stores):
        assert np.shares_memory(store.deep, kept._deep)
        held = store.keys[: store.count].T.astype(np.uint8)
        np.testing.assert_array_equal(kept._index[s, :, : store.count], held)
    for on in (1, 7, TURN, 12):
        x = np.zeros((2, INPUTS))
        x[:, on] = 1.0
        np.testing.assert_array_equal(first.act(x, greedy=True), second.act(x, greedy=True))
    for a, b in zip(first.longterm.stores, second.longterm.stores, strict=True):
        np.testing.assert_array_equal(a.deep[: a.count], b.deep[: b.count])
    second.longterm.keep(np.array([1]))
    assert len(second.longterm.stores) == 1 and second.longterm._index.shape[0] == 1
    second.longterm.clear()
    assert second.longterm.stores == [] and second.longterm._deep.shape == (0, 8)


def test_a_write_reads_its_store_once():
    from cadence.longterm import LongTermMemory

    b = brain(longterm=16)
    tell(b, 0, 0, 1)
    calls = {"read": 0}
    original = LongTermMemory.read

    def counted(self, *args, **kwargs):
        calls["read"] += 1
        return original(self, *args, **kwargs)

    LongTermMemory.read = counted
    try:
        tell(b, 0, 0, 2)  # a revision: the read before the settle is the write's recognition
        tell(b, 1, 1, 3)  # a new fact
    finally:
        LongTermMemory.read = original
    assert calls["read"] == 0  # the bank reads; no store reads one by one
    assert b.longterm.counts["revisions"] == 1 and b.longterm.stores[0].count == 2


@pytest.mark.parametrize("weights", [[0.0, 0.0], [0.01, 1.0]])
def test_a_new_key_outside_the_binary_index_matches_the_direct_read(weights):
    results = []
    for batched in (False, True):
        records = brain(longterm=8).longterm
        records.BATCHED = batched
        records._streams(1)
        keys = np.eye(records.width)[:2]
        records.record(0, keys[0], moment(10)[0])
        records.record(0, keys[1], moment(11)[0])
        records.record(0, weights @ keys, moment(12)[0])
        store = records.stores[0]
        results.append(store.values[:store.count])
    np.testing.assert_array_equal(*results)


def test_the_records_read_a_contained_key_s_own_record_as_a_bank_and_one_by_one():
    picks = []
    for batched in (True, False):
        kept = brain(longterm=8).longterm
        kept.BATCHED = batched
        kept._streams(1)
        small, large = np.zeros(kept.width), np.zeros(kept.width)
        small[:4], large[:6] = 1.0, 1.0
        kept.record(0, large, moment(10)[0])
        kept.record(0, small, moment(11)[0])
        assert kept.stores[0].count == 2 and kept.batched == batched
        if batched:
            picks.append(int(kept._choices(np.array([0]), small[None, :], 1)[0, 0]))
        else:
            picks.append(kept.stores[0].read(small, credit=False).first())
    assert picks == [1, 1]  # by cosine; the dot product ties them and reads slot 0


# -- turns in a conversation (``longterm_turn``, #305)


def turns_brain(**settings):
    return cd.Brain.compose(INPUTS, 4, modules=(32,), seed=0, backend="cpu", message=70,
                            longterm=16, longterm_turn=TURN, **apart(settings))


def say(b, *moments):
    for on in moments:
        b.act(moment(*on) if isinstance(on, tuple) else moment(on), greedy=True)


def test_rehearsal_does_not_retell_facts_or_erase_a_live_turn():
    subject = turns_brain(longterm_distinct=0.1, learning_rehearsal=1.0)
    say(subject, 0, 6, TURN, 10)
    subject.lesson(moment(3), [1])
    subject.reset()
    say(subject, 1, 7)
    records = subject.longterm
    before = records.arrays()
    subject.lesson(moment(4), [2])
    assert subject.last_learning["rehearsal_rows"] == 1
    after = records.arrays()
    for name, value in before.items():
        np.testing.assert_array_equal(after[name], value, err_msg=name)
    say(subject, TURN, 11)
    assert records.stores[0].count == 2
    assert len(records._members[0][1]) == 3


def test_refused_end_preserves_the_unfinished_turn(monkeypatch):
    subject = turns_brain(longterm_distinct=0.1, arousal={"youth": 0})
    subject.live(moment(1))
    subject.live(moment(7), reward=[0.0])
    assert subject.last_arousal["mode"] == "routine"
    before = subject.longterm.arrays()["window_entries"]
    assert len(before) == 2

    def reject(*args, **kwargs):
        raise ValueError("refused outcome")

    with monkeypatch.context() as patch:
        patch.setattr(subject.arousal, "outcome", reject)
        with pytest.raises(ValueError, match="refused outcome"):
            subject.live(moment(2), reward=[0.0], done=[True])
    np.testing.assert_array_equal(subject.longterm.arrays()["window_entries"], before)
    subject.live(moment(TURN), reward=[0.0])
    subject.live(moment(11), reward=[0.0])
    assert len(subject.longterm._members[0][0]) == 3


def test_turns_need_a_message_and_a_channel_and_name_their_settings():
    b = turns_brain()
    kept = b.longterm
    assert kept.turn == TURN and kept.rare == 0.03 and b.message.boundary is None
    assert kept.to_dict()["turn"] == TURN and "turn" not in brain(longterm=16).longterm.to_dict()
    with pytest.raises(ValueError, match="message"):
        cd.Brain.compose(INPUTS, 4, modules=(32,), seed=0, longterm=16, longterm_turn=TURN)
    with pytest.raises(ValueError, match="longterm_turn"):
        cd.Brain.compose(INPUTS, 4, modules=(32,), seed=0, message=70, longterm=16,
                         longterm_turn=INPUTS)
    with pytest.raises(ValueError, match="longterm_rare"):
        turns_brain(longterm_rare=0.0)
    with pytest.raises(ValueError, match="needs long-term records"):
        cd.Brain.compose(INPUTS, 4, modules=(32,), seed=0, message=70, longterm_turn=TURN)


def test_an_episode_writes_a_record_at_every_turn_and_keeps_its_recall():
    b = turns_brain(longterm_rare=1.0)  # every unit is content
    b.reset()
    say(b, 0, 6, TURN, 10, 1, 7, TURN, 11)  # two facts in one episode
    store = b.longterm.stores[0]
    assert store.count == 2 and b.longterm.counts["writes"] == 2
    assert np.array_equal(store.values[0], moment(10)[0]) and np.array_equal(
        store.values[1], moment(11)[0])
    code = b.message.code
    first = np.maximum(code(moment(0)), code(moment(6)))[0]
    assert np.array_equal(store.keys[0], first)  # the moments since the episode began
    second = np.maximum(code(moment(1)), code(moment(7)))[0]
    assert np.array_equal(store.keys[1], second)  # since the value before: not 10, not 0 or 6
    say(b, 0, 6, TURN)  # the first fact asked again in the same episode
    drive = b.stimulus(np.zeros((1, INPUTS)))
    assert np.allclose(drive[0, b.connectome.populations["longterm"]], 3.0 * moment(10)[0])
    say(b, 0)  # the moment after the question's turn says another agent: written as a fact
    assert store.count == 2 and b.longterm.counts["revisions"] == 1


def test_a_turn_s_key_holds_the_rare_units_alone():
    b = turns_brain()
    for _ in range(400):  # verbs 0, 1 and 2 are heard often; the agents rarely
        say(b, 6, 7, 8)
    kept = b.longterm
    code = b.message.code
    say(b, 0, 6, TURN, 10)
    key = kept.stores[0].keys[0]
    verb = code(moment(6))[0] * (kept.heard / kept.moments > kept.rare)
    assert key.any() and not (key * verb).any()  # the frequent verb's units drop out
    say(b, 0, 7, 8, TURN, 12)  # the same agent in other words: the record revised
    assert kept.stores[0].count == 1 and kept.counts["revisions"] == 1
    assert np.array_equal(kept.stores[0].values[0], moment(12)[0])


def test_a_saved_brain_with_turns_continues_as_the_one_it_was_saved_from(tmp_path):
    first = turns_brain(longterm_rare=1.0)
    say(first, 0, 6, TURN, 10, 1)  # saved inside a window
    second = cd.Brain.load(first.save(tmp_path / "turns.npz"))
    assert second.longterm.turn == TURN and second.longterm.moments == first.longterm.moments
    for on in (7, TURN, 11, 0, 6, TURN, 13):
        x = moment(on)
        np.testing.assert_array_equal(first.act(x, greedy=True), second.act(x, greedy=True))
    for name in ("window", "key", "heard"):
        np.testing.assert_array_equal(getattr(first.longterm, name),
                                      getattr(second.longterm, name))
    a, b = first.longterm.stores[0], second.longterm.stores[0]
    assert a.count == b.count == 2
    np.testing.assert_array_equal(a.keys[:2], b.keys[:2])


def test_an_imagined_branch_with_turns_writes_nothing():
    b = turns_brain(longterm_rare=1.0)
    say(b, 0, 6)
    branch = b.longterm.branch()
    branch.hear(moment(TURN))
    branch.hear(moment(10))
    assert branch.stores[0].count == 0 and b.longterm.stores[0].count == 0
    assert b.longterm.since[0] == -1 and b.longterm.window.any()


# -- records read by what tells them apart (``longterm_distinct``, #305)


def distinct_brain(**settings):
    return turns_brain(longterm_distinct=0.5, longterm_heads=2, longterm_match=0.5, **settings)


def test_distinct_needs_turns_and_names_its_setting():
    b = distinct_brain()
    assert b.longterm.distinct == 0.5 and b.longterm.to_dict()["distinct"] == 0.5
    assert "distinct" not in turns_brain().longterm.to_dict()
    with pytest.raises(ValueError, match="longterm_turn"):
        cd.Brain.compose(INPUTS, 4, modules=(32,), seed=0, message=70, message_boundary=TURN,
                         message_boundary_holds=True, longterm=16, longterm_distinct=0.5)


def test_a_question_reads_the_latest_record_of_what_it_names():
    b = distinct_brain()
    b.reset()
    say(b, 0, 6, TURN, 10)   # agent 0 with verb 0: patient 10
    say(b, 1, 6, TURN, 11)   # agent 1
    say(b, 0, 7, TURN, 12)   # agent 0 again, other words: a record of its own
    kept = b.longterm
    assert kept.stores[0].count == 3 and len(kept.codebook) >= 5
    say(b, 0, 8, TURN)       # a question naming agent 0 in words no fact used
    drive = b.stimulus(np.zeros((1, INPUTS)))
    region = b.connectome.populations["longterm"]
    assert np.allclose(drive[0, region], 3.0 * moment(12)[0])  # the latest telling
    assert kept.read_slots[0, 0] == 2


def test_a_second_head_chains_from_what_the_first_record_is_about():
    b = distinct_brain()
    b.reset()
    say(b, 0, 6, TURN, 10)   # agent 0 goes to place 10
    say(b, 1, 7, TURN, 11)   # agent 1 goes to place 11
    say(b, 0, 8, TURN, 13)   # agent 0 takes object 13
    say(b, 0, 6, TURN, 12)   # agent 0 goes to place 12
    say(b, 13, TURN)         # where is object 13?
    drive = b.stimulus(np.zeros((1, INPUTS)))
    kept = b.longterm
    assert kept.read_slots[0, 0] == 2  # the object's record
    assert kept.read_slots[0, 1] == 3  # agent 0's latest other record
    assert np.allclose(drive[0, b.connectome.populations["longterm_1"]], 3.0 * moment(12)[0])


def test_a_saved_brain_with_distinct_records_continues_as_the_one_saved(tmp_path):
    first = distinct_brain()
    say(first, 0, 6, TURN, 10, 1, 7, TURN, 11, 0)
    second = cd.Brain.load(first.save(tmp_path / "distinct.npz"))
    for on in (8, TURN, 12, 1, TURN, 0, 13):
        x = moment(on)
        np.testing.assert_array_equal(first.act(x, greedy=True), second.act(x, greedy=True))
    for name in ("codebook", "sets", "stamps", "wset", "cue"):
        np.testing.assert_array_equal(getattr(first.longterm, name),
                                      getattr(second.longterm, name), err_msg=name)
    branch = second.longterm.branch()
    branch.hear(moment(9))
    assert len(second.longterm.codebook) == len(first.longterm.codebook)


# -- the record that holds the most, and what the question asks beyond it (#311)


def best_brain(**settings):
    return turns_brain(longterm_distinct=0.1, longterm_heads=2, longterm_match=0.5,
                       longterm_best=True, **settings)


def test_best_and_rest_need_distinct_and_name_their_settings():
    b = best_brain(longterm_rest=True)
    assert b.longterm.best and b.longterm.rest
    assert b.longterm.to_dict()["best"] is True and b.longterm.to_dict()["rest"] is True
    assert "best" not in distinct_brain().longterm.to_dict()
    assert b.describe()["genes"].get("longterm_best") is True
    with pytest.raises(ValueError, match="longterm_distinct"):
        turns_brain(longterm_best=True)
    with pytest.raises(ValueError, match="boolean"):
        turns_brain(longterm_distinct=0.1, longterm_best=1)


def test_the_best_read_takes_the_record_of_subject_and_relation():
    b = best_brain()
    b.reset()
    say(b, 0, 6, TURN, 10)   # agent 0, relation 6: 10
    say(b, 0, 7, TURN, 11)   # agent 0, relation 7: 11
    say(b, 1, 6, TURN, 12)   # agent 1, relation 6: 12
    say(b, 2, 6, TURN, 13)   # agent 2, relation 6: 13 (the latest record of relation 6)
    say(b, 0, 6, 9, TURN)    # relation 6 of agent 0, with a word no record holds
    drive = b.stimulus(np.zeros((1, INPUTS)))
    assert b.longterm.read_slots[0, 0] == 0
    assert np.allclose(drive[0, b.connectome.populations["longterm"]], 3.0 * moment(10)[0])
    latest = distinct_brain()  # the latest record above the match: agent 2's
    latest.reset()
    say(latest, 0, 6, TURN, 10, 0, 7, TURN, 11, 1, 6, TURN, 12, 2, 6, TURN, 13, 0, 6, 9, TURN)
    latest.stimulus(np.zeros((1, INPUTS)))
    assert latest.longterm.read_slots[0, 0] != 0


def test_the_best_read_takes_the_latest_telling_of_a_revised_fact():
    b = best_brain()
    b.reset()
    say(b, 0, 6, TURN, 10, 1, 6, TURN, 12, 0, 6, TURN, 11)  # agent 0's fact told again
    say(b, 0, 6, TURN)
    drive = b.stimulus(np.zeros((1, INPUTS)))
    assert b.longterm.read_slots[0, 0] == 2
    assert np.allclose(drive[0, b.connectome.populations["longterm"]], 3.0 * moment(11)[0])


def test_rest_reads_the_second_fact_of_a_chain_and_nothing_for_one_fact():
    b = best_brain(longterm_rest=True)
    b.reset()
    say(b, 0, 6, TURN, 10)   # agent 0, relation 6: 10
    say(b, 1, 6, TURN, 11)   # agent 1, relation 6: 11
    say(b, 10, 7, TURN, 12)  # 10, relation 7: 12
    say(b, 11, 7, TURN, 13)  # 11, relation 7: 13
    say(b, 0, 6, 7, TURN)    # relation 7 of relation 6 of agent 0
    drive = b.stimulus(np.zeros((1, INPUTS)))
    kept = b.longterm
    assert kept.read_slots[0, 0] == 2 and kept.read_slots[0, 1] == 0  # the answer on head 0
    assert np.allclose(drive[0, b.connectome.populations["longterm"]], 3.0 * moment(12)[0])
    assert np.allclose(drive[0, b.connectome.populations["longterm_1"]], 3.0 * moment(10)[0])
    say(b, ())               # the answer's silent moment writes nothing
    say(b, 1, 6, TURN)       # one fact: the first record holds the whole question
    drive = b.stimulus(np.zeros((1, INPUTS)))
    assert kept.read_slots[0, 0] == 1 and kept.read_slots[0, 1] == -1
    assert not drive[0, b.connectome.populations["longterm_1"]].any()


def moment_of(inputs: int, on: int) -> np.ndarray:
    x = np.zeros((1, inputs))
    x[0, on] = 1.0
    return x


def test_the_records_lists_grow_past_a_dense_table_and_read_the_same():
    """Thousands of records over thousands of entries: each read takes the record the dense
    table's arithmetic takes."""
    inputs, turn = 64, 63
    b = cd.Brain.compose(inputs, 4, modules=(16,), seed=0, backend="cpu", message=70,
                         longterm=3000, longterm_turn=turn, longterm_distinct=0.1,
                         longterm_heads=2, longterm_match=0.5, longterm_best=True)
    kept = b.longterm
    rng = np.random.default_rng(0)
    b.reset()
    for _ in range(2500):  # a subject of three channels, a relation, the value
        x = np.zeros((1, inputs))
        x[0, rng.choice(48, 3, replace=False)] = 1.0
        kept.hear(x)
        for on in (48 + int(rng.integers(8)), turn, 56 + int(rng.integers(7))):
            kept.hear(moment_of(inputs, on))
    assert kept.stores[0].count == 2500 and kept.entries > 2000
    values = {kept._entries[np.asarray(kept.message.code(moment_of(inputs, on))[0],
                                       dtype=np.uint8).tobytes()] for on in range(56, 63)}
    sets = np.zeros((2500, kept.entries))
    for slot, held in kept._members[0].items():
        sets[slot, held] = 1.0
    for slot in rng.choice(2500, 20, replace=False):
        cue = np.array([e for e in kept._members[0][int(slot)] if e not in values])
        weight = kept.weights(0) * np.isin(np.arange(kept.entries), cue)
        weight = weight * (weight >= 0.1 * weight.max() - 1e-12)
        held = sets @ weight / weight.sum()
        able = held >= max(0.5, held.max() - 1e-9) - 1e-12
        want = int(np.argmax(np.where(able, kept.stamps[0, :2500], -1.0)))
        assert kept._read_distinct(0, cue) == want


# -- each stream's store through the address of pairs (cadence#310)

PAIRS = {"longterm_pairs": 8, "longterm_expansion": 256, "longterm_winners": 32,
         "longterm_candidates": 8, "longterm_fade": False}


def test_records_read_the_same_through_the_address_of_pairs_as_through_the_scan(tmp_path):
    scanned, paired = brain(longterm=600), brain(longterm=600, **PAIRS)
    assert scanned.longterm.batched and not paired.longterm.batched
    assert paired.longterm.address() == {name[len("longterm_"):]: value
                                         for name, value in PAIRS.items()}
    facts = [(agent, verb, (agent * 3 + verb) % 4) for agent in range(6) for verb in range(4)]
    for b in (scanned, paired):
        for fact in facts:
            tell(b, *fact)
        tell(b, 2, 1, 0)  # a fact told again with another patient revises its record
    store = paired.longterm.stores[0]
    assert store.coarse and store.pairs == 8 and store.count == 24 > store.candidates
    assert not store.fade and scanned.longterm.stores[0].count == 24
    assert paired.longterm.counts == scanned.longterm.counts
    for agent, verb, _ in facts:
        ask(scanned, agent, verb)
        ask(paired, agent, verb)
        np.testing.assert_array_equal(paired.longterm.read_slots, scanned.longterm.read_slots)
    np.testing.assert_array_equal(store.values[:24], scanned.longterm.stores[0].values[:24])
    path = tmp_path / "paired.npz"
    paired.save(path)
    loaded = cd.Brain.load(path)
    assert loaded.longterm.address() == paired.longterm.address()
    np.testing.assert_array_equal(loaded.longterm.stores[0].cells, store.cells)
    for agent, verb, _ in facts[:6]:
        ask(paired, agent, verb)
        ask(loaded, agent, verb)
        np.testing.assert_array_equal(loaded.longterm.read_slots, paired.longterm.read_slots)


def test_the_store_settings_are_named_checked_and_off_by_default():
    assert brain(longterm=16).longterm.address() == {}
    assert brain(longterm=16, longterm_pairs=0, longterm_fade=True).longterm.address() == {}
    with pytest.raises(ValueError, match="at least 2"):
        brain(longterm=16, longterm_pairs=1)
    with pytest.raises(ValueError, match="boolean"):
        brain(longterm=16, longterm_fade=1)
    with pytest.raises(ValueError):
        brain(longterm=16, longterm_winners=0)
    with pytest.raises(ValueError, match="needs long-term records"):
        cd.Brain.compose(INPUTS, 4, seed=0, backend="cpu", longterm_pairs=8)


def test_rest_with_one_head_holds_the_answering_record_alone():
    b = turns_brain(longterm_distinct=0.1, longterm_match=0.5, longterm_best=True,
                    longterm_rest=True)
    assert b.longterm.heads == 1 and "longterm_1" not in b.connectome.populations
    b.reset()
    say(b, 0, 6, TURN, 10, 1, 6, TURN, 11, 10, 7, TURN, 12, 11, 7, TURN, 13)
    say(b, 0, 6, 7, TURN)    # relation 7 of relation 6 of agent 0
    drive = b.stimulus(np.zeros((1, INPUTS)))
    assert b.longterm.read_slots[0, 0] == 2
    assert np.allclose(drive[0, b.connectome.populations["longterm"]], 3.0 * moment(12)[0])
    say(b, ())
    say(b, 1, 6, TURN)       # one fact
    b.stimulus(np.zeros((1, INPUTS)))
    assert b.longterm.read_slots[0, 0] == 1


def test_entries_saved_as_tables_load_as_the_lists_they_were():
    """A file that keeps the records' entries as tables (0.97.1's ``sets``, ``wset``, ``cue``)
    loads into the lists."""
    first = distinct_brain()
    say(first, 0, 6, TURN, 10, 1, 7, TURN, 11, 0, 8)
    kept = first.longterm
    saved = kept.arrays()
    tables = {k: v for k, v in saved.items()
              if k not in ("held", "window_entries", "cue_entries")}
    tables.update(sets=kept.sets, wset=kept.wset, cue=kept.cue)
    second = distinct_brain()
    second.longterm.take(tables, len(kept.stores), kept.counts)
    for name in ("sets", "wset", "cue", "codebook", "stamps"):
        np.testing.assert_array_equal(getattr(second.longterm, name), getattr(kept, name),
                                      err_msg=name)
