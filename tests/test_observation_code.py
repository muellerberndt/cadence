"""Memories key on the observation code: the observation itself, or with ``code=units`` the
brain's own sparse code of it, which ``compose(code=...)`` gives the cortex too."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from anatomy import single_region
from checkpoints import flat, metadata, write

import cadence as cd
from cadence import brain as cadence_brain
from cadence.genome import Genome, Projection, develop
from cadence.regions import Region, motor_cortex

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "observation_code"
# The acts and the array contents below were recorded on the NumPy solver; the compiled dense
# kernel (numba) orders the arithmetic otherwise and gives other bits, so those pins are read
# on the NumPy solver alone (CADENCE_FUSED=0 selects it). The connectome, the parameters and
# the checkpoint's members and metadata keys are read on every backend.
NUMPY_SOLVER = not cadence_brain._FUSED
BYTES_REASON = (
    "acts and array contents were recorded on the NumPy solver; this run uses the compiled "
    "dense kernel (CADENCE_FUSED=0 selects the NumPy loop)"
)
CUE = np.array([[1.0, 0.0, 0.5, 0.0]])
GO = np.array([[0.0, 0.0, 0.0, 1.0]])
FACT = np.array([[1.0, 0.0, 0.0, 1.0]])
NAME = np.array([[1.0, 0.0, 0.0, 0.0]])
STREAM = (CUE, GO, FACT, NAME)
MB = 1024 * 1024


# -- the founders: vector brains, byte-identical to the composition before the code


def checkpoint_digest(path: Path) -> str:
    """SHA-256 over every array of a checkpoint, by name, with the metadata JSON entries
    read back without the library version that wrote them."""
    h = hashlib.sha256()
    with np.load(path, allow_pickle=False) as data:
        for name in sorted(data.files):
            value = data[name]
            h.update(name.encode())
            if name in ("meta", "generic", "brain"):
                meta = json.loads(str(value))
                meta.pop("version", None)
                h.update(json.dumps(meta, sort_keys=True).encode())
                continue
            h.update(str(value.dtype).encode() + str(value.shape).encode())
            h.update(np.ascontiguousarray(value).tobytes())
    return h.hexdigest()


def names_digest(path: Path) -> str:
    """The checkpoint's metadata keys and member names, which no backend changes."""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["brain"]))
        names = json.dumps([sorted(meta), sorted(data.files)])
    return hashlib.sha256(names.encode()).hexdigest()


def parameter_digest(brain: cd.Brain) -> str:
    connectome, graph = brain.connectome, brain.brain
    h = hashlib.sha256()
    for values in (connectome.pre, connectome.post, connectome.count, connectome.sign,
                   graph.efficacy, graph.bias, graph.log_gain):
        h.update(np.ascontiguousarray(np.asarray(values)).tobytes())
    populations = {k: [int(i) for i in v] for k, v in connectome.populations.items()}
    h.update(json.dumps(populations).encode())
    return h.hexdigest()


def stepped(brain: cd.Brain) -> list[int]:
    width = len(brain.sensory_index)
    rng = np.random.default_rng(21)
    acts = []
    for t in range(12):
        x = STREAM[t % 4] if width == 4 else (rng.random((1, width)) < 0.2).astype(float)
        if t == 0:
            action = brain.step(x)
        elif t % 3 == 0:
            action = brain.step(x, reward=[float(t % 2)], teacher=[t % 2])
        else:
            action = brain.step(x, reward=[float(t % 2) - 0.5], done=[t == 7])
        acts.append(int(np.asarray(action).ravel()[0]))
    acts.append(int(brain.act(x, greedy=True)[0]))
    return acts


def lived(brain: cd.Brain) -> list[int]:
    width = len(brain.sensory_index)
    rng = np.random.default_rng(22)
    frames = [STREAM[t % 4] if width == 4 else (rng.random((1, width)) < 0.2).astype(float)
              for t in range(14)]
    acts = []
    for t, x in enumerate(frames):
        reward = None if t == 0 else [float(t % 3 == 0)]
        done = None if t == 0 else [t == 9]
        acts.append(int(np.asarray(brain.live(x, reward=reward, done=done))[0]))
        if t == 5:
            brain.wait(frames[(t + 1) % 14])
    phases = brain.imagine(frames[:3])
    acts.extend(
        int(np.argmax(np.asarray(phase.state.activation)[0, brain.motor_index]))
        for phase in phases
    )
    return acts


# Recorded on the composition before the observation code: each founder's connectome and
# parameters, the acts of a short life, and the format, the member and metadata names
# (``names``) and the contents of every array (``checkpoint``) of the checkpoint it saves.
# The recall memory's checkpoint metadata changed since, so a brain with it has its
# checkpoint contents compared with those of the same life lived again instead.
# Where the library later removed a setting that was inert at its founder, the description
# and checkpoint digests were re-recorded after every other value matched the recording.
# Re-recorded with the unset motor lateral at 0.0 (issue 220) where a founder has at most
# 8 motor neurons in a slot, and at the founder need scale 0.1 (issue 198) where it has arousal.
# Re-recorded at 0.95.2, where a lesson's free phase starts from the stream's activity the act
# settles from: the lives that teach after an act read new checkpoint digests (their efficacies
# move by at most 0.0021) and the image life's twelfth act reads 1 where it read 0.
# Re-recorded at 0.109.0, where the composed actor steps 0.1 and its bias 0.01 (1.0 and 0.05 until
# 0.108.1) and the two phases that score a sampled act run their whole eligibility budget:
# every checkpoint saves the new steps, and the lives that learn from outcomes read new acts
# and efficacies.
# Re-recorded at 0.110.0, whose composed actor steps about the usual and over the energy of its
# credit: under the rule of 0.109.0 (``centred=False, dopamine_cap=1.0`` in ``reward=``) every
# value reads as recorded before.
# The voting founders were re-recorded at 0.110.1, whose vote learns a trust in each of its reads
# (#432): the acts as recorded, the trust in the file; with the trust None, the plain mean of
# 0.110.0, every value reads as recorded before.
FOUNDERS: dict[str, dict] = {
    "stepped": {
        "build": (4, 2, {"modules": (8,), "seed": 3, "recall": False}),
        "life": stepped,
        "parameters": "8d42b245bdc9b36499675f913258d4ca9e532a91ad39a0bda82b666e4a441837",
        "acts": [0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 1],
        "format": "cadence-brain/1",
        "names": "a6ed98291d45f649c6219e13872602f99280ae1a942a27fc4f7cf4e1c548c253",
        "checkpoint": "8586bd8f9716fc2ecebe80b8e8cc2d7614ad1d41d633dc0cdafd4c99caaaf1c4",
    },
    "episodic": {
        "build": (4, 2, {"modules": (8,), "seed": 7, "memory_choice": True, "arousal": True,
                         "recall": False}),
        "life": lived,
        "parameters": "dcbc0983cda21c93c39ec2e5f75b9deebe3af815e53bdd9e9af7befbc7afac53",
        "acts": [1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0],
        "format": "cadence-brain/5",
        "names": "89477160a35b03cc546803666fe8a1809d2f83eec9c053be18012a2f41c19306",
        "checkpoint": "1b36042a812b699179c030ad9bf194fa50f7f180b936116df513cfc2e60b65ec",
    },
    "recalled": {  # recall without the position term of 0.89.0: these records predate it
        "build": (4, 2, {"modules": (8,), "seed": 5, "arousal": True, "recall": True, "recall_founder": True,
                         "recall_position": 0, "history_decays": (0.2, 0.9),
                         "efference_amplitude": 1.0, "memory_choice": True}),
        "life": lived,
        "parameters": "bf4d075047bb0d0713d3ab20312bd17853820de818de29e228b2edaf5bcdd26c",
        "acts": [1, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1],
        "format": "cadence-brain/5",
        "names": "db118bb4f43e210792ce2224b489d0c49aa43152bfb97b5d7c471de7d7b92bbb",
        "checkpoint": None,
    },
    "boundary": {
        # 256 inputs: a key width at which the dense separators are the recommended setting
        # as well; the recall memory keyed on the observation itself
        "build": (256, 3, {"modules": (16,), "seed": 9, "memory_choice": True, "recall": True, "recall_founder": True,
                           "recall_position": 0, "arousal": True}),
        "life": lived,
        "parameters": "2682044117eb96655f6d3e084c547a516c88d0987409bde96cf07d7074f5c49f",
        "acts": [2, 1, 2, 2, 0, 2, 2, 2, 0, 1, 2, 0, 0, 1, 0, 0, 0],
        "format": "cadence-brain/5",
        "names": "e8b63f78226775a5a5444c5b3ea563ad5cf3828b53219781894e82bf98e2b073",
        "checkpoint": None,
    },
    "wide": {
        # 2,000 inputs: wider than the recommended code's 1,024 units, keyed on the
        # observation itself with dense separators, as every width is unless asked
        "build": (2_000, 3, {"modules": (8,), "seed": 13, "memory_choice": True,
                             "arousal": True, "recall": False}),
        "life": lived,
        "parameters": "1eac71c04400948031c90dc1b00bd09f3cc5068037a88e69e6d3af225e0b89ae",
        "acts": [2, 2, 2, 1, 0, 2, 2, 0, 2, 2, 0, 2, 0, 1, 2, 2, 2],
        "format": "cadence-brain/5",
        "names": "89477160a35b03cc546803666fe8a1809d2f83eec9c053be18012a2f41c19306",
        "checkpoint": "137341dca6dc079cd925158d5cc2a4fce6e90e12ce20cd9bc409a2fef2c3626b",
    },
    "image": {
        # the single-region image brain of earlier releases, wired by hand: the hippocampus
        # keyed on the 1,600 pixels
        "build": ((40, 40), 2, {"hidden": 8, "seed": 14}),
        "builder": "single",
        "life": stepped,
        "parameters": "aecb598d8fbf5218c210bd2ad264206e9aae0e706105a6e1255a5c44316abe54",
        "acts": [1, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 0, 1],
        "format": "cadence-brain/1",
        "names": "f2424876cf58da2f2821648e3c9cbf2361ba4bc246a3787fb48e6437f19552f0",
        "checkpoint": "8de7dc45adc893271db9a397374c5b3e40e69d83b2127b36b9f97e88ae3de38d",
    },
}


def make_founder(spec: dict) -> cd.Brain:
    inputs, actions, options = spec["build"]
    if spec.get("builder") == "single":
        return single_region(inputs, actions, **options)
    return cd.Brain.compose(inputs, actions, **{"recall": False, **options})


def founder_record(tmp_path: Path) -> dict[str, dict]:
    """What the founder test checks, as recorded on the parent composition."""
    out = {}
    for name, spec in FOUNDERS.items():
        brain = make_founder(spec)
        parameters = parameter_digest(brain)
        acts = spec["life"](brain)
        path = brain.save(tmp_path / f"{name}.npz")
        out[name] = {
            "parameters": parameters, "acts": acts, "checkpoint": checkpoint_digest(path),
        }
    return out


def founder(spec: dict) -> tuple[cd.Brain, int]:
    return make_founder(spec), int(np.prod(spec["build"][0]))


@pytest.mark.parametrize("name", sorted(FOUNDERS))
def test_a_vector_or_image_brain_is_the_composition_before_the_observation_code(tmp_path, name):
    """On every backend: the connectome and parameters, what the brain keys on, and the
    checkpoint's format, members and metadata keys after the life."""
    spec = FOUNDERS[name]
    brain, inputs = founder(spec)
    options = spec["build"][2]
    assert brain.sparse_code is None and brain.code_width == brain.inputs == inputs
    assert not brain.coded_cortex
    np.testing.assert_array_equal(brain.hippocampus.pre, brain.sensory_index)
    x = (np.random.default_rng(1).random((2, inputs)) < 0.3).astype(float)
    np.testing.assert_array_equal(brain.observation_code(x), x)
    assert parameter_digest(brain) == spec["parameters"]
    spec["life"](brain)
    path = brain.save(tmp_path / "founder.npz")
    assert names_digest(path) == spec["names"]
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["brain"]))
        assert not any(name.startswith("code/") for name in data.files)
    assert meta["format"] == spec["format"] and "code" not in meta
    described = brain.describe()["layout"]["code"]
    assert described == {
        "kind": "observation", "inputs": inputs, "width": inputs, "units": 0, "fan_in": 0,
        "winners": 0, "cortex": "observation",
        "separator": "dense" if options.get("memory_choice") else None,
    }
    assert brain.hippocampus.separator is None or brain.hippocampus.separator.fan_in == 0


@pytest.mark.skipif(not NUMPY_SOLVER, reason=BYTES_REASON)
@pytest.mark.parametrize("name", sorted(FOUNDERS))
def test_the_founders_acts_and_checkpoint_bytes_are_the_recorded_ones(tmp_path, name):
    spec = FOUNDERS[name]
    brain, _ = founder(spec)
    assert spec["life"](brain) == spec["acts"]
    if spec["checkpoint"] is not None:
        assert checkpoint_digest(brain.save(tmp_path / "founder.npz")) == spec["checkpoint"]


def test_the_saved_recall_brain_loads_continues_and_saves_the_same(tmp_path):
    """The fixture, the recall founder after its life saved by 0.94.0: it loads, and saved
    again it reloads and saves the same; it continues, and the continued life's checkpoint
    reloads and saves the same; on the NumPy solver the continuation is the recorded one and
    the same life lived again saves the recorded checkpoint. Until 0.108 that was what the
    loaded fixture saves; since 0.109.0 the phases that score a sampled act run their whole
    budget, the life's acts are the fixture's and its efficacies others."""
    fixture = FIXTURES / "recalled.npz"
    provenance = json.loads((FIXTURES / "provenance.json").read_text())
    brain = cd.Brain.load(fixture)
    assert brain.sparse_code is None and brain.recall is not None and brain.memory_choice
    again = brain.save(tmp_path / "again.npz")
    assert checkpoint_digest(cd.Brain.load(again).save(tmp_path / "twice.npz")) == (
        checkpoint_digest(again)
    )
    acts = [int(np.asarray(brain.live(STREAM[(t + 1) % 4], reward=[float(t % 2)]))[0])
            for t in range(6)]
    continued = brain.save(tmp_path / "continued.npz")
    assert checkpoint_digest(cd.Brain.load(continued).save(tmp_path / "reloaded.npz")) == (
        checkpoint_digest(continued)
    )
    if NUMPY_SOLVER:
        assert acts == provenance["continuation"]["recalled"]["acts"]
        inputs, actions, options = FOUNDERS["recalled"]["build"]
        # the fixture's genes: its life began under 0.84.3, whose need scale of zero is the
        # expert route's value since the constant of 0.93.0 (the founder's arousal law otherwise),
        # and its actor took the plain step of 0.109.0 and earlier at 1.0 and 0.05, the composed
        # steps until 0.108.1
        founder = cd.Brain.compose(inputs, actions, **{"recall": False, **options}).arousal.config
        relived = cd.Brain.compose(
            inputs, actions, **{"recall": False, **{**options, "arousal": replace(founder, need_scale=0.0)}},
            reward=cd.ActorCriticConfig(
                gamma=0.9, lam=0.8, eta=1.0, eta_bias=0.05, eta_critic=0.3, dopamine_cap=1.0,
                eligibility_steps=12, centred=False,
            ),
        )
        relived.memories["episodic"].trust = None  # and its vote the plain mean of 0.110.0 and earlier
        FOUNDERS["recalled"]["life"](relived)
        assert checkpoint_digest(relived.save(tmp_path / "relived.npz")) == (
            "8c0ce56a4110ecf48537a5126da9e4d7ff707a8f447191fd4546ce00f8863666"
        )
    with np.load(fixture, allow_pickle=False) as data:
        meta = metadata(data)
    assert "seed" not in meta["recall"] and "address_prior" not in meta["recall"]
    meta["recall"]["address_prior"] = 1.0  # a retired gene is refused
    with np.load(fixture, allow_pickle=False) as data:
        arrays = flat({name: data[name].copy() for name in data.files})
    arrays["generic"] = np.array(json.dumps(meta))
    write(tmp_path / "prior.npz", arrays)
    with pytest.raises(ValueError, match="invalid saved recall ports"):
        cd.Brain.load(tmp_path / "prior.npz")


# -- the brain's sparse code


def frames(width: int, rows: int, seed: int, density: float = 0.05) -> np.ndarray:
    return (np.random.default_rng(seed).random((rows, width)) < density).astype(float)


def test_the_code_and_the_sparse_separation_are_opt_in():
    def keyed(inputs, **options):
        brain = cd.Brain.compose(inputs, 2, modules=(8,), memory_choice=True, recall=True, recall_founder=True,
                                 **options)
        described = brain.describe()["layout"]["code"]
        return (described["kind"], described["width"], described["cortex"],
                described["separator"], brain.hippocampus.separator is not None
                and brain.hippocampus.separator.fan_in, len(brain.connectome.populations["recall"]))

    # the founder at every width: the observation itself, dense separators
    assert keyed(256) == ("observation", 256, "observation", "dense", 0, 256)
    assert keyed(1025) == ("observation", 1025, "observation", "dense", 0, 1025)
    assert keyed(1025, code=0) == ("observation", 1025, "observation", "dense", 0, 1025)
    # the recommended setting above 1,024 inputs
    assert keyed(1025, code=1024) == ("code", 1024, "code", None, False, 1024)
    assert keyed(300, code=64) == ("code", 64, "code", None, False, 64)
    assert cd.Genome.observation_width(12_824) == 12_824
    assert cd.Genome.observation_width(300) == 300 and cd.Genome.observation_width(300, 64) == 64
    assert cd.Genome.observation_width((40, 40)) == 1600 and cd.Genome.observation_width((8, 8), 256) == 256
    with pytest.raises(ValueError, match="reads observations of at least 32 values"):
        cd.Brain.compose(20, 2, modules=(8,), code=16, recall=False)
    with pytest.raises(ValueError, match="at least 24 units"):
        cd.Brain.compose(300, 2, modules=(8,), code=16, recall=False)
    with pytest.raises(ValueError, match="code must be an integer"):
        cd.Brain.compose(300, 2, modules=(8,), code=1.5, recall=False)
    with pytest.raises(ValueError, match="construction setting"):
        cd.Brain.compose(300, 2, modules=(8,), recall=False).retune(code=64)


def test_the_code_is_a_sparse_unit_length_code_fixed_by_the_seed():
    brain = cd.Brain.compose(12_824, 3, modules=(8,), seed=4, episodic=False, recall=False,
                             code=1024)
    code = brain.sparse_code
    assert isinstance(code, cd.PatternSeparator)
    # one unit in ten active, at least 24: 102 of 1,024; each unit reads 51 channels, as many
    # as it takes 1,024 units to read the ON and the OFF channel of every input twice
    assert (code.inputs, code.expansion, code.winners, code.fan_in) == (12_824, 1024, 102, 51)
    assert code.cover == 2 and (code.weight > 0).all() and code.channels == 2 * 12_824
    assert code.index.max() < code.channels
    assert np.bincount(code.index.ravel(), minlength=code.channels).min() >= 2
    assert cd.Brain.compose(300, 2, modules=(8,), code=128, recall=False).sparse_code.winners == 24
    assert cd.Brain.compose(300, 2, modules=(8,), code=240, recall=False).sparse_code.winners == 24
    assert cd.Brain.compose(300, 2, modules=(8,), code=250, recall=False).sparse_code.winners == 25
    assert code.index.shape == code.weight.shape == (1024, 51) and code.projection is None
    x = frames(12_824, 5, 1)
    coded = brain.observation_code(x)
    assert coded.shape == (5, 1024)
    np.testing.assert_allclose(np.linalg.norm(coded, axis=1), 1.0)
    assert ((coded > 0).sum(axis=1) <= 102).all() and (coded >= 0).all()
    np.testing.assert_array_equal(coded, brain.observation_code(x))  # fixed
    twin = cd.Brain.compose(12_824, 3, modules=(8,), seed=4, episodic=False, recall=False,
                            code=1024)
    np.testing.assert_array_equal(twin.sparse_code.index, code.index)
    other = cd.Brain.compose(12_824, 3, modules=(8,), seed=5, episodic=False, recall=False,
                             code=1024)
    assert not np.array_equal(other.sparse_code.index, code.index)
    assert not brain.observation_code(np.zeros((1, 12_824))).any()  # nothing to code
    # observations that share most of their values share most of their code
    shared = x[:1].copy()
    shared[0, :1000] = 0.0
    apart = frames(12_824, 1, 9)
    assert coded[0] @ brain.observation_code(shared)[0] > 0.5 > coded[0] @ brain.observation_code(apart)[0]


def test_every_input_reaches_the_code_in_both_signs_and_no_two_code_alike():
    """The code reads every input through an ON and an OFF channel, and every channel: each
    is dealt two code units before the units' fan-ins are filled at random, and the weights
    are positive, so a single input of either sign drives the readers of its channel and
    reaches the code. At 12,824 inputs and 1,024 units (seed 1) no one-hot input of either
    sign codes to zero and no two of the 25,648 code alike; 1,169 of them read the same units
    as another and are told apart by the weights alone. The episodic separator's independent
    signed draw over the inputs is unchanged, byte for byte."""
    brain = cd.Brain.compose(12_824, 2, modules=(8,), code=1024, seed=1, episodic=False, recall=False)
    code = brain.sparse_code
    assert code.channels == 25_648
    assert np.bincount(code.index.ravel(), minlength=code.channels).min() >= 2
    zero, codes, units = {1.0: 0, -1.0: 0}, set(), {}
    for start in range(0, 12_824, 256):
        rows = np.arange(start, min(start + 256, 12_824))
        x = np.zeros((len(rows), 12_824))
        x[np.arange(len(rows)), rows] = 1.0
        for sign in (1.0, -1.0):
            for row in brain.observation_code(sign * x):
                active = np.flatnonzero(row)
                if not len(active):
                    zero[sign] += 1
                    continue
                codes.add((active.tobytes(), row[active].tobytes()))
                units[active.tobytes()] = units.get(active.tobytes(), 0) + 1
    assert zero == {1.0: 0, -1.0: 0}
    assert len(codes) == 25_648  # every one-hot input of either sign has a code of its own
    assert sum(n for n in units.values() if n > 1) <= 1_400  # 1,169 read the same units
    # a narrow code reads more channels per unit, as many as two readers per channel take
    narrow = cd.Brain.compose(12_824, 2, modules=(8,), code=128, seed=1, episodic=False, recall=False)
    assert narrow.sparse_code.fan_in == 401  # ceil(2 * 2 * 12,824 / 128)
    assert np.bincount(narrow.sparse_code.index.ravel(), minlength=25_648).min() >= 2
    founder = cd.PatternSeparator(12_824, 1024, 24, seed=1, fan_in=32)
    assert founder.cover == 0 and (founder.weight < 0).any() and "cover" not in founder.to_dict()
    assert founder.channels == 12_824
    # the independent draw: each unit's inputs in order, then the signed weights
    rng = np.random.default_rng(1)
    drawn = np.stack([rng.choice(12_824, 32, replace=False) for _ in range(1024)])
    np.testing.assert_array_equal(founder.index, np.sort(drawn, axis=1))
    np.testing.assert_array_equal(founder.weight, rng.standard_normal((1024, 32)) / np.sqrt(32))
    assert code.to_dict()["cover"] == 2


def test_a_negative_input_reaches_the_code_and_a_mixed_sign_one_codes_otherwise():
    """At 256 inputs and 128 units every one-hot input of either sign reaches the code, each
    with a code of its own (12,824 inputs: the test above), and at both sizes ``e_0 - e_j``
    codes otherwise than ``e_0``: the negative half of a signed observation reaches the code."""
    brain = cd.Brain.compose(256, 2, modules=(8,), code=128, seed=1, episodic=False, recall=False)
    code = brain.sparse_code
    assert (code.channels, code.fan_in) == (512, 32)
    assert np.bincount(code.index.ravel(), minlength=code.channels).min() >= 2
    one_hot = np.eye(256)
    positive, negative = brain.observation_code(one_hot), brain.observation_code(-one_hot)
    assert positive.any(axis=1).all() and negative.any(axis=1).all()
    assert len({row.tobytes() for row in np.concatenate([positive, negative])}) == 512
    for inputs, units in ((256, 128), (12_824, 1024)):
        brain = cd.Brain.compose(inputs, 2, modules=(8,), code=units, seed=1, episodic=False, recall=False)
        j = np.arange(1, min(inputs, 2049))
        alone = np.zeros((1, inputs))
        alone[0, 0] = 1.0
        mixed = np.repeat(alone, len(j), axis=0)
        mixed[np.arange(len(j)), j] = -1.0
        same = (brain.observation_code(mixed) == brain.observation_code(alone)).all(axis=1)
        assert not same.any()


def test_a_nonnegative_observation_leaves_the_off_channels_silent():
    """A nonnegative observation's code is the code of its ON part beside an all-zero OFF
    part, and the readers of the OFF channels add nothing to it; a signed observation drives
    them."""
    brain = cd.Brain.compose(300, 2, modules=(8,), code=128, seed=2, episodic=False, recall=False)
    code = brain.sparse_code
    rng = np.random.default_rng(5)
    x = rng.random((6, 300)) * (rng.random((6, 300)) < 0.2)  # nonnegative intensities
    # the code by hand: the ON channels and an all-zero OFF part, the winners, unit length
    channels = np.concatenate([x, np.zeros_like(x)], axis=1)
    drive = np.einsum("bek,ek->be", channels[:, code.index], code.weight)
    keep = np.argsort(-drive, axis=1)[:, : code.winners]
    expected = np.zeros_like(drive)
    np.put_along_axis(expected, keep, np.take_along_axis(drive, keep, axis=1), axis=1)
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(brain.observation_code(x), expected, rtol=1e-12, atol=1e-15)
    silent = cd.PatternSeparator(**code.to_dict())
    silent.index = code.index
    silent.weight = np.where(code.index >= code.inputs, 0.0, code.weight)  # no OFF readers
    np.testing.assert_array_equal(silent.code(x), code.code(x))
    signed = x - (rng.random((6, 300)) < 0.2)
    assert (signed < 0).any(axis=1).all()
    assert not (silent.code(signed) == code.code(signed)).all(axis=1).any()


def test_a_covering_separator_needs_room_for_its_readers():
    separator = cd.PatternSeparator(20, 24, 24, seed=2, fan_in=4, cover=2)
    assert separator.channels == 40 and separator.index.max() < 40
    assert np.bincount(separator.index.ravel(), minlength=40).min() >= 2
    assert all(len(np.unique(row)) == 4 for row in separator.index)
    np.testing.assert_array_equal(
        separator.index, cd.PatternSeparator(20, 24, 24, seed=2, fan_in=4, cover=2).index
    )
    # every place taken by a reader: 2 * 2 * 24 = 24 * 4
    exact = cd.PatternSeparator(24, 24, 24, seed=5, fan_in=4, cover=2)
    np.testing.assert_array_equal(np.bincount(exact.index.ravel(), minlength=48), 2)
    # a fan-in beyond the inputs and within the channels
    assert cd.PatternSeparator(20, 24, 24, seed=2, fan_in=30, cover=2).index.max() < 40
    with pytest.raises(ValueError, match="fan_in must not exceed the inputs"):
        cd.PatternSeparator(20, 24, 24, seed=2, fan_in=30)
    with pytest.raises(ValueError, match="fan_in must not exceed the channels"):
        cd.PatternSeparator(20, 24, 24, seed=2, fan_in=41, cover=2)
    for options in ({"fan_in": 0, "cover": 2}, {"fan_in": 4, "cover": 25},
                    {"fan_in": 2, "cover": 3}, {"fan_in": 4, "cover": -1}):
        with pytest.raises(ValueError):
            cd.PatternSeparator(20, 24, 24, seed=2, **options)


def test_compose_can_make_the_sensory_region_the_code():
    raw = cd.Brain.compose(12_824, 3, modules=(64,), seed=1, episodic=False, recall=False)
    coded = cd.Brain.compose(12_824, 3, modules=(64,), seed=1, episodic=False, recall=False,
                             code=1024)
    assert raw.inputs == coded.inputs == 12_824
    assert len(raw.sensory_index) == 12_824 and len(coded.sensory_index) == 1024
    assert raw.sparse_code is None and not raw.coded_cortex  # the founder keys on the observation
    assert coded.coded_cortex and coded.describe()["layout"]["code"]["cortex"] == "code"

    def sensory_synapses(brain):
        pre = np.asarray(brain.connectome.pre)
        return int(np.isin(pre, brain.sensory_index).sum())

    assert sensory_synapses(raw) == 12_824 * 64 and sensory_synapses(coded) == 1024 * 64
    x = frames(12_824, 2, 2)
    drive = coded.stimulus(x, memory=False)
    np.testing.assert_array_equal(
        drive[:, coded.sensory_index],
        coded.observation_code(x) * coded.brain.neuron_model.stimulus_amplitude,
    )
    np.testing.assert_array_equal(
        raw.stimulus(x, memory=False)[:, raw.sensory_index],
        x * raw.brain.neuron_model.stimulus_amplitude,
    )
    assert coded.act(x, greedy=True).shape == (2,)
    assert coded.describe()["layout"]["inputs"] == 12_824
    assert coded.describe()["layout"]["composition"]["code"] == 1024
    assert "code" not in raw.describe()["layout"]["composition"]
    with pytest.raises(ValueError, match="need 12824 values"):
        coded.act(np.zeros((1, 1024)))
    heard = cd.Brain.compose(12_824, 3, modules=(8,), seed=1, code=256, history_decays=(0.5,),
                             arousal=True, recall=True, recall_founder=True)
    assert len(heard.connectome.populations["history"]) == 256  # the code as heard
    heard.live(x[:1])
    heard.wait(x[1:])
    heard.live(x[1:], reward=[1.0])
    first, second = heard.observation_code(x[:1]), heard.observation_code(x[1:])
    # heard three times at decay 0.5: the first code once, the second twice
    np.testing.assert_allclose(heard.history.trace, 0.125 * first + 0.75 * second)
    assert len(heard.imagine([x[:1], x[1:]])) == 2
    image = cd.Brain.compose((40, 40), 2, modules=(8,), features=1, seed=1, code=256, recall=False)
    assert len(image.sensory_index) == 1600 and image.code_width == 256 and not image.coded_cortex
    # a custom anatomy: the memories on the code, the cortex on the observation
    custom = cd.Brain(anatomy(3_230, 16, None), code=1024)
    assert custom.sparse_code is not None and not custom.coded_cortex and custom.code_width == 1024


def test_the_memories_key_on_the_code_as_it_is():
    brain = cd.Brain.compose(2_000, 3, modules=(8,), seed=3, memory_choice=True, recall=True, recall_founder=True,
                             code=1024)
    assert brain.code_width == 1024
    np.testing.assert_array_equal(brain.hippocampus.pre, np.arange(1024))
    np.testing.assert_array_equal(brain.context_memory.pre, np.arange(1024 + 3))
    for memory in (brain.hippocampus, brain.context_memory):
        assert memory.separator is None and memory.strength.shape[1] == len(memory.pre)
    assert brain.coded_cortex and brain.recall.inputs == 0  # the sensory range is the code
    assert brain.recall.key_width == 1024 and "inputs" not in brain.describe()["memories"].get("recall")
    x = frames(2_000, 1, 4, density=0.1)
    code = brain.observation_code(x)
    key = brain.memories["episodic"].key(code)
    assert key.shape == (1, 1027)
    np.testing.assert_array_equal(key[0, :1024], 0.5 * code[0])
    brain.step(x, teacher=[1])  # shown once, under the code
    assert brain.memories["episodic"].context.shape == (1, 1027) and brain.memories["episodic"].paths[0][-1][2].shape == (1024,)
    assert brain.recall.keys.shape == (1, 1, 1024)
    np.testing.assert_array_equal(brain.recall.keys[0, 0], code[0])
    alike = x.copy()
    alike[0, :100] = 0.0
    votes = brain.memories["episodic"].vote(brain.observation_code(alike), brain.memories["episodic"].key(brain.observation_code(alike)))
    assert votes[0, 1] > 0 and votes[0, 1] > votes[0, 0]  # found again under an observation alike
    brain.step(x, reward=[1.0])
    assert brain.hippocampus.writes >= 1
    # the hippocampus of earlier releases reads the code into the drive
    earlier = cd.Brain.compose(2_000, 3, modules=(8,), seed=3, recall=True, recall_founder=True, code=1024)
    earlier.step(x)
    earlier.step(x, reward=[1.0])
    assert earlier.hippocampus.strength.shape == (1, 1024, 3)
    read = earlier.stimulus(x)[0, earlier.motor_index]
    silent = earlier.stimulus(x, memory=False)[0, earlier.motor_index]
    assert np.abs(read - silent).max() > 0


def anatomy(sensory: int, association: int, recall_width: int | None) -> cd.Connectome:
    """A custom anatomy: a plain sensory region, an association region, three actions and,
    if sized, recall and next regions."""
    regions = [Region("sensory", sensory), Region("association", association), motor_cortex(3)]
    projections = [Projection("sensory", "association", reciprocal=False),
                   Projection("association", "motor")]
    if recall_width is not None:
        regions.extend(Region(name, recall_width) for name in ("recall", "next"))
        projections.extend(
            Projection(name, "association", reciprocal=False) for name in ("recall", "next")
        )
    return develop(Genome(tuple(regions), tuple(projections)), seed=4)


def test_a_custom_anatomy_takes_the_code_and_keeps_recall_off_unless_asked(tmp_path):
    plain = cd.Brain(anatomy(3_230, 16, None))
    assert plain.recall is None and plain.sparse_code is None and plain.code_width == 3_230
    assert not plain.coded_cortex and plain.inputs == 3_230
    # the memories' code with the cortex on the observation: the regions sized by the code
    assert cd.Genome.observation_width(3_230, 1024) == 1024
    brain = cd.Brain(anatomy(3_230, 16, 1024), code=1024, recall=True, recall_founder=True, memory_choice=True,
                     memory_context=0.5, arousal=True)
    x = frames(3_230, 1, 5, density=0.1)
    brain.live(x)
    brain.live(x, reward=[1.0])
    assert brain.recall.keys.shape == (1, 2, 1024) and brain.hippocampus.writes == 1
    path = brain.save(tmp_path / "anatomy.npz")
    twin = cd.Brain.load(path)
    assert twin.describe() == brain.describe()
    np.testing.assert_array_equal(twin.live(x, reward=[0.0]), brain.live(x, reward=[0.0]))
    # the sensory region as the code: the observation width named beside it
    coded = cd.Brain(anatomy(256, 16, 256), inputs=3_230, code=256, recall=True, recall_founder=True)
    assert coded.coded_cortex and coded.inputs == 3_230 and coded.recall.value_width == 256
    assert coded.act(x, greedy=True).shape == (1,)
    assert coded.recall.inputs == 0  # the sensory range is the code
    with pytest.raises(ValueError, match="with inputs the sensory region is the code"):
        cd.Brain(anatomy(256, 16, None), inputs=3_230, code=128)
    with pytest.raises(ValueError, match="with inputs the sensory region is the code"):
        cd.Brain(anatomy(256, 16, None), inputs=3_230)  # no code: the region is not one
    with pytest.raises(ValueError, match=r"one neuron per event coordinate \(1024\)"):
        cd.Brain(anatomy(3_230, 16, 512), code=1024, recall=True, recall_founder=True)
    with pytest.raises(ValueError, match="inputs must be an integer of at least 1"):
        cd.Brain(anatomy(256, 16, None), inputs=0, code=256)


def test_storage_at_camera_width_stays_small():
    def storage(brain: cd.Brain) -> dict[str, float]:
        separators = sum(
            0 if memory.separator is None
            else sum(value.nbytes for value in memory.separator.arrays().values())
            for memory in (brain.hippocampus, brain.context_memory)
        )
        recall = brain.recall
        address = sum(a.nbytes for a in recall.head_map(0))
        tables = brain.sparse_code.index.nbytes + brain.sparse_code.weight.nbytes
        return {"separators": separators / MB, "address": address / MB, "tables": tables / MB}

    camera = cd.Brain.compose(12_824, 3, modules=(64,), seed=1, memory_choice=True, code=1024,
                              recall=True, recall_founder=True)
    assert camera.inputs == 12_824 and camera.code_width == 1024 and camera.coded_cortex
    sizes = storage(camera)
    assert sizes["separators"] == 0 and sizes["address"] < 9 and sizes["tables"] < 0.85
    assert sum(sizes.values()) < 20
    # the sensory synapses of the coded cortex against the observation's
    pre = np.asarray(camera.connectome.pre)
    assert np.isin(pre, camera.sensory_index).sum() == 1024 * 64
    # on the observation itself the separators alone would be 12,824 x 1,024 floats
    assert 12_824 * 1024 * 8 / MB > 100


def test_a_coded_checkpoint_carries_its_code_and_a_mismatch_is_refused(tmp_path):
    brain = cd.Brain.compose(2_000, 3, modules=(8,), seed=3, memory_choice=True, arousal=True,
                             recall=True, recall_founder=True, code=1024)
    x = [frames(2_000, 1, seed, density=0.1) for seed in range(3)]
    for t in range(6):
        brain.live(x[t % 3], reward=None if t == 0 else [float(t % 2)])
    path = brain.save(tmp_path / "coded.npz")
    with np.load(path, allow_pickle=False) as data:
        arrays = flat({name: data[name].copy() for name in data.files})
    meta = metadata(arrays)
    assert meta["format"] == "cadence-brain/5" and meta["features"] == ["memory_trust"]
    assert meta["code"] == {**brain.sparse_code.to_dict(), "cortex": True}
    assert arrays["code/index"].shape == arrays["code/weight"].shape == (1024, 32)
    assert meta["hippocampus"]["pre"] == 1024 and meta["episodic"]["context_memory"]["pre"] == 1027
    assert arrays["episode/path/observations"].shape[2] == 1024
    twin = cd.Brain.load(path)
    assert twin.describe() == brain.describe()
    np.testing.assert_array_equal(twin.sparse_code.index, brain.sparse_code.index)
    np.testing.assert_array_equal(twin.sparse_code.weight, brain.sparse_code.weight)
    for t in range(4):
        np.testing.assert_array_equal(
            brain.live(x[t % 3], reward=[0.5]), twin.live(x[t % 3], reward=[0.5])
        )
    coded = cd.Brain.compose(2_000, 3, modules=(8,), seed=3, code=256, arousal=True,
                             recall=True, recall_founder=True)
    coded.live(x[0])
    coded.live(x[1], reward=[1.0])
    with np.load(coded.save(tmp_path / "cortex.npz"), allow_pickle=False) as data:
        cortex_meta = metadata(data)
    assert cortex_meta["code"]["cortex"] is True and cortex_meta["composition"]["code"] == 256
    cortex_twin = cd.Brain.load(tmp_path / "cortex.npz")
    assert cortex_twin.coded_cortex and cortex_twin.inputs == 2_000
    np.testing.assert_array_equal(cortex_twin.live(x[2], reward=[0.0]), coded.live(x[2], reward=[0.0]))

    def tampered(name: str, mutate) -> Path:
        copy = {k: v.copy() for k, v in arrays.items()}
        meta = metadata(copy)
        mutate(meta, copy)
        copy["generic"] = np.array(json.dumps(meta))
        write(tmp_path / f"{name}.npz", copy)
        return tmp_path / f"{name}.npz"

    def no_code(meta, _):
        del meta["code"]

    def unknown_field(meta, _):
        meta["code"]["channels"] = 4_000

    def other_coordinates(meta, copy):  # place records keyed on other coordinates of the code
        copy["episodic/pre"] = np.roll(copy["episodic/pre"], 1)

    def beyond_the_code(meta, copy):  # and on coordinates the code does not have
        copy["episodic/pre"] = copy["episodic/pre"] + 1

    def other_fan_in(meta, _):
        meta["code"]["fan_in"] = 16

    def other_winners(meta, _):
        meta["code"]["winners"] = 24

    def other_width(meta, _):
        meta["code"]["inputs"] = 2_001

    def cortex_flag(meta, _):
        meta["code"]["cortex"] = False

    def odd_table(meta, copy):  # past the 4,000 channels, an ON and an OFF per input
        copy["code/index"][0, 0] = 4_000

    def inputs_alone(meta, copy):  # positive weights on the inputs, no OFF channel read
        rng = np.random.default_rng(1)
        copy["code/index"] = np.sort(
            np.stack([rng.choice(2_000, 32, replace=False) for _ in range(1024)]), axis=1
        )

    def nonpositive_weight(meta, copy):
        copy["code/weight"][0, 0] = 0.0

    def repeated_table(meta, copy):
        copy["code/index"][0, 1] = copy["code/index"][0, 0]

    def no_table(meta, copy):
        del copy["code/weight"]

    def fewer_units(meta, copy):  # a narrower code than the records were keyed on
        meta["code"]["expansion"], meta["code"]["winners"] = 512, 51
        copy["code/index"] = copy["code/index"][:512]
        copy["code/weight"] = copy["code/weight"][:512]

    for name, mutate, message in (
        ("no_code", no_code, "code"),
        ("unknown_field", unknown_field, "invalid saved code metadata"),
        ("other_fan_in", other_fan_in, "32 channels per unit, and keeps one unit in 10"),
        ("other_winners", other_winners, "32 channels per unit, and keeps one unit in 10"),
        # the tables read 4,000 of the 4,002 channels of 2,001 inputs
        ("other_width", other_width, "reads every channel of the observation"),
        ("inputs_alone", inputs_alone, "reads every channel of the observation"),
        ("nonpositive_weight", nonpositive_weight, "with 2 units at least, its weights positive"),
        ("cortex_flag", cortex_flag, "reads observations of 2000 values where the sensory "
                                     "region has 1024"),
        ("odd_table", odd_table, "reads distinct channels of the observation"),
        ("repeated_table", repeated_table, "reads distinct channels of the observation"),
        ("no_table", no_table, "missing saved code table"),
        ("fewer_units", fewer_units, "sensory region of 1024 neurons is not the saved code of "
                                     "512 units"),
        ("other_coordinates", other_coordinates, "keyed on other coordinates than the brain's "
                                                 "1024: a coded brain numbers them from zero"),
        ("beyond_the_code", beyond_the_code, "saved memory keys exceed their 1024 coordinates"),
    ):
        with pytest.raises(ValueError, match=message):
            cd.Brain.load(tampered(name, mutate))


def wider_than_the_graph(**options) -> cd.Brain:
    """A custom anatomy whose code is wider than its whole graph: 32 sensory, 8 association
    and 2 motor neurons and a code of 128 units, with the default episodic memory. (A recall
    memory's regions hold one neuron per code unit, so a graph with one is never narrower
    than its code.)"""
    regions = [Region("sensory", 32), Region("association", 8), Region("motor", 2)]
    projections = [Projection("sensory", "association", reciprocal=False),
                   Projection("association", "motor")]
    connectome = develop(Genome(tuple(regions), tuple(projections)), seed=3)
    return cd.Brain(connectome, code=128, seed=3, **options)


@pytest.mark.parametrize(
    "variant",
    [{}, {"memory_choice": True, "memory_context": 0.5, "arousal": True}],
    ids=["episodic", "context"],
)
def test_a_code_wider_than_the_graph_saves_and_continues_from_a_pending_action(
    tmp_path, variant
):
    """A memory keyed on the code numbers its key coordinates from zero, so a code wider than
    the graph keys on coordinates beyond the last neuron: the loader checks the keys against
    the code and the outputs against the graph. The brain saves with an action awaiting its
    outcome, loads, and continues and saves as the brain it was."""
    brain = wider_than_the_graph(**variant)
    assert brain.code_width == 128 > brain.connectome.n
    np.testing.assert_array_equal(brain.hippocampus.pre, np.arange(128))
    x = frames(32, 6, 8, density=0.3)
    brain.step(x[:1])
    for t in (1, 2, 3):
        brain.step(x[t:t + 1], reward=[float(t % 2)])
    assert brain.basal_ganglia._pending is not None  # the last action awaits its outcome
    path = brain.save(tmp_path / "wide.npz")
    twin = cd.Brain.load(path)
    assert twin.describe() == brain.describe()
    np.testing.assert_array_equal(twin.hippocampus.pre, brain.hippocampus.pre)
    np.testing.assert_array_equal(twin.hippocampus.strength, brain.hippocampus.strength)
    if brain.context_memory is not None:
        np.testing.assert_array_equal(twin.context_memory.pre, np.arange(128 + 2))
    for t in (4, 5):
        np.testing.assert_array_equal(
            brain.step(x[t:t + 1], reward=[float(t % 2)]),
            twin.step(x[t:t + 1], reward=[float(t % 2)]),
        )
    assert checkpoint_digest(brain.save(tmp_path / "later.npz")) == checkpoint_digest(
        twin.save(tmp_path / "twin.npz")
    )


def test_the_loader_bounds_the_keys_by_the_code_and_the_outputs_by_the_graph(tmp_path):
    brain = wider_than_the_graph(memory_choice=True, memory_context=0.5)
    brain.step(frames(32, 1, 9, density=0.3))
    path = brain.save(tmp_path / "wide.npz")
    with np.load(path, allow_pickle=False) as data:
        arrays = flat({name: data[name].copy() for name in data.files})
    n = brain.connectome.n

    def refused(name, mutate, message):
        copy = {k: v.copy() for k, v in arrays.items()}
        mutate(copy)
        write(tmp_path / f"{name}.npz", copy)
        with pytest.raises(ValueError, match=message):
            cd.Brain.load(tmp_path / f"{name}.npz")

    def beyond_the_code(copy):
        copy["episodic/pre"][-1] = 128

    def beyond_the_graph(copy):
        copy["episodic/post"][0] = n

    def context_beyond_its_code(copy):
        copy["temporal/pre"][-1] = 130

    def context_on_other_coordinates(copy):
        copy["temporal/pre"] = copy["temporal/pre"][::-1].copy()

    refused("code", beyond_the_code, "keys exceed their 128 coordinates")
    refused("graph", beyond_the_graph, "outputs exceed the connectome")
    refused("context", context_beyond_its_code, "keys exceed their 130 coordinates")
    refused("order", context_on_other_coordinates, "context records are keyed on other")


def parsed(path: Path) -> tuple[dict, dict]:
    """A checkpoint's metadata entries, parsed, and its other arrays by name."""
    with np.load(path, allow_pickle=False) as data:
        arrays = flat({name: data[name].copy() for name in data.files})
    meta = {name: json.loads(str(arrays.pop(name))) for name in ("generic", "meta")
            if name in arrays}
    return meta, arrays


def assert_same_saved(first: Path, second: Path) -> None:
    (meta, arrays), (again, arrays_again) = parsed(first), parsed(second)
    assert meta == again
    assert set(arrays) == set(arrays_again)
    for name, value in arrays.items():
        np.testing.assert_array_equal(arrays_again[name], value, err_msg=name)


def test_a_coded_round_trip_keeps_the_codes_seed_and_every_saved_setting(tmp_path):
    """Loading installs the saved code with its whole specification: a code drawn from a
    seed other than the default saves, loads and saves again with the same parsed metadata
    and the same arrays, and the continued lives save the same."""
    brain = cd.Brain.compose(32, 2, modules=(8,), code=24, seed=11, recall=True, recall_founder=True)
    # the code's seed: the brain's on a stream of its own, apart from the streams a brain
    # develops, acts and separates from (its seed and the next one)
    seed = int(np.random.SeedSequence([11, 7103]).generate_state(1)[0])
    assert brain.sparse_code.seed == seed and seed not in range(64)
    brain.act(np.eye(32)[:1], greedy=True)
    first = brain.save(tmp_path / "first.npz")
    twin = cd.Brain.load(first)
    assert twin.sparse_code.to_dict() == brain.sparse_code.to_dict()
    second = twin.save(tmp_path / "second.npz")
    assert parsed(second)[0]["generic"]["code"]["seed"] == seed
    assert_same_saved(first, second)
    for i in (3, 5, 2):
        x = np.eye(32)[[i]]
        np.testing.assert_array_equal(brain.act(x, greedy=True), twin.act(x, greedy=True))
    assert_same_saved(brain.save(tmp_path / "continued.npz"), twin.save(tmp_path / "twin.npz"))


def test_place_records_of_another_width_are_refused_by_the_loader(tmp_path):
    """The hippocampus of earlier releases on a coded brain: its saved records, consistent
    among themselves at another width, are refused against the brain's code."""
    brain = cd.Brain.compose(2_000, 3, modules=(8,), seed=3, code=1024, recall=True, recall_founder=True)
    x = frames(2_000, 1, 6, density=0.1)
    brain.step(x)
    brain.step(x, reward=[1.0])
    path = brain.save(tmp_path / "coded.npz")
    with np.load(path, allow_pickle=False) as data:
        arrays = flat({name: data[name].copy() for name in data.files})
    meta = metadata(arrays)
    meta["hippocampus"]["pre"] = 512
    meta["hippocampus"]["persistent_parameters"] = 512 * 3
    arrays["episodic/pre"] = np.arange(512)
    arrays["episodic/strength"] = np.zeros((1, 512, 3))
    arrays["episodic/consolidated"] = np.zeros((512, 3))
    arrays["generic"] = np.array(json.dumps(meta))
    write(tmp_path / "narrow.npz", arrays)
    with pytest.raises(ValueError, match="keyed on 512 coordinates where the brain's "
                                         "observation code has 1024"):
        cd.Brain.load(tmp_path / "narrow.npz")


def test_a_wide_brain_keyed_on_its_observation_saves_and_loads_as_before(tmp_path):
    """A wide brain without a code, the founder: its checkpoint names no code and loads keyed
    on the observation."""
    brain = cd.Brain.compose(1_500, 3, modules=(8,), seed=2, recall=True, recall_founder=True)
    x = frames(1_500, 1, 7, density=0.1)
    brain.step(x)
    brain.step(x, reward=[1.0])
    path = brain.save(tmp_path / "raw.npz")
    with np.load(path, allow_pickle=False) as data:
        meta = metadata(data)
    assert meta["format"] == "cadence-brain/1" and "code" not in meta
    assert meta["hippocampus"]["pre"] == 1_500
    twin = cd.Brain.load(path)
    assert twin.sparse_code is None and twin.code_width == 1_500
    np.testing.assert_array_equal(twin.step(x, reward=[0.0]), brain.step(x, reward=[0.0]))


def test_compose_takes_an_image_shape_like_genome():
    brain = cd.Brain.compose((6, 6), 2, modules=(8,), seed=2, recall=False)
    populations = brain.connectome.populations
    assert list(populations)[:3] == ["visual", "visual/input", "visual/output"]
    assert len(populations["visual/input"]) == 36 and len(populations["visual/output"]) == 128
    assert "sensory" not in populations and len(brain.sensory_index) == 36
    pre, post = np.asarray(brain.connectome.pre), np.asarray(brain.connectome.post)
    forward = np.isin(post, populations["association"]) & np.isin(pre, populations["visual"])
    assert forward.sum() == 128 * 8 and np.isin(pre[forward], populations["visual/output"]).all()
    assert not (np.isin(pre, populations["visual/input"]) & ~np.isin(post, populations["visual"])).any()
    assert brain.describe()["layout"]["inputs"] == 36
    assert brain.describe()["layout"]["composition"]["image"] == [6, 6, 1]
    assert brain.describe()["layout"]["composition"]["inputs"] == 36
    assert brain.sparse_code is None  # 36 pixels: the memories key on the pixels themselves
    assert len(cd.Brain.compose((6, 6), 2, modules=(8,), features=2, field=2, recall=False).connectome.populations["visual/output"]) == 2 * 25
    colour = cd.Brain.compose((4, 4, 3), 2, modules=(8,), seed=2, recall=False)
    assert len(colour.sensory_index) == 48 and colour.code_width == 48
    heard = cd.Brain.compose((6, 6), 2, modules=(8,), history_decays=(0.5,), efference_amplitude=1.0,
                             memory_choice=True, arousal=True, recall=True, recall_founder=True)
    assert len(heard.connectome.populations["history"]) == 36  # the pixels as heard
    assert len(heard.connectome.populations["recall"]) == heard.code_width == 36
    frame = np.zeros((1, 36))
    frame[0, :18] = 1.0
    other = np.zeros((1, 36))
    other[0, 18:] = 1.0
    heard.live(frame)
    heard.live(other, reward=[1.0])
    heard.wait(frame)
    heard.live(other, reward=[0.0], done=[True])
    assert heard.recall.slots == 1 and heard.hippocampus.writes >= 1
    wide = cd.Brain.compose((40, 40), 2, modules=(8,), features=1, seed=1, memory_choice=True, recall=False)
    assert wide.sparse_code is None and wide.code_width == 1600  # the pixels, as every founder
    coded = cd.Brain.compose((40, 40), 2, modules=(8,), features=1, seed=1, memory_choice=True,
                             code=1024, recall=False)
    assert coded.code_width == 1024 and not coded.coded_cortex
    np.testing.assert_array_equal(coded.hippocampus.pre, np.arange(1024))
    assert cd.Brain.compose(36, 2, modules=(8,), recall=False).sparse_code is None  # a vector length, as before
    for bad in ((6,), (6, 6, 1, 1), (0, 6), "6x6"):
        with pytest.raises(ValueError):
            cd.Brain.compose(bad, 2, modules=(8,), recall=False)
