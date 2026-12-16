"""Files the released versions saved load in this one and continue as their release continued
them; a file that needs what this version lacks is refused by name; and a brain without this
version's new options saves a file the previous release reads.

The files, and each brain's continuation after a load as its release read it, are written by
``tests/fixtures/released/make.py`` from each release's own source (``panel.py`` holds the
brains, their lives and their continuations).
"""

from __future__ import annotations

import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

import cadence as cd
from cadence import brain as kernel
from cadence._configuration import RETIRED

HERE = Path(__file__).resolve().parent / "fixtures" / "released"
RELEASED = json.loads((HERE / "released.json").read_text())
SOLVER = "fused" if kernel._FUSED else "numpy"

_spec = importlib.util.spec_from_file_location("released_panel", HERE / "panel.py")
assert _spec is not None and _spec.loader is not None
panel = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(panel)

# What the newest release in this checked-in fixture panel (0.105.0) reads.
PREVIOUS = "0.105.0"
PREVIOUS_FORMATS = frozenset(
    {"cadence-brain/1", "cadence-brain/2", "cadence-brain/3", "cadence-brain/4", "cadence-brain/5"}
)
PREVIOUS_FEATURES = frozenset(
    {"strength", "heads", "recall_strength", "surprise", "map", "bound", "cortex_reads",
     "recall_key_norm", "learning_credit", "learning_surprise_slots", "returns", "map_read"}
)

FILES = [
    pytest.param(version, name, id=f"{version}-{name}")
    for version, entry in sorted(RELEASED.items())
    for name in sorted(entry["brains"])
]


def _load(path: Path) -> cd.Brain:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cd.Brain.load(path)


def test_the_fixtures_cover_every_released_version_from_0_99_0():
    # 0.103.2 has no fixture: its file formats and features are those of 0.103.1; 0.104.1 to
    # 0.104.3 have none: the panel saves in them as in 0.104.0 and 0.104.4. 0.105.0 saves the
    # panel in 0.104.4's formats and features, with its continuations; 0.106.0, 0.106.1,
    # 0.107.0, 0.107.1, 0.108.0, 0.108.1 and 0.109.0 have none: they save the panel as 0.105.0
    # does, formats, features, continuations and weights. 0.110.0 composes another actor: five
    # of its brains, its episodic vote (the plain mean of two reads) among them. 0.110.1 has the
    # vote that learns a trust in each read, and the brains at other values than the constants
    assert set(RELEASED) == {
        "0.99.0", "0.99.1", "0.100.0", "0.101.0", "0.102.0", "0.103.0", "0.103.1", "0.104.0",
        "0.104.4", PREVIOUS, "0.110.0", "0.110.1"
    }
    assert set(RELEASED[PREVIOUS]["brains"]) == set(panel.PANEL)
    size = sum(path.stat().st_size for path in HERE.rglob("*") if path.is_file())
    assert size < 12_000_000


@pytest.mark.parametrize("version,name", FILES)
def test_a_released_file_loads_and_continues_as_its_release_did(version, name, tmp_path):
    entry = RELEASED[version]
    recorded = entry["brains"][name]
    path = HERE / entry["tag"] / f"{name}.npz"
    assert panel.record(path) == {"format": recorded["format"], "features": recorded["features"]}
    brain = _load(path)
    again = panel.record(brain.save(tmp_path / "again.npz"))
    assert again == panel.record(path), "a loaded file saves under another format"
    acts = panel.continuation(brain, name)
    assert acts == recorded["acts"][SOLVER]
    if SOLVER == "numpy":  # the bits were recorded on one machine's NumPy loop, as elsewhere
        assert panel.learned(brain) == recorded["learned"]["numpy"]


def test_the_files_of_0_110_1_hold_another_value_of_every_constant():
    """The release took by name the twenty settings 1.0.0rc1 holds fixed; a brain it saved at
    other values keeps them, and ``describe`` names them."""
    held = {}
    for name, options in panel.MOVED.items():
        moved = {setting: value for setting, value in options.items() if setting in RETIRED}
        genes = _load(HERE / "v0.110.1" / f"{name}.npz").describe()["genes"]
        assert {setting: genes[setting] for setting in moved} == moved
        assert all(value != RETIRED[setting][1] for setting, value in moved.items())
        held.update(moved)
    assert set(held) == {name for name, (release, _, _) in RETIRED.items() if release == "1.0.0rc1"}


def test_the_released_0_104_2_open_rehearsal_continues():
    """The PyPI 0.104.2 wheel wrote this file, then refused it. tests/compat/open_rehearsal.py
    records the next lesson and greedy command on the uninterrupted released brain."""
    path = HERE / "v0.104.2" / "open_rehearsal.npz"
    with np.load(path, allow_pickle=False) as saved:
        assert json.loads(str(saved["meta"]))["version"] == "0.104.2"
    brain = _load(path)
    labels = np.array([[0, -1, -1]])
    np.testing.assert_array_equal(brain.rehearsal_labels, labels)
    lesson = brain.lesson(np.array([[0., 1., 0., .5, 0., 0.]]), labels)
    assert lesson["accepted_presentations"] == 1
    brain.reset()
    action = brain.act(np.array([[1., 0., .3, 0., .5, .1]]), greedy=True)
    np.testing.assert_array_equal(action, [[1, 0, 1]])


def _with_record(source: Path, target: Path, change) -> Path:
    """A copy of ``source`` whose brain record ``change`` edits."""
    with np.load(source, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    saved = json.loads(str(arrays["brain"]))
    change(saved)
    arrays["brain"] = np.array(json.dumps(saved))
    np.savez_compressed(target, **arrays)
    return target


def test_a_file_naming_a_feature_this_version_lacks_is_refused_by_name(tmp_path):
    source = HERE / "v0.101.0" / "surprise.npz"

    def later(saved):
        saved["features"] = sorted([*saved["features"], "telepathy"])

    with pytest.raises(ValueError, match="'telepathy'"):
        cd.Brain.load(_with_record(source, tmp_path / "later.npz", later))


def test_a_file_of_a_later_format_is_refused_by_its_name(tmp_path):
    source = HERE / "v0.101.0" / "default.npz"

    def later(saved):
        saved["format"] = "cadence-brain/6"

    with pytest.raises(ValueError) as error:
        cd.Brain.load(_with_record(source, tmp_path / "later.npz", later))
    assert "cadence-brain/6" in str(error.value)


@pytest.mark.parametrize("name", sorted(panel.PANEL))
def test_a_brain_without_the_new_options_saves_what_the_previous_release_reads(name, tmp_path):
    brain = panel.earlier_vote(panel.compose(name))
    panel.life(brain, name)
    saved = panel.record(brain.save(tmp_path / f"{name}.npz"))
    assert saved["format"] in PREVIOUS_FORMATS
    assert set(saved["features"]) <= PREVIOUS_FEATURES
    assert saved == {
        "format": RELEASED[PREVIOUS]["brains"][name]["format"],
        "features": RELEASED[PREVIOUS]["brains"][name]["features"],
    }


def test_a_brain_whose_cortex_reads_the_senses_names_its_feature(tmp_path):
    """The feature a release without ``cortex_reads`` refuses by name; 0.102.0 holds it."""
    for reads in ("both", "observation"):
        brain = cd.Brain.compose(inputs=40, actions=2, code=64, cortex_reads=reads,
                                 modules=(8,), seed=0, backend="cpu")
        brain.act(np.full((1, 40), 0.5), greedy=True)
        saved = panel.record(brain.save(tmp_path / f"{reads}.npz"))
        assert saved == {"format": "cadence-brain/5", "features": ["cortex_reads"]}


def test_a_vote_with_a_learned_trust_names_its_feature(tmp_path):
    """The feature 0.110.0 and earlier refuse by name: their vote is the plain mean."""
    brain = panel.compose("choice")
    assert panel.record(brain.save(tmp_path / "trust.npz")) == {
        "format": "cadence-brain/5", "features": ["memory_trust"]
    }
    assert panel.record(panel.earlier_vote(brain).save(tmp_path / "mean.npz")) == {
        "format": "cadence-brain/1", "features": []
    }


def test_held_returns_and_a_map_read_as_a_sense_name_their_features(tmp_path):
    """The features a 0.104 release refuses by name; 0.105.0 holds them. A held map read as it
    was settled names none."""
    from cadence.space.map import Map

    held = cd.Brain.compose(10, 5, modules=(12, 8, 6), slots=(3, 2), apical=0.25, teaching="deep",
                            returns=1.0, recall=False, backend="cpu", seed=3)
    saved = panel.record(held.save(tmp_path / "returns.npz"))
    assert saved == {"format": "cadence-brain/5", "features": ["returns"]}
    for read, features in (("sheet", ["map_read"]), ("settled", [])):
        held_map = Map((0.0, 2.0, 0.0, 2.0), (12, 10), units=2, read=read)
        brain = cd.Brain.compose(senses={"touch": 3}, actions=2, trained=[held_map],
                                 recall=False, backend="cpu", seed=0)
        saved = panel.record(brain.save(tmp_path / f"{read}.npz"))
        assert saved["features"] == features
        assert _load(tmp_path / f"{read}.npz").space.read == read


def test_the_previous_release_job_saves_brains_that_continue_as_recorded(tmp_path):
    """The CI job's script (tests/compat/previous_release.py): what it saves, this version
    reads back with the continuation it recorded."""
    spec = importlib.util.spec_from_file_location(
        "previous_release", Path(__file__).resolve().parent / "compat" / "previous_release.py"
    )
    assert spec is not None and spec.loader is not None
    job = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(job)
    job.save(tmp_path)
    table = json.loads((tmp_path / "saved.json").read_text())
    assert set(table["brains"]) == set(panel.PANEL)
    job.load(tmp_path)
