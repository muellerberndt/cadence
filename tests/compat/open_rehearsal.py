"""Generate the legal rehearsal file with 0.104.2 and compare its uninterrupted continuation.

    CADENCE_FUSED=0 previous/bin/python tests/compat/open_rehearsal.py save DIR
    CADENCE_FUSED=0 current/bin/python tests/compat/open_rehearsal.py check DIR

The checked-in fixture is the first file from the released NumPy wheel. The CI comparison
generates both files on the same machine and compares every checkpoint field after resuming.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import cadence as cd
from cadence import brain as kernel

RELEASE = "0.104.2"
OBSERVATION = np.array([[1., 0., .3, 0., .5, .1]])
NEXT = np.array([[0., 1., 0., .5, 0., 0.]])
LABELS = np.array([[0, -1, -1]])


def continuation(brain: cd.Brain) -> tuple[float, list[int]]:
    report = brain.lesson(NEXT, LABELS)
    brain.reset()
    command = brain.act(OBSERVATION, greedy=True)[0].tolist()
    return report["accepted_presentations"], command


def save(directory: Path) -> None:
    if cd.__version__ != RELEASE or kernel._FUSED:
        raise RuntimeError(f"generate this witness with the NumPy loop of cadence-net {RELEASE}")
    directory.mkdir(parents=True, exist_ok=True)
    brain = cd.Brain.compose(6, 6, slots=(2, 2, 2), modules=(8,), seed=3,
                             learning_surprise=False, learning_rehearsal=1., backend="cpu")
    brain.lesson(OBSERVATION, LABELS)
    path = brain.save(directory / "open_rehearsal.npz")
    try:
        cd.Brain.load(path)
    except ValueError as error:
        assert str(error) == "invalid saved rehearsal episodes"
    else:
        raise AssertionError("0.104.2 unexpectedly reloaded its saved partial rehearsal")
    accepted, command = continuation(brain)
    brain.save(directory / "uninterrupted.npz")
    (directory / "witness.json").write_text(json.dumps({
        "release": RELEASE, "numpy": np.__version__, "accepted": accepted, "command": command,
    }, indent=2) + "\n")
    print(f"cadence {RELEASE} saved a legal OPEN rehearsal and continued with {command}")


def check(directory: Path) -> None:
    if kernel._FUSED:
        raise RuntimeError("compare this continuation with CADENCE_FUSED=0")
    witness = json.loads((directory / "witness.json").read_text())
    assert witness["release"] == RELEASE
    brain = cd.Brain.load(directory / "open_rehearsal.npz")
    np.testing.assert_array_equal(brain.rehearsal_labels, LABELS)
    accepted, command = continuation(brain)
    assert (accepted, command) == (witness["accepted"], witness["command"])
    with TemporaryDirectory() as tmp:
        path = brain.save(Path(tmp) / "resumed.npz")
        with np.load(directory / "uninterrupted.npz") as original, np.load(path) as resumed:
            assert set(original.files) == set(resumed.files)
            for name in original.files:
                if name == "meta":
                    written = json.loads(str(original[name]))
                    restored = json.loads(str(resumed[name]))
                    assert written.pop("version") == RELEASE
                    assert restored.pop("version") == cd.__version__
                    assert written == restored
                else:
                    np.testing.assert_array_equal(original[name], resumed[name], err_msg=name)
            count = len(original.files)
    print(f"cadence {cd.__version__} continued the {RELEASE} rehearsal with {command} "
          f"and matched all {count} checkpoint fields apart from the writer version")


if __name__ == "__main__":
    {"save": save, "check": check}[sys.argv[1]](Path(sys.argv[2]))
