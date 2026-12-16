"""The files this version saves, read by the previous release.

    python tests/compat/previous_release.py save DIR    # with this checkout installed
    python tests/compat/previous_release.py load DIR    # with the previous release installed

``save`` writes every brain of the released-files panel (``tests/fixtures/released/panel.py``)
after its life, with each brain's continuation after a load in this version. ``load`` reads
them under the previous release: each brain of the panel loads and continues with the same
actions and weights to the bit. The panel is composed with the actor every release up to 0.109.0
holds (``panel.earlier_actor``); a brain composed with this version's own actor, whose step is
taken about the usual (``centred``, 0.110.0), is refused by each of them: its critic reads more
regions than theirs. An episodic vote is the plain mean every release up to 0.110.0 holds
(``panel.earlier_vote``); one with a learned trust in its reads (``memory_trust``, 0.110.1) is
refused by each of them by feature name. CI also reads the 0.110.1, 0.110.0, 0.109.0, 0.108.1,
0.108.0, 0.107.1, 0.107.0, 0.106.1, 0.105.0, 0.104.4, 0.104.3 and 0.104.2 panels with the current
wheel, 0.110.1's with its brains at other values than the constants of 1.0.0rc1 (``panel.MOVED``).
0.104.1 to 0.104.4 read the two features introduced in 0.104.1. 0.104.0 refuses a brain that teaches surprise by slot by feature name, its learner
by checkpoint format, and a brain with a sensory projection beside a learned code by its
connectome. Every 0.104 release refuses a brain with held returns (``returns``) and a brain
that reads its map as a sense (``map_read``), both introduced in 0.105.0, by feature name. 0.105.0 and earlier refuse a brain
whose actor consolidates what lessons taught (``actor_consolidation``, introduced in 0.106.0) by its
actor config, as 0.96.1 refused a hold and an entropy. Every earlier release loads a brain whose
map keeps its values' declared order and its last moment's reports and views (``map_order``,
0.106.1), without them; this version checks the order comes back as declared. Older
releases refuse checkpoints that use the new Recall features by name, a brain whose bound
records key on its learned code (``bound_learned_code``) by name, and a brain whose answers a
question selects (``bound_question``) by name, and a journal of paid acts keyed on the recall
memory's key of each moment (``paid_keys``, 0.109.0) by name. CI uses the NumPy loop
(``CADENCE_FUSED=0``).
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np

import cadence as cd

PANEL = Path(__file__).resolve().parents[1] / "fixtures" / "released" / "panel.py"
_spec = importlib.util.spec_from_file_location("released_panel", PANEL)
assert _spec is not None and _spec.loader is not None
panel = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(panel)

# A feature name, its compose options, and the property the current reader must restore.
RECALL_OPTIONS = {
    "recall_importance": ({"recall_importance": True, "recall_consolidation": 0.5}, "importance", True),
    "recall_sense": ({"recall_sense": 4}, "sense", 4),
    "recall_cache": ({"recall_match": 0.25}, "match", 0.25),
}


ACTOR = panel.earlier_actor()


def keyed_on_code() -> bool:
    """Whether this version keys bound records on a learned code (``bound_learned_code``)."""
    from cadence import generic

    return "bound_learned_code" in generic.FEATURES


def bound_on_code() -> cd.Brain:
    """A brain whose bound records key on its learned code, after a few moments."""
    brain = cd.Brain.compose(senses={"eyes": 6, "ear": 4}, actions=2, learned_code=8, bound=16,
                             voice="ear", recall=False, backend="cpu", seed=4, **ACTOR)
    for k in range(3):
        brain.act({"eyes": np.eye(6)[[k]], "ear": 2.0 * np.eye(4)[[k]]}, greedy=True)
    return brain


def asks_questions() -> bool:
    """Whether this version's bound records take a question (``bound_question``)."""
    from cadence import generic

    return "bound_question" in generic.FEATURES


def bound_with_question() -> cd.Brain:
    """A brain whose answers the question it is asked selects, after a few moments."""
    brain = cd.Brain.compose(senses={"eyes": 16, "asked": 8, "ear": 8}, actions=2, code=32,
                             bound=16, voice="ear", question="asked", recall=False,
                             backend="cpu", seed=4, **ACTOR)
    for k in range(3):
        brain.act({"eyes": np.eye(16)[[k]], "asked": np.eye(8)[[0]], "ear": np.eye(8)[[k]]},
                  greedy=True)
    return brain


def keys_journal() -> bool:
    """Whether this version keys its journal of paid acts (``paid_keys``)."""
    from cadence import generic

    return "paid_keys" in generic.FEATURES


def journal() -> cd.Brain:
    """A brain whose journal of paid acts holds two rows."""
    brain = cd.Brain.compose(6, 3, modules=(8,), recall_strength=True, recall_importance=True,
                             recall_consolidation=0.25, backend="cpu", seed=2, **ACTOR)
    n = brain.connectome.n
    for k in range(2):
        brain._noted(np.eye(6)[[k]], np.array([k]), np.zeros((1, n)), np.array([0.5]),
                     np.array([0.5]))
    return brain


def trusts_reads() -> bool:
    """Whether this version's episodic vote learns a trust in each read (``memory_trust``)."""
    from cadence import generic

    return "memory_trust" in generic.FEATURES


def sets_constants() -> bool:
    """Whether this version is 0.110.1, which takes by name the settings 1.0.0rc1 holds fixed."""
    from cadence import _configuration

    return cd.__version__ == panel.LAST_TO_SET and "recall_kept" not in _configuration.RETIRED


def save(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    table = {"version": cd.__version__, "brains": {}}
    for name in sorted([*panel.PANEL, *(panel.MOVED if sets_constants() else ())]):
        path = directory / f"{name}.npz"
        brain = panel.earlier_vote(panel.compose(name, **ACTOR))
        panel.life(brain, name)
        brain.save(path)
        loaded = cd.Brain.load(path)
        table["brains"][name] = {
            "acts": panel.continuation(loaded, name),
            "learned": panel.learned(loaded),
        }
    # a sensory projection beside a learned code names no feature: the file holds its connectome
    layout = cd.Genome.composed(8, 3, modules=(8,), learned_code=8, seed=1)
    arc = cd.Projection("sensory", "motor", reciprocal=False, scale=0.1)
    anatomy = cd.develop(cd.Genome(layout.regions, (*layout.projections, arc)), seed=1)
    beside = cd.Brain.compose(
        8, 3, connectome=anatomy, learned_code=8, recall=False, backend="cpu", seed=1, **ACTOR
    )
    beside.save(directory / "sensory_projection.npz")
    by_slot = cd.Brain.compose(8, 6, modules=(8,), slots=(3, 3), learning_surprise=True,
                               learning_surprise_slots=True, backend="cpu", seed=1, **ACTOR)
    by_slot.save(directory / "learning_surprise_slots.npz")
    by_slot.learner.save(directory / "slots_learner.npz")
    if panel.version(cd.__version__) >= (0, 105, 0):
        from cadence.space.map import Map

        held = cd.Brain.compose(10, 5, modules=(12, 8, 6), slots=(3, 2), apical=0.25,
                                teaching="deep", returns=1.0, recall=False, backend="cpu", seed=3,
                                **ACTOR)
        held.save(directory / "returns.npz")
        sheet = Map((0.0, 2.0, 0.0, 2.0), (12, 10), units=2, read="sheet", overlap=1.0)
        sense = cd.Brain.compose(senses={"touch": 3}, actions=2, trained=[sheet], recall=False,
                                 backend="cpu", seed=0, **ACTOR)
        sense.save(directory / "map_read.npz")
    if panel.version(cd.__version__) >= (0, 106, 0):
        kept = cd.Brain.compose(6, 3, modules=(8,), teaching="deep", actor_consolidation=1.0,
                                recall=False, backend="cpu", seed=2, **ACTOR)
        kept.save(directory / "consolidation.npz")
    if panel.version(cd.__version__) >= (0, 106, 1):
        from cadence.space.map import Map

        held = Map((-1.0, 1.0, -0.2, 1.4), values={"size": 4, "hue": 8})
        held.moment(seen=[(0, [0.25, 0.6], {"size": np.eye(4)[1], "hue": np.eye(8)[0]})],
                    lit=lambda points: points[:, 0] < 0.25)
        host = cd.Brain.compose(inputs=held.count + held.units, actions=2, recall=False,
                                backend="cpu", seed=0, **ACTOR)
        host.space = held
        host.save(directory / "map_order.npz")  # with the map's values_order, sensed and views
    if hasattr(cd.Brain, "rest"):
        for name, (options, _, _) in RECALL_OPTIONS.items():
            brain = cd.Brain.compose(6, 3, modules=(8,), recall_strength=True,
                                     backend="cpu", seed=2, **ACTOR, **options)
            brain.step(np.eye(6)[[0]])
            brain.save(directory / f"{name}.npz")
    if keyed_on_code():
        bound_on_code().save(directory / "bound_learned_code.npz")
    if asks_questions():
        bound_with_question().save(directory / "bound_question.npz")
    if keys_journal():
        journal().save(directory / "paid_keys.npz")
    if trusts_reads():  # this version's own vote, with the actor every reader here holds
        voter = panel.compose("choice", **ACTOR)
        panel.life(voter, "choice")
        voter.save(directory / "memory_trust.npz")
    if ACTOR:  # this version's own actor, after a life; with its continuation
        own = panel.compose("default")
        panel.life(own, "default")
        own.save(directory / "centred.npz")
        own = cd.Brain.load(directory / "centred.npz")
        table["centred"] = {"acts": panel.continuation(own, "default"),
                            "learned": panel.learned(own)}
    (directory / "saved.json").write_text(json.dumps(table, indent=1))
    print(f"cadence {cd.__version__} saved {len(table['brains'])} brains")


def load(directory: Path) -> None:
    pinned = os.environ.get("PREVIOUS_RELEASE")
    if pinned and cd.__version__ != pinned:
        raise SystemExit(f"cadence {cd.__version__} is installed, the job pins {pinned}")
    table = json.loads((directory / "saved.json").read_text())
    failures = []
    for name, expected in sorted(table["brains"].items()):
        try:
            brain = cd.Brain.load(directory / f"{name}.npz")
            acts = panel.continuation(brain, name)
            learned = panel.learned(brain)
        except Exception as error:  # noqa: BLE001 - every failure is reported by brain
            failures.append(f"{name}: {type(error).__name__}: {error}")
            continue
        if acts != expected["acts"]:
            failures.append(f"{name}: acts {acts} against {expected['acts']}")
        elif learned != expected["learned"]:
            failures.append(f"{name}: the weights after the continuation differ")
    if panel.version(cd.__version__) >= (0, 104, 1):
        by_slot = cd.Brain.load(directory / "learning_surprise_slots.npz")
        assert by_slot.learner.config.surprise_slots
        assert cd.Learner.load(directory / "slots_learner.npz").config.surprise_slots
        cd.Brain.load(directory / "sensory_projection.npz")
    else:
        failures.extend(older_refusals(directory))
    if (directory / "returns.npz").exists():
        if panel.version(cd.__version__) >= (0, 105, 0):
            assert cd.Brain.load(directory / "returns.npz").returns is not None
            assert cd.Brain.load(directory / "map_read.npz").space.read == "sheet"
        else:
            failures.extend(newer_refusals(directory))
    if (directory / "consolidation.npz").exists():
        if panel.version(cd.__version__) >= (0, 106, 0):
            kept = cd.Brain.load(directory / "consolidation.npz")
            assert kept.basal_ganglia.config.consolidation == 1.0
        else:
            try:
                cd.Brain.load(directory / "consolidation.npz")
            except ValueError as error:
                if "invalid saved actor config" not in str(error):
                    failures.append(f"consolidation: not refused by its actor config: {error}")
            else:
                failures.append("consolidation: previous release silently loaded the setting")
    if (directory / "centred.npz").exists():
        if ACTOR:
            own = cd.Brain.load(directory / "centred.npz")
            assert own.basal_ganglia.config.centred
            if panel.continuation(own, "default") != table["centred"]["acts"] or (
                    panel.learned(own) != table["centred"]["learned"]):
                failures.append("centred: the continuation differs")
        else:
            try:
                cd.Brain.load(directory / "centred.npz")
            except ValueError as error:
                if "invalid saved state: actor/w_critic" not in str(error):
                    failures.append(f"centred: not refused by its critic: {error}")
            else:
                failures.append("centred: previous release silently loaded the rule")
    if (directory / "map_order.npz").exists():  # earlier releases read it without the new arrays
        order = list(cd.Brain.load(directory / "map_order.npz").space.settings["values"])
        if panel.version(cd.__version__) >= (0, 106, 1) and order != ["size", "hue"]:
            failures.append(f"map_order: the values' fields came back as {order}")
    for name, (_, attribute, value) in RECALL_OPTIONS.items():
        path = directory / f"{name}.npz"
        if not path.exists():
            continue
        if hasattr(cd.Brain, "rest"):
            brain = cd.Brain.load(path)
            if getattr(brain.recall, attribute) != value:
                failures.append(f"{name}: the saved setting did not come back")
        else:
            try:
                cd.Brain.load(path)
            except ValueError as error:
                if f"feature {name!r}" not in str(error):
                    failures.append(f"{name}: not refused by feature name: {error}")
            else:
                failures.append(f"{name}: previous release silently loaded the feature")
    path = directory / "bound_learned_code.npz"
    if path.exists():
        if keyed_on_code():
            brain = cd.Brain.load(path)
            held = brain.bound.store
            if not np.allclose(held.keys[:held.count],
                               brain._bound_keyed(np.asarray(held.values[:held.count]))):
                failures.append("bound_learned_code: the records are not keyed on the code")
        else:
            try:
                cd.Brain.load(path)
            except ValueError as error:
                if "feature 'bound_learned_code'" not in str(error):
                    failures.append(f"bound_learned_code: not refused by feature name: {error}")
            else:
                failures.append("bound_learned_code: previous release silently loaded the feature")
    path = directory / "bound_question.npz"
    if path.exists():
        if asks_questions():
            if cd.Brain.load(path).bound.question != "asked":
                failures.append("bound_question: the question did not come back")
        else:
            try:
                cd.Brain.load(path)
            except ValueError as error:
                if "feature 'bound_question'" not in str(error):
                    failures.append(f"bound_question: not refused by feature name: {error}")
            else:
                failures.append("bound_question: previous release silently loaded the feature")
    path = directory / "paid_keys.npz"
    if path.exists():
        if keys_journal():
            if cd.Brain.load(path).paid_counts.tolist() != [1, 1]:
                failures.append("paid_keys: the journal did not come back")
        else:
            try:
                cd.Brain.load(path)
            except ValueError as error:
                if "feature 'paid_keys'" not in str(error):
                    failures.append(f"paid_keys: not refused by feature name: {error}")
            else:
                failures.append("paid_keys: previous release silently loaded the feature")
    path = directory / "memory_trust.npz"
    if path.exists():
        if trusts_reads():
            if len(cd.Brain.load(path).memories["episodic"].trust) != 2:
                failures.append("memory_trust: the trust in the two reads did not come back")
        else:
            try:
                cd.Brain.load(path)
            except ValueError as error:
                if "feature 'memory_trust'" not in str(error):
                    failures.append(f"memory_trust: not refused by feature name: {error}")
            else:
                failures.append("memory_trust: previous release silently loaded the feature")
    if failures:
        raise SystemExit("\n".join(failures))
    print(
        f"cadence {cd.__version__} read {len(table['brains'])} brains of cadence "
        f"{table['version']}"
    )


def older_refusals(directory: Path) -> list[str]:
    failures: list[str] = []
    try:
        cd.Brain.load(directory / "learning_surprise_slots.npz")
    except ValueError as error:
        if "feature 'learning_surprise_slots'" not in str(error):
            failures.append(f"learning_surprise_slots: not refused by feature name: {error}")
    else:
        failures.append("learning_surprise_slots: previous release silently loaded the feature")
    try:
        cd.Brain.load(directory / "sensory_projection.npz")
    except ValueError as error:
        if "project to the code region alone" not in str(error):
            failures.append(f"sensory projection: not refused by its connectome: {error}")
    else:
        failures.append("sensory projection: previous release built a connectome it does not hold")
    try:
        cd.Learner.load(directory / "slots_learner.npz")
    except ValueError as error:
        if "cadence-checkpoint/7" not in str(error):
            failures.append(f"slots learner: not refused by format: {error}")
    else:
        failures.append("slots learner: previous release silently dropped surprise_slots")
    return failures


def newer_refusals(directory: Path) -> list[str]:
    failures: list[str] = []
    for name in ("returns", "map_read"):
        try:
            cd.Brain.load(directory / f"{name}.npz")
        except ValueError as error:
            if f"feature {name!r}" not in str(error):
                failures.append(f"{name}: not refused by feature name: {error}")
        else:
            failures.append(f"{name}: previous release silently loaded the feature")
    return failures


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    {"save": save, "load": load}[sys.argv[1]](Path(sys.argv[2]))
