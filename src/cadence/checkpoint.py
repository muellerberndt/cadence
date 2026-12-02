"""Checkpoints: a trained learner to one file and back, for deployment.

``save`` writes a single ``.npz`` holding the connectome (neurons, synapses, contacts, signs,
populations), the brain's parameters (every synapse's efficacy, every neuron's gain and bias),
the neuron model, the learner's configuration, plasticity masks, tie groups, momentum and
normalisation state, and the update count, plus the library version that wrote it. ``load``
rebuilds a ``Learner`` on any backend, so a brain trained on an accelerator runs on a CPU in a
body and keeps learning where it left off.
These are learner checkpoints; a complete composed life uses ``Brain.save/load`` instead.
When changing machine, backend or precision, check numerical and behavioural parity on the
intended workload. Checkpoint portability does not guarantee identical cross-machine results.
"""

from __future__ import annotations

import dataclasses
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from ._configuration import removed_on_load
from .brain import Apical, Backend, Brain
from .connectome import Connectome
from .learning import Learner, LearnerConfig
from .neuron import Adaptation, NeuronModel
from .receipts import canonical_json

FORMAT = "cadence-checkpoint/2"
# A learner saved by 0.86.0 to 0.92.1 with the numerical policy ``initial_damping`` above 0,
# which 0.93.0 retired: refused by name.
INITIAL_DAMPING_FORMAT = "cadence-checkpoint/4"
# A graph with an apical compartment, or a learner with the settings that came with it
# (``normalize_relative``, ``nudged_fixed``): older loaders must refuse it instead of settling or
# teaching the brain without them.
APICAL_FORMAT = "cadence-checkpoint/5"
CREDIT_FORMAT = "cadence-checkpoint/6"
_CREDIT_FIELDS = ("drive_budget", "credit_window", "credit_calibration", "credit_transport")
# A learner whose surprise lessons leave agreeing slots open (``surprise_slots``): a reader
# without the setting would drop it and teach every slot of a taught row, so it refuses the
# name. The file carries an apical compartment and the credit settings as the formats named
# for them do.
SLOTS_FORMAT = "cadence-checkpoint/7"

__all__ = ["FORMAT", "load", "save"]


def _has_learning_credit(config: LearnerConfig) -> bool:
    return any(getattr(config, field) for field in _CREDIT_FIELDS)


def _learner_data(learner: Learner) -> dict[str, np.ndarray]:
    from . import __version__

    brain = learner.brain
    config = learner.config.to_dict()
    c = brain.connectome
    meta = {
        "format": FORMAT,
        "version": __version__,
        "n": int(c.n),
        "label": c.label,
        "populations": {k: [int(i) for i in v] for k, v in c.populations.items()},
        "neuron_model": brain.neuron_model.to_dict(),
        "config": config,
        "reciprocal": bool(learner.reciprocal),
        "slots": [int(k) for k in learner.slot_sizes],
        "updates": int(learner.updates),
        "contrast_updates": int(learner.contrast_updates),
        "backend": brain.backend,
        "precision": brain.precision,
        "dense_limit": int(brain.dense_limit),
    }
    compartment: dict[str, np.ndarray] = {}
    if learner.config.normalize_relative or learner.config.nudged_fixed:
        meta["format"] = APICAL_FORMAT
    if brain.apical is not None:
        meta["format"] = APICAL_FORMAT
        spec: dict[str, Any] = {"fraction": brain.apical.fraction, "floor": brain.apical.floor}
        if brain.apical.pool_fractions is not None:
            spec["pool_fractions"] = list(brain.apical.pool_fractions)
        meta["apical"] = spec
        compartment = {
            "apical_synapses": brain.apical.synapses,
            "apical_groups": brain.apical.groups,
        }
    if _has_learning_credit(learner.config):
        # Older readers ignore unknown optimizer settings in their existing formats.
        meta["format"] = CREDIT_FORMAT
    if learner.config.surprise_slots:
        meta["format"] = SLOTS_FORMAT
    assert learner.plastic_synapses is not None and learner.plastic_neurons is not None
    return dict(
        **compartment,
        meta=np.array(canonical_json(meta)),
        pre=c.pre,
        post=c.post,
        count=c.count,
        sign=c.sign,
        efficacy=brain.efficacy,
        log_gain=brain.log_gain,
        bias=brain.bias,
        outputs=learner.output_index,
        plastic_synapses=learner.plastic_synapses,
        plastic_neurons=learner.plastic_neurons,
        tie_groups=learner.tie_groups if learner.tie_groups is not None else np.zeros(0, np.int64),
        synapse_rate=learner.synapse_rate if learner.synapse_rate is not None else np.zeros(0),
        velocity=learner.velocity,
        velocity_bias=learner.velocity_bias,
        second_moment=learner.second_moment,
        second_moment_bias=learner.second_moment_bias,
    )


def _replace(data: dict[str, Any], path: Path, *, compressed: bool = True) -> None:
    """Write ``data`` as the archive at ``path``: the complete archive is written to a file
    beside it, which then takes its place, so a write that fails leaves the file that was there
    as it was. The path is taken as given, and its directory exists."""
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
            temporary = Path(handle.name)
            (np.savez_compressed if compressed else np.savez)(handle, **data)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write(data: dict[str, Any], path: str | Path, *, compressed: bool = True) -> Path:
    """Replace only after a complete archive has been written, keeping the previous checkpoint.

    ``compressed=False`` writes a plain archive: float parameters compress little, and a
    brain of tens of millions of synapses takes minutes to deflate but seconds to write."""
    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_suffix(path.suffix + ".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    _replace(data, path, compressed=compressed)
    return path


def _written(path: Any) -> Any:
    """The path to read for ``path``. It is ``path`` as given, with one exception: where no file
    is at a path that does not end in ``.npz`` and a file is at that path with ``.npz`` added
    (the name ``_write`` gave it), that file's path. A file at the path given is the file read,
    and a path that names no file fails in the read as it did before."""
    try:
        given = Path(path)
    except TypeError:
        return path
    if given.name and given.suffix != ".npz" and not os.path.isfile(given):
        named = given.with_suffix(given.suffix + ".npz")
        if os.path.isfile(named):
            return named
    return path


def save(learner: Learner, path: str | Path, *, compressed: bool = True) -> Path:
    """Atomically write ``learner`` to ``path``; returns the path written: ``path`` itself, or
    with ``.npz`` added where it does not end in it. ``load`` takes the path returned, and the
    path given where no other file is at it."""
    return _write(_learner_data(learner), path, compressed=compressed)


def _known_config(saved: dict[str, Any]) -> dict[str, Any]:
    """The saved config's fields that ``LearnerConfig`` has; any other saved field is dropped
    silently, so a checkpoint carrying settings this version lacks loads without them. A
    field the learner retired (``LearnerConfig.RETIRED``) loads at the one value at which its
    law is this version's and is refused otherwise, with the release that retired it."""
    for name, (_, kept, _) in LearnerConfig.RETIRED.items():
        if name in saved:
            value = saved[name]
            if isinstance(value, bool) != isinstance(kept, bool) or value != kept:
                raise ValueError(removed_on_load("learner", name, value, f"learning_{name}"))
    fields = {f.name for f in dataclasses.fields(LearnerConfig)}
    return {k: v for k, v in saved.items() if k in fields}


def load(
    path: str | Path,
    *,
    backend: Backend | None = None,
    device: str | None = None,
    config: LearnerConfig | None = None,
    precision: str | None = None,
) -> Learner:
    """Rebuild a learner from a checkpoint; ``backend`` and ``device`` may differ from the saved.

    ``config`` replaces the saved learner configuration (a deployment may learn at another rate,
    or not at all: set ``eta`` and ``eta_bias`` to zero and the brain only settles). ``path``
    is the path ``save`` returned, or the path it was given: a file at the path given is the
    file read, and with none there the path with ``.npz`` added is read.
    """
    with np.load(Path(_written(path)), allow_pickle=False) as data:
        meta: dict[str, Any] = json.loads(str(data["meta"]))
        saved = meta.get("format")
        apical_format = saved in (APICAL_FORMAT, CREDIT_FORMAT, SLOTS_FORMAT)
        if saved == INITIAL_DAMPING_FORMAT or "numerical_policy" in meta:
            policy = meta.get("numerical_policy")
            value = policy.get("initial_damping") if isinstance(policy, dict) else policy
            release, _, instead = LearnerConfig.RETIRED["initial_damping"]
            raise ValueError(
                f"this checkpoint was saved under {INITIAL_DAMPING_FORMAT} with the learner's "
                f"initial_damping={value!r}, which was retired in {release}: {instead}"
            )
        if saved not in (FORMAT, APICAL_FORMAT, CREDIT_FORMAT, SLOTS_FORMAT):
            raise ValueError(
                f"not a checkpoint this version reads: {saved!r}; it reads {FORMAT}, "
                f"{APICAL_FORMAT}, {CREDIT_FORMAT} and {SLOTS_FORMAT}; cadence 0.94.0 loads "
                "cadence-checkpoint/1"
            )
        compartment_arrays = {"apical_synapses", "apical_groups"} & set(data.files)
        if (
            ("apical" in meta and compartment_arrays != {"apical_synapses", "apical_groups"})
            or ("apical" not in meta and compartment_arrays)
            or ("apical" in meta and not apical_format)
        ):
            raise ValueError(
                "an apical compartment belongs to checkpoint format cadence-checkpoint/5"
            )
        depth_settings = bool(
            meta["config"].get("normalize_relative") or meta["config"].get("nudged_fixed")
        )
        if saved == APICAL_FORMAT and "apical" not in meta and not depth_settings:
            raise ValueError(
                "a cadence-checkpoint/5 file holds an apical compartment or the learner's "
                "normalize_relative or nudged_fixed"
            )
        if depth_settings and not apical_format:
            raise ValueError(
                "normalize_relative and nudged_fixed belong to checkpoint format "
                "cadence-checkpoint/5"
            )
        if saved == CREDIT_FORMAT and not any(meta["config"].get(name) for name in _CREDIT_FIELDS):
            raise ValueError(f"{CREDIT_FORMAT} requires a learning credit setting")
        if (saved == SLOTS_FORMAT) != bool(meta["config"].get("surprise_slots")):
            raise ValueError(f"surprise_slots belongs to checkpoint format {SLOTS_FORMAT}")
        # An ordinary checkpoint keeps the documented complete-config override, including
        # when the saved config contains unsupported old settings.
        effective_config = config or LearnerConfig(**_known_config(meta["config"]))
        target_backend = backend or meta["backend"]
        target_precision = precision if precision is not None else meta.get("precision")

        connectome = Connectome(
            n=int(meta["n"]),
            pre=data["pre"],
            post=data["post"],
            count=data["count"],
            sign=data["sign"],
            populations={k: tuple(v) for k, v in meta["populations"].items()},
            label=str(meta["label"]),
        )
        model: dict[str, Any] = dict(meta["neuron_model"])
        adaptation = model.pop("adaptation", None)
        neuron_model = NeuronModel(
            **model, adaptation=Adaptation(**adaptation) if adaptation else None
        )
        apical = None
        if "apical" in meta:
            spec = meta["apical"]
            if not isinstance(spec, dict) or set(spec) not in (
                {"fraction", "floor"}, {"fraction", "floor", "pool_fractions"},
            ):
                raise ValueError("invalid checkpoint apical compartment")
            apical = Apical(
                np.asarray(data["apical_synapses"]),
                np.asarray(data["apical_groups"]),
                spec["fraction"],
                spec["floor"],
                spec.get("pool_fractions"),
            )
        brain = Brain(
            connectome,
            neuron_model,
            backend=target_backend,
            efficacy=np.asarray(data["efficacy"]),
            log_gain=data["log_gain"],
            bias=data["bias"],
            device=device,
            dense_limit=int(meta["dense_limit"]),
            precision=target_precision,
            apical=apical,
        )
        tie = data["tie_groups"]
        rate = data["synapse_rate"] if "synapse_rate" in data.files else np.zeros(0)
        learner = Learner(
            brain,
            data["outputs"].tolist(),
            effective_config,
            plastic_synapses=np.asarray(data["plastic_synapses"]),
            plastic_neurons=np.asarray(data["plastic_neurons"]),
            reciprocal=bool(meta["reciprocal"]),
            tie_groups=tie if len(tie) else None,
            synapse_rate=rate.astype(float) if len(rate) else None,
            slots=meta.get("slots", 1),
            updates=int(meta["updates"]),
            contrast_updates=int(meta.get("contrast_updates", meta["updates"])),
        )
        if learner.updates < 0 or not 0 <= learner.contrast_updates <= learner.updates:
            raise ValueError("checkpoint update count must be nonnegative")
        for name in ("velocity", "velocity_bias", "second_moment", "second_moment_bias"):
            value = data[name].astype(float)
            size = connectome.n if name.endswith("bias") else connectome.synapses
            if value.shape != (size,) or not np.isfinite(value).all():
                raise ValueError(f"invalid checkpoint optimizer array: {name}")
            if name.startswith("second_moment") and (value < 0).any():
                raise ValueError(f"negative checkpoint second moment: {name}")
            setattr(learner, name, value)
    return learner
