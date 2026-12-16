"""The free/nudged learning rule.

Learning in a brain is two settling phases and one local comparison. The
net settles *free*, with only its input stimulated; that settled state is its
answer, and nothing about the goal enters it. Then, starting from that
state, the net settles again *nudged*: the output neurons feel an extra
drive toward the target, and the nudge spreads back over the feedback
synapses into the rest of the net. Every synapse then moves its own scale
on the difference between what its two endpoints did in the two phases:

    scale[e] += eta / beta * ( s+[pre] * s+[post] - s0[pre] * s0[post] )
    bias[i]  += eta_b / beta * ( s+[i] - s0[i] )

That is a contrastive Hebbian rule. It reads two numbers per synapse and
one per neuron, so it is as local as settling itself; and the goal
enters through exactly one door, the nudge of the second phase. The learner
runs the nudge both ways, ``+beta`` and ``-beta``, from the same free state
and contrasts those two; that cancels the leading error of a one-sided nudge
on a smooth equilibrium branch.

For the rule to reach hidden neurons the connectome needs feedback: a synapse
from the output neurons back toward the hidden ones. ``layered`` builds such
a connectome, with forward and feedback synapses tied into one reciprocal pair,
optional lateral inhibition among the outputs, and named populations for the
layers.

The rule is exact in a limit. With symmetric effective recurrent weights and a
smooth stable equilibrium branch, converged phases give a gradient in the
small-nudge limit. The raw contrast concerns effective weights; efficacy
derivatives also need the contact/gain factor. The cross-entropy nudge uses T
times that loss. See docs/settling.md#learning-the-freenudged-rule for the parameter convention and
finite-step limits. Two things break that in practice, and
``learning_neuron_model`` is chosen to avoid them: a neuron below rest with a
hard rectifier publishes nothing and cannot be moved (hence a small ``leak``),
and a neuron on a steep sigmoid sits either silent or saturated (hence unit
slope). The equilibrium tests check the alignment of the rule against finite
differences.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

import numpy as np

from ._credit import (
    CreditPlan,
    calibrate_feedback,
    limit_projections,
    projection_groups,
    transport_contrast,
)
from .blocks import block_contrast
from .brain import (
    Backend,
    Brain,
    BrainState,
    Equilibrium,
    Nudge,
    _drive_finite,
    _host_copy,
    _MlxState,
    _on_host,
    _resident,
    _trusted,
)
from .certificate import lipschitz_constant
from .connectome import Connectome
from .neuron import NeuronModel

__all__ = [
    "GraphHolder",
    "Learner",
    "LearnerConfig",
    "LearningPhaseError",
    "layered",
    "embedded",
    "learning_neuron_model",
    "LearnedState",
    "calibrate_bias",
    "naive_efficacy",
    "seam_report",
    "preflight",
]


SCALE_CAP = 8.0  # the default of LearnerConfig.scale_cap: the magnitude a synapse may not exceed
# added to a relative floor's divisor: a projection whose synapses never moved divides its
# zero step by this rather than by zero
_RELATIVE_TINY = 1e-12
# The equation error of a taught phase must be small compared with the force that
# distinguishes it from the free phase. Keep the mean-slot loss and its beta unchanged.
_NUDGE_RESIDUAL_SHARE = 0.125
# Lessons in a row without an admitted transport factor before the learner says so, where no
# ``credit_window`` sets the run (the window the guides name).
_TRANSPORT_WINDOW = 15


def _compiled_passes() -> bool:
    """Whether the compiled per-synapse passes of ``cadence.fused`` are in use (same bits)."""
    try:
        from .fused import compiled
    except ImportError:  # pragma: no cover
        return False
    return compiled()


_PROJECTION_ROOM = 64  # a matrix of one row per projection holds this many times its values at most
_MOMENTS = ("velocity", "velocity_bias", "second_moment", "second_moment_bias")


@dataclass(frozen=True, slots=True)
class LearnerConfig:
    beta: float = 0.1  # nudge strength
    eta: float = 0.2  # synapse learning rate, divided by beta in the update
    eta_bias: float | None = None  # bias learning rate; None derives eta / 10 at construction
    free_steps: int = 100  # most steps the free phase may take
    nudged_steps: int = 50  # most steps a nudged phase may take
    tolerance: float | None = 1e-4  # finite movement tolerance; qualified equation residual
    nudge: str = "cross_entropy"  # "quadratic" or "cross_entropy"
    temperature: float = 0.2  # softmax temperature of the cross-entropy nudge
    # >0: forgetting factor of the per-synapse RMS of its raw contrast that divides its step;
    # with momentum this is the adaptive local step (Adam written per synapse), bias-corrected
    normalize: float = 0.0
    normalize_floor: float = 1e-3  # added to the RMS so a quiet synapse does not blow up
    momentum: float = 0.0  # >0: each synapse steps on a running average of its own contrast
    # the magnitude a plastic synapse's efficacy may not exceed; a smaller cap keeps a readout
    # neuron out of saturation, where a nudge has no slope and nothing can move again
    scale_cap: float = SCALE_CAP
    qualified: bool = False  # opt-in: require free and teaching equation residuals
    damping: int = 3  # candidate numerical strategy: at most this many dt halvings
    # opt-in: a lesson teaches only the rows whose free answer differs from the label; a row the
    # net already answers as shown gets no nudged phase and no update: the lesson is the surprise
    surprise: bool = False
    # with ``surprise``, opt-in: a lesson's step is scaled by the share of its rows it taught, so
    # one wrong row of sixteen moves the net a sixteenth as far as sixteen do; the contrast and
    # the optimizer's running moments still read the taught rows alone
    surprise_share: bool = False
    # >0: in place of normalize_floor, each synapse's RMS gets this share of the RMS of its
    # projection (the block of synapses between its two neuron ranges) added, and each bias
    # this share of its range's; a constant floor binds where credit is faint (a deep module)
    # and is too small where it is strong, so the projection's own scale is the reference
    normalize_relative: float = 0.0
    # finite teaching only: the nudged phases run their whole ``nudged_steps`` instead of
    # stopping at ``tolerance``; a nudge's effect on a region several synapses from the output
    # moves less than a coarse tolerance in a sweep, and the opposite phases' common drift
    # cancels in the contrast, so the free phase may stay coarse
    nudged_fixed: bool = False
    # Optional projected teaching update. Zero leaves the original rule unchanged.
    drive_budget: float = 0.0  # summed learned projection drive in activation-logit units
    credit_window: int = 0  # opt-in regional reports and sustained low-contrast warnings
    credit_calibration: int = 0  # composed lessons between optional feedback calibration probes
    credit_transport: float = 0.0  # highest teaching-only gain for a change in apical return
    # opt-in (#238), a composed brain's: after each lesson this many times its rows (at least one
    # row), drawn from a reservoir of the lessons' rows kept over the life, each with the moments
    # its stream heard in its episode, are replayed on fresh streams and taught again under the
    # same rule (``Brain``); with ``surprise`` only the rows the brain now answers wrong move it.
    # A learner alone replays nothing.
    rehearsal: float = 0.0
    # the lesson rows the reservoir keeps, each with its episode: a uniform sample of every row
    rehearsal_capacity: int = 512
    # opt-in, a composed brain's free solves on the compiled CPU path: a row stops at the check
    # it qualifies and the activation is made in arithmetic that vectorizes
    # (``Brain.equilibrate``); the same equations, order and tolerance, other bits
    fast_settle: bool = False
    # opt-in, a composed brain's on the CPU (``cadence._moment``): the work around the solve
    # kernels of a moment (the recall memory's read, write and address lesson, the place store's
    # read, the carried gains' contrast) in compiled passes; the same equations, other bits
    compiled_moment: bool = False
    # with ``surprise``, opt-in, a learner of several slots: a taught row pulls only the slots
    # whose answer differs from their label. A labelled slot the answer already gives as shown is
    # left open at that row (``OPEN``): its target is what the slot says in the lesson's own
    # free phase, so no synapse learns that answer again from the row. With ``surprise_share``
    # the step is scaled by the share of the lesson's labelled slots it taught
    surprise_slots: bool = False

    # Fields this library no longer takes, each with the release that retired it, the one
    # value at which a saved config still loads (the law of this version) and what the learner
    # does instead. ``checkpoint.load`` refuses another saved value by name, and a composed
    # brain refuses the public name ``learning_<field>`` (``cadence._configuration.RETIRED``).
    RETIRED = MappingProxyType({
        "centered": ("0.85.0", True, "every lesson contrasts the +beta and -beta phases; "
                     "cadence-net 0.84.3 takes it"),
        "decay": ("0.85.0", 0.0, "no leak: a synapse moves on its contrast alone; cadence-net "
                  "0.84.3 takes it"),
        "initial_damping": ("0.93.0", 0, "every qualified phase starts at the full step of the "
                            "damping ladder; cadence 0.92.1 takes it"),
    })

    def __post_init__(self) -> None:
        # Config fields have host scalar semantics, including before a save/load.
        # NumPy float32 arithmetic must not silently differ from restored floats.
        for name in self.__slots__:
            value = getattr(self, name)
            if isinstance(value, np.integer):
                object.__setattr__(self, name, int(value))
            elif isinstance(value, np.floating):
                object.__setattr__(self, name, float(value))
        if not np.isfinite(self.rehearsal) or self.rehearsal < 0:
            raise ValueError("rehearsal must be finite and nonnegative")
        if (
            isinstance(self.rehearsal_capacity, bool)
            or not isinstance(self.rehearsal_capacity, int)
            or self.rehearsal_capacity < 1
        ):
            raise ValueError("rehearsal_capacity must be a positive integer")
        if self.eta_bias is None:
            # Unless chosen, the bias rate follows the synapse rate.
            if not np.isfinite(self.eta) or self.eta < 0:
                raise ValueError(
                    "beta must be finite and positive; learning rates finite and nonnegative"
                )
            object.__setattr__(self, "eta_bias", self.eta / 10.0)
        eta_bias = self.eta_bias
        assert eta_bias is not None
        if self.nudge not in ("quadratic", "cross_entropy"):
            raise ValueError("nudge must be 'quadratic' or 'cross_entropy'")
        if not np.isfinite(self.scale_cap) or self.scale_cap <= 0:
            raise ValueError("scale_cap must be finite and positive")
        if (
            not np.isfinite([self.beta, self.eta, eta_bias]).all()
            or self.beta <= 0
            or self.eta < 0
            or eta_bias < 0
        ):
            raise ValueError(
                "beta must be finite and positive; learning rates finite and nonnegative"
            )
        if not 0 <= self.normalize < 1:
            raise ValueError("normalize is a forgetting factor in [0, 1)")
        if not 0 <= self.momentum < 1:
            raise ValueError("momentum lies in [0, 1)")
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not np.isfinite(self.normalize_floor) or self.normalize_floor <= 0:
            raise ValueError("normalize_floor must be finite and positive")
        if not np.isfinite(self.normalize_relative) or self.normalize_relative < 0:
            raise ValueError("normalize_relative must be finite and nonnegative")
        if self.normalize_relative and not self.normalize:
            raise ValueError("normalize_relative needs normalize above zero")
        if not isinstance(self.nudged_fixed, bool):
            raise ValueError("nudged_fixed must be boolean")
        if isinstance(self.drive_budget, (bool, np.bool_)) or not (
            np.isfinite(self.drive_budget) and self.drive_budget >= 0
        ):
            raise ValueError("drive_budget must be finite and nonnegative")
        if (isinstance(self.credit_window, bool) or not isinstance(self.credit_window, int)
                or self.credit_window < 0):
            raise ValueError("credit_window must be a nonnegative integer")
        if (isinstance(self.credit_calibration, bool)
                or not isinstance(self.credit_calibration, int)
                or self.credit_calibration < 0):
            raise ValueError("credit_calibration must be a nonnegative integer")
        if isinstance(self.credit_transport, (bool, np.bool_)) or not (
            self.credit_transport == 0 or 1 <= self.credit_transport <= 6
        ):
            raise ValueError("credit_transport must be zero or a gain in [1, 6]")
        if not isinstance(self.fast_settle, bool):
            raise ValueError("fast_settle must be boolean")
        if not isinstance(self.compiled_moment, bool):
            raise ValueError("compiled_moment must be boolean")
        if self.tolerance is not None and (not np.isfinite(self.tolerance) or self.tolerance < 0):
            raise ValueError("tolerance must be finite and nonnegative, or None")
        if not isinstance(self.qualified, bool):
            raise ValueError("qualified must be boolean")
        if self.qualified and self.tolerance is None:
            raise ValueError("qualified learning requires a finite residual tolerance")
        if (
            isinstance(self.damping, bool)
            or not isinstance(self.damping, (int, np.integer))
            or self.damping < 0
        ):
            raise ValueError("damping must be a nonnegative integer")
        for name in ("free_steps", "nudged_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.normalize > 0 and max(self.eta, eta_bias) > 0.05:
            warnings.warn(
                "LearnerConfig with normalize > 0 and eta or eta_bias above 0.05: "
                "RMS normalization can make parameter steps much larger than raw contrasts "
                "suggest and may saturate the readout. Consider smaller rates; "
                "see docs/teach.md#rates-under-normalization.",
                RuntimeWarning,
                stacklevel=3,
            )
        if self.eta > 0 and eta_bias > self.eta:
            warnings.warn(
                f"LearnerConfig with eta_bias ({eta_bias:g}) above eta ({self.eta:g}): "
                "the bias step dominates the synapse step. The default couples "
                "eta_bias to eta / 10; when lowering eta through dataclasses.replace, "
                "set eta_bias too, or pass eta_bias=None to re-derive it. "
                "See docs/settling.md#7-every-knob.",
                RuntimeWarning,
                stacklevel=3,
            )
        if not isinstance(self.surprise_slots, bool):
            raise ValueError("surprise_slots must be boolean")
        if self.surprise_slots and not self.surprise:
            raise ValueError(
                "surprise_slots leaves the slots a surprise lesson's answer already gives as "
                "shown open: it needs surprise=True (learning_surprise)"
            )
        if self.surprise_share and not self.surprise:
            warnings.warn(
                "LearnerConfig with surprise_share=True and surprise=False: the share scales "
                "surprise lessons only, so it changes nothing here; set surprise=True "
                "(learning_surprise) to teach by surprise.",
                RuntimeWarning,
                stacklevel=3,
            )
        if self.qualified and self.nudged_steps < self.free_steps:
            warnings.warn(
                f"LearnerConfig with qualified=True and nudged_steps ({self.nudged_steps}) "
                f"below free_steps ({self.free_steps}): qualified teaching checks every "
                "phase against the full equations within its budget, and a nudged budget "
                "sized for finite teaching refuses lessons the free budget would settle. "
                "Set nudged_steps comparable to free_steps; "
                "see docs/settling.md#qualified-teaching-budgets.",
                RuntimeWarning,
                stacklevel=3,
            )

    def to_dict(self) -> dict[str, Any]:
        # a new setting at its neutral value is left out, so a record of a config without it
        # reads the same as before the setting existed
        return {
            k: getattr(self, k) for k in self.__slots__
            if not (k in _NEUTRAL and getattr(self, k) == _NEUTRAL[k])
        }


# A lesson's label for a motor slot it leaves open: the slot is neither judged nor pulled at that
# row (``Learner.step``; a learner of several slots).
OPEN = -1

_NEUTRAL: dict[str, Any] = {
    "normalize_relative": 0.0, "nudged_fixed": False, "rehearsal": 0.0, "rehearsal_capacity": 512,
    "surprise_share": False, "fast_settle": False, "compiled_moment": False,
    "drive_budget": 0.0, "credit_window": 0, "credit_calibration": 0, "credit_transport": 0.0,
    "surprise_slots": False,
}


# The rehearsal's reservoir (``LearnerConfig.rehearsal``), which the composed brain keeps: its
# draws, replacements and cut are keyed by counts, so a checkpoint continues them without a
# random state.
def _mixed(count: int) -> int:
    """A fixed pseudo-random 64-bit number for each count (splitmix64): the rehearsal's draws
    and the reservoir's replacements, the same after a checkpoint without a random state."""
    mask = (1 << 64) - 1
    z = (int(count) + 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return z ^ (z >> 31)


def _reservoir_slot(seen: int, kept: int, capacity: int) -> int | None:
    """Where a rehearsal reservoir of ``kept`` items puts the item offered as its ``seen``-th:
    after them within ``capacity``; beyond it in place of the item at a fixed draw from
    ``0..seen``, when the draw falls within ``capacity`` (None: the item is not kept), so the
    reservoir is a uniform sample of every item offered."""
    if kept < capacity:
        return kept
    slot = _mixed(seen) % (seen + 1)
    return slot if slot < capacity else None


def _reservoir_draws(draws: int, count: int, kept: int) -> np.ndarray:
    """The items of a reservoir of ``kept`` items that ``count`` rehearsal draws take, the draws
    counted on from ``draws``."""
    return np.array([_mixed(draws + i) % kept for i in range(count)], dtype=np.int64)


def _reservoir_cut(seen: int, kept: int, capacity: int) -> np.ndarray:
    """The items a reservoir of ``kept`` items keeps within ``capacity``: all of them, or a
    uniform choice keyed by the count of items seen (so the same after a checkpoint), in
    their order."""
    if kept <= capacity:
        return np.arange(kept)
    keys = [_mixed(seen + (1 << 40) + row) for row in range(kept)]
    return np.sort(np.argsort(keys, kind="stable")[:capacity])


@dataclass(frozen=True)
class LearnedState:
    free: BrainState | None
    nudged: BrainState | None
    opposite: BrainState | None = None  # the -beta phase
    # per offered row, True where the nudged phases ran, under ``surprise`` only; the three
    # states then hold those rows. A batch without a disagreeing row has ``free`` as ``nudged``
    # when the free phase judged it, and no state at all when the caller's answer did.
    taught: np.ndarray | None = None


_PHASE_KEYS = (
    "steps", "residual", "residual_checks", "damping_halvings", "stagnation_checks",
    "row_sweeps", "row_residual_checks",
)


def _rows(state: BrainState, rows: np.ndarray, drive: Any = None) -> BrainState:
    """A batched state restricted to the rows of a boolean mask: a state a launch made stays on
    the MLX device, and ``drive`` is those rows' own there; a state resting on a torch device
    stays there; any other comes to the host."""
    handle = state.device
    unread: Any = None
    if handle is not None and not isinstance(handle, _MlxState) and _resident(handle.get("s")):
        return BrainState(unread, unread, unread, state.steps, device=_torch_rows(handle, rows))
    change = state.activity_change
    if isinstance(handle, _MlxState):
        return BrainState(
            unread, unread, unread, state.steps,
            activity_change=None if change is None else np.asarray(change)[rows],
            device=handle["plan"].rows_of(handle, rows, drive),
        )
    return BrainState(
        np.asarray(state.v)[rows], np.asarray(state.activation)[rows],
        np.asarray(state.adaptation)[rows], state.steps,
        activity_change=None if change is None else np.asarray(change)[rows],
    )


def _state_rows(state: BrainState) -> int:
    """The rows of a batched state where ``_rows`` takes them: the device's shape while the
    state rests on a torch or MLX device (nothing comes to the host), else the host's."""
    handle = state.device
    if handle is not None and not isinstance(handle, _MlxState) and _resident(handle.get("s")):
        return int(handle["s"].shape[0])
    if isinstance(handle, _MlxState):
        return int(handle["vm"].shape[0])
    return int(np.atleast_2d(state.v).shape[0])


def _torch_rows(handle: dict[str, Any], rows: np.ndarray) -> dict[str, Any]:
    """A torch-resident state's handle restricted to the rows of a boolean mask, taken on the
    device: of a lesson that teaches some rows only the mask goes to the device."""
    import torch

    index = torch.as_tensor(np.flatnonzero(rows), dtype=torch.long, device=handle["s"].device)
    tensors = {key: handle[key].index_select(0, index) for key in ("v", "a", "s")}
    change = handle.get("change")

    def fetch(key: str) -> np.ndarray:  # the host copy, made when something reads it
        return np.asarray(tensors[key].cpu().double().numpy())

    return {**handle, **tensors, "fetch": fetch,
            "change": None if change is None else change.index_select(0, index)}


def _taken_rows(drive: Any, taught: np.ndarray) -> Any:
    """The rows of a drive a boolean mask marks; an MLX array takes their indices."""
    if type(drive).__module__ == "mlx.core":
        import mlx.core as mx

        return drive[mx.array(np.flatnonzero(taught).astype(np.int32))]
    return drive[taught]


def _restrict(state: BrainState, taught: np.ndarray | None, drive: Any = None) -> BrainState:
    """``state`` restricted to the taught rows, or itself when every row is taught; ``drive`` is
    those rows' own, where it is the one the state settled under."""
    return state if taught is None or bool(taught.all()) else _rows(state, taught, drive)


# The report of a lesson whose caller-read answer matches every label, by batch size and
# qualification (``Learner._untaught``): the same numbers at every such lesson.
_UNTAUGHT: dict[tuple[int, bool], dict[str, float]] = {}


def _taught_report(taught: np.ndarray | None, batch: int) -> dict[str, float]:
    """How many rows were offered, how many the lesson taught, and how many it agreed with."""
    count = float(batch if taught is None else int(taught.sum()))
    return {
        "attempted_presentations": float(batch),
        "accepted_presentations": count,
        "agreed_presentations": float(batch) - count,
    }


def _phase_report(
    phases: Mapping[str, Equilibrium], *, accepted: bool, qualified: bool
) -> dict[str, float]:
    report = {
        "accepted": float(accepted),
        "qualified": float(qualified and accepted),
        "qualification_required": float(qualified),
        "attempted_presentations": float(np.size(next(iter(phases.values())).residual)),
    }
    report["accepted_presentations"] = report["attempted_presentations"] if accepted else 0.0
    for name, phase in phases.items():
        rows = np.size(phase.residual)
        report[f"{name}_steps"] = float(phase.steps)
        report[f"{name}_residual"] = float(np.max(phase.residual))
        if qualified and name != "free":
            report[f"{name}_tolerance"] = phase.tolerance
        report[f"{name}_residual_checks"] = float(phase.residual_checks)
        report[f"{name}_damping_halvings"] = float(phase.damping_halvings)
        report[f"{name}_stagnation_checks"] = float(phase.stagnation_checks)
        report[f"{name}_row_sweeps"] = float(rows * phase.steps)
        report[f"{name}_row_residual_checks"] = float(rows * phase.residual_checks)
    report["total_steps"] = float(sum(phase.steps for phase in phases.values()))
    report["total_residual_checks"] = float(sum(phase.residual_checks for phase in phases.values()))
    report["total_stagnation_checks"] = float(sum(
        phase.stagnation_checks for phase in phases.values()
    ))
    report["total_row_sweeps"] = float(sum(
        np.size(phase.residual) * phase.steps for phase in phases.values()
    ))
    report["total_row_residual_checks"] = float(sum(
        np.size(phase.residual) * phase.residual_checks for phase in phases.values()
    ))
    return report


class LearningPhaseError(RuntimeError):
    """A refused lesson, retaining every attempted phase and its computational work.

    ``phase`` names the failed solve; ``phases`` contains the earlier and failed
    equilibria. ``report`` counts attempted presentations, phase sweeps,
    residual evaluations and complete-state stagnation comparisons.
    No parameter update or optimizer-history write has occurred.
    ``hint`` names a configuration cause when one is known, such as a nudged
    budget far below the free budget.
    """

    def __init__(
        self, phase: str, phases: Mapping[str, Equilibrium], hint: str | None = None,
        *, unresolved: int = 0,
    ) -> None:
        self.phase = phase
        self.phases = dict(phases)
        self.hint = hint
        self.report = _phase_report(phases, accepted=False, qualified=True)
        failed = phases[phase]
        if unresolved:
            self.report["unresolved_nudge_rows"] = float(unresolved)
            message = f"signed learning phases did not resolve the motor nudge in {unresolved} rows"
        else:
            message = (
                f"{phase} learning phase did not settle within {failed.steps} steps: "
                f"residual={float(np.max(failed.residual)):.6g}, tolerance={failed.tolerance:g}"
            )
        super().__init__(message + "; no learning update applied" + (f"; {hint}" if hint else ""))


class GraphHolder:
    """The current graph of every learner built on it.

    ``Learner.brain`` reads the graph held here, and a learner's update replaces it here in
    one assignment, after every check has passed: each learner on one holder settles and
    teaches the graph the latest update left, and a refused update replaces nothing. A
    learner built from a graph has a holder of its own; ``Learner.sharing`` builds one on
    another learner's holder. A checkpoint holds the graph, not the sharing.
    """

    def __init__(self, brain: Brain) -> None:
        self.brain = brain

    def __repr__(self) -> str:
        return f"GraphHolder({self.brain!r})"


@dataclass
class Learner:
    """Owns the plastic ``efficacy`` and ``bias`` of a brain and applies the learning rule.

    ``brain`` is read from the learner's ``holder`` (``GraphHolder``); ``Learner.sharing``
    builds a second learner on the same holder, so each one's updates reach the other.
    """

    brain: Brain
    outputs: Sequence[int]
    config: LearnerConfig = field(default_factory=LearnerConfig)
    plastic_synapses: np.ndarray | None = None  # bool per synapse; default all
    plastic_neurons: np.ndarray | None = None  # bool per neuron: whose bias moves and decays
    reciprocal: bool = True  # a synapse and its reverse share one efficacy: a reciprocal pair
    tie_groups: np.ndarray | None = None  # int per synapse (-1: none); a group shares one scale
    # float per synapse multiplying its step (default one): a fan-in scale, a per-projection
    # rate; a wide population's inbound synapses need a smaller step than a narrow one's. A rate
    # of zero holds the synapse: it takes no step of its own and the optimizer keeps its running
    # moments as they are, and a neuron whose every inbound synapse steps at zero holds its bias
    # the same way (``held``). A reciprocal pair steps by the mean of its two directions' steps,
    # so the pair holds where both are at zero; one alone takes half its partner's step
    synapse_rate: np.ndarray | None = None
    # the outputs as groups, each its own softmax choice, all nudged together: a count of
    # equal groups, or one size per group (a body's controller: a move of nine, a grip of two)
    slots: int | Sequence[int] = 1
    updates: int = 0
    contrast_updates: int = 0  # optimizer history excludes externally applied reward updates
    velocity: np.ndarray = field(init=False, repr=False)
    velocity_bias: np.ndarray = field(init=False, repr=False)
    second_moment: np.ndarray = field(init=False, repr=False)
    second_moment_bias: np.ndarray = field(init=False, repr=False)
    last_calibration: dict[str, Any] = field(default_factory=dict, init=False, repr=False)
    last_credit_calibration: dict[str, Any] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        outputs = np.asarray(list(self.outputs))
        if outputs.ndim != 1 or outputs.size == 0:
            raise ValueError("outputs must contain at least one neuron index")
        if not np.issubdtype(outputs.dtype, np.integer):
            raise ValueError("outputs must contain integer neuron indices")
        if (outputs < 0).any() or (outputs >= self.brain.connectome.n).any():
            raise ValueError("output neuron index is outside the connectome")
        if np.unique(outputs).size != outputs.size:
            raise ValueError("outputs must contain distinct neuron indices")
        self.output_index = outputs.astype(np.int64)
        self.output_mask = np.zeros(self.brain.connectome.n)
        self.output_mask[self.output_index] = 1.0
        if isinstance(self.slots, (int, np.integer)):
            if (
                isinstance(self.slots, bool)
                or self.slots < 1
                or len(self.output_index) % self.slots
            ):
                raise ValueError("slots must divide the number of output neurons")
            sizes = [len(self.output_index) // self.slots] * self.slots
        else:
            if any(isinstance(k, bool) or not isinstance(k, (int, np.integer)) for k in self.slots):
                raise ValueError("slot sizes must be integers")
            sizes = [int(k) for k in self.slots]
            if not sizes or min(sizes) < 1 or sum(sizes) != len(self.output_index):
                raise ValueError("slot sizes must be positive and add up to the output neurons")
        # The platform's index type: a 32-bit NumPy (a browser's Python) refuses int64 counts and
        # offsets in ``np.repeat`` and ``reduceat``; on a 64-bit platform it is int64.
        self.slot_sizes = np.asarray(sizes, dtype=np.intp)
        self.slot_offsets = np.concatenate([[0], np.cumsum(self.slot_sizes)[:-1]]).astype(np.intp)
        self.slot_count = len(sizes)  # ``slots`` keeps what was asked for
        self.slot_size = int(self.slot_sizes[0]) if len(set(sizes)) == 1 else 0  # equal, or not
        self.output_groups: np.ndarray | None = None
        if self.slot_count > 1:  # one softmax per slot: a whole utterance settles at once
            self.output_groups = np.full(self.brain.connectome.n, -1, dtype=np.int64)
            groups = np.repeat(np.arange(self.slot_count), self.slot_sizes)
            self.output_groups[self.output_index] = groups
        if self.plastic_synapses is None:
            self.plastic_synapses = np.ones(self.brain.connectome.synapses, dtype=bool)
        if self.plastic_neurons is None:
            self.plastic_neurons = np.ones(self.brain.connectome.n, dtype=bool)
        w = self.brain.connectome
        for name, size in (("plastic_synapses", w.synapses), ("plastic_neurons", w.n)):
            mask = np.asarray(getattr(self, name))
            if mask.shape != (size,) or mask.dtype != np.bool_:
                raise ValueError(f"{name} must be a boolean vector of length {size}")
            setattr(self, name, mask)
        if self.synapse_rate is not None:
            rate = np.asarray(self.synapse_rate, dtype=float)
            if rate.shape != (w.synapses,) or not np.isfinite(rate).all() or (rate < 0).any():
                raise ValueError(
                    f"synapse_rate must be a finite nonnegative vector of length {w.synapses}"
                )
            self.synapse_rate = rate
        self.second_moment = np.zeros(w.synapses)  # per synapse, for normalized steps
        self.second_moment_bias = np.zeros(w.n)
        self.velocity = np.zeros(w.synapses)  # per synapse, for momentum
        self.velocity_bias = np.zeros(w.n)
        self.reverse = np.full(w.synapses, -1, dtype=np.int64)
        if self.reciprocal and w.synapses:
            key = w.post * w.n + w.pre
            reverse_key = w.pre * w.n + w.post
            order = np.argsort(key)
            hit = np.searchsorted(key[order], reverse_key)
            hit = np.minimum(hit, len(order) - 1)
            found = key[order][hit] == reverse_key
            self.reverse[found] = order[hit[found]]
        # Index arrays for the update, made once: the paired synapses and the tied members,
        # so an update touches those and not every synapse of a wide net.
        self._paired = np.flatnonzero(self.reverse >= 0)
        self._paired_reverse = self.reverse[self._paired]
        if not np.array_equal(self.reverse[self._paired_reverse], self._paired):
            raise ValueError(
                "reciprocal learning needs unique pairs; merge with from_synapses first"
            )
        self._members = np.zeros(0, dtype=np.int64)
        self._member_groups = np.zeros(0, dtype=np.int64)
        self._member_count = np.zeros(0)
        if self.tie_groups is not None:
            groups = np.asarray(self.tie_groups)
            if (
                groups.shape != (w.synapses,)
                or not np.issubdtype(groups.dtype, np.integer)
                or (groups < -1).any()
            ):
                raise ValueError("tie_groups must be an integer per synapse, -1 for untied")
            self.tie_groups = groups.copy()
            members = np.flatnonzero(groups >= 0)
            partners = self.reverse[members]
            self._members = np.union1d(members, partners[partners >= 0])
            if len(self._members):
                # Close explicit ties over reciprocal partners. Compact IDs avoid allocating
                # an array up to the largest user-supplied label, and overlapping ties compose.
                parent = {int(i): int(i) for i in self._members}

                def root(i: int) -> int:
                    while parent[i] != i:
                        parent[i] = parent[parent[i]]
                        i = parent[i]
                    return i

                representatives: dict[int, int] = {}
                for i in self._members:
                    if self.reverse[i] >= 0:
                        parent[root(int(i))] = root(int(self.reverse[i]))
                    group = int(groups[i])
                    if group >= 0:
                        representative = representatives.setdefault(group, int(i))
                        parent[root(int(i))] = root(representative)
                _, self._member_groups = np.unique(
                    [root(int(i)) for i in self._members], return_inverse=True
                )
                self._member_count = np.bincount(self._member_groups).astype(float)

    @property
    def holder(self) -> GraphHolder:
        """The holder of this learner's current graph, shared by the learners built on it."""
        holder: GraphHolder = self.__dict__["_holder"]
        return holder

    @classmethod
    def sharing(cls, other: Learner, outputs: Sequence[int], **options: Any) -> Learner:
        """A learner on ``other``'s holder: it settles and teaches the graph ``other`` holds,
        and each one's updates replace the graph both read. ``options`` are the constructor's
        fields after ``outputs`` (``config``, ``plastic_synapses``, ``slots``, ...); masks
        that keep the two learners' synapses apart keep one's decay off the other's."""
        learner = cls(other.brain, outputs, **options)
        learner.__dict__["_holder"] = other.holder
        return learner

    # -- phases

    def free(self, drive: np.ndarray, warm: BrainState | None = None) -> BrainState:
        """Settle with the input stimulated and nothing else: the net's own answer.

        ``warm`` starts settling from an earlier state instead of rest,
        say the state the same inputs settled to on the previous pass. Within
        one attracting basin this can save steps; multiple attractors can
        give different answers from different starts.
        """
        cfg = self.config
        if cfg.qualified:
            phase = self._qualified_phase(drive, warm, cfg.free_steps)
            if not np.all(phase.qualified):
                raise LearningPhaseError("free", {"free": phase})
            return replace(phase.state, steps=phase.steps)
        return self.brain.settle_batch(
            drive, steps=cfg.free_steps, state=warm, tolerance=cfg.tolerance
        )

    def nudge_for(
        self,
        target: np.ndarray,
        beta: float,
        weight: np.ndarray | None = None,
        apical_gain: np.ndarray | None = None,
    ) -> Nudge:
        cfg = self.config
        temperature = cfg.temperature if cfg.nudge == "cross_entropy" else None
        # With several slots each slot's nudge carries beta / slots, so the contrast over 2 beta is
        # the gradient of the mean loss over the slots and eta means the same at any slot count.
        return Nudge(
            target,
            self.output_mask,
            beta / self.slot_count,
            softmax_temperature=temperature,
            weight=weight,
            groups=self.output_groups,
            apical_gain=apical_gain,
        )

    def nudged(
        self,
        drive: np.ndarray,
        free: BrainState,
        target: np.ndarray,
        sign: float = 1.0,
        weight: np.ndarray | None = None,
    ) -> BrainState:
        """From the free state, settle with the output neurons pulled toward ``target``.

        ``sign`` of -1 pushes them away instead: the opposite phase of a centered
        contrast. ``weight`` scales the pull row by row (an advantage, when the
        target is an action that was taken).
        """
        # an apical compartment passes the nudge's change at the gain the free phase set
        held = self.brain.apical_gain(drive, free, own_precision=True)
        return self._nudged(
            drive, free, self.nudge_for(target, sign * self.config.beta, weight, held),
            "nudged" if sign >= 0 else "opposite",
        )

    def _diagnostic(
        self, drive: np.ndarray, state: BrainState, nudge: Nudge | None = None
    ) -> np.ndarray:
        """A finite phase's residual for its report: in a device brain's own precision, since it
        counts work and certifies nothing, and a float64 copy of the kernel would pay float64."""
        return self.brain.residual(drive, state, nudge=nudge, own_precision=True)

    def _nudged(
        self, drive: np.ndarray, free: BrainState, nudge: Nudge, name: str
    ) -> BrainState:
        """The phase ``name`` (``nudged`` or ``opposite``) under ``nudge``, from the free state;
        the caller built the nudge, so a check that follows can read the same one."""
        cfg = self.config
        if cfg.qualified:
            phase = self._qualified_phase(drive, free, cfg.nudged_steps, nudge)
            if not np.all(phase.qualified):
                raise LearningPhaseError(name, {name: phase}, self._nudged_budget_hint())
            return replace(phase.state, steps=phase.steps)
        return self.brain.settle_batch(
            drive,
            steps=cfg.nudged_steps,
            state=free,
            nudge=nudge,
            tolerance=self._finite_nudge_tolerance(nudge),
        )

    def _finite_nudge_tolerance(self, nudge: Nudge) -> float | None:
        """Do not stop at a movement threshold too coarse to see a small motor pull.

        From a fixed point, the first sweep can move a directly taught output
        by at most dt times the force times the activation's Lipschitz bound.
        Hidden units have not received that movement yet. In this case run
        both signs for the caller's whole finite budget, like nudged_fixed.
        """
        cfg = self.config
        tolerance = cfg.tolerance
        if cfg.nudged_fixed or not tolerance:
            return None
        if nudge.anchor_gain is None:
            rule = self.brain.neuron_model
            weight = 1.0 if nudge.weight is None else float(np.max(np.abs(nudge.weight)))
            span = 1.0 if cfg.nudge == "cross_entropy" else 1.0 + rule.leak
            move = abs(nudge.beta) * weight * span * rule.dt * lipschitz_constant(rule)
            if move <= tolerance:
                return None
        return tolerance

    def _nudged_budget_hint(self) -> str | None:
        """Name the budget mismatch when a refused nudged phase had less room than the free one."""
        cfg = self.config
        if cfg.nudged_steps >= cfg.free_steps:
            return None
        return (
            f"the nudged budget ({cfg.nudged_steps}) is below the free budget "
            f"({cfg.free_steps}); qualified nudged phases must resolve the motor pull, "
            "see docs/settling.md#qualified-teaching-budgets"
        )

    def _qualified_phase(
        self, drive: np.ndarray, state: BrainState | None, budget: int,
        nudge: Nudge | None = None,
    ) -> Equilibrium:
        cfg = self.config
        if cfg.tolerance is None:
            raise ValueError("qualified learning requires a finite residual tolerance")
        tolerance = cfg.tolerance
        if nudge is not None and state is not None:
            pull = self._pull_size(nudge, state)
            if (pull > 0).any():
                tolerance = min(tolerance, _NUDGE_RESIDUAL_SHARE * float(pull[pull > 0].min()))
        return self.brain.equilibrate(
            drive, state=state, budget=budget, tolerance=tolerance,
            nudge=nudge, damping=cfg.damping,
        )

    def _transport_reference(
        self, drive: np.ndarray, ordinary: BrainState,
    ) -> tuple[BrainState, Equilibrium | None, dict[str, float]]:
        """Seek a precise zero-force reference without changing ordinary play."""
        if not self.config.credit_transport or not self.config.nudged_steps:
            return ordinary, None, {}
        budget = min(self.config.free_steps, 160)
        if self.brain.apical is None or budget < 1:
            return ordinary, None, {
                "credit_transport_reference_sweeps": 0.,
                "credit_transport_no_apical": float(self.brain.apical is None),
            }
        result = self.brain.equilibrate(
            drive, state=ordinary, budget=budget, tolerance=2e-7, chunk=16,
        )
        sweeps = result.row_sweeps if result.row_sweeps is not None else len(drive) * result.steps
        report = {"credit_transport_reference_sweeps": float(sweeps),
                  "credit_transport_reference_checks": float(result.residual_checks),
                  "credit_transport_reference_residual": float(result.residual.max())}
        if not result.qualified.all():
            report["credit_transport_reference_refused"] = 1.
            return ordinary, None, report
        return result.state, result, report

    def _transport_signs(
        self, drive: np.ndarray, free: BrainState, pull: Nudge, reference: Equilibrium | None,
    ) -> tuple[tuple[Equilibrium, Equilibrium] | None, dict[str, float]]:
        if reference is None:
            return None, {"credit_transport_factor": 0.} if self.config.credit_transport else {}
        return transport_contrast(
            self.brain, drive, free, pull, self.config.credit_transport,
            min(160, self.config.nudged_steps),
        )

    def _transport_outcome(self, transport: dict[str, float]) -> None:
        """Say where ``credit_transport`` admitted no factor and the lesson ran the ordinary
        signed phases: ``credit_transport_refused`` joins the lesson's report, one for such a
        lesson and zero where a factor was admitted. A run of ``credit_window`` such lessons
        (15 where no window is set) warns once, with what refused the latest; an admitted
        factor ends the run. The run's length is a diagnostic and is not saved, so a report
        stays a function of its lesson."""
        if not self.config.credit_transport or "credit_transport_factor" not in transport:
            return
        refused = not transport["credit_transport_factor"] > 0.0
        transport["credit_transport_refused"] = float(refused)
        run = self.__dict__["_transport_refusals"] = (
            self.__dict__.get("_transport_refusals", 0) + 1 if refused else 0
        )
        if run != (self.config.credit_window or _TRANSPORT_WINDOW):
            return
        cfg = self.config
        if transport.get("credit_transport_no_apical"):
            why = "the graph has no apical compartment, and only an apical graph has a branch"
        elif not cfg.nudged_steps:
            why = "the signed phases have a budget of no sweeps"
        elif transport.get("credit_transport_reference_refused"):
            why = (
                "the zero-force reference did not qualify (residual "
                f"{transport.get('credit_transport_reference_residual', float('nan')):.3g} "
                f"against 2e-07 within {min(cfg.free_steps, 160)} sweeps)"
            )
        else:
            why = (
                f"none of the {int(transport.get('credit_transport_trials', 0.0))} candidate "
                f"solves of the latest lesson was admitted within {min(160, cfg.nudged_steps)} "
                "signed sweeps"
            )
        warnings.warn(
            f"credit_transport admitted no factor in {run} lessons in a row, which ran "
            f"the ordinary signed phases: {why}. The lesson reports hold credit_transport_factor "
            "and the credit_transport_reference_* fields; see "
            "docs/settling.md#transporting-a-correction-without-amplifying-ordinary-return.",
            RuntimeWarning,
            stacklevel=4,
        )

    def _pull_size(self, nudge: Nudge, free: BrainState) -> np.ndarray:
        """Peak absolute teaching drive per row, including temperature, weights and open slots."""
        activity = np.atleast_2d(_on_host(free, "activation"))
        return np.asarray(np.max(np.abs(nudge.drive(activity)), axis=1))

    def _labels(self, labels: np.ndarray, open: bool = False) -> np.ndarray:
        """Validated class labels, ``(batch,)`` or with several slots ``(batch, slots)``. With
        ``open`` (a lesson's labels) a slotted learner also takes ``OPEN`` (-1) in a slot: the
        lesson leaves that slot of that row open, neither judged nor pulled; a row keeps at
        least one labelled slot."""
        labels = np.asarray(labels)
        if labels.dtype == np.int64 and labels.ndim == 1 and self.slot_count == 1 and labels.size:
            # one slot's labels of the kind returned: the checks below in two reductions
            if labels.min() < 0 or labels.max() >= self.slot_size:
                raise ValueError("a label lies outside its output slot's choices")
            return labels
        if self.slot_count > 1:
            if labels.ndim != 2 or labels.shape[1] != self.slot_count:
                raise ValueError("a slotted learner takes labels shaped (batch, slots)")
        elif labels.ndim != 1:
            raise ValueError("labels must have shape (batch,) for a single output slot")
        if not np.issubdtype(labels.dtype, np.integer):
            raise ValueError("labels must be integer class indices")
        if (labels >= self.slot_sizes).any():
            raise ValueError("a label lies outside its output slot's choices")
        if (labels < 0).any():
            if not open or self.slot_count == 1 or (labels < OPEN).any():
                raise ValueError("a label lies outside its output slot's choices")
            if (labels < 0).all(axis=1).any():
                raise ValueError("a lesson's row labels at least one slot: every slot is open")
        return labels.astype(np.int64, copy=False)

    def soft_targets(self, probabilities: Any) -> np.ndarray:
        """Per-neuron target activation for a distribution over each row's actions: ``(batch,
        outputs)``, one column per output neuron in the order of ``output_index``, nonnegative,
        and summing to one over each slot's columns (with one slot, over the row). A one-hot row
        is the target ``targets`` gives its label."""
        p = np.asarray(probabilities, dtype=float)
        if p.ndim != 2 or p.shape[1] != len(self.output_index):
            raise ValueError(
                "targets must have shape (batch, outputs): one probability per output neuron"
            )
        if not np.isfinite(p).all() or (p < 0).any():
            raise ValueError("target probabilities must be finite and nonnegative")
        if len(p) and not np.allclose(
            np.add.reduceat(p, self.slot_offsets, axis=1), 1.0, rtol=0.0, atol=1e-6
        ):
            raise ValueError("target probabilities must sum to one over each output slot")
        target = np.zeros((len(p), self.brain.connectome.n))
        target[:, self.output_index] = p
        return target

    def targets(self, labels: np.ndarray) -> np.ndarray:
        """Per-neuron target activation for class labels: ``(batch,)``, or ``(batch, slots)``.
        A slot a lesson leaves open (``OPEN``) holds no target here: ``_open_targets`` gives it
        the slot's own answer once the free phase has settled."""
        labels = self._labels(labels, open=True)
        batch = len(labels)
        target = np.zeros((batch, self.brain.connectome.n))
        target[:, self.output_index] = 0.0
        if self.slot_count > 1:
            if labels.size and labels.min() < 0:  # the open slots hold no target
                rows, slots = np.nonzero(labels >= 0)
                shown = labels[rows, slots] + self.slot_offsets[slots]
                target[rows, self.output_index[shown]] = 1.0
                return target
            neurons = self.output_index[labels + self.slot_offsets[None, :]]
            target[np.arange(batch)[:, None], neurons] = 1.0
        else:
            target[np.arange(batch), self.output_index[labels]] = 1.0
        return target

    def _open_targets(
        self, target: np.ndarray, free: BrainState, open: np.ndarray | None
    ) -> np.ndarray:
        """``target`` with every slot the lesson leaves open (``open``, ``(rows, slots)``, True
        at a label of ``OPEN``) holding what the slot says in the free phase ``free``: its own
        softmax under the cross-entropy nudge, its own activation under the quadratic one. The
        pull on an open slot is then zero at the free state, and the slot moves with the rest
        of the net through the nudged phases: the lesson teaches it nothing of its own."""
        if open is None or not open.any():
            return target
        cfg = self.config
        activity = np.atleast_2d(np.asarray(free.part(self.output_index), dtype=float))
        if len(activity) != len(target) or open.shape != (len(target), self.slot_count):
            raise ValueError("the open slots, the targets and the free state hold the same rows")
        target = np.array(target, dtype=float)
        for k in np.flatnonzero(open.any(axis=0)):
            rows = np.flatnonzero(open[:, k])
            start = int(self.slot_offsets[k])
            columns = np.arange(start, start + int(self.slot_sizes[k]))
            own = activity[np.ix_(rows, columns)]
            if cfg.nudge == "cross_entropy":
                z = own / cfg.temperature
                z -= z.max(axis=1, keepdims=True)
                own = np.exp(z)
                own /= own.sum(axis=1, keepdims=True)
            target[np.ix_(rows, self.output_index[columns])] = own
        return target

    # -- the rule

    def _validate_phases(
        self, free: BrainState, nudged: BrainState, opposite: BrainState | None
    ) -> None:
        """A contrast pairs the same streams, never NumPy's broadcast rows.

        Read resident tensor shapes without fetching activations from a device.
        The check covers shapes only; it certifies neither equilibrium nor provenance.
        """
        shapes = []
        for state in (free, nudged) if opposite is None else (free, nudged, opposite):
            activation = state.__dict__.get("activation")
            if activation is None and state.device is not None and "s" in state.device:
                shape = tuple(state.device["s"].shape)
            else:
                shape = np.asarray(state.activation).shape
            shapes.append(shape)
        shape = shapes[0]
        if (len(shape) != 2 or shape[0] == 0 or shape[1] != self.brain.connectome.n
                or any(other != shape for other in shapes[1:])):
            raise ValueError("all phases must have the same nonempty (batch, neurons) shape")

    def contrast(
        self, free: BrainState, nudged: BrainState, opposite: BrainState | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The per-synapse and per-neuron differences the rule reads, already divided by beta.

        One-sided: ``(nudged - free) / beta``. Centered: ``(nudged - opposite) / (2 beta)``.
        """
        self._validate_phases(free, nudged, opposite)
        w = self.brain.connectome
        beta = self.config.beta
        minus_state, span = (free, beta) if opposite is None else (opposite, 2.0 * beta)
        on_device = None if self.brain._small_contrast(nudged) else self.brain.contrast_on_device(
            nudged, minus_state
        )
        if on_device is not None:  # both phases still on the accelerator: read the contrast there
            edges, neurons = on_device
            assert nudged.device is not None
            batch = int(nudged.device["s"].shape[0])
            return edges / (batch * span), neurons / (batch * span)
        s_plus, s_minus = nudged.activation, minus_state.activation
        if self.brain._blocked and w.synapses > 4 * w.n:
            if self.config.compiled_moment and _compiled_passes():
                # the compiled moment's contrast: the same products in one compiled pass, which
                # its lesson in one call makes too (``_moment.taught_lesson``)
                from . import _moment

                found = _moment.contrast(self.brain.layout, s_plus, s_minus, span)
                if found is not None:
                    return found
            gram = block_contrast(self.brain.layout, s_plus, s_minus, len(s_plus) * span)
            return gram, (s_plus - s_minus).mean(axis=0) / span
        if not self.brain._blocked:
            # Sparse graphs must not materialize the layout's potentially n-by-n matrix.
            # Bound each temporary to about one million batch/synapse entries.
            edges = np.empty(w.synapses)
            chunk = max(1, 1_000_000 // len(s_plus))
            for start in range(0, w.synapses, chunk):
                pre, post = w.pre[start : start + chunk], w.post[start : start + chunk]
                a_plus, a_minus = s_plus[:, pre], s_minus[:, pre]
                b_plus, b_minus = s_plus[:, post], s_minus[:, post]
                products = a_plus * (b_plus - b_minus) + (a_plus - a_minus) * b_minus
                edges[start : start + chunk] = products.mean(axis=0) / span
            return edges, (s_plus - s_minus).mean(axis=0) / span
        a_plus, a_minus = s_plus[:, w.pre], s_minus[:, w.pre]
        b_plus, b_minus = s_plus[:, w.post], s_minus[:, w.post]
        products = a_plus * (b_plus - b_minus) + (a_plus - a_minus) * b_minus
        return products.mean(axis=0) / span, (s_plus - s_minus).mean(axis=0) / span

    def contrast_rows(
        self, free: BrainState, nudged: BrainState, opposite: BrainState | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The same differences as ``contrast``, one row per batch element: ``(batch, edges)``
        and ``(batch, n)``. What a per-row eligibility trace reads."""
        self._validate_phases(free, nudged, opposite)
        w = self.brain.connectome
        beta = self.config.beta
        s_plus = nudged.activation
        if opposite is None:
            s_minus, span = free.activation, beta
        else:
            s_minus, span = opposite.activation, 2.0 * beta
        a_plus, a_minus = s_plus[:, w.pre], s_minus[:, w.pre]
        b_plus, b_minus = s_plus[:, w.post], s_minus[:, w.post]
        hebb = a_plus * (b_plus - b_minus) + (a_plus - a_minus) * b_minus
        return hebb / span, (s_plus - s_minus) / span

    def held(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """What a rate of zero holds (``synapse_rate``): the synapses at rate zero, and the neurons
        whose every inbound synapse steps at zero, whose biases take no step either. A neuron no
        synapse reaches is held by none. A held synapse or bias keeps its optimizer moments as they
        are. A synapse is named by its rate alone: one direction of a reciprocal pair at zero is
        named and keeps its moments, and takes half its partner's step through the pair's mean.
        ``(None, None)`` where no rate is zero."""
        rate = self.synapse_rate
        if rate is None or not len(rate) or float(np.min(rate)) > 0:
            return None, None
        zero = np.asarray(rate) == 0
        w = self.brain.connectome
        inbound = np.bincount(w.post, minlength=w.n)
        stopped = np.bincount(w.post[zero], minlength=w.n)
        neurons = (inbound > 0) & (stopped == inbound)
        return zero, (neurons if neurons.any() else None)

    def _stepping_neurons(self) -> np.ndarray:
        """The neurons whose biases move: the plastic ones a rate of zero does not hold."""
        assert self.plastic_neurons is not None
        neurons = self.held()[1]
        return self.plastic_neurons if neurons is None else self.plastic_neurons & ~neurons

    def _hold_moments(self, before: Mapping[str, np.ndarray]) -> None:
        """Give the synapses and neurons a rate of zero holds (``held``) their moments of
        ``before`` back, after an update wrote the others."""
        synapses, neurons = self.held()
        for name, mask in (("velocity", synapses), ("second_moment", synapses),
                           ("velocity_bias", neurons), ("second_moment_bias", neurons)):
            if mask is not None and getattr(self, name) is not before[name]:
                setattr(self, name, np.where(mask, before[name], getattr(self, name)))

    def apply(
        self, delta_scale: np.ndarray, delta_bias: np.ndarray, usual: np.ndarray | None = None
    ) -> dict[str, float]:
        """Apply a per-synapse and per-neuron step: masks, tying, decay, bounds; then set the brain.

        This is the last half of ``update``; a rule that computes its own step (a
        three-factor trace, say) hands it here so every learner shares one notion of
        which synapses move, how a tied pair moves, and what bounds hold. With ``usual``, one
        activity per neuron, the step is taken about it: each bias also steps by minus the drive
        its neuron's synapses gained at those activities, so that at them nothing but
        ``delta_bias`` changes.
        """
        return self._apply(delta_scale, delta_bias, usual=usual)

    def _drive_gained(self, moved: np.ndarray, usual: np.ndarray) -> np.ndarray:
        """The drive each neuron gains at the activities ``usual`` from its synapses' efficacies
        moving by ``moved``; a synapse on the apical compartment adds none."""
        w = self.brain.connectome
        drive = moved * self.brain._gain_pre * usual[w.pre]
        if self.brain.apical is not None:
            drive[self.brain.apical.synapses] = 0.0
        return np.bincount(w.post, weights=drive, minlength=w.n)

    def _apply(
        self, delta_scale: np.ndarray, delta_bias: np.ndarray, free: BrainState | None = None,
        usual: np.ndarray | None = None,
    ) -> dict[str, float]:
        cfg = self.config
        assert self.plastic_synapses is not None
        all_trainable = bool(self.plastic_synapses.all())
        delta_scale = np.asarray(delta_scale, dtype=float)
        delta_bias = np.asarray(delta_bias, dtype=float)
        if (
            delta_scale.shape != (self.brain.connectome.synapses,)
            or delta_bias.shape != (self.brain.connectome.n,)
            or not np.isfinite(delta_scale).all()
            or not np.isfinite(delta_bias).all()
        ):
            raise ValueError("steps must be finite vectors, one per synapse and one per neuron")
        if (all_trainable and self.synapse_rate is None and not len(self._members)
                and free is None and len(delta_scale) and self.brain._torch is None
                and _compiled_passes()):
            return self._compiled_apply(delta_scale, delta_bias, usual)  # writes into neither
        delta_scale = np.array(delta_scale, dtype=float)  # this update's own copy
        if not all_trainable:
            delta_scale[~self.plastic_synapses] = 0.0
        if self.synapse_rate is not None:  # each synapse's own step, before tying
            delta_scale *= self.synapse_rate
        if len(self._paired):  # one synapse, one weight: both directions move by the same amount
            mean = 0.5 * (delta_scale[self._paired] + delta_scale[self._paired_reverse])
            delta_scale[self._paired] = mean
        if len(self._members):  # a group moves by the mean of its members' contrasts
            total = np.bincount(self._member_groups, weights=delta_scale[self._members])
            delta_scale[self._members] = (total / np.maximum(self._member_count, 1.0))[
                self._member_groups
            ]
        if not all_trainable:  # tying never moves a frozen synapse
            delta_scale[~self.plastic_synapses] = 0.0
        if not np.isfinite(delta_scale).all():
            raise ValueError("scaled and tied steps must remain finite")
        prior = self.brain.efficacy
        scale = prior + delta_scale
        cap = cfg.scale_cap
        scale = np.where(self.plastic_synapses, np.clip(scale, -cap, cap), scale)
        limited = 0
        if free is not None and np.any(delta_scale):
            scale, limited = self._limit_drive(scale, free)
            delta_scale = scale - prior
        if usual is not None:
            delta_bias = delta_bias - self._drive_gained(scale - prior, usual)
        delta_bias = np.where(self._stepping_neurons(), delta_bias, 0.0)
        bias = self.brain.bias + delta_bias
        kernel = self.brain._torch
        if kernel is None:
            self.brain = self.brain.with_parameters(efficacy=scale, bias=bias)
        else:
            # The kernel keeps the parameters on its device and is updated in place, so a
            # state that rests on it continues there; rebuilding the brain would re-upload
            # every weight and strand every settled state on a kernel no longer used.
            torch = kernel.torch
            self.brain = self.brain._with_device_parameters(
                torch.from_numpy(np.ascontiguousarray(scale)).to(kernel.device, kernel.param_dtype),
                torch.from_numpy(np.ascontiguousarray(bias)).to(kernel.device, kernel.param_dtype),
            )
        self.updates += 1
        report = {
            "scale_step": float(np.abs(delta_scale).mean()) if delta_scale.size else 0.0,
            "bias_step": float(np.abs(delta_bias).mean()),
        }
        if free is not None:
            report["drive_limited_projections"] = float(limited)
        return report

    def _credit_plan(self) -> CreditPlan:
        graph = self.brain.connectome
        held = self.__dict__.get("_credit_anatomy")
        if held is None or held[0] is not graph:
            held = (graph, CreditPlan.build(graph, self.output_index))
            self.__dict__["_credit_anatomy"] = held
        return cast(CreditPlan, held[1])

    def _limit_drive(self, scale: np.ndarray, free: BrainState) -> tuple[np.ndarray, int]:
        brain = self.brain
        layout = brain.layout
        if layout.fragments:
            # one block over the whole matrix in place of the projections: the budget would
            # read the whole graph as one projection, from a dense array of n by n entries
            raise ValueError(
                "drive_budget gives each projection into a hidden region a share of that "
                "region's budget, and this connectome's layout holds none: its contiguous "
                f"populations cut it into {layout.fragments} blocks, more than the layout "
                "takes, so it is one block over the whole matrix. Name fewer contiguous "
                "populations (drop the ones that only wired the connectome), or set the "
                "budget to 0 (learning_drive_budget=0)"
            )
        plan = self._credit_plan()
        assert self.plastic_synapses is not None
        adjustable = self.plastic_synapses.copy()
        held = self.held()[0]
        if held is not None:
            adjustable &= ~held
        # A projection constraint must not move a frozen tied partner or undo a tie.
        adjustable[self._paired] &= adjustable[self._paired_reverse]
        if len(self._members):
            complete = np.ones(len(self._member_count), dtype=bool)
            np.logical_and.at(complete, self._member_groups, adjustable[self._members])
            adjustable[self._members] &= complete[self._member_groups]
        kept = self.__dict__.get("_credit_projection_groups")
        if kept is None or kept[0] is not layout:
            kept = (layout, projection_groups(
                layout, self._paired, self._paired_reverse, self._members,
                self._member_groups, len(self._member_count),
            ))
            self.__dict__["_credit_projection_groups"] = kept
        measured = np.zeros(layout.pairs, dtype=bool)
        monitored = adjustable & plan.hidden[brain.connectome.post]
        gain = brain._gain_pre
        voltage = np.full(layout.ranges, self.config.drive_budget / brain.neuron_model.slope)
        if brain.apical is not None:
            # Apical RMS is already bounded relative to the basal RMS. Budget
            # basal drive separately and leave room for that extra contribution.
            # Capping raw apical weights here can choke a tied motor readout.
            monitored &= ~brain.apical.synapses
            gain = np.where(brain.apical.synapses, 0.0, gain)
            if brain.apical.pool_fractions is None:
                voltage /= 1.0 + brain.apical.fraction
            else:
                fraction = np.zeros(brain.connectome.n)
                pools = zip(brain.apical.fractions, brain.apical.members, strict=True)
                for value, members in pools:
                    fraction[members] = value
                voltage /= 1.0 + np.maximum.reduceat(fraction, layout.starts[:-1])
        measured[layout.block_of_edge[monitored]] = True
        return limit_projections(
            layout, scale, gain, _on_host(free, "activation"), adjustable, measured,
            kept[1], voltage,
        )

    def _report_credit(
        self, free: BrainState, nudged: BrainState, opposite: BrainState
    ) -> dict[str, float]:
        window = self.config.credit_window
        if not window:
            return {}
        movement = np.abs(_on_host(nudged, "activation") - _on_host(opposite, "activation"))
        voltage = np.abs(_on_host(nudged, "v") - _on_host(opposite, "v"))
        with np.errstate(over="ignore"):
            slope = self.brain.neuron_model.slope_at(_on_host(free, "v"))
        motor = float(movement[:, self.output_index].mean())
        report = {"credit_motor_contrast": motor,
                  "credit_motor_voltage_contrast": float(voltage[:, self.output_index].mean())}
        assert self.plastic_synapses is not None
        graph = self.brain.connectome
        edges = self.plastic_synapses
        if self.synapse_rate is not None:
            edges = edges & (self.synapse_rate > 0)
        plastic = (np.bincount(graph.post[edges], minlength=graph.n) > 0) | self._stepping_neurons()
        streaks = self.__dict__.setdefault("_credit_streaks", {})
        stalled = []
        plan = self._credit_plan()
        for name, index in plan.regions:
            index = index[plastic[index]]
            if not len(index):
                streaks.pop(name, None)
                continue
            region = float(movement[:, index].mean())
            distances = plan.motor_distance[index]
            reachable = distances >= 0
            report[f"credit_{name}_contrast"] = region
            report[f"credit_{name}_voltage_contrast"] = float(voltage[:, index].mean())
            report[f"credit_{name}_slope"] = float(slope[:, index].mean())
            report[f"credit_{name}_return_share"] = float(reachable.mean())
            report[f"credit_{name}_max_return_hops"] = float(distances.max())
            if motor > 0.0:
                streaks[name] = streaks.get(name, 0) + 1 if region <= 1e-3 * motor else 0
                if streaks[name] == window:
                    stalled.append(name if reachable.all() else f"{name} (incomplete return path)")
        if stalled:
            warnings.warn(
                f"motor teaching contrast has not measurably reached {', '.join(stalled)} "
                f"over {window} lessons with motor movement", RuntimeWarning, stacklevel=3,
            )
        return report

    def calibrate_credit(
        self, drive: np.ndarray, *, budget: int = 96, apply: bool = True
    ) -> dict[str, Any]:
        """Calibrate existing feedback and hidden bias on held drives, without labels.

        An admitted adjustment affects both subsequent action and teaching. Candidate
        probes qualify on the original equations at the graph's live time step.
        Use ``apply=False`` to inspect the same search without changing the graph.
        """
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 16:
            raise ValueError("credit calibration budget must be an integer of at least 16")
        inputs = np.atleast_2d(_host_copy(drive) if _resident(drive) else np.asarray(drive, float))
        if inputs.ndim != 2 or not len(inputs) or inputs.shape[1] != self.brain.connectome.n:
            raise ValueError("credit calibration needs held drives with one column per neuron")
        if not np.isfinite(inputs).all():
            raise ValueError("credit calibration drives must be finite")
        graph, report = calibrate_feedback(self, inputs, budget)
        report["applied"] = bool(apply and graph is not self.brain)
        if report["applied"]:
            self.brain = graph
        self.last_credit_calibration = report
        return report

    def _scheduled_credit(self, drive: Any) -> dict[str, float]:
        """Optional composed trigger after successful teaching on the current memory read."""
        interval = self.config.credit_calibration
        if not interval or not self.contrast_updates or self.contrast_updates % interval:
            return {}
        rows = np.zeros(int(drive.shape[0]), dtype=bool)
        rows[np.linspace(0, len(rows) - 1, min(len(rows), 3), dtype=int)] = True
        report = self.calibrate_credit(_taken_rows(drive, rows))
        report["contrast_updates"] = self.contrast_updates
        return {"credit_calibration_applied": float(report["applied"]),
                "credit_calibration_sweeps": float(report["sweeps"]),
                "credit_calibration_residual_checks": float(report["residual_checks"])}

    def _compiled_apply(
        self, delta_scale: np.ndarray, delta_bias: np.ndarray, usual: np.ndarray | None = None
    ) -> dict[str, float]:
        """``apply`` for an all-plastic learner without per-synapse rates or tied groups: the
        pair tying, the bound and the effective weights in one compiled pass (``fused.tied_step``,
        the same bits), which the brain takes as they are."""
        from .fused import tied_step

        partner = self.__dict__.get("_partner")
        if partner is None or partner[0] is not self._paired:
            full = np.full(self.brain.connectome.synapses, -1, dtype=np.int64)
            full[self._paired] = self._paired_reverse
            partner = (self._paired, full)
            self.__dict__["_partner"] = partner
        prior = self.brain.efficacy
        delta_scale, scale, weights, finite = tied_step(
            delta_scale, partner[1], prior, self.brain._gain_pre, self.config.scale_cap,
        )
        if not finite[0]:
            raise ValueError("scaled and tied steps must remain finite")
        assert self.plastic_neurons is not None
        if usual is not None:
            delta_bias = delta_bias - self._drive_gained(scale - prior, usual)
        delta_bias = np.where(self.plastic_neurons, delta_bias, 0.0)
        self.brain = self.brain._with_update(
            scale, weights, self.brain.bias + delta_bias, finite[1:]
        )
        self.updates += 1
        return {
            "scale_step": float(np.abs(delta_scale).mean()),
            "bias_step": float(np.abs(delta_bias).mean()),
        }

    def _device_kernel(self, plus: BrainState, minus: BrainState) -> Any:
        """The torch kernel both states rest on, when the update can stay on the device."""
        kernel = self.brain._torch
        if kernel is None:
            return None
        for state in (plus, minus):
            if state.device is None or state.device.get("holder") is not kernel:
                return None
        return kernel

    def _host_moments(self) -> None:
        """Materialise optimizer history only when a host caller reads or edits it."""
        held = self.__dict__.get("_device_moments")
        if held is not None:
            kernel = self.brain._mlx
            if kernel is not None:  # by block, and over the neurons
                for name in ("velocity", "second_moment"):
                    self.__dict__["_" + name] = kernel.to_edges(held[name])
                for name in ("velocity_bias", "second_moment_bias"):
                    self.__dict__["_" + name] = np.array(held[name], dtype=np.float64)
            else:
                for name in _MOMENTS:
                    self.__dict__["_" + name] = held[name].detach().cpu().double().numpy().copy()
            self.__dict__["_device_moments"] = None

    def _moments_on_device(self, kernel: Any) -> dict[str, Any]:
        held = self.__dict__.get("_device_moments")
        if held is None or held["holder"] is not kernel:
            self._host_moments()
            held = {"holder": kernel}
            for name in _MOMENTS:
                held[name] = (
                    kernel.torch.from_numpy(np.ascontiguousarray(self.__dict__["_" + name]))
                    .to(kernel.device, kernel.param_dtype)
                    .clone()
                )
            self.__dict__["_device_moments"] = held
        return cast(dict[str, Any], held)

    def _adaptive_device(self, kernel: Any, edges: Any, neurons: Any) -> tuple[Any, Any]:
        """The host update's bias-corrected momentum/RMS, with history on the device."""
        cfg = self.config
        if not (cfg.momentum or cfg.normalize):
            return edges, neurons
        # the new history is written beside the old, which stays as it was for a refused update
        # (``update``): each moment the rule moves is made out of place, the arithmetic of a
        # copy moved in place without the copy, and one it does not move is the same tensor
        previous = self._moments_on_device(kernel)
        held = {"holder": kernel, **{name: previous[name] for name in _MOMENTS}}
        self.__dict__["_device_moments"] = held
        count = self.contrast_updates + 1
        raw_edges, raw_neurons = edges, neurons
        if cfg.momentum:
            m = cfg.momentum
            held["velocity"] = previous["velocity"].mul(m).add_(edges, alpha=1.0 - m)
            held["velocity_bias"] = previous["velocity_bias"].mul(m).add_(neurons, alpha=1.0 - m)
            correction = 1.0 - m**count
            edges = held["velocity"] / correction
            neurons = held["velocity_bias"] / correction
        if cfg.normalize:
            rho = cfg.normalize
            held["second_moment"] = previous["second_moment"].mul(rho).addcmul_(
                raw_edges, raw_edges, value=1.0 - rho
            )
            held["second_moment_bias"] = previous["second_moment_bias"].mul(rho).addcmul_(
                raw_neurons, raw_neurons, value=1.0 - rho
            )
            correction = 1.0 - rho**count
            if cfg.normalize_relative:
                rms = (held["second_moment"] / correction).sqrt()
                rms_bias = (held["second_moment_bias"] / correction).sqrt()
                torch = kernel.torch
                divisors = []
                for values, group in zip(
                    (rms, rms_bias), self._projections_on_device(kernel), strict=True
                ):
                    # each group's values in a row of their own, summed in a fixed order: atomic
                    # adds onto a few sums take far longer and their order varies from run to run
                    if group[4] is not None:
                        group[4].view(-1)[group[3]] = values * values
                        power = group[4].sum(dim=1)
                    else:
                        power = torch.zeros(int(group[1]), dtype=values.dtype, device=values.device)
                        power.index_add_(0, group[0], values * values)
                    floor = (power / group[2]).sqrt()[group[0]]
                    divisors.append(values + cfg.normalize_relative * floor + _RELATIVE_TINY)
                edges, neurons = edges / divisors[0], neurons / divisors[1]
            else:
                edges = edges / ((held["second_moment"] / correction).sqrt() + cfg.normalize_floor)
                neurons = neurons / (
                    (held["second_moment_bias"] / correction).sqrt() + cfg.normalize_floor
                )
        ix = self._device_indices(kernel)
        for name, mask in (("velocity", "held_synapses"), ("second_moment", "held_synapses"),
                           ("velocity_bias", "held_neurons"),
                           ("second_moment_bias", "held_neurons")):
            if ix[mask] is not None and held[name] is not previous[name]:
                held[name] = kernel.torch.where(ix[mask], previous[name], held[name])
        if not bool(kernel.torch.stack([
            kernel.torch.isfinite(held[name]).all() for name in _MOMENTS
        ]).all()):
            raise ValueError("optimizer moments must remain finite")
        return edges, neurons

    def _projections_on_device(self, kernel: Any) -> list[tuple[Any, ...]]:
        """``_projections`` on the kernel's device: per value its group, the group count, each
        group's member count, where the value lies in a matrix of one row per group, and that
        matrix, made once per kernel and layout."""
        held = self.__dict__.get("_projection_device")
        layout = self.brain.layout
        if held is None or held[0] is not kernel or held[1] is not layout:
            torch = kernel.torch
            groups = []
            for group in self._projections():
                size = int(group.max()) + 1 if len(group) else 0
                members = np.bincount(group, minlength=size)
                widest = int(members.max()) if size else 0
                place, matrix = None, None
                if size * widest <= _PROJECTION_ROOM * max(len(group), 1):
                    order = np.argsort(group, kind="stable")
                    first = np.cumsum(members) - members
                    place = np.empty(len(group), dtype=np.int64)
                    place[order] = (
                        group[order] * widest + np.arange(len(group)) - first[group[order]]
                    )
                    place = torch.from_numpy(place).to(kernel.device)
                    matrix = torch.zeros(
                        size, widest, dtype=kernel.param_dtype, device=kernel.device
                    )
                groups.append((
                    torch.from_numpy(np.ascontiguousarray(group)).to(kernel.device),
                    size,
                    torch.from_numpy(np.maximum(members, 1).astype(float)).to(
                        kernel.device, kernel.param_dtype
                    ),
                    place,
                    matrix,
                ))
            held = (kernel, layout, groups)
            self.__dict__["_projection_device"] = held
        return cast(list[tuple[Any, ...]], held[2])

    def _device_indices(self, kernel: Any) -> dict[str, Any]:
        """Index tensors of the update on the kernel's device, made once per kernel and masks."""
        torch = kernel.torch
        assert self.plastic_synapses is not None and self.plastic_neurons is not None
        key = (
            id(kernel),
            id(self.plastic_synapses),
            id(self.plastic_neurons),
            id(self.synapse_rate),
        )
        cache = self.__dict__.setdefault("_device_cache", {})
        if (
            cache.get("key") != key
            or not np.array_equal(cache.get("host_synapses"), self.plastic_synapses)
            or not np.array_equal(cache.get("host_neurons"), self.plastic_neurons)
        ):
            dev = kernel.device
            if self.synapse_rate is not None:
                self.synapse_rate.flags.writeable = False

            def to(x: np.ndarray, dtype: Any = None) -> Any:
                return torch.from_numpy(np.ascontiguousarray(x)).to(dev, dtype)

            all_synapses = bool(self.plastic_synapses.all())
            held_synapses, held_neurons = self.held()
            stepping = self._stepping_neurons()
            all_neurons = bool(stepping.all())
            cache.clear()
            cache.update(
                key=key,
                host_synapses=self.plastic_synapses.copy(),
                host_neurons=self.plastic_neurons.copy(),
                host_rate=self.synapse_rate,  # read-only from here: a new array is a new key
                rate=None
                if self.synapse_rate is None
                else to(self.synapse_rate.copy(), kernel.param_dtype),
                paired=to(self._paired) if len(self._paired) else None,
                paired_reverse=to(self._paired_reverse) if len(self._paired) else None,
                members=to(self._members) if len(self._members) else None,
                member_groups=to(self._member_groups) if len(self._members) else None,
                member_count=to(self._member_count, kernel.param_dtype)
                if len(self._members)
                else None,
                synapses=None if all_synapses else to(self.plastic_synapses, kernel.param_dtype),
                neurons=None if all_neurons else to(stepping, kernel.param_dtype),
                held_synapses=None if held_synapses is None else to(held_synapses),
                held_neurons=None if held_neurons is None else to(held_neurons),
            )
        return cast(dict[str, Any], cache)

    def _apply_device(
        self, kernel: Any, delta_scale: Any, delta_bias: Any, usual: Any = None
    ) -> dict[str, float]:
        """``apply`` on the device: the same masks, tying, decay and bounds, no host array."""
        candidate = self._device_candidate(kernel, delta_scale, delta_bias, usual)
        flags = kernel.torch.stack(
            [flag.to(kernel.dtype) for flag in candidate["flags"]]
            + [step.to(kernel.dtype) for step in candidate["steps"]]
        ).cpu().numpy()
        self._device_refusal(flags[:4])
        return self._install_device(candidate, flags[4:])

    def _device_candidate(
        self, kernel: Any, delta_scale: Any, delta_bias: Any, usual: Any = None
    ) -> dict[str, Any]:
        """The parameters ``_apply_device`` would install, with its checks and its report, all on
        the device and none read: ``flags`` (the steps finite, the scaled and tied steps finite, the
        parameters and weights finite, their summed values finite, in the order ``apply`` refuses
        them) and ``steps`` (the report's synapse and bias steps). ``_device_refusal`` reads the
        flags, ``_install_device`` installs."""
        torch, cfg = kernel.torch, self.config
        if (
            tuple(delta_scale.shape) != (self.brain.connectome.synapses,)
            or tuple(delta_bias.shape) != (self.brain.connectome.n,)
        ):
            raise ValueError("steps must be finite vectors, one per synapse and one per neuron")
        given = torch.isfinite(delta_scale).all() & torch.isfinite(delta_bias).all()
        ix = self._device_indices(kernel)
        d = delta_scale.clone()
        if ix["synapses"] is not None:
            d = d * ix["synapses"]
        if ix["rate"] is not None:  # each synapse's own step, before tying
            d = d * ix["rate"]
        if (
            ix["paired"] is not None
        ):  # one synapse, one weight: both directions move by the same amount
            d[ix["paired"]] = 0.5 * (d[ix["paired"]] + d[ix["paired_reverse"]])
        if ix["members"] is not None:  # a group moves by the mean of its members' contrasts
            total = torch.zeros(len(ix["member_count"]), dtype=d.dtype, device=d.device)
            total.index_add_(0, ix["member_groups"], d[ix["members"]])
            d[ix["members"]] = (total / torch.clamp(ix["member_count"], min=1.0))[
                ix["member_groups"]
            ]
        if ix["synapses"] is not None:  # tying never moves a frozen synapse
            d = d * ix["synapses"]
        tied = torch.isfinite(d).all()
        scale = kernel.scale + d
        bounded = torch.clamp(scale, -cfg.scale_cap, cfg.scale_cap)
        scale = (
            bounded
            if ix["synapses"] is None
            else torch.where(ix["synapses"].bool(), bounded, kernel.scale)
        )
        if usual is not None:
            delta_bias = delta_bias - kernel.drive_gained(scale - kernel.scale, usual)
        db = delta_bias if ix["neurons"] is None else delta_bias * ix["neurons"]
        bias = kernel.bias_param + db
        checked = kernel.parameter_check(scale, bias)
        zero = torch.zeros((), dtype=d.dtype, device=d.device)
        return {
            "scale": scale, "bias": bias, "checked": checked,
            "flags": (given, tied, checked[3], checked[4]),
            "steps": (d.abs().mean() if d.numel() else zero, db.abs().mean()),
        }

    @staticmethod
    def _device_refusal(flags: Any) -> None:
        """The refusal of a ``_device_candidate`` whose four flags were read as ``flags``."""
        if not flags[0]:
            raise ValueError("steps must be finite vectors, one per synapse and one per neuron")
        if not flags[1]:
            raise ValueError("scaled and tied steps must remain finite")
        from .brain import _TorchKernel

        _TorchKernel.parameter_refusal(bool(flags[2]), bool(flags[3]))

    def _install_device(self, candidate: dict[str, Any], steps: Any) -> dict[str, float]:
        """Install a ``_device_candidate`` whose flags read clear; ``steps`` its report's two
        numbers, read."""
        self.brain = self.brain._with_device_parameters(
            candidate["scale"], candidate["bias"], candidate["checked"]
        )
        self.updates += 1
        return {"scale_step": float(steps[0]), "bias_step": float(steps[1])}

    def _projections(self) -> tuple[np.ndarray, np.ndarray]:
        """Each synapse's projection (its block of the layout) and each neuron's range."""
        layout = self.brain.layout
        held = self.__dict__.get("_projection_index")
        if held is None or held[0] is not layout:
            ranges = np.searchsorted(layout.starts, np.arange(self.brain.connectome.n), "right") - 1
            held = (layout, np.asarray(layout.block_of_edge), np.asarray(ranges))
            self.__dict__["_projection_index"] = held
        return held[1], held[2]

    def _relative_rms(self, rms: np.ndarray, rms_bias: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The divisors of a relative floor: each RMS plus ``normalize_relative`` times the RMS
        of its projection (synapses) or its range (biases)."""
        synapses, neurons = self._projections()
        return self._relative_divisor(rms, synapses), self._relative_divisor(rms_bias, neurons)

    def _relative_divisor(self, values: np.ndarray, group: np.ndarray) -> np.ndarray:
        share = self.config.normalize_relative
        size = int(group.max()) + 1 if len(group) else 0
        if len(group) and _compiled_passes():  # the same sums in one compiled pass
            from .fused import relative_floor

            return relative_floor(values, group, size, share, _RELATIVE_TINY)
        power = np.bincount(group, weights=values * values, minlength=size)
        count = np.maximum(np.bincount(group, minlength=size), 1)
        return np.asarray(values + share * np.sqrt(power / count)[group] + _RELATIVE_TINY)

    def _compiled_step(
        self, raw_synapse: np.ndarray, raw_neuron: np.ndarray, count: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """``_update``'s step from the contrasts: the per-synapse arithmetic in compiled passes
        (``fused.optimizer_step``, the same bits), the per-neuron one as written below."""
        from .fused import optimizer_step

        cfg = self.config
        m, rho = cfg.momentum, cfg.normalize
        momentum_correction = 1.0 - m**count if m > 0 else 1.0
        rho_correction = 1.0 - rho**count if rho > 0 else 1.0
        neuron_term = raw_neuron
        if m > 0:
            self.velocity_bias = m * self.velocity_bias + (1 - m) * raw_neuron
            neuron_term = self.velocity_bias / momentum_correction
        group = self._projections()[0]
        velocity, second, delta_scale = optimizer_step(
            raw_synapse, self.velocity, self.second_moment, m, momentum_correction, rho,
            rho_correction, cfg.eta, cfg.normalize_floor, cfg.normalize_relative, _RELATIVE_TINY,
            group, int(group.max()) + 1,
        )
        if m > 0:
            self.velocity = velocity
        if rho > 0:
            self.second_moment = second
            self.second_moment_bias = rho * self.second_moment_bias + (1 - rho) * raw_neuron**2
            root = np.sqrt(self.second_moment_bias / rho_correction)
            if cfg.normalize_relative:
                rms_bias = self._relative_divisor(root, self._projections()[1])
            else:
                rms_bias = root + cfg.normalize_floor
            neuron_term = neuron_term / rms_bias
        assert cfg.eta_bias is not None  # resolved at construction
        return delta_scale, cfg.eta_bias * neuron_term

    def _mlx_update_tables(self, plus: BrainState, minus: BrainState) -> dict[str, Any] | None:
        """What a lesson's update reads on the MLX device, where both phases rest there and the
        update takes this learner: every synapse plastic, no group but ties, each synapse's step
        as ``synapse_rate`` gives it. A rate moves by a new array: the one read here is read-only,
        since comparing millions of them would cost a lesson's fifth."""
        kernel = self.brain._mlx
        if (
            kernel is None or kernel.plain or plus.device is None or minus.device is None
            or plus.device.get("holder") is not kernel.root
            or minus.device.get("holder") is not kernel.root
            or len(self._members)
            or not bool(np.all(self.plastic_synapses))
        ):
            return None
        rate = self.synapse_rate
        held = self.__dict__.get("_mlx_tables")
        if (
            held is None or held[0] is not kernel.root or held[1] is not self._paired
            or held[3] is not rate or (rate is not None and rate.flags.writeable)
        ):
            tables = kernel.update_tables(self.brain._gain_pre, self._paired, self._paired_reverse)
            if tables is not None:
                tables["plastic_neurons"] = kernel.mx.array(
                    np.asarray(self._stepping_neurons(), dtype=np.float32)
                )
                if rate is not None:
                    rate.flags.writeable = False
                    tables["rates"] = kernel.block_rates(rate)
                    synapses, neurons = self.held()
                    if synapses is not None:  # by block, where a block holds any
                        flat = kernel.layout.flat(synapses.astype(float))
                        tables["held_blocks"] = [
                            (k, kernel.mx.array(np.ascontiguousarray(part) > 0))
                            for k, part in enumerate(kernel.layout.blocks(flat)) if part.any()
                        ]
                    if neurons is not None:
                        tables["held_neurons"] = kernel.mx.array(neurons)
            held = (kernel.root, self._paired, tables, rate)
            self.__dict__["_mlx_tables"] = held
        return cast("dict[str, Any] | None", held[2])

    def _update_on_mlx(
        self, plus: BrainState, minus: BrainState, span: float, share: float,
        tables: dict[str, Any],
    ) -> dict[str, float]:
        """``_update`` on the MLX device, in float32: the contrast, the moments, the ties, the
        bound, the blocks and the biases, in one launch."""
        kernel = self.brain._mlx
        assert kernel is not None and plus.device is not None and minus.device is not None
        cfg = self.config
        assert cfg.eta_bias is not None  # resolved at construction
        count = self.contrast_updates + 1
        m, rho = cfg.momentum, cfg.normalize
        held = self.__dict__.get("_device_moments")
        if held is None or held["holder"] is not kernel.root:
            self._host_moments()
            held = {
                "holder": kernel.root,
                "velocity": kernel.to_blocks(self.__dict__["_velocity"]),
                "second_moment": kernel.to_blocks(self.__dict__["_second_moment"]),
                "velocity_bias": kernel.mx.array(
                    np.asarray(self.__dict__["_velocity_bias"], dtype=np.float32)
                ),
                "second_moment_bias": kernel.mx.array(
                    np.asarray(self.__dict__["_second_moment_bias"], dtype=np.float32)
                ),
            }
        if kernel.scale is None:
            held = {**held, "scale": kernel.to_blocks(self.brain.efficacy)}
        rows = int(plus.device["vm"].shape[0] if "vm" in plus.device else plus.device["s"].shape[0])
        new, moments, size, bias_size = kernel.taught(
            plus.device, minus.device, rows * span, held, tables,
            (
                m, 1 - m, 1.0 - m**count if m > 0 else 1.0, rho, 1 - rho,
                1.0 - rho**count if rho > 0 else 1.0, share * cfg.eta, cfg.normalize_floor,
                cfg.normalize_relative, _RELATIVE_TINY,
            ),
            share * cfg.eta_bias, cfg.scale_cap, m > 0, rho > 0, bool(cfg.normalize_relative),
        )
        mx = kernel.mx
        for k, mask in tables.get("held_blocks", ()):  # a rate of zero keeps the moments it held
            for name in ("velocity", "second_moment"):
                moments[name][k] = mx.where(mask, held[name][k], moments[name][k])
        if "held_neurons" in tables:
            for name in ("velocity_bias", "second_moment_bias"):
                moments[name] = mx.where(tables["held_neurons"], held[name], moments[name])
        self.__dict__["_device_moments"] = moments
        self.brain = self.brain._with_mlx_parameters(new)
        self.updates += 1
        self.contrast_updates += 1
        return {"scale_step": size, "bias_step": bias_size}

    def update(
        self,
        free: BrainState,
        nudged: BrainState,
        opposite: BrainState | None = None,
        *,
        share: float = 1.0,
    ) -> dict[str, float]:
        """Move every trainable synapse and every neuron on its own two-phase difference.
        ``share`` scales the step the optimizer takes (``surprise_share``: the share of the
        lesson's rows it taught); the contrast and the running moments are read in full."""
        # Proposed optimizer history is part of the update transaction. A bad
        # contrast or an unrepresentable parameter step must not poison a retry.
        moments = {"_" + name: self.__dict__.get("_" + name) for name in _MOMENTS}
        held = self.__dict__.get("_device_moments")
        try:
            report = self._update(free, nudged, opposite, share)
        except Exception:
            self.__dict__.update(moments)
            self.__dict__["_device_moments"] = held
            raise
        report.update(self._report_credit(free, nudged, free if opposite is None else opposite))
        return report

    def _update(
        self,
        free: BrainState,
        nudged: BrainState,
        opposite: BrainState | None = None,
        share: float = 1.0,
    ) -> dict[str, float]:
        self._validate_phases(free, nudged, opposite)
        cfg = self.config
        assert cfg.eta_bias is not None  # resolved at construction
        minus_state, span = (free, cfg.beta) if opposite is None else (opposite, 2.0 * cfg.beta)
        tables = None if cfg.drive_budget else self._mlx_update_tables(nudged, minus_state)
        if tables is not None:
            report = self._update_on_mlx(nudged, minus_state, span, share, tables)
            return report
        kernel = self._device_kernel(nudged, minus_state)
        if kernel is not None:  # both phases rest on the torch device: the whole update stays there
            edges, neurons = kernel.contrast_tensors(nudged.device["s"], minus_state.device["s"])
            norm = float(nudged.device["s"].shape[0]) * span
            edges, neurons = self._adaptive_device(kernel, edges / norm, neurons / norm)
            edge_step, bias_step = share * cfg.eta * edges, share * cfg.eta_bias * neurons
            report = (
                self._apply(edge_step.cpu().numpy(), bias_step.cpu().numpy(), free)
                if cfg.drive_budget else self._apply_device(kernel, edge_step, bias_step)
            )
            self.contrast_updates += 1
            return report
        synapse_term, neuron_term = self.contrast(free, nudged, opposite)
        if not np.isfinite(synapse_term).all() or not np.isfinite(neuron_term).all():
            raise ValueError("phase contrasts must be finite")
        raw_synapse, raw_neuron = synapse_term, neuron_term
        count = self.contrast_updates + 1  # only this optimizer's own history
        before = {name: getattr(self, name) for name in _MOMENTS}
        if len(raw_synapse) and _compiled_passes():
            delta_scale, delta_bias = self._compiled_step(raw_synapse, raw_neuron, count)
            self._hold_moments(before)
            if not all(np.isfinite(getattr(self, name)).all() for name in _MOMENTS):
                raise ValueError("optimizer moments must remain finite")
            report = (
                self._apply(share * delta_scale, share * delta_bias, free)
                if cfg.drive_budget else self.apply(share * delta_scale, share * delta_bias)
            )
            self.contrast_updates += 1
            return report
        if cfg.momentum > 0:  # local: a synapse accumulates only its own contrast
            m = cfg.momentum
            self.velocity = m * self.velocity + (1 - m) * synapse_term
            self.velocity_bias = m * self.velocity_bias + (1 - m) * neuron_term
            correction = 1.0 - m**count  # a short history is an average over fewer updates
            synapse_term, neuron_term = self.velocity / correction, self.velocity_bias / correction
        if cfg.normalize > 0:  # local: a synapse reads only its own history
            rho = cfg.normalize
            self.second_moment = rho * self.second_moment + (1 - rho) * raw_synapse**2
            self.second_moment_bias = rho * self.second_moment_bias + (1 - rho) * raw_neuron**2
            correction = 1.0 - rho**count
            if cfg.normalize_relative:
                rms, rms_bias = self._relative_rms(
                    np.sqrt(self.second_moment / correction),
                    np.sqrt(self.second_moment_bias / correction),
                )
            else:
                rms = np.sqrt(self.second_moment / correction) + cfg.normalize_floor
                rms_bias = np.sqrt(self.second_moment_bias / correction) + cfg.normalize_floor
            synapse_term, neuron_term = synapse_term / rms, neuron_term / rms_bias
        delta_scale = share * cfg.eta * synapse_term
        delta_bias = share * cfg.eta_bias * neuron_term
        self._hold_moments(before)
        if not all(np.isfinite(getattr(self, name)).all() for name in _MOMENTS):
            raise ValueError("optimizer moments must remain finite")
        report = (self._apply(delta_scale, delta_bias, free) if cfg.drive_budget
                  else self.apply(delta_scale, delta_bias))
        self.contrast_updates += 1
        return report

    def step(
        self,
        drive: np.ndarray,
        labels: np.ndarray | None,
        warm: BrainState | None = None,
        weight: np.ndarray | None = None,
        *,
        answer: np.ndarray | None = None,
        targets: np.ndarray | None = None,
    ) -> tuple[LearnedState, dict[str, float]]:
        """One free phase, the nudged phase(s), one update; returns the states and step sizes.

        ``weight`` is one number per row: how hard, and in which direction, that
        row's label is pulled. With actions as labels and advantages as weights
        this is the policy-gradient step, and the goal still enters only through
        the nudge.

        With ``surprise`` set, the net's answer for every row is compared with its label;
        only the rows that disagree get the nudged phases and the update, read over those
        rows alone, and ``LearnedState.taught`` marks them. ``answer`` is that answer as the
        caller read it before the lesson, ``(batch,)`` or ``(batch, slots)`` like the labels
        (the composed brain passes the settle its act reads); the agreeing rows are then
        dropped before the free phase, and a batch without a disagreeing row runs no phase.
        Without ``answer`` the free phase's own answer judges, after it ran on every row. In
        both cases ``accepted_presentations`` counts the rows taught and
        ``agreed_presentations`` the rest.

        ``targets`` in place of ``labels`` (None) pulls each row toward a distribution over its
        actions (``soft_targets``) through the same nudged phases; a one-hot row teaches as its
        label does. A distribution has no single answer to agree with: ``surprise`` judges
        labels, and every row of targets is taught.

        The drive is refused as the solver refuses it (one column per neuron, finite, on the
        host or on its device) before any answer is compared, so a batch that agrees is
        refused as one that does not; so is a ``warm`` state of another batch. A
        lesson whose taught rows all weigh zero pulls nothing and is the lesson of no row: no
        nudged phase runs, and the parameters, the optimizer's moments and its count of
        updates stay as they are.
        """
        target: np.ndarray | None = None
        if labels is None:
            if targets is None:
                raise ValueError("a lesson needs labels or targets")
            target = self.soft_targets(targets)
            batch = len(target)
        else:
            if targets is not None:
                raise ValueError("a lesson takes labels or targets, not both")
            labels = self._labels(labels, open=True)
            batch = len(labels)
        if not _resident(drive):
            drive = np.asarray(drive, dtype=float)
        if drive.ndim == 1:
            drive = drive[None, :]
        if drive.ndim != 2 or drive.shape[0] != batch:
            raise ValueError("drive and labels must have the same batch size")
        self._refuse_drive(drive)
        if weight is not None:
            weight = self._row_weights(weight, batch)
        if warm is not None and _state_rows(warm) != batch:
            # the solver's refusal, made before a lesson judged by its answer takes the rows
            raise ValueError("state batch does not match the drive batch")
        cfg = self.config
        judged = None
        if cfg.surprise and answer is not None and labels is not None:
            judged = self._differs(np.asarray(answer), labels)
            if not judged.any():
                return self._untaught(judged)
        if weight is not None and not np.any(weight if judged is None else weight[judged]):
            return self._untaught(np.zeros(batch, dtype=bool))  # no row pulls: no phase runs
        # the slots the lesson leaves open (labels of ``OPEN``), at the rows the phases run on
        open_slots: np.ndarray | None = None
        # under ``surprise_slots``: the slots the lesson pulls and the slots it labels
        slots: tuple[int, int] | None = None
        if target is None:  # the labels' targets, made where a phase reads them
            assert labels is not None
            target = self.targets(labels)
            if self.slot_count > 1 and labels.size and labels.min() < 0:
                open_slots = labels < 0
            if judged is not None:
                assert answer is not None
                open_slots = self._open_agreed(open_slots, np.asarray(answer), labels)
                slots = self._taught_slots(open_slots, judged, labels)
        if judged is not None:
            drive, target, weight = self._lesson(judged, drive, target, weight)
            warm = None if warm is None else _restrict(warm, judged)
            if open_slots is not None:
                open_slots = open_slots[judged]
        if cfg.qualified:
            phases: dict[str, Equilibrium] = {}
            phases["free"] = self._qualified_phase(drive, warm, cfg.free_steps)
            if not np.all(phases["free"].qualified):
                raise LearningPhaseError("free", phases)
            free = replace(phases["free"].state, steps=phases["free"].steps)
            free, transport_reference, transport = self._transport_reference(drive, free)
            taught = judged if judged is not None else self._taught(free, labels)
            if taught is not None and not taught.any():
                return self._agreed(free, phases, taught)
            if judged is None and self._silent(weight, taught):
                return self._agreed(free, phases, np.zeros(batch, dtype=bool))
            if judged is None:
                if taught is not None and labels is not None:  # judged by the free answer
                    open_slots = self._open_agreed(open_slots, self._answer(free), labels)
                    slots = self._taught_slots(open_slots, taught, labels)
                drive, target, weight = self._lesson(taught, drive, target, weight)
                free = _restrict(free, taught, drive)
                if open_slots is not None and taught is not None:
                    open_slots = open_slots[taught]
            target = self._open_targets(target, free, open_slots)
            held = self.brain.apical_gain(drive, free, own_precision=True)
            pull = self.nudge_for(target, cfg.beta, weight, held)
            boosted, work = self._transport_signs(drive, free, pull, transport_reference)
            transport.update(work)
            self._transport_outcome(transport)
            if boosted is not None:
                phases["nudged"], phases["opposite"] = boosted
            else:
                for name, sign in (("nudged", 1.0), ("opposite", -1.0)):
                    phases[name] = self._qualified_phase(
                        drive, free, cfg.nudged_steps,
                        pull if sign > 0 else self.nudge_for(target, sign * cfg.beta, weight, held),
                    )
                    if not np.all(phases[name].qualified):
                        raise LearningPhaseError(name, phases, self._nudged_budget_hint())
            nudged = replace(phases["nudged"].state, steps=phases["nudged"].steps)
            opposite = replace(phases["opposite"].state, steps=phases["opposite"].steps)
            # At backend rounding, two equation checks can still pass without
            # separating the states. A genuinely zero-force row is not a refusal.
            moved = np.any(
                _on_host(nudged, "v")[:, self.output_index]
                != _on_host(opposite, "v")[:, self.output_index], axis=1,
            )
            unresolved = int(np.count_nonzero((self._pull_size(pull, free) > 0) & ~moved))
            if unresolved:
                raise LearningPhaseError("opposite", phases, unresolved=unresolved)
            report = self.update(free, nudged, opposite, share=self._share(taught, slots))
            report.update(_phase_report(phases, accepted=True, qualified=True))
            report.update(_taught_report(taught, batch))
            report.update(transport)
            if slots is not None:
                report["taught_slots"] = float(slots[0])
            return LearnedState(free, nudged, opposite, taught), report
        if (judged is not None and weight is None and cfg.compiled_moment
                and open_slots is None and not cfg.credit_transport):
            # the compiled moment's lesson: the three phases and their checks in one call
            found = self._phases_compiled(drive, warm, target)
            if found is not None:
                free, nudged, opposite, phases = found
                exhausted = cfg.tolerance is not None and free.steps >= cfg.free_steps > 0
                report = self.update(free, nudged, opposite, share=self._share(judged))
                report.update(_phase_report(phases, accepted=True, qualified=False))
                report.update(_taught_report(judged, batch))
                report["free_budget_exhausted"] = float(exhausted)
                self._warn_exhausted(exhausted)
                return LearnedState(free, nudged, opposite, judged), report
        free = self.free(drive, warm)
        # Finite phases get post-solve residual diagnostics. They count additional
        # work and do not certify the lesson.
        phases = {
            "free": Equilibrium(free, self._diagnostic(drive, free), free.steps,
                                cfg.tolerance if cfg.tolerance is not None else 0.0,
                                residual_checks=1),
        }
        # Finite teaching updates from whatever state the budget reached. A free
        # phase that used its entire budget usually did not reach the movement
        # stop; the lesson was then learned from a state that may not have
        # settled. The report counts it and a warning says so.
        exhausted = cfg.tolerance is not None and free.steps >= cfg.free_steps > 0
        free, transport_reference, transport = self._transport_reference(drive, free)
        taught = judged if judged is not None else self._taught(free, labels)
        if judged is None and self._silent(weight, taught):
            taught = np.zeros(batch, dtype=bool)  # the taught rows pull nothing
        if taught is not None and not taught.any():
            state, report = self._agreed(free, phases, taught)
            report["free_budget_exhausted"] = float(exhausted)
            self._warn_exhausted(exhausted)
            return state, report
        if judged is None:
            if taught is not None and labels is not None:  # judged by the free answer
                open_slots = self._open_agreed(open_slots, self._answer(free), labels)
                slots = self._taught_slots(open_slots, taught, labels)
            drive, target, weight = self._lesson(taught, drive, target, weight)
            free = _restrict(free, taught, drive)
            if open_slots is not None and taught is not None:
                open_slots = open_slots[taught]
        target = self._open_targets(target, free, open_slots)
        held = self.brain.apical_gain(drive, free, own_precision=True)  # read once, by both phases
        # one nudge per phase, read by the phase and by its diagnostic check
        pull = self.nudge_for(target, cfg.beta, weight, held)
        push = self.nudge_for(target, -cfg.beta, weight, held)
        boosted, work = self._transport_signs(drive, free, pull, transport_reference)
        transport.update(work)
        self._transport_outcome(transport)
        if boosted is not None:
            phases["nudged"], phases["opposite"] = boosted
            nudged, opposite = boosted[0].state, boosted[1].state
        else:
            nudged = self._nudged(drive, free, pull, "nudged")
            opposite = self._nudged(drive, free, push, "opposite")
            phases["nudged"] = Equilibrium(
                nudged, self._diagnostic(drive, nudged, pull),
                nudged.steps, cfg.tolerance if cfg.tolerance is not None else 0.0,
                residual_checks=1,
            )
            phases["opposite"] = Equilibrium(
                opposite, self._diagnostic(drive, opposite, push),
                opposite.steps, cfg.tolerance if cfg.tolerance is not None else 0.0,
                residual_checks=1,
            )
        report = self.update(free, nudged, opposite, share=self._share(taught, slots))
        report.update(_phase_report(phases, accepted=True, qualified=False))
        report.update(_taught_report(taught, batch))
        report.update(transport)
        report["free_budget_exhausted"] = float(exhausted)
        if slots is not None:
            report["taught_slots"] = float(slots[0])
        self._warn_exhausted(exhausted)
        return LearnedState(free, nudged, opposite, taught), report

    def _refuse_drive(self, drive: Any) -> None:
        """Refuse a drive as the solver refuses it, before a lesson reads its labels: one
        column per neuron and every entry finite, on the host or on its device
        (``brain._drive_finite``; a drive the library made from arrays it read is not read
        again)."""
        n = self.brain.connectome.n
        if drive.shape[1] != n:
            raise ValueError("drive must have one column per neuron")
        if n == 0 or not _drive_finite(drive):
            raise ValueError("drive must be finite and the brain must contain neurons")

    @staticmethod
    def _row_weights(weight: Any, batch: int) -> np.ndarray:
        """A lesson's weights as one finite number per row, refused as a nudge refuses them."""
        weights = np.asarray(weight, dtype=float)
        if weights.shape != (batch,):
            raise ValueError("nudge weight must have one entry per batch row")
        if not np.isfinite(weights).all():
            raise ValueError("nudge weight must be finite")
        return weights

    @staticmethod
    def _silent(weight: np.ndarray | None, taught: np.ndarray | None) -> bool:
        """Whether the rows a lesson teaches all weigh zero: it then pulls nothing."""
        if weight is None:
            return False
        return not np.any(weight if taught is None else weight[taught])

    def _phases_compiled(
        self, drive: Any, warm: BrainState | None, target: np.ndarray
    ) -> tuple[BrainState, BrainState, BrainState, dict[str, Equilibrium]] | None:
        """A finite lesson's free phase, nudged phases and their residual checks in one compiled
        call (``_moment.lesson_phases``, under ``compiled_moment``): the states and the phases'
        records ``step`` makes through ``free``, ``_nudged`` and ``_diagnostic``, to the bit; None
        where a phase takes another path or one of them is overridden."""
        from . import _moment

        kind = type(self)
        if (
            not (_moment.ONE_CALL and _moment.SHORTCUTS) or not _compiled_passes()
            or kind.free is not Learner.free or kind._nudged is not Learner._nudged
            or kind._diagnostic is not Learner._diagnostic
            or kind.nudge_for is not Learner.nudge_for
        ):
            return None
        found = _moment.lesson_phases(self, drive, warm, target)
        if found is None:
            return None
        free, nudged, opposite, checks = found
        tolerance = self.config.tolerance if self.config.tolerance is not None else 0.0
        phases = {
            name: Equilibrium(state, check, state.steps, tolerance, residual_checks=1)
            for name, state, check in zip(
                ("free", "nudged", "opposite"), (free, nudged, opposite), checks, strict=True
            )
        }
        return free, nudged, opposite, phases

    def _differs(self, answer: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """True per row where an answer differs from its label in any slot."""
        if answer.shape != labels.shape:
            raise ValueError("answer must have the labels' shape")
        differs = np.asarray(answer != labels, dtype=bool)
        if differs.ndim == 2 and labels.size and labels.min() < 0:
            # a slot the lesson leaves open agrees
            differs &= labels >= 0
        return np.asarray(differs.any(axis=1)) if differs.ndim == 2 else differs

    def _share(self, taught: np.ndarray | None, slots: tuple[int, int] | None = None) -> float:
        """Under ``surprise_share``, the share of the lesson's rows it taught, and with
        ``surprise_slots`` (``slots``: the slots it pulls, the slots it labels) the share of
        its labelled slots it taught; else one."""
        if taught is None or not (self.config.surprise and self.config.surprise_share):
            return 1.0
        if slots is not None:
            return slots[0] / slots[1] if slots[1] else 0.0
        return float(np.mean(taught))

    def _open_agreed(
        self, open_slots: np.ndarray | None, answer: np.ndarray, labels: np.ndarray
    ) -> np.ndarray | None:
        """Under ``surprise_slots``, the slots a lesson leaves open (``open_slots``, True at a
        label of ``OPEN``, or None) with every labelled slot ``answer`` gives as shown: such a
        slot is left open at its row, as a label of ``OPEN`` leaves it. ``open_slots`` as it is
        without the option, and for a learner of one slot, whose row is its slot."""
        if not (self.config.surprise and self.config.surprise_slots) or self.slot_count == 1:
            return open_slots
        agreed = np.asarray(answer == labels, dtype=bool)
        return agreed if open_slots is None else np.asarray(open_slots | agreed)

    def _taught_slots(
        self, open_slots: np.ndarray | None, taught: np.ndarray, labels: np.ndarray
    ) -> tuple[int, int] | None:
        """Under ``surprise_slots``, how many slots the lesson pulls (the slots of its taught
        rows it does not leave open) and how many it labels over every row offered; None
        without the option."""
        if (not (self.config.surprise and self.config.surprise_slots) or self.slot_count == 1
                or open_slots is None):
            return None
        return int(np.count_nonzero(~open_slots[taught])), int(np.count_nonzero(labels >= 0))

    def _taught(self, free: BrainState, labels: np.ndarray | None) -> np.ndarray | None:
        """Under ``surprise``, True per row where the free answer differs from its label; None
        for targets, which teach every row."""
        if not self.config.surprise or labels is None:
            return None
        return self._differs(self._answer(free), labels)

    def _lesson(
        self,
        taught: np.ndarray | None,
        drive: np.ndarray,
        target: np.ndarray,
        weight: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """The rows the phases run on: every row, or the disagreeing ones. The step has read
        the whole drive finite, so the rows taken of a drive that rests on a device are marked
        as read (``brain._trusted``) and no phase reads them again for its check."""
        if taught is None or bool(taught.all()):
            return drive, target, weight
        rows = _trusted(_taken_rows(drive, taught))
        return rows, target[taught], None if weight is None else np.asarray(weight)[taught]

    def _untaught(self, taught: np.ndarray) -> tuple[LearnedState, dict[str, float]]:
        """The lesson of a batch whose caller-read answer matches every label: no phase runs,
        nothing changes; every phase counts zero work."""
        cfg = self.config
        held = _UNTAUGHT.get((len(taught), cfg.qualified))
        if held is None:
            report = {
                "accepted": 1.0,
                "qualified": float(cfg.qualified),
                "qualification_required": float(cfg.qualified),
                "attempted_presentations": float(len(taught)),
            }
            for name in ("free", "nudged", "opposite"):
                for key in _PHASE_KEYS:
                    report[f"{name}_{key}"] = 0.0
            for key in ("steps", "residual_checks", "stagnation_checks", "row_sweeps",
                        "row_residual_checks"):
                report[f"total_{key}"] = 0.0
            report.update(_taught_report(taught, len(taught)))
            if not cfg.qualified:
                report["free_budget_exhausted"] = 0.0
            held = _UNTAUGHT[(len(taught), cfg.qualified)] = report
        return LearnedState(None, None, None, taught), self._no_slots(dict(held))

    def _no_slots(self, report: dict[str, float]) -> dict[str, float]:
        """``report`` of a lesson that taught no row, with ``taught_slots`` at zero under
        ``surprise_slots``; as it is without the option."""
        if self.config.surprise and self.config.surprise_slots and self.slot_count > 1:
            report["taught_slots"] = 0.0
        return report

    def _agreed(
        self, free: BrainState, phases: Mapping[str, Equilibrium], taught: np.ndarray
    ) -> tuple[LearnedState, dict[str, float]]:
        """The lesson of a batch whose free answer matches every label, or whose taught rows
        all weigh zero: the free phase alone, no nudged phase, no update; the phases that did
        not run count zero work."""
        cfg = self.config
        report = _phase_report(phases, accepted=True, qualified=cfg.qualified)
        for name in ("nudged", "opposite"):
            for key in _PHASE_KEYS:
                report[f"{name}_{key}"] = 0.0
        report.update(_taught_report(taught, len(taught)))
        return LearnedState(free, free, None, taught), self._no_slots(report)

    # finite lessons that ran a free phase, and those whose free phase used its whole budget
    finite_lessons = 0
    exhausted_lessons = 0

    def _warn_exhausted(self, exhausted: bool) -> None:
        """Count a finite lesson and warn where its free phase used its whole budget. The 10th,
        100th, 1,000th such lesson (each power of ten) says how many of this learner's lessons
        they are, so a warning seen once is told apart from a brain that seldom settles."""
        self.finite_lessons += 1
        if exhausted:
            self.exhausted_lessons += 1
            count = self.exhausted_lessons
            often = ""
            if count >= 10 and count == 10 ** (len(str(count)) - 1):
                often = (
                    f" This is the case in {count} of this learner's {self.finite_lessons} "
                    "finite lessons so far."
                )
            warnings.warn(
                "finite teaching free phase used its entire free_steps budget; the "
                "lesson may have been learned from a state that did not settle "
                "(free_residual in the report holds the equation residual). Raise "
                "free_steps, lower the gain, or opt into qualified=True to refuse "
                "such lessons; "
                "see docs/settling.md#finite-free-phases-that-run-out-of-budget." + often,
                RuntimeWarning,
                stacklevel=3,
            )

    # -- calibration

    def calibrate(
        self, drive: np.ndarray, *, level: float | None = None, grid: Sequence[float] | None = None
    ) -> float:
        """Choose the sampled gain whose free output operating point is nearest the target.

        Left unset, the target is competitive: the mean over rows and output
        slots of the highest output activation, at 0.5: one choice up, the
        others wherever the competition puts them. An explicit ``level``
        instead targets the mean over every output neuron, which on a readout
        of n choices pushes all n toward that level together and saturates a
        competitive readout well before the winner is useful.

        The default grid tries the current gain first, then its powers-of-two
        multiples from 1/256 to 256. An explicit grid retains its order and
        first-on-tie rule. Qualified learners admit only fully qualified, finite
        candidate states; finite learners keep their finite-phase contract.
        ``last_calibration`` retains every candidate and its work, including
        refusals. No admissible candidate raises ``RuntimeError`` without
        changing the graph or optimizer.

        Use training inputs before label-based selection. This bounded operating-
        point heuristic need not reach the target or make every output responsive.
        """
        drive = np.asarray(drive, dtype=float)
        if drive.ndim == 1:
            drive = drive[None, :]
        if (drive.ndim != 2 or drive.shape[0] == 0
                or drive.shape[1] != self.brain.connectome.n
                or not np.isfinite(drive).all()):
            raise ValueError("calibration needs a nonempty finite drive with one column per neuron")
        target = "mean" if level is not None else "top"
        if level is None:
            level = 0.5
        if np.ndim(level) != 0 or not np.isfinite(level):
            raise ValueError("calibration needs a finite scalar target level")
        if grid is None:
            current = self.brain.neuron_model.gain
            with np.errstate(over="ignore", under="ignore"):
                multiples = np.ldexp(current, np.array([k for k in range(-8, 9) if k]))
            candidates = [float(current), *(
                float(gain) for gain in multiples if np.isfinite(gain) and gain > 0
            )]
        else:
            values = np.asarray(list(grid), dtype=float)
            if values.ndim != 1:
                raise ValueError("calibration gains must be a one-dimensional sequence")
            candidates = values.tolist()
        if (
            not candidates
            or not np.isfinite(candidates).all()
            or min(candidates) <= 0
        ):
            raise ValueError("calibration needs finite positive gains")
        cfg = self.config
        attempts: list[dict[str, Any]] = []
        report: dict[str, Any] = {
            "qualification_required": cfg.qualified, "level": float(level), "target": target,
            "selected_gain": None, "candidates": attempts,
            "attempted_candidates": 0, "admitted_candidates": 0,
            "attempted_presentations": 0, "total_steps": 0,
            "total_residual_checks": 0, "total_stagnation_checks": 0,
            "total_activation_checks": 0, "total_row_activation_checks": 0,
            "total_row_sweeps": 0, "total_row_residual_checks": 0,
        }
        self.last_calibration = report
        best_brain, best_gap = None, float("inf")
        for gain in candidates:
            brain = self._with_gain(gain)
            if cfg.qualified:
                assert cfg.tolerance is not None
                phase = brain.equilibrate(
                    drive, budget=cfg.free_steps, tolerance=cfg.tolerance, damping=cfg.damping
                )
            else:
                state = brain.settle_batch(drive, steps=cfg.free_steps, tolerance=cfg.tolerance)
                phase = Equilibrium(
                    state, brain.residual(drive, state), state.steps,
                    cfg.tolerance if cfg.tolerance is not None else 0.0, residual_checks=1,
                )
            state = phase.state
            finite = all(np.isfinite(value).all() for value in (
                state.v, state.activation, state.adaptation, phase.residual
            ))
            rounding = 8 * np.finfo(
                np.float32 if brain._mlx is not None or (brain._torch is not None
                    and brain._torch.dtype == brain._torch.torch.float32)
                else np.float64
            ).eps
            consistent = finite and np.allclose(
                state.activation, brain.neuron_model.activation(state.v),
                rtol=rounding, atol=rounding,
            )
            qualified = bool(consistent and np.all(phase.qualified))
            admitted = bool(consistent and (qualified or not cfg.qualified))
            mean_out = top_out = None
            if admitted:
                outputs = state.activation[:, self.output_index]
                mean_out = float(outputs.mean())
                # One winner per output slot: the competitive operating point.
                top_out = float(np.maximum.reduceat(outputs, self.slot_offsets, axis=1).mean())
            metric = top_out if target == "top" else mean_out
            gap = abs(metric - level) if metric is not None else None
            rows = drive.shape[0]
            attempts.append({
                "gain": gain, "admitted": admitted, "qualified": qualified,
                "finite": bool(finite), "activation_consistent": bool(consistent),
                "mean_output": mean_out, "top_output": top_out, "gap": gap,
                "residual": [float(x) if np.isfinite(x) else None for x in phase.residual],
                "steps": phase.steps, "residual_checks": phase.residual_checks,
                "damping_halvings": phase.damping_halvings,
                "stagnation_checks": phase.stagnation_checks,
                "activation_checks": int(finite),
                "row_activation_checks": rows * int(finite),
                "row_sweeps": rows * phase.steps,
                "row_residual_checks": rows * phase.residual_checks,
            })
            report["attempted_candidates"] += 1
            report["admitted_candidates"] += int(admitted)
            report["attempted_presentations"] += rows
            for name, value in (
                ("steps", phase.steps), ("residual_checks", phase.residual_checks),
                ("stagnation_checks", phase.stagnation_checks),
                ("activation_checks", int(finite)),
                ("row_activation_checks", rows * int(finite)),
                ("row_sweeps", rows * phase.steps),
                ("row_residual_checks", rows * phase.residual_checks),
            ):
                report[f"total_{name}"] += value
            if gap is not None and gap < best_gap:
                best_brain, best_gap = brain, gap
        if best_brain is None:
            raise RuntimeError("no admissible calibration candidate; graph and optimizer unchanged")
        self.brain = best_brain
        selected = float(best_brain.neuron_model.gain)
        report["selected_gain"] = selected
        return selected

    def _with_gain(self, gain: float) -> Brain:
        return Brain(
            self.brain.connectome,
            self.brain.neuron_model.replace(gain=gain),
            backend=self.brain.backend,
            device=str(self.brain._torch.device) if self.brain._torch is not None else None,
            efficacy=(self.brain._torch.host_scale() if self.brain._efficacy is None
                      and self.brain._torch is not None else self.brain.efficacy),
            log_gain=self.brain.log_gain,
            bias=(self.brain._torch.host_bias() if self.brain._bias is None
                  and self.brain._torch is not None else self.brain.bias),
            dense_limit=self.brain.dense_limit,
            layout=self.brain.layout,
            precision=self.brain.precision,
            apical=self.brain.apical,
        )

    # -- readout

    def predict(self, drive: np.ndarray) -> np.ndarray:
        """Most active output neuron after the free phase; ``(batch, slots)`` when slotted."""
        return self._answer(self.free(drive))

    def _answer(self, state: BrainState) -> np.ndarray:
        """Most active output neuron of a settled state; ``(batch, slots)`` when slotted."""
        out = state.part(self.output_index)
        if self.slot_count > 1 and self.slot_size == 0:  # unequal slots: one argmax each
            choice = [
                np.argmax(out[:, o : o + k], axis=1)
                for o, k in zip(self.slot_offsets, self.slot_sizes, strict=True)
            ]
            return np.asarray(np.stack(choice, axis=1), dtype=np.int64)
        if self.slot_count > 1:
            out = out.reshape(len(out), self.slot_count, self.slot_size)
        return np.asarray(np.argmax(out, axis=-1), dtype=np.int64)

    def accuracy(self, drive: np.ndarray, labels: np.ndarray, batch: int = 256) -> float:
        """Fraction of correct class choices, averaged over rows and output slots."""
        labels = self._labels(labels)
        if labels.size == 0:
            raise ValueError("accuracy needs at least one labeled example")
        if not isinstance(batch, (int, np.integer)) or batch < 1:
            raise ValueError("batch must be a positive integer")
        drive = np.asarray(drive, dtype=float)
        if drive.ndim == 1:
            drive = drive[None, :]
        if drive.ndim != 2 or drive.shape[0] != len(labels):
            raise ValueError("drive and labels must have the same batch size")
        hits = 0
        for start in range(0, len(labels), batch):
            hits += int(
                (self.predict(drive[start : start + batch]) == labels[start : start + batch]).sum()
            )
        return hits / labels.size

    def parameters(self) -> int:
        """Trainable numbers: one per synapse (a tied pair or group counts once) plus the biases."""
        assert self.plastic_synapses is not None and self.plastic_neurons is not None
        synapses = self.brain.connectome.synapses
        keys = np.arange(synapses)
        paired = self.reverse >= 0
        keys[paired] = np.minimum(keys[paired], self.reverse[paired])
        if len(self._members):
            keys[self._members] = synapses + self._member_groups
        # one flag per distinct key, not a sort of every key: linear in the synapses
        counted = np.zeros(synapses + len(self._member_count), dtype=bool)
        counted[keys[self.plastic_synapses]] = True
        return int(np.count_nonzero(counted)) + int(np.count_nonzero(self.plastic_neurons))

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "outputs": [int(i) for i in self.output_index],
            "slots": [int(k) for k in self.slot_sizes],
            "updates": self.updates,
            "contrast_updates": self.contrast_updates,
            "parameters": self.parameters(),
            "brain": self.brain.to_dict(),
        }

    # -- checkpoints

    def save(self, path: str | Path, *, compressed: bool = True) -> Path:
        """Write this learner, connectome and parameters included, to one ``.npz`` file;
        ``compressed=False`` trades disk space for a fast write of a very large brain."""
        from .checkpoint import save

        return save(self, path, compressed=compressed)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        backend: Backend | None = None,
        device: str | None = None,
        config: LearnerConfig | None = None,
        precision: str | None = None,
    ) -> Learner:
        """Rebuild a learner from ``save``; see ``cadence.checkpoint.load``."""
        from .checkpoint import load

        return load(path, backend=backend, device=device, config=config, precision=precision)


def _moment_property(name: str) -> property:
    """An optimizer moment as a mutable NumPy attribute, copied from the device only when
    read or assigned, so device updates make no per-step transfer."""

    def get(learner: Learner) -> np.ndarray:
        learner._host_moments()
        return cast(np.ndarray, learner.__dict__["_" + name])

    def put(learner: Learner, value: np.ndarray) -> None:
        learner._host_moments()
        learner.__dict__["_" + name] = np.asarray(value, dtype=float)

    return property(get, put)


for _moment_name in _MOMENTS:
    setattr(Learner, _moment_name, _moment_property(_moment_name))


def _graph_property() -> property:
    """``Learner.brain``: the graph the learner's holder carries. Assigning a graph replaces
    the holder's, for every learner built on it; construction gives a learner its own."""

    def get(learner: Learner) -> Brain:
        holder: GraphHolder = learner.__dict__["_holder"]
        return holder.brain

    def put(learner: Learner, brain: Brain) -> None:
        holder = learner.__dict__.get("_holder")
        if holder is None:
            learner.__dict__["_holder"] = GraphHolder(brain)
        else:
            holder.brain = brain

    return property(get, put, doc=get.__doc__)


# The dataclass field ``brain`` stays the constructor's argument and keeps its type for readers;
# the property reads and replaces it through the holder.
setattr(Learner, "brain", _graph_property())  # noqa: B010


def layered(
    inputs: int,
    hidden: int,
    outputs: int,
    *,
    density: float = 0.3,
    feedback: float = 1.0,
    lateral: float = 0.0,
    seed: int = 0,
    count: float = 1.0,
    init: float = 1.0,
    skip: bool = False,
    skip_init: float | None = None,
    excitatory_forward: bool = False,
) -> Connectome:
    """Input, hidden, and output neurons with forward, feedback, and lateral synapses.

    Forward synapses run input to hidden (random, ``density``) and hidden to
    output (dense); feedback synapses run output to hidden with scale
    ``feedback`` so the nudge can reach the hidden neurons; lateral synapses
    among the outputs carry ``lateral`` (negative: winner takes most); with
    ``skip`` every input also reaches every output directly. ``skip_init`` overrides
    the initialization scale of only those direct projections; ``None`` uses ``init``.
    Zero starts them at zero: they are trainable, and the initial effective weights and
    predictions equal those of the same net without ``skip``.
    Forward synapses start with random signs and fan-scaled magnitudes times
    ``init`` (positive only when ``excitatory_forward``); each feedback
    synapse starts equal to its forward partner scaled by ``feedback``, so a
    symmetric learner sees one synapse with one weight. Sets: ``input``,
    ``hidden``, ``output``.
    """
    for name, value in (("inputs", inputs), ("hidden", hidden), ("outputs", outputs)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not 0 <= density <= 1:
        raise ValueError("density must lie in [0, 1]")
    if not np.isfinite([feedback, lateral, count, init]).all() or min(count, init) < 0:
        raise ValueError("connection settings must be finite; count and init nonnegative")
    if skip_init is not None and (not np.isfinite(skip_init) or skip_init < 0):
        raise ValueError("skip_init must be finite and nonnegative, or None")
    rng = np.random.default_rng(seed)
    n = inputs + hidden + outputs
    i0, h0, o0 = 0, inputs, inputs + hidden
    pre: list[np.ndarray] = []
    post: list[np.ndarray] = []
    sign: list[np.ndarray] = []

    def forward_signs(size: int, fan_in: float, fan_out: float, scale: float = init) -> np.ndarray:
        # Fan-scaled magnitudes (Glorot), so a fresh layer's drive is of order one.
        if size == 0:
            return np.zeros(0)
        magnitude = rng.uniform(0.0, 1.0, size=size) * np.sqrt(6.0 / (fan_in + fan_out)) * scale
        if excitatory_forward:
            return np.asarray(magnitude, dtype=float)
        return np.asarray(rng.choice([-1.0, 1.0], size=size) * magnitude, dtype=float)

    # input -> hidden, sparse
    mask = rng.random((inputs, hidden)) < density
    in_rows, hid_cols = np.nonzero(mask)
    pre.append(i0 + in_rows)
    post.append(h0 + hid_cols)
    sign.append(forward_signs(len(in_rows), inputs * density, hidden * density))
    # hidden -> output, dense
    grid_h, grid_o = np.meshgrid(np.arange(hidden), np.arange(outputs), indexing="ij")
    pre.append(h0 + grid_h.ravel())
    post.append(o0 + grid_o.ravel())
    sign.append(forward_signs(hidden * outputs, hidden, outputs))
    # output -> hidden feedback, dense, the same sign as its forward partner, scaled
    pre.append(o0 + grid_o.ravel())
    post.append(h0 + grid_h.ravel())
    sign.append(feedback * sign[-1])
    if skip:  # input -> output, dense
        grid_i, grid_o2 = np.meshgrid(np.arange(inputs), np.arange(outputs), indexing="ij")
        pre.append(i0 + grid_i.ravel())
        post.append(o0 + grid_o2.ravel())
        sign.append(
            forward_signs(
                inputs * outputs, inputs, outputs, init if skip_init is None else skip_init
            )
        )
    # output <-> output lateral
    a, b = np.meshgrid(np.arange(outputs), np.arange(outputs), indexing="ij")
    keep = a.ravel() != b.ravel()
    pre.append(o0 + a.ravel()[keep])
    post.append(o0 + b.ravel()[keep])
    sign.append(np.full(int(keep.sum()), lateral))
    return Connectome.from_synapses(
        n,
        pre=np.concatenate(pre),
        post=np.concatenate(post),
        count=np.full(sum(len(p) for p in pre), count),
        sign=np.concatenate(sign),
        populations={
            "input": range(i0, h0),
            "hidden": range(h0, o0),
            "output": range(o0, n),
        },
        label=f"layered:{inputs}x{hidden}x{outputs}",
    )


def embedded(
    vocabulary: int,
    positions: int,
    dim: int,
    hidden: int,
    outputs: int,
    *,
    seed: int = 0,
    init: float = 1.0,
) -> tuple[Connectome, np.ndarray]:
    """A window of one-hot tokens through a shared embedding: the connectome and its tie groups.

    Input neurons: ``positions`` blocks of ``vocabulary`` one-hot neurons. Embedding neurons:
    ``positions`` blocks of ``dim`` neurons; the synapse from token ``t`` at any position to
    embedding unit ``d`` of that position is one tie group, so every position reads the
    same embedding. Then a dense layer from all embedding neurons to ``hidden`` neurons, and
    from those to ``outputs``, with feedback synapses tied in pairs as in ``layered``. Pass
    the tie groups to ``Learner(tie_groups=...)``. Sets: ``input``, ``embedding``,
    ``hidden``, ``output``.
    """
    for name, value in (
        ("vocabulary", vocabulary),
        ("positions", positions),
        ("dim", dim),
        ("hidden", hidden),
        ("outputs", outputs),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not np.isfinite(init) or init < 0:
        raise ValueError("init must be finite and nonnegative")
    rng = np.random.default_rng(seed)
    n_in, n_emb = positions * vocabulary, positions * dim
    i0, e0, h0, o0 = 0, n_in, n_in + n_emb, n_in + n_emb + hidden
    n = o0 + outputs
    pre: list[np.ndarray] = []
    post: list[np.ndarray] = []
    sign: list[np.ndarray] = []
    tie: list[np.ndarray] = []
    # the shared embedding: the same random start for every position, one group per (token, unit)
    shape = (vocabulary, dim)
    table = rng.choice([-1.0, 1.0], size=shape) * rng.uniform(0.0, 1.0, size=shape)
    table = table * np.sqrt(6.0 / (1 + dim)) * init
    tok, unit = np.meshgrid(np.arange(vocabulary), np.arange(dim), indexing="ij")
    for p in range(positions):
        pre.append(i0 + p * vocabulary + tok.ravel())
        post.append(e0 + p * dim + unit.ravel())
        sign.append(table.ravel())
        tie.append((tok * dim + unit).ravel())

    def magnitude(size: int, fan_in: float, fan_out: float) -> np.ndarray:
        signs = rng.choice([-1.0, 1.0], size=size) * rng.uniform(0.0, 1.0, size=size)
        return np.asarray(signs * np.sqrt(6.0 / (fan_in + fan_out)) * init, dtype=float)

    emb, hid = np.meshgrid(np.arange(n_emb), np.arange(hidden), indexing="ij")
    forward = magnitude(n_emb * hidden, n_emb, hidden)
    pre += [e0 + emb.ravel(), h0 + hid.ravel()]
    post += [h0 + hid.ravel(), e0 + emb.ravel()]
    sign += [forward, forward]
    tie += [np.full(n_emb * hidden, -1), np.full(n_emb * hidden, -1)]
    hid2, out = np.meshgrid(np.arange(hidden), np.arange(outputs), indexing="ij")
    forward = magnitude(hidden * outputs, hidden, outputs)
    pre += [h0 + hid2.ravel(), o0 + out.ravel()]
    post += [o0 + out.ravel(), h0 + hid2.ravel()]
    sign += [forward, forward]
    tie += [np.full(hidden * outputs, -1), np.full(hidden * outputs, -1)]
    connectome = Connectome.from_synapses(
        n,
        pre=np.concatenate(pre),
        post=np.concatenate(post),
        sign=np.concatenate(sign),
        populations={
            "input": range(i0, e0),
            "embedding": range(e0, h0),
            "hidden": range(h0, o0),
            "output": range(o0, n),
        },
        label=f"embedded:{positions}x{vocabulary}->{dim}->{hidden}->{outputs}",
    )
    # Connectome.from_synapses sorts synapses; recover each synapse's tie group by (pre, post)
    all_pre, all_post, all_tie = np.concatenate(pre), np.concatenate(post), np.concatenate(tie)
    key: dict[tuple[int, int], int] = {
        (int(a), int(b)): int(g) for a, b, g in zip(all_pre, all_post, all_tie, strict=True)
    }
    groups = np.array(
        [key[(int(a), int(b))] for a, b in zip(connectome.pre, connectome.post, strict=True)],
        dtype=np.int64,
    )
    return connectome, groups


def learning_neuron_model(
    gain: float = 1.0,
    *,
    slope: float = 1.0,
    leak: float = 0.1,
    dt: float = 0.5,
    stimulus_amplitude: float = 1.0,
) -> NeuronModel:
    """A graded rule for nets that learn: unit slope, a zero threshold, a small leak, unit stimulus.

    At threshold zero the re-based sigmoid emits nothing at rest and rises
    smoothly for positive drive; with unit slope it saturates only around a
    drive of four, so a fan-scaled layer sits in the responsive range rather
    than silent or saturated. The leak lets a neuron below rest publish a
    small negative activation, so the rule can still move it. A unit stimulus
    amplitude makes an input neuron read its level roughly linearly, and the
    larger step converges in tens of steps rather than hundreds.
    """
    return NeuronModel(
        dt=dt,
        slope=slope,
        threshold=0.0,
        gain=gain,
        stimulus_amplitude=stimulus_amplitude,
        leak=leak,
    )


def calibrate_bias(
    brain: Brain,
    drives: np.ndarray,
    targets: Mapping[str | Sequence[int], float],
    *,
    per_neuron: bool = False,
    rounds: int = 3,
    span: tuple[float, float] = (-6.0, 6.0),
    iterations: int = 16,
    steps: int = 100,
    tolerance: float | None = 1e-4,
    qualified: bool = False,
    damping: int = 3,
    report: dict[str, Any] | None = None,
) -> np.ndarray:
    """Search for biases near declared population activity targets under a set of drives.

    ``targets`` maps a population (a name in the connectome, or neuron indices) to the mean
    activation it should have, averaged over its members and over ``drives`` (rows of
    stimulus drive as ``settle_batch`` takes them: the situations the brain will meet).
    One shared bias per population, the population's threshold, or one per member with
    ``per_neuron`` (a readout's cells are read one by one, so each is centred). Each bias is
    found by bisection within ``span``, every population in turn, ``rounds`` times, so that
    populations that feed each other settle jointly; a target no bias in the span reaches
    leaves the bias at the span's end, and the caller checks the returned means. Returns the
    bias array, the brain's own plus the calibration; the brain itself is unchanged.

    Every midpoint and final state must be finite and have consistent activation,
    including finite searches without a report. Finite bisection is the default.
    With ``qualified=True``, every midpoint and
    the final cold state must satisfy the original equations within ``steps``
    sweeps, using up to ``damping`` numerical halvings. A refused solve raises
    ``RuntimeError`` before its activity can steer the search. ``report`` retains
    every attempted solve, including refusals, its work and final target gaps.
    Numerical qualification does not guarantee that the targets are reached.

    This is the operating point a connectome does not carry: the wiring says who talks to
    whom, not how excitable each cell is. A threshold cannot tame a runaway excitatory loop;
    that needs a gain, ``Brain(log_gain=...)`` selected by protocol. A qualified responsive
    candidate can put a readout in the range where a nudge has a slope; inspect its final
    means and target gaps.
    """
    for name, value, minimum in (
        ("rounds", rounds, 1), ("iterations", iterations, 1),
        ("steps", steps, 0), ("damping", damping, 0),
    ):
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer)) or value < minimum):
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if not isinstance(per_neuron, (bool, np.bool_)) or not isinstance(qualified, (bool, np.bool_)):
        raise ValueError("per_neuron and qualified must be boolean")
    def finite_scalar(value: Any) -> bool:
        scalar = np.asarray(value)
        return scalar.ndim == 0 and scalar.dtype.kind in "iuf" and bool(np.isfinite(scalar))

    if tolerance is None:
        if qualified:
            raise ValueError("qualified bias calibration requires a finite tolerance")
    elif not finite_scalar(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    bounds = np.asarray(span, dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
        raise ValueError("span must contain two finite increasing bounds")
    if report is not None and not isinstance(report, dict):
        raise ValueError("report must be a dictionary or None")
    drives = np.atleast_2d(np.asarray(drives, dtype=float))
    n = brain.connectome.n
    if (drives.ndim != 2 or drives.shape[0] == 0 or drives.shape[1] != n
            or not np.isfinite(drives).all()):
        raise ValueError(
            "bias calibration needs a nonempty finite drive with one column per neuron"
        )
    if not isinstance(targets, Mapping):
        raise ValueError("targets must map populations to activity levels")
    groups: list[tuple[np.ndarray, float]] = []
    descriptions: list[dict[str, Any]] = []
    for who, target in targets.items():
        if isinstance(who, str):
            if who not in brain.connectome.populations:
                raise ValueError(f"unknown population {who!r}")
            idx = np.asarray(brain.connectome.populations[who], dtype=np.int64)
        else:
            try:
                values = np.asarray(list(who))
            except TypeError as exc:
                raise ValueError("population indices must be a sequence of integers") from exc
            if values.ndim != 1 or values.dtype.kind not in "iu":
                raise ValueError("population indices must be a sequence of integers")
            idx = values.astype(np.int64)
        if idx.size == 0 or np.unique(idx).size != idx.size:
            raise ValueError(f"population {who!r} must contain distinct nonempty indices")
        if (idx < 0).any() or (idx >= n).any():
            raise ValueError(f"population {who!r} lies outside the connectome")
        if not finite_scalar(target) or not 0.0 <= target <= 1.0:
            raise ValueError("targets are activations in [0, 1]")
        members = [np.array([i]) for i in idx] if per_neuron else [idx]
        for member in members:
            groups.append((member, float(target)))
            descriptions.append({
                "population": who if isinstance(who, str) else None,
                "indices": member.tolist(), "target": float(target),
            })
    receipt: dict[str, Any] = report if report is not None else {}
    receipt.clear()
    receipt.update({
        "qualification_required": bool(qualified), "completed": False,
        "per_neuron": bool(per_neuron), "rounds": int(rounds), "iterations": int(iterations),
        "steps": int(steps), "tolerance": tolerance, "damping": int(damping),
        "span": bounds.tolist(),
        "targets": descriptions, "solves": [], "final_means": [], "target_gaps": [],
        "attempted_solves": 0, "admitted_solves": 0,
        "attempted_trials": 0, "admitted_trials": 0, "attempted_presentations": 0,
        "total_steps": 0, "total_residual_checks": 0, "total_stagnation_checks": 0,
        "total_activation_checks": 0, "total_row_activation_checks": 0,
        "total_row_sweeps": 0, "total_row_residual_checks": 0,
    })
    # Reading resident parameters directly keeps the source graph's lazy host
    # fields untouched, including when the first qualified trial refuses.
    efficacy = (brain._torch.host_scale() if brain._efficacy is None and brain._torch is not None
                else brain.efficacy)
    bias = np.array(
        brain._torch.host_bias()
        if brain._bias is None and brain._torch is not None else brain.bias,
        dtype=float,
    )

    def candidate(b: np.ndarray) -> Brain:
        return Brain(
            brain.connectome, brain.neuron_model, backend=brain.backend,
            efficacy=efficacy, log_gain=brain.log_gain, bias=b,
            device=str(brain._torch.device) if brain._torch is not None else None,
            dense_limit=brain.dense_limit, layout=brain.layout, precision=brain.precision,
            apical=brain.apical,
        )

    def solve(b: np.ndarray, *, kind: str, round_index: int, group: int | None) -> BrainState:
        trial = candidate(b)
        phase: Equilibrium | None = None
        if qualified:
            assert tolerance is not None
            phase = trial.equilibrate(drives, budget=steps, tolerance=tolerance, damping=damping)
            state = phase.state
        else:
            state = trial.settle_batch(drives, steps=steps, tolerance=tolerance)
            if report is not None:
                phase = Equilibrium(
                    state, trial.residual(drives, state), state.steps,
                    tolerance if tolerance is not None else 0.0, residual_checks=1,
                )
        values = [state.v, state.activation, state.adaptation]
        if phase is not None:
            values.append(phase.residual)
        finite = all(np.isfinite(value).all() for value in values)
        rounding = 8 * np.finfo(
            np.float32 if trial._mlx is not None or (trial._torch is not None
                and trial._torch.dtype == trial._torch.torch.float32) else np.float64
        ).eps
        consistent = bool(finite and np.allclose(
            state.activation, trial.neuron_model.activation(state.v),
            rtol=rounding, atol=rounding,
        ))
        if phase is None:
            # A finite search need not meet an equation tolerance, but invalid
            # numerical states cannot decide which half of the bias span survives.
            if not consistent:
                raise RuntimeError(f"invalid bias calibration {kind}; original graph unchanged")
            return state
        passed = bool(consistent and np.all(phase.qualified))
        admitted = bool(consistent and (passed or not qualified))
        rows = len(drives)
        counts = {
            "steps": phase.steps, "residual_checks": phase.residual_checks,
            "stagnation_checks": phase.stagnation_checks, "activation_checks": int(finite),
            "row_activation_checks": rows * int(finite), "row_sweeps": rows * phase.steps,
            "row_residual_checks": rows * phase.residual_checks,
        }
        receipt["solves"].append({
            "kind": kind, "round": round_index, "group": group,
            "trial_bias": float(b[groups[group][0][0]]) if group is not None else None,
            "mean_output": (float(state.activation[:, groups[group][0]].mean())
                            if admitted and group is not None else None),
            "admitted": admitted, "qualified": passed, "finite": bool(finite),
            "activation_consistent": consistent, "damping_halvings": phase.damping_halvings,
            "residual": [float(x) if np.isfinite(x) else None for x in phase.residual],
            **counts,
        })
        receipt["attempted_solves"] += 1
        receipt["admitted_solves"] += int(admitted)
        receipt["attempted_trials"] += int(kind == "midpoint")
        receipt["admitted_trials"] += int(kind == "midpoint" and admitted)
        receipt["attempted_presentations"] += rows
        for name, value in counts.items():
            receipt[f"total_{name}"] += value
        if not admitted:
            reason = "unqualified" if qualified else "invalid"
            raise RuntimeError(f"{reason} bias calibration {kind}; original graph unchanged")
        return state

    for round_index in range(rounds):
        for group, (idx, target) in enumerate(groups):
            lo, hi = bounds
            for _ in range(iterations):
                mid = 0.5 * lo + 0.5 * hi
                trial = bias.copy()
                trial[idx] = mid
                state = solve(trial, kind="midpoint", round_index=round_index, group=group)
                if float(state.activation[:, idx].mean()) < target:
                    lo = mid
                else:
                    hi = mid
            bias[idx] = 0.5 * lo + 0.5 * hi
    final = solve(bias, kind="final", round_index=rounds, group=None)
    if qualified or report is not None:
        receipt["final_means"] = [float(final.activation[:, idx].mean()) for idx, _ in groups]
        receipt["target_gaps"] = [
            abs(mean - target)
            for mean, (_, target) in zip(receipt["final_means"], groups, strict=True)
        ]
    receipt["completed"] = True
    return bias


def naive_efficacy(connectome: Connectome, plastic: np.ndarray) -> np.ndarray:
    """Efficacies that give every plastic synapse class the same weight.

    On the plastic set the efficacy is the class's sign times the set's mean count over the
    class's own count, so ``gain * count * efficacy`` is one number for every class; the
    other synapses keep their sign. A specimen's synapse counts at a memory site are that
    specimen's memories, and they can favour one stimulus before any lesson; a lesson that
    should start naive starts here.
    """
    plastic = np.asarray(plastic, dtype=bool)
    if plastic.shape != (connectome.synapses,):
        raise ValueError("plastic must have one entry per synapse")
    efficacy = np.array(connectome.sign, dtype=float)
    if plastic.any():
        counts = connectome.count[plastic]
        efficacy[plastic] = connectome.sign[plastic] * counts.mean() / counts
    return efficacy


def seam_report(
    connectome: Connectome, pre: str | Sequence[int], post: str | Sequence[int]
) -> dict[str, Any]:
    """The plastic seam from ``pre`` to ``post``: its classes and synapses, and its coverage.

    ``coverage_pre`` is the fraction of pre neurons with a class onto some post neuron,
    ``classes_per_post`` the number of classes into each post neuron (by index). A seam
    thinned by custody shows here: a synapse floor that removes noise elsewhere also removes
    a distributed memory, whose synapses are many and weak.
    """

    def members(who: str | Sequence[int]) -> np.ndarray:
        return (
            np.asarray(connectome.populations[who], dtype=np.int64)
            if isinstance(who, str)
            else np.asarray(list(who), dtype=np.int64)
        )

    a, b = members(pre), members(post)
    in_pre = np.zeros(connectome.n, dtype=bool)
    in_pre[a] = True
    in_post = np.zeros(connectome.n, dtype=bool)
    in_post[b] = True
    seam = in_pre[connectome.pre] & in_post[connectome.post]
    per_post = np.bincount(connectome.post[seam], minlength=connectome.n)
    senders = np.unique(connectome.pre[seam])
    return {
        "classes": int(seam.sum()),
        "synapses": float(connectome.count[seam].sum()),
        "coverage_pre": float(len(senders) / len(a)) if len(a) else 0.0,
        "classes_per_post": {int(i): int(per_post[i]) for i in b},
        "median_count": float(np.median(connectome.count[seam])) if seam.any() else 0.0,
    }


def preflight(
    brain: Brain,
    outputs: Sequence[int],
    plastic: np.ndarray,
    drives: np.ndarray,
    *,
    level: float = 0.5,
    saturation: float = 0.02,
    shared_max: float = 0.25,
    eligibility_min: int = 10,
    steps: int = 100,
    tolerance: float | None = 1e-4,
) -> dict[str, Any]:
    """The checks a lesson needs before its first decision, each with the block that repairs it.

    The brain settles under ``drives`` (rows of stimulus drive, the situations it will decide
    in) and four conditions are read:

    - a readout in ``outputs`` within ``saturation`` of 0 or 1 under every drive has no slope
      for a nudge, so no lesson moves it: ``calibrate_bias``;
    - the code of the plastic synapses' senders (the members at or above ``level``) shared
      between two drives beyond ``shared_max`` of the union carries nothing a lesson can attach
      to one situation and not the other: a population upstream ignites at the global gain,
      and its gain is selected by protocol on the ``specific`` fact (``Brain(log_gain=...)``);
    - fewer than ``eligibility_min`` plastic synapses from active senders onto a readout under a
      drive leaves the lesson almost no eligibility there: the seam is thin, most often cut by
      a synapse floor in custody (``seam_report``);
    - two drives whose driven neurons overlap beyond ``shared_max`` of their union are the
      same situation to the brain before it settles anything; the senses must tell them
      apart.

    Returns ``{"outputs", "shared", "inputs", "eligibility", "warnings"}``: the readings and one
    warning per finding, in words, naming the remedy. An empty ``warnings`` list is what a
    receipt should show before the lessons start.
    """
    C = brain.connectome
    plastic = np.asarray(plastic, dtype=bool)
    if plastic.shape != (C.synapses,):
        raise ValueError("plastic must have one entry per synapse")
    drives = np.atleast_2d(np.asarray(drives, dtype=float))
    outputs = [int(i) for i in outputs]
    act = brain.settle_batch(drives, steps=steps, tolerance=tolerance).activation
    warnings: list[str] = []
    readouts: dict[int, dict[str, Any]] = {}
    for i in outputs:
        lo, hi = float(act[:, i].min()), float(act[:, i].max())
        rail = bool(np.all((act[:, i] <= saturation) | (act[:, i] >= 1.0 - saturation)))
        readouts[i] = {"min": lo, "max": hi, "saturated": rail}
        if rail:
            warnings.append(
                f"output {i} sits within {saturation} of 0 or 1 under every drive (from {lo:.2f} "
                f"to {hi:.2f}): no slope for a nudge; calibrate_bias"
            )
    senders = np.unique(C.pre[plastic])
    codes = act[:, senders] >= level
    driven = drives > 0.0
    shared: dict[tuple[int, int], float] = {}
    inputs: dict[tuple[int, int], float] = {}
    for a in range(len(drives)):
        for b in range(a + 1, len(drives)):
            union = int((driven[a] | driven[b]).sum())
            same = float((driven[a] & driven[b]).sum() / union) if union else 0.0
            inputs[(a, b)] = same
            if union and same > shared_max:
                warnings.append(
                    f"drives {a} and {b} drive {same:.2f} of the same neurons (at most"
                    f" {shared_max}): the same situation before the brain settles anything;"
                    " make the senses tell them apart"
                )
            union = int((codes[a] | codes[b]).sum())
            share = float((codes[a] & codes[b]).sum() / union) if union else 0.0
            shared[(a, b)] = share
            if union and share > shared_max:
                warnings.append(
                    f"the plastic senders' code is {share:.2f} shared between drives {a} and {b}"
                    f" (at most {shared_max}): a population upstream ignites at the global gain;"
                    " select its gain by protocol on the specific fact (Brain(log_gain=...))"
                )
    eligibility: dict[int, list[int]] = {}
    for i in outputs:
        onto = plastic & (C.post == i)
        pre = C.pre[onto]
        counts = [int((act[r, pre] >= level).sum()) for r in range(len(drives))]
        eligibility[i] = counts
        thin = [r for r, n in enumerate(counts) if n < eligibility_min]
        if thin:
            warnings.append(
                f"output {i} has {int(onto.sum())} plastic classes and under drive"
                f"{'s' if len(thin) > 1 else ''} {', '.join(map(str, thin))} fewer than"
                f" {eligibility_min} come from active senders: the seam is thin; seam_report,"
                " and keep it whole in custody"
            )
    return {
        "outputs": readouts,
        "shared": shared,
        "inputs": inputs,
        "eligibility": eligibility,
        "warnings": warnings,
    }
