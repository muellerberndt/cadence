"""A generic brain for simple tasks: senses, cortex, a motor choice, dopamine and memory.

``Brain`` composes the standard regions into one connectome that settles as a whole:

* a sensory region: a blank population for a vector observation, or a ``visual_cortex`` for
  an image;
* an association ``cortex`` that every sensory region projects to;
* a ``motor_cortex`` with one neuron per action, connected to the association cortex by
  reciprocal synapse pairs so that a nudge on the choice reaches the cortex;
* a basal-ganglia analogue, an external ``ActorCritic`` whose linear critic reads every
  region but the motor cortex and whose
  dopamine prediction error moves every plastic synapse through its eligibility trace;
* optionally a ``prefrontal_cortex`` driven by a ``Trace`` of the association cortex, a
  working memory of the moments before;
* optionally a ``history`` region driven by a ``History`` of the observations as heard, at
  one or more timescales;
* optionally ``recall`` and ``next`` regions driven by a ``Recall``, the index memory of the
  stream's own recent moments, each moment addressed before its settle (with several heads,
  one pair of regions per head);
* a default hippocampal-memory analogue, ``SynapticMemory`` from sensory to motor
  neurons, recording outcomes quickly and consolidating them through repetition/salience.
  With ``memory_choice=True`` (opt-in) it is an episodic memory: its
  records of outcomes and of demonstrated actions are kept twice, keyed by the observation
  (place) and by the temporal context of what the stream saw and did (context), the two
  reads vote in the choice, and an attempt that ended in reward is replayed backwards along
  the path that reached it.

``step`` runs one ongoing perceive/feedback/act loop; demonstrations and rewards are
signals in that loop, without a train/eval mode. The lower-level ``fit``, ``act``
and ``learn`` operations expose individual mechanisms for controlled experiments.
The learned equilibrium is its world model in operation; this composition does
not integrate a learned environmental transition predictor, hierarchical goals or language.
Its connectome comes from a ``Genome``, so ``evolve`` can select its region sizes/densities, and a
designed region can replace any of them.
"""

from __future__ import annotations

import math
import os
import sys
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from functools import wraps
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, TypeVar, cast

import numpy as np

from . import _moment
from ._configuration import (
    CONSTANTS,
    HELD,
    POINT,
    RETIRED,
    HeldConstants,
    apart,
    arousal_config,
    configured,
    held_constants,
    plain,
    real,
    refuse,
    removed_on_load,
    rescaled,
    scales_of,
    settings_given,
    split_genes,
    taught,
    teaching_fields,
    teaching_point,
)
from .arousal import Arousal, ArousalConfig
from .blocks import Layout
from .blocks import layout as make_layout
from .bound import BoundRecords
from .brain import (
    Apical,
    Backend,
    BrainState,
    Equilibrium,
    _held_drive,
    _host_copy,
    _resident,
    _trusted,
)
from .brain import Brain as NeuralGraph
from .code import LearnedCode
from .connectome import Connectome
from .fields import LearnedFields
from .genome import Genome, Projection, develop, tie_groups, tied_blocks
from .learning import (
    LearnedState,
    Learner,
    LearnerConfig,
    _reservoir_cut,
    _reservoir_draws,
    _reservoir_slot,
    learning_neuron_model,
)
from .longterm import LongTermMemory, LongTermRecords
from .memories import EpisodicRecords, Memories, Moment, command, record_action
from .memory import SynapticMemory
from .plasticity import ActorCritic, ActorCriticConfig, Maturity, _batch_of
from .regions import Region, cortex, motor_cortex, prefrontal_cortex, visual_cortex
from .resident import (
    _backend_of_the_run,
    _Candidate,
    _fastest_backends,
    _memory_on_device,
    _Moment,
    _on_host,
    arrays_of,
)
from .stream import (
    Efference,
    FastSynapses,
    Hearing,
    HeldMessage,
    History,
    PatternSeparator,
    Recall,
    Trace,
    _route_matrix,
)
from .surprise import Focus, Orienting, Surprise

__all__ = ["Brain"]

# The checkpoint format of a brain: one group per memory (``Brain.save``). ``Brain.load`` reads
# it alone: the formats before it, ``cadence-generic/1`` to ``/10``, are refused by name, and
# cadence 0.94.0 loads them and saves this one.
BRAIN_FORMAT = "cadence-brain/1"
# A brain with maturity (#253) saves under its own format name, which 0.93.1 and earlier refuse;
# every other brain keeps BRAIN_FORMAT.
MATURITY_FORMAT = "cadence-brain/2"
# A brain whose store fades (``memory_fade``, #253) saves under a format name of its own, which
# 0.95.2 and earlier refuse, with or without maturity: the highest name a file needs is its one
# name, and a ``cadence-brain/3`` file with a maturity carries it as a ``cadence-brain/2`` file
# does.
FADE_FORMAT = "cadence-brain/3"
# A brain with long-term records (``longterm=records``, #288) saves under a format name of its
# own, which 0.96.0 and earlier refuse, whatever else the brain holds: its file carries a maturity
# and a fading store as the files named for them do. Every other brain keeps its name.
LONGTERM_FORMAT = "cadence-brain/4"
# One format for every brain a reader of 0.99.1 or earlier cannot continue: its record names the
# features the file needs (``features``, sorted names), and a reader refuses a file that names a
# feature it does not hold. A later option adds a name to ``FEATURES`` and no format name; the
# four names above stay for the files those readers do continue. The features: ``strength``
# (memories that grow strong: ``longterm_strength`` or ``memory_keep``, #336), ``heads`` (the
# learned heads into the brain's records and their route to the motor: ``longterm_attention``,
# ``longterm_motor``, #325), ``recall_strength`` (the recall memory's slots keep a depth and
# a full bank gives up its weakest: ``recall_strength``, #336), ``surprise`` (the brain's
# surprise and the focus it draws, #337), ``map`` (a held map of things whose sheet carries
# values or reads surprise, which a reader of 0.99.1 cannot build), ``bound`` (records of
# bound moments, ``compose(bound=records)``, 0.101) and ``cortex_reads`` (a cortex that reads the
# observation itself beside or in place of its fixed code, ``compose(cortex_reads=...)``, 0.102.0),
# ``recall_key_norm`` (unit-normalized recall keys), ``learning_credit`` (optional lesson
# controls and reports, 0.104.0), ``learning_surprise_slots`` (surprise lessons that leave
# the slots already answered as shown open), ``returns`` (held returns from the motor slots,
# ``compose(returns=...)``, #394) and ``map_read`` (a held map read as a sense,
# ``Map(read="sheet")``, #393), ``recall_importance`` (the recall memory learns which
# moments matter from what its reads were paid, and writes them deeper: ``recall_importance``)
# and ``recall_sense`` (a region that holds the read's match: ``recall_sense``, #419) and
# ``recall_cache`` (a read of only the slots that answer the moment: ``recall_match``, #420) and
# ``bound_learned_code`` (records of bound moments keyed on the learned code, which a reader
# that keys them on a fixed code cannot read) and ``bound_question`` (records whose answers a
# question selects and weighs, ``compose(question=sense)``, which a reader without it would
# answer from every question's words) and ``paid_keys`` (a journal of paid acts keyed on the
# recall memory's key of each moment, ``recall_consolidation``, whose rows a reader that matches
# moments bit for bit would read otherwise) and ``memory_trust`` (an episodic vote whose reads
# count by the trust the brain has learned in them, ``memory_choice``, #432).
FEATURES_FORMAT = "cadence-brain/5"
FEATURES = frozenset(
    {"strength", "heads", "recall_strength", "surprise", "map", "bound", "cortex_reads",
     "recall_key_norm", "learning_credit", "learning_surprise_slots", "returns", "map_read",
     "recall_importance", "recall_sense", "recall_cache", "bound_learned_code",
     "bound_question", "paid_keys", "memory_trust"}
)
# A memory's group in BRAIN_FORMAT and the prefix the reader validates its arrays under; the
# episodic memory's arrays are the context store's and the stream's (``_flat_layout``).
_MEMORY_PREFIXES = {
    "working_memory": "working/",
    "efference": "efference/",
    "history": "history/",
    "message": "message/",
    "longterm": "longterm/",
    "recall": "recall/",
    "hippocampus": "episodic/",
}
_REWARD_ARRAYS = (
    "w_critic",
    "trace",
    "trace_bias",
    "trace_critic",
    "salience",
    "_drive",
    "_noise",
    "usual",
    "usual_outcome",
)
# A stream's kept noise of its choices (``ActorCritic._kept_choice``): ``-inf`` marks a stream whose
# next choice is drawn afresh, so the array is saved and loaded without the check for finite values.
_UNFINISHED_ARRAYS = frozenset({"actor/_noise"})
# A stream's state in the actor, which a replay of episodes holds (``Brain._streams``): its free
# phase and the parameters it was settled under, the drive, a pending action and the
# eligibility.
_STREAM_ACTOR = (
    "_free", "_free_brain", "_drive", "_pending", "_pending_memory", "_pending_hearing",
    "_pending_entropy", "_noise", "trace",
    "trace_bias", "trace_critic", "trace_memory", "trace_hearing", "_trace_device", "_trace_mlx",
    "salience",
)
# The brain's records of its streams' moments, held by a replay with the streams themselves.
_STREAM_RECORDS = (
    "_moment", "_moment_code", "_quiet", "_heat", "_gave", "_quiet_vote",
    "_coded_moment", "_code_settlement",
    "_prepared",
    "last_learning",
    "_last_settlement", "_lived", "_last_arousal", "_acted", "_awaiting", "_forecast_read",
    "_episode_moments", "_episode_told",
)
# The moments a replayed episode reaches without a recall memory: as many as the founder
# memory keeps slots (with one, its ``capacity``).
_EPISODE_REACH = 64


# The motor lateral weight an unset ``lateral`` resolves to: no motor-to-motor synapses, at
# every menu size. At -0.5 the undamped free solve oscillates from 4 actions on (at 8 actions
# a fifth of one-row acts and every act of 16 rows settle only under the damping fallback, at
# 544 sweeps against 32, and a teaching free phase of 16 rows runs out its budget on most
# lessons), so a competing readout is a choice made against 0.0 on development tasks.
_LATERAL_UNSET = 0.0

# The brain's sparse code, opt-in (``code=units``): each input is read through two rectified
# channels, ON max(x, 0) and OFF max(-x, 0), every channel by _CODE_COVER units at least, with
# positive weights, each unit reading _CODE_FAN_IN channels (more where that many cannot read
# every channel _CODE_COVER times); one unit in _CODE_WINNERS_SHARE is active per observation
# and at least _CODE_WINNERS_FLOOR (too sparse a code leaves the cortex and the memory too
# little overlap between a question and the moment it asks for); the memories key on the code
# as it is.
_CODE_FAN_IN = 32
_CODE_COVER = 2
_CODE_WINNERS_SHARE = 10
_CODE_WINNERS_FLOOR = 24
# The code's own stream of the brain's seed. A brain develops, acts and draws its episodic
# separators from its seed and the next one, so a code drawn from an offset of the seed would
# share its stream with a brain of a nearby seed.
_CODE_STREAM = 7103

_Operation = TypeVar("_Operation", bound=Callable[..., Any])


_PLACED_LATER = "it takes its backend at its first moment, when its rows are known"


def _place_of(candidate: _Candidate, precision: str | None) -> dict[str, Any]:
    """The constructor's settings of a place a brain can run."""
    place: dict[str, Any] = {"backend": candidate.backend}
    if candidate.device is not None:
        place["device"] = candidate.device
    if candidate.precision is not None or precision is not None:
        place["precision"] = candidate.precision or precision
    return place


def _operation(method: _Operation) -> _Operation:
    """A public operation: the recall memory binds the content products it reuses to its
    bank for the operation's length (``Recall._scope``). A warning the method issues for its
    caller counts this wrapper's frame."""

    @wraps(method)
    def operated(self: Brain, *args: Any, **kwargs: Any) -> Any:
        if self._unplaced:
            self._place_for(args[0] if args else kwargs.get("observations"))
        recall = self.recall
        if recall is None:
            return method(self, *args, **kwargs)
        token = recall._enter()
        if token is None:  # within an operation in progress, which this one shares
            return method(self, *args, **kwargs)
        try:
            return method(self, *args, **kwargs)
        finally:
            recall._leave(token)

    return cast(_Operation, operated)


def _moment_of_life(method: _Operation) -> _Operation:
    """A moment of life (``live``, ``step``, or ``learn`` called on its own): a mature brain's
    use relaxes once when the outermost of them returns; a refused moment leaves it."""

    @wraps(method)
    def lived(self: Brain, *args: Any, **kwargs: Any) -> Any:
        if self._unplaced:  # before anything of this brain is held across the moment
            self._place_for(args[0] if args else kwargs.get("observations"))
        maturity = self.basal_ganglia.maturity
        store = self.hippocampus
        fading = isinstance(store, SynapticMemory) and bool(store.fade)
        if maturity is None and not fading:
            return method(self, *args, **kwargs)
        self._life_depth += 1
        try:
            result = method(self, *args, **kwargs)
        finally:
            self._life_depth -= 1
        if self._life_depth == 0:
            if maturity is not None:
                maturity.relax()
            if fading:  # the moment's place key cues the records it uses (``memory_fade``)
                assert isinstance(store, SynapticMemory)
                if method.__name__ == "learn":  # ``learn(reward, done, next_observations)``
                    x = args[2] if len(args) > 2 else kwargs.get("next_observations")
                else:
                    x = args[0] if args else kwargs.get("observations")
                store.fade_moment(None if x is None else self._fade_key(x))
        return result

    return cast(_Operation, lived)


def _learning() -> LearnerConfig:
    # Retain the recovered finite teaching law; numerical damping belongs to
    # qualified free settlement, where it does not change these learning phases.
    return LearnerConfig(
        beta=0.1,
        eta=0.5,
        temperature=0.2,
        tolerance=3e-3,
        free_steps=1024,
        nudged_steps=12,
        momentum=0.9,
    )


# The settle's step in a brain with an apical compartment (``apical=fraction``). A normalized
# top-down input is a loop of bounded magnitude, not of bounded gain: at the full step its
# fast mode rings and a teaching free phase can run out its budget; the half step damps it.
# The fixed point, and so every answer and contrast the settle reaches, is the same.
_APICAL_STEP = 0.5


def _regions(connectome: Connectome) -> np.ndarray:
    """Each neuron's region by rank: the populations named without a slash, ordered by their
    first neuron as ``develop`` lays a genome out; -1 for a neuron of no region."""
    region = np.full(connectome.n, -1, dtype=np.int64)
    named = [
        (min(members), name) for name, members in connectome.populations.items()
        if "/" not in name and len(members)
    ]
    for rank, (_, name) in enumerate(sorted(named)):
        region[np.asarray(connectome.populations[name], dtype=np.int64)] = rank
    return region


def _paired(connectome: Connectome) -> np.ndarray:
    """Whether each synapse's reverse synapse exists."""
    n = connectome.n
    pre, post = np.asarray(connectome.pre), np.asarray(connectome.post)
    order = np.sort(pre * n + post)
    reverse = post * n + pre
    hit = np.minimum(np.searchsorted(order, reverse), max(len(order) - 1, 0))
    return (order[hit] == reverse) if len(order) else np.zeros(0, dtype=bool)


def _apical(connectome: Connectome, fraction: float, returns: np.ndarray | None = None) -> Apical:
    """The top-down half of every reciprocal pair between two regions, as an apical
    compartment of ``fraction``.

    The regions are the populations named without a slash, ordered by their first neuron as
    ``develop`` lays a genome out. A synapse lands apically when its reverse synapse exists
    and its presynaptic region comes after its postsynaptic one: a module's input from the
    module above it, the association's from the motor region, any region's from an observer.
    The one-way projections (the sensory input, the working trace, the efference copy, the
    history and the recall memory) and the synapses within a region stay basal; the held
    returns (``returns``, a flag a synapse) land apically. Each region that receives apical
    synapses is one pool."""
    region = _regions(connectome)
    pre, post = np.asarray(connectome.pre), np.asarray(connectome.post)
    synapses = _paired(connectome) & (region[pre] > region[post]) & (region[post] >= 0)
    if returns is not None:
        synapses = synapses | returns
    groups = np.full(connectome.n, -1, dtype=np.int64)
    for rank in np.unique(region[post[synapses]]):
        groups[region == rank] = rank
    return Apical(synapses, groups, fraction)


def _returns(connectome: Connectome, returns: Any, fraction: float) -> np.ndarray | None:
    """The held returns of a brain composed with ``returns`` (#394), a flag a synapse: every
    synapse from a motor neuron onto a neuron of a region laid out before the motor region
    whose reverse synapse does not exist. None for a brain without them. Refused without the
    apical compartment they land on, and where the anatomy has no such synapse."""
    scale = real("returns", returns, low=0)
    if not scale:
        return None
    if not fraction:
        raise ValueError(
            "returns land on the apical compartment: compose with apical= (0.25, for one)"
        )
    region = _regions(connectome)
    pre, post = np.asarray(connectome.pre), np.asarray(connectome.post)
    motor = np.asarray(connectome.populations["motor"], dtype=np.int64)
    found = (
        np.isin(pre, motor) & ~_paired(connectome) & (region[post] >= 0)
        & (region[post] < region[pre])
    )
    if not found.any():
        raise ValueError(
            "returns are one-way synapses from the motor region onto regions before it: "
            "compose a chain of modules, or give the anatomy Projection('motor', name, "
            "reciprocal=False) (or from a slot, 'motor/slot')"
        )
    return np.asarray(found, dtype=bool)


def _saved_returns(value: Any, learner: Learner) -> np.ndarray | None:
    """A saved brain's held returns: the motor's one-way synapses onto the regions before it,
    which the checkpoint must hold apical and out of every lesson; None for a brain saved
    without them."""
    if value is None:
        return None
    brain = learner.brain
    if value is not True or brain.apical is None:
        raise ValueError("invalid saved returns: held returns are saved with their compartment")
    found = _returns(brain.connectome, 1.0, brain.apical.fraction)
    assert found is not None and learner.plastic_synapses is not None
    if not brain.apical.synapses[found].all() or learner.plastic_synapses[found].any():
        raise ValueError(
            "the saved returns disagree with the saved synapses: held returns land apically "
            "and no lesson teaches them"
        )
    return found


def _centred_returns(
    connectome: Connectome, returns: np.ndarray, motor: np.ndarray, slots: Any
) -> np.ndarray:
    """The brain's efficacies at birth (the connectome's signs) with the held returns centred:
    onto each receiver, the contacts from one slot's motor neurons are moved to mean zero and
    scaled back to the length they had, so a slot whose choices are equal drives nothing and
    only a difference between its neurons reaches the receiver."""
    efficacy = np.asarray(connectome.sign, dtype=float).copy()
    weight = efficacy * np.asarray(connectome.count, dtype=float)
    if isinstance(slots, (int, np.integer)) and not isinstance(slots, bool):
        sizes = [len(motor) // int(slots)] * int(slots)
    else:
        sizes = [int(size) for size in slots]
    pre, post = np.asarray(connectome.pre), np.asarray(connectome.post)
    found = np.flatnonzero(returns)
    for group in np.split(np.sort(motor), np.cumsum(sizes)[:-1]):
        mine = found[np.isin(pre[found], group)]
        for receiver in np.unique(post[mine]):
            at = mine[post[mine] == receiver]
            block = weight[at]
            centred = block - block.mean()
            size = np.linalg.norm(centred)
            if len(at) > 1 and size > 0:
                weight[at] = centred * (np.linalg.norm(block) / size)
            else:
                weight[at] = 0.0  # one contact, or equal ones, carry no difference
    count = np.asarray(connectome.count, dtype=float)
    efficacy[returns] = weight[returns] / np.where(count[returns] > 0, count[returns], 1.0)
    return efficacy


def _reward() -> ActorCriticConfig:
    # The composed actor steps 0.1 per unit dopamine and trace, its bias 0.01. The step of
    # 1.0 it had until 0.108.1 walked a policy over a long life of outcomes to one held action
    # (#296), collapsed in a continuing life and in one-moment episodes beside the episodic
    # vote, where a tenth learns as a linear actor-critic does (benchmarks/continuing_life).
    # The step is over the energy of its credit, so a rare outcome of ten moves the weights by no
    # more than 0.5 and counts in full: dopamine saturates at 10, not at an ordinary reward.
    return ActorCriticConfig(
        gamma=0.9, lam=0.8, eta=0.1, eta_bias=0.01, eta_critic=0.3, eligibility_steps=12,
        dopamine_cap=10.0,
    )


def _validate_efference_amplitude(value: Any) -> float:
    """The read gain of the efference copy: a finite nonnegative real scalar; zero is the
    brain without one."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not np.isfinite(value)
        or value < 0
    ):
        raise ValueError("efference_amplitude must be a finite nonnegative real scalar")
    return float(value)


def _history_decays(value: Any) -> tuple[float, ...]:
    """The decays of a heard history, one block of the region each: reals in [0, 1). The empty
    sequence is the brain without a history."""
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, (Sequence, np.ndarray)):
        raise ValueError("history_decays must be a sequence of reals in [0, 1)")
    decays = tuple(real("history_decays", decay, low=0) for decay in value)
    if any(decay >= 1 for decay in decays):
        raise ValueError("history_decays must lie in [0, 1)")
    return decays


# what ``Brain.compose(..., recall=True)`` gives a new brain's lessons beside its memory
# (``Recall.COMPOSED``): the teaching point, at no apical, and settings a caller's value overrides
_COMPOSED_TEACHING = "deep"
_COMPOSED_SETTINGS: dict[str, Any] = {
    "learning_surprise": True, "learning_fast_settle": True, "carried_gain": 0.01,
    # the observations as heard, one block that holds the moment before (``History``)
    "history_decays": (0.0,),
    # the store's fast correction toward an outcome, a fifth of the way: its records average
    # over the outcomes they see (#169, Amendment 3); ``memory_rate=1.0`` writes as 0.96 did
    "memory_rate": 0.2,
}
# the association's width those lessons hold at: past it the two projections that grow with the
# width (``_width_rates``) and the read's address map each step at this over the width
_COMPOSED_WIDTH = 64


def _width_rates(connectome: Connectome) -> np.ndarray | None:
    """Each synapse's step in a new brain with a wide association: ``_COMPOSED_WIDTH`` over its
    width on the two projections whose fan-in grows with it, prefrontal to association and the
    association-motor pair, and 1 on every other; None at or under that width, and for a
    connectome without those regions, where every step stays whole."""
    populations = connectome.populations
    if any(name not in populations for name in ("association", "motor", "prefrontal")):
        return None
    width = len(populations["association"])
    if width <= _COMPOSED_WIDTH:
        return None

    def among(name: str) -> np.ndarray:
        members = np.zeros(connectome.n, dtype=bool)
        members[np.asarray(populations[name], dtype=np.int64)] = True
        return members

    association, motor = among("association"), among("motor")
    pre, post = connectome.pre, connectome.post
    grows = (
        (among("prefrontal")[pre] & association[post])
        | (association[pre] & motor[post])
        | (motor[pre] & association[post])
    )
    rate = np.ones(connectome.synapses)
    rate[grows] = _COMPOSED_WIDTH / width
    return rate


def _rated_by_hand(brain: Brain) -> bool:
    """Whether the brain holds per-synapse rates other than the ones its width gave it."""
    rate = brain.learner.synapse_rate
    if rate is None:
        return False
    composed = _width_rates(brain.connectome)
    return composed is None or not np.array_equal(rate, composed)


def _projection_rates(connectome: Connectome, rate: np.ndarray) -> dict[str, Any]:
    """Each projection's step where a brain holds per-synapse rates, by ``"pre->post"``: one number
    for a projection that moves as one, else its least and largest, and no entry at a step of 1."""
    names = [name for name in connectome.populations if "/" not in name]
    label = np.full(connectome.n, -1, dtype=np.int64)
    for index, name in enumerate(names):
        label[np.asarray(connectome.populations[name], dtype=np.int64)] = index
    pre, post = label[connectome.pre], label[connectome.post]
    pair = pre * len(names) + post
    moved = (rate != 1.0) & (pre >= 0) & (post >= 0)
    out: dict[str, Any] = {}
    for key in np.unique(pair[moved]):
        values = rate[pair == key]
        low, high = float(values.min()), float(values.max())
        out[f"{names[key // len(names)]}->{names[key % len(names)]}"] = (
            low if low == high else [low, high]
        )
    return out


def _tied_map(tied: Any) -> dict[tuple[str, str], tuple[int, int]]:
    """The tied projections as given (``tied``), validated: a mapping from ``(pre, post)``, two
    names, to ``(blocks of pre, blocks of post)``; ``(1, 1)`` ties nothing and is left out."""
    if tied is None:
        return {}
    refusal = (
        "tied maps a projection, (pre, post), to its blocks, (blocks of pre, blocks of post): "
        'tied={("sensory", "association"): (3, 1)}'
    )
    if not isinstance(tied, Mapping):
        raise ValueError(refusal)
    out: dict[tuple[str, str], tuple[int, int]] = {}
    for ends, blocks in tied.items():
        if (
            not isinstance(ends, tuple)
            or len(ends) != 2
            or not all(isinstance(name, str) and name for name in ends)
        ):
            raise ValueError(refusal)
        pair = tied_blocks(blocks)
        if pair != (1, 1):
            out[(ends[0], ends[1])] = pair
    return out


def _tied_rows(tied: Mapping[tuple[str, str], tuple[int, int]]) -> list[list[Any]]:
    """``tied`` as a checkpoint and a description hold it: ``[pre, post, blocks of pre, blocks
    of post]`` per projection."""
    return [[pre, post, int(a), int(b)] for (pre, post), (a, b) in tied.items()]


def _saved_tied(value: Any) -> dict[tuple[str, str], tuple[int, int]]:
    """``_tied_rows`` read back, validated."""
    if value is None:
        return {}
    if not isinstance(value, list) or any(
        not isinstance(row, list)
        or len(row) != 4
        or not all(isinstance(name, str) and name for name in row[:2])
        for row in value
    ):
        raise ValueError("invalid saved tied projections")
    out = _tied_map({(row[0], row[1]): (row[2], row[3]) for row in value})
    if len(out) != len(value):
        raise ValueError("invalid saved tied projections")
    return out


def _tied_apart(learner: Learner) -> bool:
    """Whether a tie group of ``learner`` holds synapses of different efficacy, or of different
    presynaptic gain and contact count: tied synapses are one weight, from their start on."""
    members, groups = learner._members, learner._member_groups
    if not len(members):
        return False
    graph = learner.brain
    for values in (graph.efficacy[members], graph._gain_pre[members]):
        low = np.full(len(learner._member_count), np.inf)
        high = np.full(len(learner._member_count), -np.inf)
        np.minimum.at(low, groups, values)
        np.maximum.at(high, groups, values)
        if (low != high).any():
            return True
    return False


def _recall_genes(recall: Any, genes: dict[str, Any]) -> dict[str, Any]:
    """The recall memory's settings, validated: its founders and options at their founders
    with every ``recall_<setting>`` of ``genes`` over them (those names are removed from
    ``genes``), or an empty mapping for a brain without it. A retired setting is refused by
    name (``Recall.removed``)."""
    if not isinstance(recall, bool):
        raise ValueError("recall must be boolean")
    founders = Recall.founders()
    settings: dict[str, Any] = {}
    # ``compose``'s word for a memory at its founders: read there, no setting of the memory
    named_founder = genes.pop("recall_founder", None)
    if named_founder is not None and not isinstance(named_founder, bool):
        raise ValueError("recall_founder must be boolean")
    if named_founder is not None and not recall:
        raise ValueError("recall settings need recall=True")
    for name in [name for name in genes if name.startswith("recall_")]:
        setting = name[len("recall_"):]
        if setting in Recall.RETIRED:
            raise ValueError(Recall.removed(setting))
        if setting not in founders and setting not in Recall.OPTIONS:
            raise TypeError(f"unknown brain setting: {name!r}")
        settings[setting] = Recall.setting(setting, genes.pop(name))
    if not recall:
        if settings:
            raise ValueError("recall settings need recall=True")
        return {}
    held = {**founders, **Recall.options(), **settings}
    if held["gain_after"] and held["next"] and "gain_next" not in settings:
        # released late, the next ports' gains start at the constant
        held["gain_next"] = RETIRED["recall_gain_next"][1]
    return held


def _learned_code_units(value: Any) -> int:
    """The units of the brain's learned code: ``learned_code`` as given, 0 or None for none."""
    if value is None:
        return 0
    units = _count("learned_code", value)
    if units == 1:
        raise ValueError("a learned code holds at least 2 units")
    return units


def _learned_code_genes(learned_code: Any, genes: dict[str, Any]) -> dict[str, Any]:
    """The learned code's settings, validated: its units and founders with every
    ``learned_code_<setting>`` of ``genes`` over them (those names are removed from
    ``genes``), or an empty mapping for a brain without it."""
    units = _learned_code_units(learned_code)
    settings: dict[str, Any] = {}
    for name in [name for name in genes if name.startswith("learned_code_")]:
        setting = name[len("learned_code_"):]
        if setting not in LearnedCode.GENES:
            raise TypeError(f"unknown brain setting: {name!r}")
        settings[setting] = LearnedCode.setting(setting, genes.pop(name))
    if not units:
        if settings:
            raise ValueError("learned_code settings need learned_code=units")
        return {}
    return {"units": units, **LearnedCode.founders(), **settings}


_LEARNED_CODE_TOGETHER = (
    "code and learned_code together are not built: the learned code's key joins the "
    "observation itself as its identity, at the identity weight 0.9; name one of them"
)


def _learned_fields_features(value: Any) -> int:
    """The fields of the brain's learned receptive fields: ``learned_fields`` as given, 0 or None
    for none."""
    if value is None:
        return 0
    features = _count("learned_fields", value)
    if features < 2:
        raise ValueError("learned fields hold at least 2 fields")
    return features


def _learned_fields_width(features: int) -> int:
    """The width of the learned fields' output, the sensory region and the memories' key."""
    return features * LearnedFields.POOLS * LearnedFields.POOLS


def _image_shape(inputs: Any) -> tuple[int, int, int] | None:
    """``(height, width, channels)`` of an image shape, or None for a vector length."""
    if isinstance(inputs, (bool, np.bool_, int, np.integer)):
        return None
    if isinstance(inputs, (str, bytes, Mapping)) or not isinstance(inputs, (Sequence, np.ndarray)):
        raise ValueError("inputs is a vector length or an image shape (height, width[, channels])")
    shape = tuple(inputs)
    if len(shape) not in (2, 3):
        raise ValueError("image inputs must be (height, width) or (height, width, channels)")
    if any(
        isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1
        for value in shape
    ):
        raise ValueError("image inputs must be (height, width) or (height, width, channels)")
    height, width, *rest = (int(value) for value in shape)
    return height, width, rest[0] if rest else 1


def _matched_slots(answer: Any, labels: Any) -> float:
    """How many slots, over every row, ``answer`` gives as ``labels`` show: with one motor slot
    the rows that agree, with several every agreeing slot of every row. Zero for labels of
    another shape than the answer, which the lesson refuses."""
    given, shown = np.asarray(answer), np.asarray(labels)
    return float(np.count_nonzero(given == shown)) if given.shape == shown.shape else 0.0


def _demo_options(record_demo: Any) -> dict[str, Any]:
    """An ordinary lesson calls existing teaching hooks with their original arguments."""
    return {} if record_demo is True else {"record_demo": record_demo}


def _count(name: str, value: Any, low: int = 0) -> int:
    """A Python or NumPy integer of at least ``low``; booleans are refused."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < low
    ):
        raise ValueError(f"{name} must be an integer of at least {low}")
    return int(value)


def _code_units(code: Any) -> int:
    """The units of the brain's sparse code: ``code`` as given, 0 or None for none."""
    return 0 if code is None else _count("code", code)


# What the cortex of a vector brain with a fixed code reads (``cortex_reads``): the code (the
# founder, the sensory region is the code); the observation itself (the sensory region holds it,
# and the code keys the memories alone); or both (the sensory region is the code, and a region of
# one neuron per input beside it, ``observation``, holds the observation itself). Every memory
# keys on the code whichever the cortex reads: a held message hears the sensory region's code,
# and the observation itself is refused beside one.
_CORTEX_READS = ("code", "observation", "both")
_OBSERVATION = "observation"  # the region that holds the observation itself beside the code


def _cortex_reads(value: Any) -> str:
    """``cortex_reads`` as given: ``"code"``, ``"observation"`` or ``"both"``; None, unset, is the
    founder ``"code"``."""
    if value is None:
        return "code"
    if not isinstance(value, str) or value not in _CORTEX_READS:
        raise ValueError(
            'cortex_reads is what the cortex of a brain with code=units reads: "code" (the '
            'founder), "observation" or "both"'
        )
    return value


def _cortex_reads_refusal(reads: str, *, image: bool = False, learned: bool = False) -> str:
    """The refusal of ``cortex_reads`` other than ``"code"`` on a brain without a fixed code, with
    a learned code or with an image."""
    if image:
        return (
            f'cortex_reads="{reads}" is for a vector brain: an image brain\'s cortex reads the '
            "image through its visual cortex or its learned fields; leave cortex_reads unset"
        )
    if learned:
        return (
            f'cortex_reads="{reads}" is for a fixed code (code=units): a learned code is what the '
            "cortex reads, and its key joins the observation itself; leave cortex_reads unset"
        )
    return (
        f'cortex_reads="{reads}" chooses what the cortex reads of its observation and of the '
        "fixed code its memories key on: compose the brain with code=units, such as "
        f'Brain.compose(inputs=64, actions=2, code=256, cortex_reads="{reads}")'
    )


def _code_winners(units: int) -> int:
    """The active units of a code of ``units``: one in ten, at least 24. Too sparse a code
    leaves the cortex and the memory too little overlap between a question and the moment it
    asks for."""
    return max(_CODE_WINNERS_FLOOR, units // _CODE_WINNERS_SHARE)


def _code_fan_in(inputs: int, units: int) -> int:
    """The channels each unit of a code of ``units`` reads: 32, or as many as it takes for
    ``units`` units to read each of the ``2 * inputs`` channels (an ON and an OFF channel per
    input) twice."""
    return max(_CODE_FAN_IN, -(-_CODE_COVER * 2 * inputs // units))


def _code_seed(seed: int) -> int:
    """The seed of the code of a brain of ``seed``: drawn from it on a stream of its own,
    ``SeedSequence([seed, 7103])``."""
    return int(np.random.SeedSequence([seed, _CODE_STREAM]).generate_state(1)[0])


def _sparse_code(inputs: int, units: int, seed: int) -> PatternSeparator:
    """The brain's sparse code: ``units`` code neurons with positive weights reading each input
    through two rectified channels, ON ``max(x, 0)`` and OFF ``max(-x, 0)``, every channel read
    by two units at least, each unit reading 32 channels (more where 32 cannot read every
    channel twice), the readers dealt first and the rest of each fan-in drawn at random from
    the seed; the largest sums of one unit in ten kept, at least 24 (``observation_code``
    scales the code to unit length)."""
    if inputs < _CODE_FAN_IN:
        raise ValueError(
            f"a code reads observations of at least {_CODE_FAN_IN} values; the observation "
            f"has {inputs} values"
        )
    if units < _CODE_WINNERS_FLOOR:
        raise ValueError(f"a code holds at least {_CODE_WINNERS_FLOOR} units")
    return PatternSeparator(
        inputs, units, _code_winners(units), seed=seed, fan_in=_code_fan_in(inputs, units),
        cover=_CODE_COVER,
    )


def _unit_rows(code: np.ndarray) -> np.ndarray:
    """Each row scaled to unit length; a row without a positive unit stays zero."""
    norm = np.linalg.norm(code, axis=1, keepdims=True)
    return np.asarray(code / np.where(norm > 0.0, norm, 1.0))


# -- senses by name (``Brain.compose(senses=...)``, a map in ``trained=``)
#
# The sensory region stays one population: a population per sense would cut the block layout at
# each sense (``cadence.blocks.layout`` cuts at every contiguous population), and the settle
# would sum the same messages in another order. The names are held beside the region, as
# columns of the observation: ``{"named": {sense: [start, stop] or {field: [start, stop]}},
# "declared": composed with senses=, "space": how many columns the brain reads from its map
# (those of the sense ``space``)}``. The brain's own sensory region holds its declared senses
# and then the map's read; a trained module's inputs follow in the module's own regions.

_SPACE = "space"  # the sense a held map's read joins as


def _is_map(part: Any) -> bool:
    """Whether ``part`` is a map of things. ``cadence.space`` is imported only where a program
    names it, and no map exists before that."""
    module = sys.modules.get(f"{__package__}.space.map")
    return module is not None and isinstance(part, module.Map)


def _declared_senses(senses: Any) -> dict[str, Any]:
    """``compose(senses=...)`` as declared: each sense's width, or its fields' widths, in the
    declared order."""
    if not isinstance(senses, Mapping) or not senses:
        raise ValueError(
            "senses maps each sense's name to its width, or to the widths of its fields: "
            "senses={'touch': 8, 'eyes': {'hue': 12, 'shape': 30}}"
        )
    out: dict[str, Any] = {}
    for name, spec in senses.items():
        if not isinstance(name, str) or not name:
            raise ValueError("a sense's name is a nonempty string")
        if name == _SPACE:
            raise ValueError(
                f"{_SPACE!r} names the sense a map's read joins as (trained=[a map]): give the "
                "declared sense another name"
            )
        if not isinstance(spec, Mapping):
            out[name] = _count(f"the width of sense {name!r}", spec, low=1)
            continue
        if not spec:
            raise ValueError(f"sense {name!r} declares no field")
        fields = {}
        for field, width in spec.items():
            if not isinstance(field, str) or not field:
                raise ValueError(f"sense {name!r}: a field's name is a nonempty string")
            fields[field] = _count(f"the width of field {field!r} of sense {name!r}", width,
                                   low=1)
        out[name] = fields
    return out


def _sense_columns(widths: Mapping[str, Any], start: int) -> tuple[dict[str, Any], int]:
    """The observation's columns of senses laid side by side from column ``start``: each
    sense's ``[start, stop]``, or its fields' by name; and the column after the last."""
    out: dict[str, Any] = {}
    for name, spec in widths.items():
        if isinstance(spec, Mapping):
            fields = {}
            for field, width in spec.items():
                fields[field] = [start, start + int(width)]
                start += int(width)
            out[name] = fields
        else:
            out[name] = [start, start + int(spec)]
            start += int(spec)
    return out, start


def _sense_span(columns: Any) -> tuple[int, int]:
    """The columns a sense takes in the observation, from its first field to its last."""
    if isinstance(columns, Mapping):
        spans = [_sense_span(part) for part in columns.values()]
        return spans[0][0], spans[-1][1]
    return int(columns[0]), int(columns[1])


def _sense_rows(what: str, value: Any, columns: Any) -> np.ndarray | None:
    """The rows a caller gives for one sense: a batch of the sense's width, or for a sense with
    fields a mapping of field to rows, a field left out silent; None where the mapping names no
    field (the sense is silent). Refused by the sense's name."""
    start, stop = _sense_span(columns)
    width = stop - start
    if isinstance(value, Mapping):
        if not isinstance(columns, Mapping):
            raise ValueError(f"{what} has no fields: it takes rows of {width} values")
        parts: dict[str, np.ndarray] = {}
        for field, given in value.items():
            if field not in columns:
                raise ValueError(
                    f"{what} has no field {field!r}: its fields are "
                    + ", ".join(repr(known) for known in columns)
                )
            rows = _sense_rows(f"field {field!r} of {what}", given, columns[field])
            assert rows is not None  # a field has no fields of its own
            parts[field] = rows
        if not parts:
            return None
        counts = {len(rows) for rows in parts.values()}
        if len(counts) > 1:
            told = ", ".join(f"{field!r} {len(rows)}" for field, rows in parts.items())
            raise ValueError(f"the fields of {what} give different numbers of rows: {told}")
        out = np.zeros((counts.pop(), width))
        for field, rows in parts.items():
            first, last = _sense_span(columns[field])
            out[:, first - start : last - start] = rows
        return out
    try:
        rows = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{what} takes rows of {width} numbers") from None
    if rows.ndim < 2 or not rows.shape[0] or not np.isfinite(rows).all():
        raise ValueError(f"{what} takes a nonempty finite batch of rows; use [row] for one")
    rows = rows.reshape(len(rows), -1)
    if rows.shape[1] != width:
        raise ValueError(f"{what} takes {width} values per row, got {rows.shape[1]}")
    return rows


def _load_senses(saved: Any, inputs: int, held: bool) -> dict[str, Any]:
    """A checkpoint's senses, validated against the brain's inputs and put in the order of
    their columns (a checkpoint's metadata keeps no order of its own): named columns side by
    side up to the last input, the map's read among them, and the map itself in the file."""
    refusal = ValueError("invalid saved senses")
    if not isinstance(saved, dict) or set(saved) != {"named", "declared", "space"}:
        raise refusal
    named, declared, tail = saved["named"], saved["declared"], saved["space"]
    if (
        not isinstance(named, dict) or not named or not isinstance(declared, bool)
        or isinstance(tail, bool) or not isinstance(tail, int) or not 0 <= tail < inputs
    ):
        raise refusal
    for name, columns in named.items():
        parts = list(columns.values()) if isinstance(columns, dict) else [columns]
        if not isinstance(name, str) or not parts:
            raise refusal
        for part in parts:
            if (
                not isinstance(part, list) or len(part) != 2
                or any(isinstance(end, bool) or not isinstance(end, int) for end in part)
                or not 0 <= part[0] < part[1] <= inputs
            ):
                raise refusal
    named = {
        name: dict(sorted(columns.items(), key=lambda field: field[1][0]))
        if isinstance(columns, dict) else columns
        for name, columns in named.items()
    }
    named = dict(sorted(named.items(), key=lambda sense: _sense_span(sense[1])[0]))
    column = None
    for columns in named.values():
        for first, last in columns.values() if isinstance(columns, dict) else [columns]:
            if column is not None and first != column:
                raise refusal
            column = last
    first = _sense_span(next(iter(named.values())))[0]
    if column != inputs or (declared and first != 0):
        raise refusal
    if tail:
        first, last = _sense_span(named.get(_SPACE, [0, 0]))
        if last - first != tail:
            raise refusal
        if not held:
            raise ValueError(
                "the saved senses read a map of things the checkpoint does not hold"
            )
    return {"named": named, "declared": declared, "space": tail}


# The arrays of a settled state, as a checkpoint keeps each state it holds (the free phase, a
# pending action's two nudged phases, the state sensed while an outcome is awaited).
_STATE_ARRAYS = ("v", "activation", "adaptation")


def _state_arrays(prefix: str, state: BrainState) -> dict[str, np.ndarray]:
    """A settled state's arrays as a checkpoint keeps them, under ``prefix``."""
    return {prefix + name: np.asarray(getattr(state, name)) for name in _STATE_ARRAYS}


def _saved_state(data: Mapping[str, Any], prefix: str, steps: Any) -> BrainState:
    """The settled state a checkpoint keeps under ``prefix``, settled in ``steps`` sweeps."""
    v, activation, adaptation = (data[prefix + name].copy() for name in _STATE_ARRAYS)
    return BrainState(v, activation, adaptation, int(steps))


_HeldTraces = list[tuple[Trace | History | HeldMessage | LongTermRecords, dict[str, Any]]]


def _restore_traces(held: _HeldTraces) -> None:
    """Return the traces ``Brain._held_traces`` held to their arrays."""
    for trace, values in held:
        if isinstance(trace, LongTermRecords):
            trace.resume(values)
            continue
        for name, value in values.items():
            setattr(trace, name, value)


# The episodic memory that ``Brain.compose(..., memory_choice=True)`` builds: place and context
# records vote in the choice, remember demonstrations and replay an attempt that ended in reward.
_EPISODIC_FOUNDERS: dict[str, Any] = {
    "memory_choice": True,
    "memory_context": 0.5,
    # a known outcome moves a record halfway: remembered at once, revised by repetition
    "memory_rate": 0.5,
}
_EPISODIC_SETTINGS = (
    "memory_choice", "memory_context", "memory_extinction", "memory_context_hold", "memory_fade",
    "memory_keep",
)
# The constants of the stores the brain builds, the founders every reading used (``RETIRED``):
# the share of a stream's record each later write keeps (``memory_decay``) and the cells of the
# episodic separation and those active per key (``memory_expansion``, ``memory_winners``). A
# saved memory loads with its own (an instrument's memory attached to a brain keeps its decay
# and separation); ``EpisodicRecords.REPLAY`` and ``.DEMONSTRATIONS`` are the episodic records'
# own.
_MEMORY_DECAY = 0.9
_MEMORY_EXPANSION = 1024
_MEMORY_WINNERS = 24
# The brain's maturity (``maturity``, #253): the founders of the use scale (``U_c``, in the
# actor's own step units per synapse) and of the recovery (moments).
_MATURITY_FOUNDERS: dict[str, float] = {"maturity_scale": 10.0, "maturity_recovery": 200_000.0}
# The initial magnitudes of the projections from the heard history and from the recall and
# next regions, constants since 0.93.0 (``history_scale``, ``recall_scale``); the composition
# records them as 0.92.1 did.
_HISTORY_SCALE = 1.2
_RECALL_SCALE = 1.2
# The initial magnitude of the projections from a held message and from its read port, and the
# founders of the message's settings (``message=units`` names the units of a block).
_MESSAGE_SCALE = 1.2
_MESSAGE_FOUNDERS: dict[str, Any] = {
    "phases": 4, "winners": 5, "fan_in": 16, "amplitude": 1.5, "gains": 1, "read": False,
    "read_amplitude": 3.0, "read_rate": 0.01, "read_temperature": 0.25,
    "boundary": None, "boundary_holds": False, "roles": (),
}


# The founders of the brain's long-term records (``longterm=records`` names the records a stream
# holds): heads, the drive of a held record, the cosine at which a record holds the message's key
# for a read, and at which a write is that record told again (only the same key, for keys of
# zeros and ones: two keys of a held message that differ in one unit are two facts, #288);
# with ``longterm_turn`` the input channel that marks a turn, several in an episode, and the share
# of the moments heard at or below which a code unit is content for a turn's key (#305); and
# each stream's store (#310): the units whose pairs file a record (0: the store's address of
# units), the address's units, the cue's winners and the candidates a read scores (None: the
# store's own founders), and whether the records fade (False for records written once: the
# fading touches every slot each moment)
_LONGTERM_FOUNDERS: dict[str, Any] = {
    "heads": 1, "amplitude": 3.0, "match": 0.75, "revise": 0.999, "turn": None, "rare": 0.03,
    "distinct": None, "best": False, "rest": False,
    "pairs": 0, "expansion": None, "winners": None, "candidates": None, "fade": True,
    "attention": None, "motor": 0.0,
    # a record's strength (#336): kept past LongTermRecords.KEEP tellings, the rest forgotten in
    # time, the brain's surprise at a write counted as tellings
    "strength": False,
}
# The sizes of the address of pairs where ``longterm_pairs`` builds one, constants: the one point
# a brain was read at (benchmarks/memory_scale, the fifth declaration, #310).
_LONGTERM_PAIRS: dict[str, int] = {"expansion": 16384, "winners": 256, "candidates": 4096}
# The settings a brain is composed with and keeps for its life: ``retune`` refuses each of them
# as a construction setting, and ``grow`` names those it does not add as construction choices.
_CONSTRUCTION = frozenset({
    "inputs", "actions", "modules", "observers", "lateral", "scales", "slots", "seed",
    "features", "field", "learned_fields", "ports", "fields_motor",
    "episodic", "backend", "device", "precision", "dense_limit", "connectome",
    "history_decays",
    "message", "message_phases", "message_winners", "message_fan_in", "message_gains",
    "message_boundary", "message_boundary_holds", "message_roles", "message_read",
    "longterm", *(f"longterm_{name}" for name in _LONGTERM_FOUNDERS),
    "carried_gain",
    *_EPISODIC_SETTINGS, "recall", *(f"recall_{name}" for name in Recall.CONSTRUCTION),
    *(f"recall_{name}" for name in Recall.CONSTRUCTION_OPTIONS), "code", "cortex_reads",
    "learned_code", *(f"learned_code_{name}" for name in LearnedCode.GENES),
    "attention", "apical", "returns", "maturity", "tied", "trained", "surprise", "bound",
    "voice", "question",
}) - set(RETIRED)
# surprise reads each neuron's residual in float64 on the host (``NeuralGraph.residual``)
_SURPRISE_HOST = (
    "surprise reads each neuron's residual on the host in float64: compose the brain with "
    "backend='cpu'"
)


def _longterm_genes(longterm: Any, genes: Mapping[str, Any]) -> dict[str, Any]:
    """The settings of the brain's long-term records: ``longterm`` the records a stream holds
    (0 or None for none) and every ``longterm_<setting>`` among ``genes`` over its founder.
    Empty without them; a ``longterm_`` setting without them is refused."""
    named = {name[len("longterm_"):]: value for name, value in genes.items()
             if name.startswith("longterm_")}
    unknown = set(named) - set(_LONGTERM_FOUNDERS)
    if unknown:
        raise TypeError(f"unknown longterm setting: longterm_{sorted(unknown)[0]}")
    if longterm is None or (not isinstance(longterm, (bool, np.bool_)) and longterm == 0):
        if named:
            raise ValueError(
                f"longterm_{sorted(named)[0]} needs long-term records: pass longterm=records"
            )
        return {}
    out = {"records": _count("longterm", longterm, low=1), **_LONGTERM_FOUNDERS, **named}
    out["heads"] = _count("longterm_heads", out["heads"], low=1)
    out["amplitude"] = real("longterm_amplitude", out["amplitude"], low=0)
    for name in ("match", "revise"):
        out[name] = real(f"longterm_{name}", out[name], low=0)
        if out[name] > 1:
            raise ValueError(f"longterm_{name} is a cosine: it lies in [0, 1]")
    if out["turn"] is not None:
        out["turn"] = _count("longterm_turn", out["turn"], low=0)
    out["rare"] = real("longterm_rare", out["rare"], low=0)
    if not 0 < out["rare"] <= 1:
        raise ValueError("longterm_rare is a share of the moments heard: it lies in (0, 1]")
    if out["distinct"] is not None:
        out["distinct"] = real("longterm_distinct", out["distinct"], low=0)
        if out["turn"] is None or not 0 < out["distinct"] <= 1:
            raise ValueError("longterm_distinct is a share of a cue's heaviest weight in (0, 1], "
                             "and it reads turns: it needs longterm_turn=channel")
    for name in ("best", "rest"):
        if not isinstance(out[name], (bool, np.bool_)):
            raise ValueError(f"longterm_{name} must be boolean")
        out[name] = bool(out[name])
        if out[name] and out["distinct"] is None:
            raise ValueError(f"longterm_{name} reads records by what tells them apart: it "
                             "needs longterm_distinct")
    out["pairs"] = _count("longterm_pairs", out["pairs"], low=0)
    if out["pairs"] == 1:
        raise ValueError("longterm_pairs is 0 or the units whose pairs file a record: at least 2")
    if out["pairs"]:
        out.update({name: size for name, size in _LONGTERM_PAIRS.items() if name not in named})
    for name in ("expansion", "winners", "candidates"):
        if out[name] is not None:
            out[name] = _count(f"longterm_{name}", out[name], low=1)
    if not isinstance(out["fade"], (bool, np.bool_)):
        raise ValueError("longterm_fade must be boolean")
    out["fade"] = bool(out["fade"])
    # the scale of a plastic projection from each head's region to the motor region (#325)
    out["motor"] = real("longterm_motor", out["motor"], low=0)
    if out["attention"] is not None:
        # the rate of the heads' lesson (``RecordHeads``, #325)
        out["attention"] = real("longterm_attention", out["attention"], low=0)
        if out["distinct"] is None:
            raise ValueError("longterm_attention teaches each head where to look among records "
                             "read by what tells them apart: it needs longterm_distinct")
    if not isinstance(out["strength"], (bool, np.bool_)):
        raise ValueError("longterm_strength must be boolean")
    out["strength"] = bool(out["strength"])
    if out["strength"] and not out["fade"]:
        raise ValueError("longterm_strength reads the records' fade: it needs longterm_fade")
    return out


def _message_genes(message: Any, genes: Mapping[str, Any]) -> dict[str, Any]:
    """The settings of a held message: ``message`` the units of a block (0 or None for none)
    and every ``message_<setting>`` among ``genes`` over its founder. Empty without one; a
    ``message_`` setting without the message is refused."""
    named = {name[len("message_"):]: value for name, value in genes.items()
             if name.startswith("message_")}
    unknown = set(named) - set(_MESSAGE_FOUNDERS)
    if unknown:
        raise TypeError(f"unknown message setting: message_{sorted(unknown)[0]}")
    if message is None or (not isinstance(message, (bool, np.bool_)) and message == 0):
        if named:
            raise ValueError(
                f"message_{sorted(named)[0]} needs a message: pass message=units"
            )
        return {}
    out = {"units": _count("message", message, low=1), **_MESSAGE_FOUNDERS, **named}
    for name in ("phases", "winners", "fan_in", "gains"):
        out[name] = _count(f"message_{name}", out[name], low=1)
    for name in ("read", "boundary_holds"):
        if not isinstance(out[name], (bool, np.bool_)):
            raise ValueError(f"message_{name} must be boolean")
        out[name] = bool(out[name])
    if out["boundary"] is not None:
        out["boundary"] = _count("message_boundary", out["boundary"], low=0)
    try:  # the role groups' channels are checked against the inputs by the message itself
        out["roles"] = tuple(tuple(int(c) for c in group) for group in (out["roles"] or ()))
    except (TypeError, ValueError) as exc:
        raise ValueError("message_roles are groups of input channels") from exc
    out["blocks"] = out["phases"] * (len(out["roles"]) + 1 if out["roles"] else 1)
    if out["units"] % out["gains"]:
        raise ValueError("message_gains must divide the units of a block")
    for name in ("amplitude", "read_amplitude", "read_rate"):
        out[name] = real(f"message_{name}", out[name], low=0)
    out["read_temperature"] = real("message_read_temperature", out["read_temperature"], low=1e-9)
    if out["winners"] > out["units"]:
        raise ValueError("message_winners must not exceed the units of a block")
    return out


def _load_code(
    meta: dict[str, Any], data: Mapping[str, Any], sensory: int
) -> tuple[int, PatternSeparator, bool] | None:
    """The brain's sparse code a checkpoint names: the observation width, the code with its
    saved tables, and whether the sensory region is the code; None for a brain without one."""
    spec = meta.get("code")
    if spec is None:
        if any(name.startswith("code/") for name in data):
            raise ValueError("saved code tables require code metadata")
        return None
    fields = {"inputs", "expansion", "winners", "seed", "center", "fan_in", "cover", "cortex"}
    if not isinstance(spec, dict) or set(spec) != fields or not isinstance(spec["cortex"], bool):
        raise ValueError("invalid saved code metadata")
    for name in ("inputs", "expansion", "winners", "seed", "fan_in", "cover"):
        value = spec[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"saved code {name} must be a nonnegative integer")
    if (
        spec["center"] != 0
        or spec["cover"] != _CODE_COVER
        or not spec["expansion"]
        or spec["fan_in"] != _code_fan_in(spec["inputs"], spec["expansion"])
        or spec["winners"] != _code_winners(spec["expansion"])
    ):
        raise ValueError(
            f"a saved code reads each input through an ON and an OFF channel, {_CODE_FAN_IN} "
            f"channels per unit, and keeps one unit in {_CODE_WINNERS_SHARE} (at least "
            f"{_CODE_WINNERS_FLOOR}), uncentred, every channel read by {_CODE_COVER} units "
            f"(more channels per unit where {_CODE_FAN_IN} cannot read each that often)"
        )
    cortex = spec["cortex"]
    try:
        code = _sparse_code(spec["inputs"], spec["expansion"], spec["seed"])
    except ValueError as exc:
        raise ValueError("invalid saved code metadata") from exc
    if cortex and code.expansion != sensory:
        raise ValueError(
            f"the sensory region of {sensory} neurons is not the saved code of "
            f"{code.expansion} units"
        )
    if not cortex and code.inputs != sensory:
        raise ValueError(
            f"the saved code reads observations of {code.inputs} values where the sensory "
            f"region has {sensory} neurons"
        )
    for name in ("index", "weight"):
        if "code/" + name not in data:
            raise ValueError(f"missing saved code table: {name}")
    index, weight = data["code/index"], data["code/weight"]
    shape = (code.expansion, code.fan_in)
    if (
        index.shape != shape
        or weight.shape != shape
        or index.dtype.kind not in "iu"
        or weight.dtype.kind not in "iuf"
        or not np.isfinite(weight).all()
        or (index < 0).any()
        or (index >= code.channels).any()
        or any(len(np.unique(row)) != len(row) for row in index)
    ):
        raise ValueError(
            "a saved code reads distinct channels of the observation, an ON and an OFF "
            "channel per input"
        )
    if (
        (weight <= 0).any()
        or np.bincount(index.ravel(), minlength=code.channels).min() < code.cover
    ):
        raise ValueError(
            "a saved code reads every channel of the observation, the ON and the OFF channel "
            f"of each input, with {code.cover} units at least, its weights positive"
        )
    # the saved tables, not ones drawn anew: the code is part of every key
    code.index, code.weight = index.astype(np.int64), weight.astype(float)
    return code.inputs, code, cortex


def _region_widths(populations: Mapping[str, Any], prefix: str) -> list[int]:
    """Numbered regions in topology order, independent of serialized mapping order."""
    names = [name for name in populations
             if name.startswith(prefix) and name[len(prefix):].isdigit()]
    return [len(populations[name]) for name in sorted(names, key=lambda n: int(n[len(prefix):]))]


def _load_composition(value: Any, learner: Learner) -> dict[str, Any] | None:
    """Validate optional construction provenance without rebuilding learned wiring."""
    if value is None:
        return None
    expected = {"inputs", "actions", "modules", "observers", "slots", "lateral",
                "sensory_scale", "working_memory_scale", "seed"}
    if not isinstance(value, dict) or set(value) - {
        "history_scale", "recall_scale", "image", "code", "learned_code", "attention", "apical",
        "learned_fields", "ports", "tied", "fields_motor", "cortex_reads", "returns",
    } != expected:
        raise ValueError("invalid saved composition provenance")
    if "cortex_reads" in value and (
        value["cortex_reads"] not in ("both", "observation")
        or ("code" in value) != (value["cortex_reads"] == "both")
        or "image" in value
    ):
        raise ValueError("invalid saved composition cortex_reads")
    if "tied" in value and not _saved_tied(value["tied"]):
        raise ValueError("invalid saved composition tied projections")
    compartment = learner.brain.apical
    if ("apical" in value) != (compartment is not None) or (
        compartment is not None and real("saved apical", value["apical"], low=0)
        != compartment.fraction
    ):
        raise ValueError("a composed apical compartment is saved with its graph, and only then")
    if "attention" in value and value["attention"] is not True:
        raise ValueError("invalid saved composition attention")
    if "returns" in value and (
        compartment is None or not real("saved returns", value["returns"], low=0)
    ):
        raise ValueError("invalid saved composition returns")
    for name in ("inputs", "actions", "seed"):
        number = value[name]
        if isinstance(number, bool) or not isinstance(number, int) or number < (name != "seed"):
            raise ValueError(f"invalid saved composition {name}")
    for name in ("modules", "observers", "slots"):
        numbers = value[name]
        if not isinstance(numbers, list) or any(
            isinstance(number, bool) or not isinstance(number, int) or number < 1
            for number in numbers
        ):
            raise ValueError(f"invalid saved composition {name}")
        if not numbers and name != "observers":
            raise ValueError(f"invalid saved composition {name}")
    real("saved sensory_scale", value["sensory_scale"], low=0)
    real("saved working_memory_scale", value["working_memory_scale"], low=0)
    real("saved lateral", value["lateral"])
    populations = learner.brain.connectome.populations
    if ("history_scale" in value) != ("history" in populations):
        raise ValueError("a composed history's scale is saved with its population, and only then")
    if ("recall_scale" in value) != ("recall" in populations):
        raise ValueError("a composed recall's scale is saved with its population, and only then")
    for name, constant in (("history_scale", _HISTORY_SCALE), ("recall_scale", _RECALL_SCALE)):
        if name in value and (
            isinstance(value[name], bool) or not isinstance(value[name], (int, float))
            or value[name] != constant
        ):
            raise ValueError(removed_on_load("composition", name, value[name], name))
    sensory = "sensory" if "sensory" in populations else "visual/input"
    width = len(populations.get(sensory, ()))
    if "image" in value:
        image = value["image"]
        if (
            not isinstance(image, list)
            or len(image) not in (2, 3)
            or any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in image)
            or int(np.prod(image)) + value.get("ports", 0) != value["inputs"]
            or sensory != ("sensory" if "learned_fields" in value else "visual/input")
        ):
            raise ValueError("invalid saved composition image")
    ports = value.get("ports", 0)
    if isinstance(ports, bool) or not isinstance(ports, int) or ports < ("ports" in value):
        raise ValueError("invalid saved composition ports")
    if ports and "learned_fields" not in value:
        raise ValueError("saved ports need learned fields")
    if "learned_fields" in value:
        # the image read through that many learned fields, the sensory region their pools
        # followed by the declared ports
        features = value["learned_fields"]
        if (
            isinstance(features, bool)
            or not isinstance(features, int)
            or features < 2
            or _learned_fields_width(features) + ports != width
            or "image" not in value
        ):
            raise ValueError("invalid saved composition learned_fields")
    if "code" in value:
        # the sensory region is the code of the observations, of that many units
        units = value["code"]
        if (
            isinstance(units, bool)
            or not isinstance(units, int)
            or units != width
            or sensory != "sensory"
            or "image" in value
        ):
            raise ValueError("invalid saved composition code")
    if "learned_code" in value:
        # the code region of that many units, between the sensory region and the first module
        units = value["learned_code"]
        if (
            isinstance(units, bool)
            or not isinstance(units, int)
            or units != len(populations.get("code", ()))
            or sensory != "sensory"
            or "image" in value
            or "code" in value
        ):
            raise ValueError("invalid saved composition learned_code")
    if "attention" in value and (
        "learned_code" not in value or "recall" not in populations or "next" not in populations
    ):
        raise ValueError("saved attention needs a learned code and recall/next populations")
    modules = _region_widths(populations, "module_") + [len(populations.get("association", ()))]
    observers = _region_widths(populations, "observer_")
    if (
        ("code" not in value and "learned_fields" not in value and value["inputs"] != width)
        or value["actions"] != len(learner.output_index)
        or value["modules"] != modules
        or value["observers"] != observers
        or value["slots"] != list(learner.slot_sizes)
    ):
        raise ValueError("saved composition provenance disagrees with the actual layout")
    return dict(plain(value))


def _load_memory(
    metadata: Any,
    data: Mapping[str, Any],
    neurons: int,
    prefix: str = "episodic/",
    keys: int | None = None,
    shared: PatternSeparator | None = None,
    gate: bool = False,
) -> FastSynapses | None:
    """Validate and restore a detached memory before constructing the resumed composition.

    The memory's outputs (``post``) are neurons of the graph, below ``neurons``. Its key
    coordinates (``pre``) are neurons too, unless ``keys`` names the width of the code they
    number from zero (the observation code, with the motor neurons after it for context
    records), which can exceed the graph. ``shared`` is the separator of the store this one
    is separated as (the direct payments read the place records'), saved once with that
    store: such a memory saves no separator of its own. ``gate`` admits the surprise gate's
    noise scales, which only the place records carry (``maturity``)."""

    def array(name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
        key = prefix + name
        if key not in data:
            raise ValueError(f"missing saved memory state: {name}")
        value: np.ndarray = data[key]
        if (
            value.dtype.kind not in "iuf"
            or not np.isfinite(value).all()
            or (shape is not None and value.shape != shape)
        ):
            raise ValueError(f"invalid saved memory state: {name}")
        return value.copy()

    if metadata is None:
        if any(key.startswith(prefix) for key in data):
            raise ValueError("saved memory arrays require hippocampus metadata")
        return None
    if not isinstance(metadata, dict):
        raise ValueError("invalid hippocampus metadata")
    try:
        kind = metadata.get("kind")
        if kind not in (None, "consolidating"):
            raise ValueError("unsupported saved memory kind")
        for name in ("normalize", "replace"):
            if not isinstance(metadata[name], bool):
                raise ValueError(f"saved memory {name} must be boolean")
        for name in ("pre", "post", "writes"):
            value = metadata[name]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"saved memory {name} must be a nonnegative integer")
        pre, post = array("pre", (metadata["pre"],)), array("post", (metadata["post"],))
        if np.any(pre < 0) or np.any(pre >= (neurons if keys is None else keys)):
            raise ValueError(
                "saved memory keys exceed the connectome"
                if keys is None
                else f"saved memory keys exceed their {keys} coordinates"
            )
        if np.any(post < 0) or np.any(post >= neurons):
            raise ValueError("saved memory outputs exceed the connectome")
        separator = None
        spec = metadata.get("separator")  # An unseparated memory may omit this field.
        if shared is not None:
            if spec is not None or any(key.startswith(prefix + "separator/") for key in data):
                raise ValueError(
                    "the saved direct payments carry a separator; they read the place records'"
                )
            separator = shared
        elif spec is None:
            if any(key.startswith(prefix + "separator/") for key in data):
                raise ValueError("saved separator arrays require separator metadata")
        else:
            if not isinstance(spec, dict):
                raise ValueError("invalid separator metadata")
            # a sparse separator names its fan-in; a dense one's metadata may omit it
            if set(spec) - {"fan_in"} != {"inputs", "expansion", "winners", "seed", "center"}:
                raise ValueError("incomplete or unsupported separator metadata")
            for name in ("inputs", "expansion", "winners", "seed", "fan_in"):
                value = spec.get(name, 0)
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"saved separator {name} must be a nonnegative integer")
            if spec["inputs"] != len(pre):
                raise ValueError("saved separator inputs must match memory pre neurons")
            # Do not regenerate these arrays from the seed: projections can be customized,
            # and the running center of FastSynapses can have changed after observations.
            mean = array("separator/mean", (spec["inputs"],))
            separator = PatternSeparator(**spec)
            if separator.fan_in:
                shape = (spec["expansion"], spec["fan_in"])
                index, weight = array("separator/index", shape), array("separator/weight", shape)
                if (
                    index.dtype.kind not in "iu"
                    or (index < 0).any()
                    or (index >= spec["inputs"]).any()
                    or any(len(np.unique(row)) != len(row) for row in index)
                ):
                    raise ValueError("a sparse separator reads distinct inputs of its key")
                separator.index, separator.weight = index.astype(np.int64), weight
            else:
                projection = array("separator/projection", (spec["inputs"], spec["expansion"]))
                separator.projection = projection
            separator.mean = mean
        options = {
            name: metadata[name]
            for name in ("decay", "rate", "amplitude", "normalize", "replace", "rule", "writes")
        }
        # a memory's decay and separation are the memory's own on load: an instrument's memory
        # attached to a brain keeps them, and the brain builds its stores at the constants
        memory: FastSynapses
        if kind == "consolidating":
            memory = SynapticMemory(
                pre, post, separator=separator, consolidation=metadata["consolidation"], **options
            )
        else:
            if prefix + "consolidated" in data:
                raise ValueError("consolidated weights require consolidating memory metadata")
            memory = FastSynapses(pre, post, separator=separator, **options)
        strength = array("strength")
        if strength.ndim != 3 or strength.shape[1:] != (memory.key_width, len(post)):
            raise ValueError("invalid saved memory strength dimensions")
        mass = array("mass", (len(strength),))
        if np.any(mass < 0):
            raise ValueError("saved memory mass must be nonnegative")
        if isinstance(memory, SynapticMemory):
            memory.consolidated = array("consolidated", (memory.key_width, len(post)))
            gated = metadata.get("surprise_gate", False)
            if not isinstance(gated, bool):
                raise ValueError("saved memory surprise_gate must be boolean")
            if gated and not gate:
                raise ValueError("only the place records are surprise-gated")
            if gated:  # the records' noise scales (``maturity``)
                noise = array("gate_noise", memory.consolidated.shape)
                if (noise < 0).any():
                    raise ValueError("saved memory gate_noise must be nonnegative")
                memory.gate_noise = noise.astype(float)
            elif prefix + "gate_noise" in data:
                raise ValueError("saved noise scales require the surprise gate's metadata")
            fade = real("saved memory fade", metadata.get("fade", 0.0), low=0, high=1)
            if fade:  # a fading store's depths and recent traces (``memory_fade``)
                if fade >= 1:
                    raise ValueError("saved memory fade must lie in [0, 1)")
                memory.fade = fade
                depth = array("fade_depth", (memory.key_width,))
                recent = array("fade_recent", (memory.key_width,))
                if (depth < 0).any() or (recent < 0).any():
                    raise ValueError("saved fade depths and traces must be nonnegative")
                memory.fade_depth, memory.fade_recent = depth.astype(float), recent.astype(float)
                memory.fade_keep = real("saved memory fade_keep", metadata.get("fade_keep", 0.0),
                                        low=0)
            elif prefix + "fade_depth" in data or prefix + "fade_recent" in data:
                raise ValueError("saved fade depths require the fade's metadata")
            elif metadata.get("fade_keep"):
                raise ValueError("a saved memory_keep needs the fade's metadata")
            if (
                metadata.get("persistent_parameters", memory.consolidated.size)
                != memory.consolidated.size
            ):
                raise ValueError("inconsistent saved persistent parameter count")
        memory.strength, memory.mass = strength, mass
        return memory
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("invalid or incomplete saved memory metadata") from exc


def _load_maturity(saved: Any) -> Maturity:
    """The saved maturity (``cadence-brain/2``), every field validated by name."""
    fields = ("scale", "recovery", "use")
    if not isinstance(saved, dict):
        raise ValueError("saved maturity must map scale, recovery and use")
    for name in fields:
        if name not in saved:
            raise ValueError(f"saved maturity misses {name}")
    for name in saved:
        if name not in fields:
            raise ValueError(f"unknown saved maturity field: {name!r}")
    scale = real("saved maturity scale", saved["scale"], low=1e-12)
    recovery = real("saved maturity recovery", saved["recovery"], low=1)
    use = real("saved maturity use", saved["use"], low=0, high=Maturity.LIMIT)
    return Maturity(scale, recovery, use)


def _load_fields(meta: dict[str, Any], data: Mapping[str, Any], sensory: int,
                 ) -> tuple[LearnedFields, int] | None:
    """The learned fields a checkpoint names, with their saved tables, and the ports beside
    them, checked against the sensory region; None for a brain without them."""
    spec = meta.get("learned_fields")
    ports = meta.get("ports", 0)
    if isinstance(ports, bool) or not isinstance(ports, int) or ports < ("ports" in meta):
        raise ValueError("invalid saved ports")
    if spec is None:
        if any(name.startswith("learned_fields/") for name in data):
            raise ValueError("saved learned field tables require learned_fields metadata")
        if ports:
            raise ValueError("saved ports need learned fields")
        return None
    names = {"height", "width", "channels", "features", "seed", "colour", "learning", "work"}
    if not isinstance(spec, dict) or set(spec) != names or not isinstance(spec["learning"], bool):
        raise ValueError("invalid saved learned_fields metadata")
    try:
        fields = LearnedFields(
            spec["height"], spec["width"], spec["channels"], spec["features"],
            seed=spec["seed"], colour=spec["colour"],
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid saved learned_fields metadata") from exc
    if fields.outputs + ports != sensory:
        raise ValueError(
            f"the sensory region of {sensory} neurons is not the saved fields' "
            f"{fields.outputs} pooled responses and {ports} ports"
        )
    for name in ("dictionary", "thresholds"):
        if "learned_fields/" + name not in data:
            raise ValueError(f"missing saved learned field table: {name}")
    fields.take(data["learned_fields/dictionary"], data["learned_fields/thresholds"])
    fields.learning = spec["learning"]
    work = spec["work"]
    if not isinstance(work, dict) or set(work) != set(fields.work):
        raise ValueError("invalid saved learned_fields metadata")
    fields.work.update({name: int(value) for name, value in work.items()})
    return fields, ports


def _validate_learned_code(meta: dict[str, Any], data: Mapping[str, Any], learner: Learner) -> int:
    """The learned code a checkpoint names, validated against the connectome and its saved
    tables: its units, or 0 for a brain without one."""
    spec = meta.get("learned_code")
    if spec is None:
        if any(name.startswith("learned_code/") for name in data) or any(
            name in data for name in ("moment/code", "lived/code")
        ):
            raise ValueError("saved learned code tables require learned_code metadata")
        return 0
    populations = learner.brain.connectome.populations
    fields = {"inputs", "units", "context", "seed", "stepping", "learning", "top_down", "work",
              *LearnedCode.GENES}
    if not isinstance(spec, dict) or set(spec) != fields:
        raise ValueError("invalid saved learned code metadata")
    if not isinstance(spec["learning"], bool):
        raise ValueError("saved learned code learning must be boolean")
    real("saved learned code top_down", spec["top_down"], low=0)
    for name in ("inputs", "units", "context", "seed", "stepping"):
        value = spec[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"saved learned code {name} must be a nonnegative integer")
    # the held code steps its own phase alone: the brain keeps the model's step, the half
    # step with an apical compartment
    dt = learner.brain.neuron_model.dt
    expected = 1.0 if learner.brain.apical is None else _APICAL_STEP
    if dt != expected:
        raise ValueError("the saved learned code's stepping disagrees with the saved step")
    work = spec["work"]
    if not isinstance(work, dict) or any(
        isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in work.values()
    ):
        raise ValueError("saved learned code work must count nonnegative integers")
    for name in LearnedCode.GENES:
        try:
            LearnedCode.setting(name, spec[name])
        except ValueError as exc:
            raise ValueError(f"invalid saved learned code {name}") from exc
    if "code" not in populations or "prefrontal" not in populations or "sensory" not in populations:
        raise ValueError("a learned code needs sensory, code and prefrontal populations")
    units = int(spec["units"])
    if units != len(populations["code"]):
        raise ValueError(
            f"the code population of {len(populations['code'])} neurons is not the saved "
            f"learned code of {units} units"
        )
    if spec["inputs"] != len(populations["sensory"]) or spec["context"] != len(
        populations["prefrontal"]
    ):
        raise ValueError("the saved learned code reads other widths than the connectome has")
    shapes = {
        "dictionary": (spec["inputs"], units),
        "weights": (units, spec["context"]),
        "thresholds": (units,),
    }
    for name, shape in shapes.items():
        key = "learned_code/" + name
        if key not in data:
            raise ValueError(f"missing saved learned code table: {name}")
        table: np.ndarray = data[key]
        if table.shape != shape or table.dtype.kind not in "iuf" or not np.isfinite(table).all():
            raise ValueError(f"invalid saved learned code table: {name}")
    if (data["learned_code/thresholds"] < 0).any():
        raise ValueError("a learned code's thresholds are nonnegative")
    if not np.allclose(
        np.linalg.norm(data["learned_code/dictionary"], axis=0), 1.0, rtol=0, atol=1e-9
    ):
        raise ValueError("a learned code's dictionary has unit-length columns")
    return units


def _validate_life_state(
    meta: dict[str, Any],
    data: Mapping[str, Any],
    learner: Learner,
    code: tuple[int, PatternSeparator, bool] | None,
    learned: int = 0,
    fields: tuple[LearnedFields, int] | None = None,
) -> None:
    """Reject corrupt continuation state before exposing a resumed agent. ``code`` is the
    brain's sparse code the checkpoint names, validated: the observations are saved at their
    width, and the memories' keys have the code's. ``learned`` is the units of the learned
    code the checkpoint names, the memories' key width then."""
    n = learner.brain.connectome.n
    populations = learner.brain.connectome.populations
    association = len(populations["association"])
    sensory = len(populations.get("sensory", populations.get("visual/input", ())))
    observed = sensory if code is None else code[0]
    code_width = sensory if code is None else code[1].expansion
    if learned:  # the memories' key: the code, joined to an observation no wider than it
        code_width = learned + (sensory if LearnedCode.joins(sensory, learned) else 0)
    if fields is not None:  # the frames are saved whole, the keys at the pools' width
        observed, code_width = fields[0].inputs + fields[1], fields[0].outputs + fields[1]

    def array(name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
        if name not in data:
            raise ValueError(f"missing saved state: {name}")
        value: np.ndarray = data[name]
        if (
            value.dtype.kind not in "biuf"
            or (name not in _UNFINISHED_ARRAYS and not np.isfinite(value).all())
            or (shape is not None and value.shape != shape)
        ):
            raise ValueError(f"invalid saved state: {name}")
        return value

    def count(name: str) -> int:
        value = meta.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"invalid saved count: {name}")
        return value

    def actions(name: str, rows: int, what: str) -> np.ndarray:
        # each row's action, one per motor slot, within its slot's menu
        slotted = learner.slot_count > 1
        action = array(name, (rows, learner.slot_count) if slotted else (rows,))
        limit = learner.slot_sizes[None, :] if slotted else len(learner.output_index)
        if action.dtype.kind not in "iu" or (action < 0).any() or (action >= limit).any():
            raise ValueError(f"invalid saved {what}action indices")
        return action

    def trace(prefix: str, width: int, what: str) -> None:
        # a trace's arrays: its value and the latest source read per stream, and cold flags
        array(prefix + "trace", (batch, width))
        array(prefix + "last", (batch, width))
        if array(prefix + "cold", (batch,)).dtype != np.bool_:
            raise ValueError(f"invalid saved {what} cold flags")

    count("updates")
    bias = meta.get("b_critic")
    if isinstance(bias, bool) or not isinstance(bias, (int, float)) or not np.isfinite(bias):
        raise ValueError("invalid saved critic bias")
    for name in ("pending", "free_current"):
        if name in meta and not isinstance(meta[name], bool):
            raise ValueError(f"invalid saved flag: {name}")
    batch = 0
    if meta["free_steps"] is not None:
        count("free_steps")
        v = array("free/v")
        if v.ndim != 2 or v.shape[1] != n or not len(v):
            raise ValueError("invalid saved free-state dimensions")
        batch = len(v)
        for name in _STATE_ARRAYS[1:]:
            array("free/" + name, (batch, n))
    elif meta.get("pending", False) or meta.get("free_current", False):
        raise ValueError("saved pending action or cache needs a free state")
    if meta.get("pending", False):
        # a sampled action awaiting its outcome was chosen on the drive of its free state
        array("actor/_drive", (batch, n))
    if ("actor/trace" in data) != ("actor/trace_bias" in data):
        raise ValueError("incomplete saved eligibility traces")
    # the neurons the critic reads (``Brain._valued``)
    centred = _actor_config(meta["reward"]).centred
    valued = n - len(learner.output_index) if centred else association
    array("actor/w_critic", (valued,))
    for name, width in (
        ("trace", learner.brain.connectome.synapses),
        ("trace_bias", n),
        ("trace_critic", valued + 1),
        ("salience", n),
        # the drive the free state was settled for, required above with a pending action; a
        # lesson clears it so that the next act settles afresh, and a brain saved before that
        # act keeps its free state without one
        ("_drive", n),
    ):
        if "actor/" + name in data:
            array("actor/" + name, (batch, width))
    # each neuron's usual activity, the mean reward and discount, and the outcomes they are over
    usual = [name in data for name in ("actor/usual", "actor/usual_outcome")]
    if len({*usual, "usual_count" in meta}) > 1:
        raise ValueError("incomplete saved usual activity")
    if "actor/usual" in data:  # each neuron's usual activity, and the outcomes it is the mean of
        array("actor/usual", (n,))
        if not 0.0 <= array("actor/usual_outcome", (2,))[1] <= 1.0:
            raise ValueError("a saved usual discount lies from 0 to 1")
        count("usual_count")
    if "actor/_noise" in data:  # the kept noise of each stream's choices, one per motor neuron
        slotted = learner.slot_count > 1
        noise = array(
            "actor/_noise",
            (batch, learner.slot_count, int(learner.slot_sizes.max())) if slotted
            else (batch, len(learner.output_index)),
        )
        if not (noise < np.inf).all():  # a number, or -inf where the next choice is drawn afresh
            raise ValueError("invalid saved state: actor/_noise")
    if "prepared" in data:
        array("prepared", (batch, observed))
    if meta.get("pending", False):
        array("pending/value", (batch,))
        for phase in ("plus", "minus"):
            count("pending_" + phase + "_steps")
            for name in _STATE_ARRAYS:
                array(f"pending/{phase}/{name}", (batch, n))
    if meta.get("pending", False) or "moment/observations" in data or "moment/action" in data:
        if not meta.get("pending", False):
            raise ValueError("saved action observations need pending credit")
        array("moment/observations", (batch, observed))
        actions("moment/action", batch, "")
        if learned:  # the code the decision was keyed on, settled at its moment
            array("moment/code", (batch, code_width))
    if "moment/code" in data and (not learned or "moment/observations" not in data):
        raise ValueError("a saved moment's code belongs to a pending action of a learned code")
    lived = meta.get("lived")
    if "lived" not in meta:
        if "lived/observations" in data or "lived/action" in data:
            raise ValueError("saved lived arrays require lived metadata")
    else:
        if "arousal" not in meta or not isinstance(lived, dict):
            raise ValueError("a saved lived action needs arousal state")
        forecast, was_sampled = lived.get("forecast"), lived.get("sampled")
        if (
            isinstance(forecast, bool)
            or not isinstance(forecast, (int, float))
            or not np.isfinite(forecast)
            or not isinstance(was_sampled, bool)
            or not isinstance(lived.get("own"), bool)
        ):
            raise ValueError("invalid saved lived forecast")
        if was_sampled != bool(meta.get("pending", False)) or batch != 1:
            raise ValueError("a saved lived action must match the pending action of one stream")
        observations = array("lived/observations", (1, observed))
        action = actions("lived/action", 1, "lived ")
        if learned:
            array("lived/code", (1, code_width))
        if was_sampled:
            if (
                not np.array_equal(observations, array("moment/observations", (1, observed)))
                or not np.array_equal(action, array("moment/action", action.shape))
                or float(forecast) != float(array("pending/value", (1,))[0])
            ):
                raise ValueError("saved lived action must match its pending feedback")
    if "lived/code" in data and (not learned or "lived" not in meta):
        raise ValueError("a saved lived code belongs to a lived action of a learned code")
    awaiting = meta.get("awaiting")
    if "awaiting" not in meta:
        if any(name.startswith("awaiting/") for name in data):
            raise ValueError("saved awaiting arrays require awaiting metadata")
    else:
        if not isinstance(awaiting, dict) or "arousal" not in meta:
            raise ValueError("a saved sensed state needs a live stream's arousal")
        if batch != 1 or not (meta.get("pending", False) or "lived" in meta):
            raise ValueError("a saved sensed state must belong to the awaited action of one stream")
        steps = awaiting.get("steps")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError("invalid saved count: awaiting steps")
        for name in _STATE_ARRAYS:
            array("awaiting/" + name, (1, n))
    working = meta["working_memory"]
    if working is not None:
        source, target = working["source"], working["target"]
        if source not in populations or target not in populations:
            raise ValueError("invalid saved working-memory ports")
        trace("working/", len(populations[source]), "working-memory")
    efference = meta.get("efference")
    if efference is None and (
        "efference" in populations or any(name.startswith("efference/") for name in data)
    ):
        raise ValueError("saved efference neurons and state require efference metadata")
    if efference is not None:
        source, target = efference["source"], efference["target"]
        if (
            source != "motor"
            or target != "efference"
            or target not in populations
            or len(populations[target]) != len(populations[source])
        ):
            raise ValueError("invalid saved efference ports")
        _validate_efference_amplitude(efference["amplitude"])
        trace("efference/", len(populations[source]), "efference")
    heard = meta.get("history")
    if heard is None and (
        "history" in populations or any(name.startswith("history/") for name in data)
    ):
        raise ValueError("saved history neurons and state require history metadata")
    if heard is not None:
        # with a learned code the history hears the code region, what the cortex reads
        sources = ("code",) if learned else ("sensory", "visual/input")
        if (
            not isinstance(heard, dict)
            or set(heard) != {"decays", "amplitude", "source", "target", "neurons"}
            or not isinstance(heard["decays"], list)
            or heard["source"] not in sources
            or heard["source"] not in populations
            or heard["target"] != "history"
            or "history" not in populations
        ):
            raise ValueError("invalid saved history ports")
        decays = _history_decays(heard["decays"])
        real("saved history_amplitude", heard["amplitude"], low=0)
        width = len(populations["history"])
        heard_width = learned or sensory
        if not decays or width != len(decays) * heard_width or heard["neurons"] != width:
            raise ValueError("a saved history needs one block of sensory width per decay")
        array("history/trace", (batch, width))
    told = meta.get("message")
    if told is None and (
        "message" in populations and any(name.startswith("message/") for name in data)
    ):
        raise ValueError("saved message state requires message metadata")
    if told is not None:
        if not isinstance(told, dict) or "message" not in populations or learned:
            raise ValueError("invalid saved message")
        try:
            held = _message_genes(
                told["units"],
                {f"message_{name}": told[name] for name in _MESSAGE_FOUNDERS if name in told},
            )
            seed = told["seed"]
        except (KeyError, TypeError) as exc:
            raise ValueError("invalid saved message") from exc
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("invalid saved message seed")
        width = held["blocks"] * held["units"]
        if (
            told.get("inputs") != sensory
            or len(populations["message"]) != width
            or told.get("neurons") != width
            or (held["read"] and len(populations.get("message_read", ())) != held["units"])
        ):
            raise ValueError("a saved message needs one neuron per unit of every block")
        array("message/trace", (batch, width))
        steps = array("message/told", (batch,))
        if steps.dtype.kind not in "iu" or (steps < 0).any():
            raise ValueError("invalid saved message counts")
        if array("message/held", (batch,)).dtype.kind != "b":
            raise ValueError("invalid saved message boundary flags")
        if held["roles"]:
            counts = array("message/counts", (batch, len(held["roles"]) + 1))
            if counts.dtype.kind not in "iu" or (counts < 0).any():
                raise ValueError("invalid saved message role counts")
        array("message/previous", (batch, association))
        if held["read"]:
            for kind, outputs in (("content", held["units"]), ("turn", held["blocks"])):
                array(f"message/{kind}_x", (sensory, outputs))
                array(f"message/{kind}_c", (association, outputs))
                array(f"message/{kind}_b", (outputs,))
    _validate_longterm_state(meta, data, learner, batch, sensory)
    _validate_recall_state(meta, data, learner, batch, sensory, code_width)
    _validate_episodic_state(meta, data, learner, batch, code_width)


def _saved_memories(
    told: Mapping[str, Any] | None, kept: Mapping[str, Any] | None,
    recalled: Mapping[str, Any] | None, data: Mapping[str, Any],
) -> dict[str, Any]:
    """The settings of a saved brain's held message (``told``), long-term records (``kept``) and
    recall memory (``recalled``) by their public names, every one its file leaves out at the
    founder that stands for."""
    out: dict[str, Any] = {}
    if told is not None:
        out["message"] = told["units"]
    if kept is not None:
        out["longterm"] = kept["capacity"]
    if recalled is not None:
        out["recall"] = True
    for prefix, saved, founders in (
        ("message", told, _MESSAGE_FOUNDERS), ("longterm", kept, _LONGTERM_FOUNDERS),
        ("recall", recalled, {**Recall.founders(), **Recall.options()}),
    ):
        if saved is not None:
            out.update({f"{prefix}_{name}": saved.get(name, founder)
                        for name, founder in founders.items()})
    if recalled is not None:
        out["recall_position"] = _saved_position(recalled, data)
    return out


def _validate_longterm_state(
    meta: dict[str, Any], data: Mapping[str, Any], learner: Learner, batch: int, sensory: int
) -> None:
    """The settings of a brain's long-term records and the streams' turns; each stream's
    records are validated against the settings as they are taken (``LongTermRecords.take``)."""
    populations = learner.brain.connectome.populations
    kept = meta.get("longterm")
    if kept is None:
        if "longterm" in populations and any(name.startswith("longterm/") for name in data):
            raise ValueError("saved long-term records require their metadata")
        return
    told = meta.get("message")
    if (
        not isinstance(kept, dict)
        or not isinstance(told, dict)
        or (kept.get("turn") is None and (told.get("boundary") is None
                                          or told.get("boundary_holds") is not True))
    ):
        raise ValueError("saved long-term records need a held message held from a turn")
    try:
        settings = _longterm_genes(
            kept["capacity"],
            {f"longterm_{name}": kept.get(name, founder)
             for name, founder in _LONGTERM_FOUNDERS.items()},
        )
        streams = kept["records"]
        seed = kept["seed"]
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid saved long-term records") from exc
    if (
        not isinstance(streams, list)
        or isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
    ):
        raise ValueError("invalid saved long-term records")
    for name in LongTermRecords.ports(settings["heads"]):
        if len(populations.get(name, ())) != sensory:
            raise ValueError("saved long-term records need one neuron per input on every port")
    since = data.get("longterm/since")
    slots = data.get("longterm/read_slots")
    if (
        since is None or slots is None
        or np.shape(since) != (batch,) or np.shape(slots) != (batch, settings["heads"])
        or np.asarray(since).dtype.kind not in "iu" or np.asarray(slots).dtype.kind not in "iu"
    ):
        raise ValueError("invalid saved long-term records: the streams' turns")
    for s in range(len(streams)):
        if f"longterm/store/{s}/state" not in data:
            raise ValueError("missing saved long-term records")


def _validate_recall_state(
    meta: dict[str, Any],
    data: Mapping[str, Any],
    learner: Learner,
    batch: int,
    sensory: int,
    width: int,
) -> None:
    """The settings, slots and address map of a recall memory; ``width`` is the observation
    code's, the observations the memory is given. A file saved under a
    retired setting at a value other than the one the memory keeps for it is refused with the
    sentence ``Recall.removed`` gives, naming the release that retired it."""
    populations = learner.brain.connectome.populations
    recalled = meta.get("recall")
    if recalled is None:
        if any(name.startswith("recall/") for name in data):
            raise ValueError("saved recall state requires recall metadata")
        return
    names = {*Recall.RUNTIME, *Recall.CONSTRUCTION}
    # a retired setting is saved where the format of its release wrote it: like the options,
    # only where it differed from its founder
    optional = {"inputs", "hearing", "gain_lessons", *Recall.OPTIONS, *Recall.RETIRED}
    if (
        not isinstance(recalled, dict)
        or set(recalled) - optional
        != names | {"source", "target", "neurons", "writes"}
        or recalled["source"] not in ("sensory", "visual/input")
        or recalled["source"] not in populations
        or recalled["target"] != "recall"
        or "recall" not in populations
    ):
        raise ValueError("invalid saved recall ports")
    for name, (_, kept, _) in Recall.RETIRED.items():
        if name in recalled and recalled[name] != kept:
            raise ValueError(Recall.removed(name))
    settings = {name: Recall.setting(name, recalled[name]) for name in names}
    # an option is saved where it differs from its founder, and takes its founder where absent
    settings.update({name: Recall.setting(name, recalled[name]) for name in Recall.OPTIONS
                     if name in recalled})
    if settings.get("heads", 1) > 1 and "compete" not in recalled:
        raise ValueError(
            f"this memory's heads read alike, as 0.91.2 and earlier saved them: "
            f"{Recall.removed('compete')}"
        )
    settings["position"] = _saved_position(recalled, data)
    if settings.get("drive_gain"):
        real("saved carried_gain", meta["carried_gain"]["rate"], low=0)
    writes = recalled["writes"]
    if isinstance(writes, bool) or not isinstance(writes, int) or writes < 0:
        raise ValueError("invalid saved recall write count")
    seen = recalled.get("gain_lessons", 0)
    if isinstance(seen, bool) or not isinstance(seen, int) or seen < 0:
        raise ValueError("invalid saved recall gain lesson count")
    inputs = recalled.get("inputs", sensory)
    if isinstance(inputs, bool) or not isinstance(inputs, int) or inputs != width:
        raise ValueError(
            f"a saved recall memory keys on observations of {inputs} values where the "
            f"observation code has {width}"
        )
    association = len(populations["association"])
    key = width
    # with ``action`` a slot also carries the command, one value per motor neuron, in its key
    # and value, and the maps read the command of the moment before
    command = len(learner.output_index) if settings.get("action", False) else 0
    value = key + command  # the values are the events
    # the window's k events in order
    window = settings.get("window", 1)
    address = window * key + command
    heads = settings.get("heads", 1)
    regions = tuple(name for port in Recall.ports(heads, settings["next"]) for name in port)
    # with ``when`` every head's when region: two features of the age, two more of the place
    when = (4 if settings.get("anchor", False) else 2) if settings.get("when", False) else 0
    sense = settings.get("sense", 0)  # with ``sense`` the region that holds the read's match
    if (
        any(len(populations.get(name, ())) != key for name in regions)
        or any(len(populations.get(f"{name}_action", ())) != command
               for name in (regions if command else ()))
        or any(len(populations.get(name, ())) != when
               for name in (Recall.when_regions(heads) if when else ()))
        or (sense and len(populations.get(Recall.SENSE, ())) != sense)
        or recalled["neurons"] != value * len(regions) + when * heads + sense
    ):
        raise ValueError("a saved recall memory needs recall and next regions of its value width")

    def array(name: str, shape: tuple[int, ...]) -> np.ndarray:
        stored: np.ndarray = data.get("recall/" + name, None)
        if (
            stored is None
            or stored.dtype.kind not in "biuf"
            or not np.isfinite(stored).all()
            or stored.shape != shape
        ):
            raise ValueError(f"invalid saved recall state: {name}")
        return stored

    keys = data.get("recall/keys")
    if keys is None or keys.ndim != 3:
        raise ValueError("invalid saved recall state: keys")
    if meta["free_steps"] is None:
        # A reset that keeps slots clears the free state before the next streams act.
        # The retained slots still own their rows independently of that cleared state.
        batch = keys.shape[0]
    slots = keys.shape[1]
    if keys.shape[0] != batch or slots > settings["capacity"]:
        raise ValueError("saved recall slots must belong to the saved streams, within capacity")
    array("keys", (batch, slots, address))
    for name in ("values", "nexts"):
        array(name, (batch, slots, value))
    if array("held", (batch, slots)).dtype != np.bool_:
        raise ValueError("invalid saved recall state: held")
    array("previous", (batch, association))
    if command:
        array("acted", (batch, command))
    maps: dict[str, tuple[int, ...]] = {}
    states: set[str] = set()

    def saved(kind: str, *outputs: int) -> None:
        # every head's maps of one kind, each onto ``outputs`` (one number without)
        shapes = ((key + command, *outputs), (association, *outputs), outputs or (1,))
        for h in range(heads):
            maps.update(zip(Recall.map_names(kind, h), shapes, strict=True))

    saved("address", address)
    count = Recall.position_count(settings.get("position", 0), settings["capacity"])
    if count:  # every head's position maps, with a position term
        saved("position", count)
    # the maps beside the table, each with its option, and the per-stream state each reads:
    # the episodes' counts (at least 0) and the reads' focus (at least -1, before a read)
    for kind, noun, outputs, state, low in (
        ("anchor", "anchored", (count + 1,), "told", 0),
        ("relative", "relative", (2 * Recall.RELATIVE + 2,), "focus", -1),
        ("slope", "slope", (), None, 0),
        ("grid", "grid", (sum(settings.get("grid", ())),), None, 0),
    ):
        if settings.get(kind):
            saved(kind, *outputs)
            if state:
                states.add(state)
                if array(state, (batch,)).dtype.kind not in "iu" or (
                    data["recall/" + state] < low
                ).any():
                    raise ValueError(f"invalid saved recall state: {state}")
        elif (state and "recall/" + state in data) or any(
            name.startswith(f"recall/{kind}_") for name in data
        ):
            raise ValueError(f"saved {noun} maps belong to a recall memory with {kind}")
    if settings.get("gain", 0.0):  # the gains, one per read port, with the option
        maps["gains"] = (len(regions),)
    elif "recall/gains" in data:
        raise ValueError("saved recall gains belong to a recall memory with gain")
    if settings.get("strength", False):  # each slot's depth, with the option
        maps["depth"] = (batch, slots)
        if (array("depth", (batch, slots)) < 0).any():
            raise ValueError("invalid saved recall state: depth")
    elif "recall/depth" in data:
        raise ValueError("saved recall depths belong to a recall memory with strength")
    if settings.get("importance", False):  # the learned worth and its scores' statistics
        maps["worth"] = (address,)
        maps["worth_stats"] = (3,)
        stats = array("worth_stats", (3,))
        if stats[0] < 0 or stats[2] < 0:
            raise ValueError("invalid saved recall state: worth_stats")
    elif any("recall/" + name in data for name in ("worth", "worth_stats", "mark")):
        raise ValueError("a saved recall worth belongs to a recall memory with importance")
    if "recall/mark" in data:  # the read a pending action's outcome will pay
        if not meta.get("pending", False):
            raise ValueError("a saved recall mark belongs to a pending action")
        array("mark", (batch, address))
    if "recall/mark_attention" in data:  # and its attention over the slots
        if "recall/mark" not in data:
            raise ValueError("a saved recall mark's attention belongs to a saved mark")
        attention = array("mark_attention", (batch, slots))
        if (attention < 0).any() or (attention > 1).any():
            raise ValueError("invalid saved recall state: mark_attention")
    for name, shape in maps.items():
        array(name, shape)
    if window > 1:  # the window's previous events per stream: a window of another length
        past = data.get("recall/past")  # is refused by the shape
        array("past", (0 if past is None or not len(past) else batch, window - 1, key))
    # the actor's eligibility of the address map, and the contrast of a pending action
    columns = heads * address  # with position_reward the position and anchored buckets follow
    if settings.get("position_reward", 0.0) and count:
        columns += heads * count + (heads * (count + 1) if settings.get("anchor", False) else 0)
    if settings.get("gain", 0.0):  # and one column per read port for the gains
        columns += len(regions)
    eligibility = (batch, key + command + association + 1, columns)
    if "recall/trace" in data:
        array("trace", eligibility)
    if "recall/pending" in data or "recall/pending_kept" in data:
        if not meta.get("pending", False):
            raise ValueError("a saved address contrast belongs to a pending action")
    if "recall/pending" in data:
        array("pending", eligibility)
    for kept in ("trace_kept", "pending_kept"):  # as the actor keeps them, with or without the
        if "recall/" + kept in data:  # address columns
            width = data["recall/" + kept].shape[-1]
            if width not in (columns, columns - heads * address):
                raise ValueError(f"invalid saved recall state: {kept}")
            array(kept, (batch, key + command, width))
    # the streams whose latest slot closed an episode, saved while one does
    if "recall/ended" in data and array("ended", (batch,)).dtype != np.bool_:
        raise ValueError("invalid saved recall state: ended")
    expected = {"keys", "values", "nexts", "held", "previous", *maps, *states}
    if command:
        expected |= {"acted"}
    if window > 1:
        expected |= {"past"}
    if {name[len("recall/"):] for name in data if name.startswith("recall/")} - {
        "trace", "pending", "trace_kept", "pending_kept", "ended", "mark", "mark_attention"
    } != expected:
        raise ValueError("unexpected saved recall arrays")


def _saved_position(recalled: Mapping[str, Any], data: Any) -> int:
    """A saved memory's position term: the option as saved, else its founder where the file
    holds the maps (the option left out at its founder); a file saved before the position term
    holds neither and loads without one."""
    if "position" in recalled:
        return int(Recall.setting("position", recalled["position"]))
    if any(name.startswith("recall/position_") for name in data):
        return int(Recall.options()["position"])
    return 0


def _actor_config(values: Any) -> ActorCriticConfig:
    """A saved actor's config: one saved before 0.110.0, which names no ``centred``, keeps the
    plain step its rates were set for."""
    if not isinstance(values, dict):
        raise ValueError("invalid saved actor config")
    try:
        return ActorCriticConfig(**{"centred": False, **values})
    except TypeError as exc:
        raise ValueError("invalid saved actor config") from exc


def _actor_record(config: ActorCriticConfig) -> dict[str, Any]:
    """An actor's config as a file holds it: the plain step is saved without ``centred``, so the
    releases before 0.110.0 read the file."""
    values = config.to_dict()
    if not config.centred:
        del values["centred"]
    return values


def _saved_features(saved: Mapping[str, Any]) -> list[str]:
    """The features a checkpoint's metadata holds that belong to ``FEATURES_FORMAT``, sorted:
    ``strength`` (``longterm_strength``, ``memory_keep``), ``heads`` (``longterm_attention``,
    ``longterm_motor``), ``recall_strength`` (the recall memory's ``strength``), ``surprise``
    (the brain's surprise), ``map`` (a held map with ``values`` or ``surprise``),
    ``bound_learned_code`` (bound records beside a learned code), ``bound_question`` (bound
    records with a question), ``paid_keys`` (a keyed journal of paid acts), ``memory_trust``
    (an episodic vote with a learned trust in its reads) and the others of ``FEATURES``."""
    out = []
    if saved.get("rest_keyed") is True:
        out.append("paid_keys")
    held = saved.get("space")
    if isinstance(held, dict) and (held.get("values") or held.get("surprise")):
        out.append("map")
    if isinstance(held, dict) and held.get("read", "settled") != "settled":
        out.append("map_read")
    if saved.get("returns") is True:
        out.append("returns")
    if "surprise" in saved:
        out.append("surprise")
    if "bound" in saved:
        out.append("bound")
        if "learned_code" in saved:
            out.append("bound_learned_code")
        if isinstance(saved["bound"], dict) and saved["bound"].get("question") is not None:
            out.append("bound_question")
    if "cortex_reads" in saved:
        out.append("cortex_reads")
    if saved.get("learning_credit") is True:
        out.append("learning_credit")
    if saved.get("learning_surprise_slots") is True:
        out.append("learning_surprise_slots")
    memories = saved.get("memories")
    if not isinstance(memories, dict):
        return sorted(out)
    records, store = memories.get("longterm"), memories.get("hippocampus")
    recalled, voting = memories.get("recall"), memories.get("episodic")
    if isinstance(voting, dict) and "trust" in voting:
        out.append("memory_trust")
    if isinstance(records, dict) and (
            records.get("attention") is not None or records.get("motor")):
        out.append("heads")
    if isinstance(recalled, dict) and bool(recalled.get("strength")):
        out.append("recall_strength")
    if isinstance(recalled, dict) and bool(recalled.get("key_norm")):
        out.append("recall_key_norm")
    if isinstance(recalled, dict) and bool(recalled.get("importance")):
        out.append("recall_importance")
    if isinstance(recalled, dict) and bool(recalled.get("sense")):
        out.append("recall_sense")
    if isinstance(recalled, dict) and bool(recalled.get("match")):
        out.append("recall_cache")
    if (isinstance(records, dict) and bool(records.get("strength"))) or (
            isinstance(store, dict) and bool(store.get("fade_keep"))):
        out.append("strength")
    return sorted(out)


def _saved_fade(saved: Mapping[str, Any]) -> bool:
    """Whether a checkpoint's metadata names a fading store (``memory_fade`` above zero): the
    brains that save ``FADE_FORMAT``. The store's reader validates the value itself."""
    memories = saved.get("memories")
    store = memories.get("hippocampus") if isinstance(memories, dict) else None
    return isinstance(store, dict) and bool(store.get("fade"))


def _flat_layout(
    saved: dict[str, Any], data: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """A checkpoint in the layout the reader validates: each memory's settings at the top of the
    metadata and its arrays under a prefix of its own."""
    memories = saved.get("memories")
    if not isinstance(memories, dict) or set(memories) - {*_MEMORY_PREFIXES, "episodic"}:
        raise ValueError("invalid saved memories")
    if "actor" not in saved:
        raise ValueError("missing saved actor config")
    meta = {k: v for k, v in saved.items() if k not in ("memories", "actor")}
    meta["reward"] = saved["actor"]
    meta["working_memory"] = memories.get("working_memory")
    meta["hippocampus"] = memories.get("hippocampus")
    for name in ("efference", "history", "message", "longterm", "recall", "episodic"):
        if name in memories:
            meta[name] = memories[name]
    arrays: dict[str, Any] = {}
    for name in data:
        if name == "brain":
            continue
        if not name.startswith("memories/"):
            arrays[name] = data[name]
            continue
        group, _, rest = name[len("memories/"):].partition("/")
        if group not in memories or not rest:
            raise ValueError("saved memory arrays require their memory's settings")
        if group != "episodic":
            arrays[_MEMORY_PREFIXES[group] + rest] = data[name]
        elif rest.startswith("context_memory/"):
            arrays["temporal/" + rest[len("context_memory/"):]] = data[name]
        elif rest.startswith("paid_memory/"):
            arrays["paid/" + rest[len("paid_memory/"):]] = data[name]
        elif rest in ("trust", *EpisodicRecords._STATE) or rest.startswith("path/"):
            arrays["episode/" + rest] = data[name]
        else:
            raise ValueError("unexpected saved episodic array")
    return meta, arrays


def _validate_episodic_state(
    meta: dict[str, Any], data: Mapping[str, Any], learner: Learner, batch: int, sensory: int
) -> None:
    """The settings and stream state of an episodic memory's choice; ``batch`` is the number of
    streams and ``sensory`` the width of the observation code the records are keyed on."""
    names = ("episode/context", "episode/decision") + tuple(
        "episode/path/" + name
        for name in (
            "keys", "actions", "observations", "lengths", "rewards", "received", "guess"
        )
    )
    episodic = meta.get("episodic")
    if episodic is None:
        if any(name in data for name in names) or any(n.startswith("temporal/") for n in data):
            raise ValueError("saved episodic stream state requires episodic metadata")
        return
    founders = {"choice", "context", "replay", "demonstrations", "context_memory"}
    extra = set(episodic) - founders if isinstance(episodic, dict) else set()
    if (
        not isinstance(episodic, dict)
        or not founders <= set(episodic)
        or extra - {"extinction", "paid_memory", "hold", "trust"}
        or ("extinction" in extra) != ("paid_memory" in extra)
        or episodic["choice"] is not True
    ):
        raise ValueError("invalid episodic metadata")
    if "hold" in episodic and episodic["hold"] not in ("unchanged", "punished"):
        raise ValueError("invalid saved memory_context_hold")
    if "extinction" in episodic:
        threshold = real("saved memory_extinction", episodic["extinction"], low=0, high=1)
        paid = episodic["paid_memory"]
        if not threshold or not isinstance(paid, dict) or paid.get("pre") != sensory:
            raise ValueError(
                "an extinction threshold reads a store of direct payments keyed by the "
                f"observation code: {sensory} coordinates"
            )
    elif any(name.startswith("paid/") for name in data):
        raise ValueError("saved direct payments require an extinction threshold")
    context = real("saved memory_context", episodic["context"], low=0)
    if context >= 1:
        raise ValueError("invalid saved memory_context")
    replay, shown = episodic["replay"], episodic["demonstrations"]
    if isinstance(replay, bool) or replay != EpisodicRecords.REPLAY:
        raise ValueError(removed_on_load("episodic memory", "replay", replay, "memory_replay"))
    if isinstance(shown, bool) or shown != EpisodicRecords.DEMONSTRATIONS:
        raise ValueError(
            removed_on_load("episodic memory", "demonstrations", shown, "memory_demonstrations")
        )
    memory = meta.get("hippocampus")
    if not isinstance(memory, dict) or memory.get("pre") != sensory:
        raise ValueError(
            "an episodic memory's place records are keyed by the observation code: "
            f"{sensory} coordinates, where the saved records have "
            f"{None if not isinstance(memory, dict) else memory.get('pre')}"
        )
    width = sensory + len(learner.output_index)
    temporal = episodic["context_memory"]
    if (temporal is None) != (context == 0):
        raise ValueError("a temporal context keys a second store of records, and only then")
    if temporal is not None and (not isinstance(temporal, dict) or temporal.get("pre") != width):
        raise ValueError(
            "an episodic memory's context records are keyed by the observation code and the "
            f"motor neurons: {width} coordinates"
        )
    learned = "trust" in episodic  # named in the settings, its numbers an array
    if (learned and episodic["trust"] != "learned") or learned != ("episode/trust" in data):
        raise ValueError("a saved trust in the reads is named as learned and saved as an array")
    if not learned and any("episode/" + name in data for name in ("trace", "pending")):
        raise ValueError("a saved eligibility of the reads requires their learned trust")
    holds = ("episode/before", "episode/seen")
    if temporal is None and any(name in data for name in names[:2] + (names[2],) + holds):
        raise ValueError("saved temporal context state requires context records")
    if "hold" not in episodic and any(name in data for name in holds):
        raise ValueError("saved held contexts require memory_context_hold")

    def array(name: str) -> np.ndarray:
        value: np.ndarray = data[name]
        if value.dtype.kind not in "biuf" or not np.isfinite(value).all():
            raise ValueError(f"invalid saved state: {name}")
        return value

    reads = 1 if temporal is None else 2
    if learned:  # one number for each kind of record, one at most in all
        trust = array("episode/trust").astype(float)
        if trust.shape != (reads,) or (trust < 0).any() or trust.sum() > 1.0 + 1e-9:
            raise ValueError("invalid saved trust in the reads of an episodic memory")
    for name, columns in (
        ("episode/context", width), ("episode/decision", width), ("episode/before", width),
        ("episode/seen", sensory),
    ):
        if name in data:
            value = array(name)
            if value.ndim != 2 or not len(value) or value.shape[1] != columns:
                raise ValueError(f"invalid saved state: {name}")
    for name in ("episode/trace", "episode/pending"):  # one row for every stream
        if name in data and array(name).shape != (batch, reads):
            raise ValueError(f"invalid saved state: {name}")
    path = [name for name in names[3:] if name in data]
    if path and len(path) != 6:
        raise ValueError("incomplete saved replay paths")
    if path and (temporal is not None) != ("episode/path/keys" in data):
        raise ValueError("saved replay paths carry context keys exactly with context records")
    if path:
        lengths = array("episode/path/lengths")
        actions = array("episode/path/actions")
        observations = array("episode/path/observations")
        streams = len(lengths)
        if (
            lengths.ndim != 1
            or lengths.dtype.kind not in "iu"
            or not streams
            or (lengths < 0).any()
            or (lengths > replay + 1).any()
        ):
            raise ValueError("invalid saved replay path lengths")
        longest = int(lengths.max())
        slotted = learner.slot_count > 1
        shape = (streams, longest, learner.slot_count) if slotted else (streams, longest)
        if (
            (
                temporal is not None
                and array("episode/path/keys").shape != (streams, longest, width)
            )
            or observations.shape != (streams, longest, sensory)
            or actions.shape != shape
            or actions.dtype.kind not in "iu"
        ):
            raise ValueError("invalid saved replay path dimensions")
        limit = learner.slot_sizes[None, None, :] if slotted else len(learner.output_index)
        if (actions < 0).any() or (actions >= limit).any():
            raise ValueError("invalid saved replay path actions")
        rewards, received = array("episode/path/rewards"), array("episode/path/received")
        guess = array("episode/path/guess")
        if (
            rewards.shape != (streams, longest)
            or received.shape != (streams, longest)
            or received.dtype != np.bool_
            or guess.shape != (streams, longest)
            or not np.isfinite(rewards).all()
            or not np.isfinite(guess).all()
            or (guess < 0).any()
            or (guess > 1).any()
        ):
            raise ValueError("invalid saved replay path outcomes")


def _slot_shares(shares: np.ndarray, slots: int) -> np.ndarray:
    """Saved shares of paid acts (``paid_shares``, ``_gave``) in the shape of the acts: with
    several motor slots, a save of 0.108.1 or earlier held one share of the whole act, the
    product over its slots; each slot then reads its geometric mean, which is exact for a calm
    act (one in every slot)."""
    if slots == 1 or shares.ndim == 2:
        return shares
    return np.repeat(shares[:, None] ** (1.0 / slots), slots, axis=1)


def _load_paid_acts(brain: Brain, meta: dict[str, Any], data: Mapping[str, Any]) -> None:
    """The paid acts a rest replays (``recall_consolidation``), validated, into the loaded
    ``brain``: one row per observation, within the recall bank's capacity, with the recall
    memory's key of each row's moment (``paid_keys``, named by ``rest_keyed``; a save of 0.108.1
    or earlier holds none, and its rows are keyed once from their moments: where a learned code
    refuses that settle, the brain loads without the journal and warns)."""
    learner, recall = brain.learner, brain.recall
    names = ("moments", "actions", "counts", "drives", "heats", "shares")
    count = meta.get("rest_acts")
    slots = learner.slot_count
    if (
        recall is None or not recall.importance
        or isinstance(count, bool) or not isinstance(count, int)
        or not 1 <= count <= recall.capacity
        or ("rest_keyed" in meta and meta["rest_keyed"] is not True)
        or ("rest/keys" in data) != (meta.get("rest_keyed") is True)
        or any("rest/" + name not in data for name in names)
        or any(name.startswith("rest/") and name[5:] not in (*names, "votes", "keys")
               for name in data)
    ):
        raise ValueError("invalid saved paid acts")
    moments, actions, counts, drives, heats, shares = (
        data["rest/" + name] for name in names
    )
    votes, keys = data.get("rest/votes"), data.get("rest/keys")
    if (
        moments.shape != (count, brain.inputs)
        or moments.dtype.kind not in "biuf"
        or not np.isfinite(moments).all()
        or actions.shape != ((count,) if slots == 1 else (count, slots))
        or actions.dtype.kind not in "iu"
        or (actions < 0).any()
        or (actions >= learner.slot_sizes).any()
        or counts.shape != (count,)
        or counts.dtype.kind not in "iu"
        or (counts < 1).any()
        or (counts > np.iinfo(np.int64).max).any()
        or drives.shape != (count, brain.connectome.n)
        or drives.dtype.kind != "f"
        or not np.isfinite(drives).all()
        or heats.shape != (count, slots)
        or heats.dtype.kind != "f"
        or not np.isfinite(heats).all()
        or (heats < 0).any()
        or ((heats == 0).any(axis=1) & (heats > 0).any(axis=1)).any()
        or shares.shape not in {(count,), (count, slots)}
        or (slots == 1 and shares.ndim != 1)
        or shares.dtype.kind != "f"
        or not np.isfinite(shares).all()
        or (shares < 0).any()
        or (shares > 1).any()
        or (votes is not None and (
            not brain.memory_choice or votes.shape != (count, len(brain.motor_index))
            or votes.dtype.kind != "f" or not np.isfinite(votes).all()
        ))
        or (keys is not None and (
            keys.ndim != 2 or len(keys) != count or keys.dtype.kind != "f"
            or not np.isfinite(keys).all()
        ))
    ):
        raise ValueError("invalid saved paid acts")
    region = brain.learned_code
    counted = None if region is None else dict(region.work)
    try:
        if keys is not None:
            try:
                width = brain._journal_keys(moments[:1].astype(float)).shape[1]
            except RuntimeError:  # a key's settle refused: the saved keys stand
                width = keys.shape[1]
            if keys.shape[1] != width:
                raise ValueError("invalid saved paid acts")
        else:
            try:
                keys = brain._journal_keys(moments.astype(float))
            except RuntimeError:
                warnings.warn(
                    "the journal of paid acts of an earlier release is keyed on load, and the "
                    "learned code's settle of its moments was refused: the brain loads without "
                    "it, and its rest consolidates no act paid before the save",
                    RuntimeWarning,
                    stacklevel=3,
                )
                return
    finally:  # the load's settles are no work of the life: the count stays the saved one
        if region is not None and counted is not None:
            region.work.clear()
            region.work.update(counted)
    brain.paid_drives = drives.astype(float)
    brain.paid_heats = heats.astype(float)
    brain.paid_shares = _slot_shares(shares.astype(float), slots)
    brain.paid_moments = moments.astype(float)
    brain.paid_actions = actions.astype(np.int64)
    brain.paid_counts = counts.astype(np.int64)
    brain.paid_keys = np.array(keys, dtype=float)
    if votes is not None:
        brain._paid_votes = np.asarray(votes, dtype=float)


def _load_episodes(brain: Brain, meta: dict[str, Any], data: Mapping[str, Any]) -> None:
    """The rehearsal's reservoir and the streams' episodes a brain saved
    (``learning_rehearsal``), validated, into the loaded ``brain``."""
    learner = brain.learner
    counts = meta.get("rehearsal")
    names = ("heard", "told", "lengths", "moments", "labels")
    if (
        not isinstance(counts, dict)
        or any("rehearsal/" + name not in data for name in names)
        or not all(
            isinstance(counts.get(name), int) and not isinstance(counts[name], bool)
            and counts[name] >= 0
            for name in ("seen", "draws")
        )
    ):
        raise ValueError("invalid saved rehearsal episodes")
    heard, told, lengths, moments, labels = (data["rehearsal/" + name] for name in names)
    reach, width = brain._episode_reach(), brain.inputs
    slots = learner.slot_count
    if (
        told.ndim != 1
        or told.dtype.kind not in "iu"
        or (told < 0).any()
        or heard.ndim != 3
        or heard.shape[1:] != (len(told), width)
        or len(heard) > reach - 1
        or lengths.ndim != 1
        or lengths.dtype.kind not in "iu"
        or (lengths < 1).any()
        or (lengths > reach).any()
        or len(lengths) > learner.config.rehearsal_capacity
        or moments.shape != (int(lengths.sum()), width)
        or labels.shape != ((len(lengths),) if slots == 1 else (len(lengths), slots))
        or labels.dtype.kind not in "iu"
        or (labels < (-1 if slots > 1 else 0)).any()
        or (slots > 1 and (labels == -1).all(axis=1).any())
        or (brain.recall is not None and brain.recall.tokens is not None and (labels < 0).any())
        or (labels >= learner.slot_sizes).any()
        or not np.isfinite(heard).all()
        or not np.isfinite(moments).all()
    ):
        raise ValueError("invalid saved rehearsal episodes")
    brain._episode_moments = [np.array(moment, dtype=float) for moment in heard]
    brain._episode_told = told.astype(np.int64)
    brain.rehearsal_moments = [
        part.astype(float) for part in np.split(moments, np.cumsum(lengths)[:-1])
    ] if len(lengths) else []
    brain.rehearsal_labels = labels.astype(np.int64)
    brain.rehearsal_seen, brain.rehearsal_draws = counts["seen"], counts["draws"]


def _observation_width(
    inputs: int | Sequence[int], code: int | None = None, learned_code: int | None = None,
    learned_fields: int | None = None, ports: int = 0,
) -> int:
    """``Genome.observation_width``: the key width of the memories of a brain with these
    settings."""
    fields = _learned_fields_features(learned_fields)
    if fields:  # the key: the fields' pooled responses, then the ports
        return _learned_fields_width(fields) + _count("ports", ports)
    image = _image_shape(inputs)
    width = int(np.prod(image)) if image is not None else _count("inputs", inputs, low=1)
    units = _learned_code_units(learned_code)
    if units:  # the key: the code, joined to an observation no wider than it
        return units + (width if LearnedCode.joins(width, units) else 0)
    return _code_units(code) or width


def _layout(
    inputs: int | Sequence[int],
    actions: int,
    options: Mapping[str, Any],
    *,
    modules: Sequence[int] = (64,),
    observers: Sequence[int] = (),
    lateral: float | None = None,
    scales: Mapping[str, Any] | None = None,
    features: int = 8,
    field: int = 3,
    code: int | None = None,
    learned_code: int | None = None,
    seed: int = 0,
    slots: int | Sequence[int] = 1,
    learned_fields: int | None = None,
    ports: int = 0,
    tied: Any = None,
    fields_motor: float = 0.0,
    cortex_reads: str | None = "code",
) -> tuple[Genome, dict[str, Any]]:
    """The layout ``Brain.compose`` develops (``Genome.composed``) and the settings it resolved.
    ``options`` are compose's other settings; the efference copy, the heard history, the recall
    memory and the learned code's ``cortex`` and ``identity`` add regions and projections, and
    the rest do not change the layout. ``tied`` marks projections of the layout as tied
    (``Projection.tied``), each named by its two regions. ``cortex_reads`` (with ``code``) is
    what the sensory regions hold: the code, the observation itself, or both."""
    options = settings_given(options)
    for name in options:
        refusal = rescaled(name)
        if refusal is not None:
            raise ValueError(refusal)

    def size(value: Any) -> int:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError("population sizes must be positive integers")
        if value < 1:
            raise ValueError("population sizes must be positive integers")
        return int(value)

    image = _image_shape(inputs)
    inputs = size(inputs) if image is None else int(np.prod(image))
    actions = size(actions)
    units = _code_units(code)
    learned = _learned_code_units(learned_code)
    if learned and units:
        raise ValueError(_LEARNED_CODE_TOGETHER)
    if learned and image is not None:
        raise ValueError(
            "a learned code needs a vector brain: an image brain's sensory region is its "
            "visual cortex"
        )
    fields = _learned_fields_features(learned_fields)
    if fields and image is None:
        raise ValueError("learned fields need an image: inputs=(height, width[, channels])")
    if fields and (units or learned):
        raise ValueError(
            "learned fields are the image brain's code: code and learned_code are not built "
            "beside them"
        )
    # the sensory region is the code when a vector brain asks for one, and the fields' pooled
    # responses when an image brain learns its fields
    beside = _count("ports", ports)  # the vector read beside the fields' pools
    if beside and not fields:
        raise ValueError(
            "ports are read beside learned fields: inputs=(height, width[, channels]) with "
            "learned_fields=features"
        )
    reads = _cortex_reads(cortex_reads)
    if reads != "code" and (not units or image is not None):
        raise ValueError(
            _cortex_reads_refusal(reads, image=image is not None, learned=bool(learned))
        )
    coded_cortex = bool(units) and image is None and reads != "observation"
    sensory_width = units if coded_cortex else inputs
    if fields:
        sensory_width = _learned_fields_width(fields) + beside
        inputs += beside  # a row: the flattened image, then the ports
    if learned:  # the key: the code, joined to an observation no wider than it
        code_width = learned + (inputs if LearnedCode.joins(inputs, learned) else 0)
    elif fields:
        code_width = sensory_width
    else:
        code_width = units or inputs
    heard_width = learned or sensory_width  # what the history hears: the code it reads
    scale = scales_of(scales)
    sensory_scale, working_memory_scale = scale["sensory"], scale["trace"]
    history_scale, recall_scale = _HISTORY_SCALE, _RECALL_SCALE
    heard = _history_decays(options.get("history_decays", ()))
    recalled = _recall_genes(
        options.get("recall", False),
        {name: value for name, value in options.items() if name.startswith("recall_")},
    )
    if lateral is None:
        lateral = _LATERAL_UNSET
    if (
        isinstance(lateral, (bool, np.bool_))
        or not isinstance(lateral, (int, float, np.integer, np.floating))
        or not np.isfinite(lateral)
    ):
        raise ValueError("lateral must be a finite signed weight")
    lateral = float(lateral)
    if not np.isfinite(lateral):
        raise ValueError("lateral must be a finite signed weight")
    if (
        isinstance(seed, (bool, np.bool_))
        or not isinstance(seed, (int, np.integer))
        or seed < 0
    ):
        raise ValueError("seed must be a nonnegative integer")
    if isinstance(modules, (str, bytes)) or isinstance(observers, (str, bytes)):
        raise ValueError("modules and observers must be sequences of population sizes")
    try:
        widths = tuple(size(value) for value in modules)
        observer_widths = tuple(size(value) for value in observers)
    except TypeError as exc:
        raise ValueError("modules and observers must be sequences of population sizes") from exc
    if not widths:
        raise ValueError("at least one processing module is required")
    names = [f"module_{index}" for index in range(len(widths) - 1)] + ["association"]
    if image is None or fields:
        regions = [Region("sensory", sensory_width)]
    else:
        height, width, channels = image
        regions = [
            visual_cortex(
                height, width, channels=channels, features=features, field=field, seed=seed
            )
        ]
    if learned:
        # the code region, every ordered pair of its units a lateral synapse; the
        # dictionary, the lateral weights and the predictor take the region's own tables
        # once the brain is built, in place of the developed draw
        regions.append(cortex(learned, lateral=-1.0, name="code"))
    regions.extend(Region(name, width) for name, width in zip(names, widths, strict=True))
    regions.extend(
        (prefrontal_cortex(widths[-1]), motor_cortex(actions, lateral=lateral, slots=slots))
    )
    if learned:
        projections = [
            Projection("sensory", "code", scale=1.0, reciprocal=False),
            Projection("code", names[0], scale=sensory_scale, reciprocal=False),
        ]
    else:
        projections = [
            Projection(regions[0].name, names[0], scale=sensory_scale, reciprocal=False)
        ]
    projections.extend(
        Projection(left, right) for left, right in zip(names, names[1:], strict=False)
    )
    projections.extend(
        (
            Projection("association", "motor"),
            Projection(
                "prefrontal", "association", scale=working_memory_scale, reciprocal=False
            ),
        )
    )
    if learned:
        projections.append(Projection("prefrontal", "code", scale=0.0, reciprocal=False))
    observed = [*names, "motor"]
    for index, width in enumerate(observer_widths):
        name = f"observer_{index}"
        regions.append(Region(name, width))
        projections.extend(Projection(source, name) for source in observed)
        observed.append(name)
    if _validate_efference_amplitude(options.get("efference_amplitude", 0.0)):
        # Appended last: every earlier region and projection is developed from the same
        # random draws, so the brain with the copy is the brain without it plus the
        # efference neurons and their one projection.
        regions.append(Region("efference", actions))
        projections.append(Projection("efference", "association", scale=12.0, reciprocal=False))
    if heard:
        # Appended last, after any efference copy: the brain with the history is the brain
        # without it plus one block of sensory width per decay and their one projection.
        regions.append(Region("history", len(heard) * heard_width))
        projections.append(
            Projection("history", "association", scale=history_scale, reciprocal=False)
        )
    if recalled:
        # Appended last, after any history: the brain with the recall memory is the brain
        # without it plus the recall and next regions, one neuron per value coordinate
        # (the values are the events, of the code's width), and one projection from each;
        # every further head's read port is wired as the first and appended after it, so the
        # brain of H heads is the brain of H - 1 heads plus one port and its projections.
        read_ports = [
            name for port in Recall.ports(recalled["heads"], recalled["next"]) for name in port
        ]
        for name in read_ports:
            regions.append(Region(name, code_width))
            projections.append(
                Projection(name, "association", scale=recall_scale, reciprocal=False)
            )
        if recalled["action"]:
            # every port's read of the executed command, one neuron per motor neuron, appended
            # last: the brain that keeps the command is the brain without it plus these regions,
            # whose synapses into the association start at zero, so a newborn settles as one
            # without them until learning gives them weight
            for name in read_ports:
                regions.append(Region(f"{name}_action", actions))
                projections.append(
                    Projection(f"{name}_action", "association", scale=0.0, reciprocal=False)
                )
        if recalled["when"]:
            # every head's read of when, two neurons of the age and with the anchor two of the
            # place, appended after everything else: the
            # brain that delivers when is the brain without it plus these regions, whose
            # synapses into the association start at zero
            for name in Recall.when_regions(recalled["heads"]):
                regions.append(Region(name, 4 if recalled["anchor"] else 2))
                projections.append(Projection(name, "association", scale=0.0, reciprocal=False))
        if recalled["sense"]:
            # the read's match on neurons of its own, appended after everything else of the
            # memory: the brain with the sense is the brain without it plus this region, which
            # the observer regions read where the brain has them and the association
            # otherwise, through synapses that start at zero
            regions.append(Region(Recall.SENSE, recalled["sense"]))
            readers = [f"observer_{index}" for index in range(len(observer_widths))]
            projections.extend(
                Projection(Recall.SENSE, reader, scale=0.0, reciprocal=False)
                for reader in readers or ["association"]
            )
    messaged = _message_genes(options.get("message"), options)
    if messaged:
        # Appended last, after every memory: the brain with the message is the brain without
        # it plus one neuron per unit of every block and their one projection; the read's
        # port, one neuron per unit of a block, follows with its own
        if learned or image is not None:
            raise ValueError(
                "a message needs a vector brain without a learned code in this version"
            )
        regions.append(Region("message", messaged["blocks"] * messaged["units"]))
        if messaged["amplitude"] or not messaged["read"]:
            # the association reads the whole message; a message composed silent beside its
            # read (``message_amplitude=0.0``) is read through the port alone
            projections.append(
                Projection("message", "association", scale=_MESSAGE_SCALE, reciprocal=False)
            )
        if messaged["read"]:
            regions.append(Region("message_read", messaged["units"]))
            projections.append(
                Projection("message_read", "association", scale=_MESSAGE_SCALE, reciprocal=False)
            )
    longterm = _longterm_genes(options.get("longterm"), options)
    if longterm:
        # Appended last, after the message: the brain with long-term records is the brain
        # without them plus one region per head, one neuron per coordinate of the observation as
        # the message hears it, and their one-way projections into the association
        if not messaged:
            raise ValueError(
                "longterm keys its records on the brain's held message: pass message=units"
            )
        for name in LongTermRecords.ports(longterm["heads"]):
            regions.append(Region(name, heard_width))
            projections.append(
                Projection(name, "association", scale=_RECALL_SCALE, reciprocal=False)
            )
        if longterm["motor"]:
            # after every head's region: the brain with the pathway is the brain without it
            # plus one plastic projection from each head's region to the motor region
            for name in LongTermRecords.ports(longterm["heads"]):
                projections.append(
                    Projection(name, "motor", scale=longterm["motor"], reciprocal=False)
                )
    if reads == "both":
        # Appended last, after every memory: the brain whose cortex reads both is the brain whose
        # cortex reads the code plus one neuron per input, which holds the observation itself,
        # and their one projection into the first module at the sensory scale
        regions.append(Region(_OBSERVATION, inputs))
        projections.append(
            Projection(_OBSERVATION, names[0], scale=sensory_scale, reciprocal=False)
        )
    shared = _tied_map(tied)
    for (pre, post), blocks in shared.items():
        # one set of synapses for every block of a projection of this layout
        named = [k for k, p in enumerate(projections) if (p.pre, p.post) == (pre, post)]
        if not named:
            raise ValueError(
                f"tied names a projection of this layout by its two regions: none runs from "
                f"{pre!r} to {post!r}; the layout holds "
                + ", ".join(f"({p.pre!r}, {p.post!r})" for p in projections)
            )
        if beside and "sensory" in (pre, post):
            raise ValueError(
                "the sensory region holds the fields' pools and then the ports, which equal "
                "blocks do not follow: a tie on it needs ports=0"
            )
        projections[named[0]] = replace(projections[named[0]], tied=blocks)
    if (
        isinstance(fields_motor, (bool, np.bool_))
        or not isinstance(fields_motor, (int, float, np.integer, np.floating))
        or not np.isfinite(fields_motor)
        or fields_motor < 0
    ):
        raise ValueError("fields_motor must be a finite nonnegative scale")
    fields_motor = float(fields_motor)
    if fields_motor and not fields:
        raise ValueError(
            "fields_motor reads the pools of learned fields: inputs=(height, width[, channels]) "
            "with learned_fields=features"
        )
    if fields_motor:
        # Appended last: the brain with the pathway is the brain without it plus one plastic
        # projection from the pools (and ports) to the motor region, beside the association's
        projections.append(
            Projection("sensory", "motor", scale=fields_motor, reciprocal=False)
        )
    returned = real("returns", options.get("returns", 0.0), low=0)
    if returned:
        # Appended last: the brain with held returns (#394) is the brain without them plus one
        # one-way projection from the motor region to each module below the association, which
        # the brain marks apical, centres per slot and holds (``_returns``)
        projections.extend(
            Projection("motor", name, scale=returned, reciprocal=False) for name in names[:-1]
        )
    genome = Genome(tuple(regions), tuple(projections), label="composed-brain")
    return genome, {
        "fields_motor": fields_motor,
        "inputs": inputs,
        "actions": actions,
        "units": units,
        "learned": learned,
        "fields": fields,
        "ports": beside,
        "coded_cortex": coded_cortex,
        "cortex_reads": reads,
        "image": image,
        "lateral": lateral,
        "widths": widths,
        "observer_widths": observer_widths,
        "sensory_scale": sensory_scale,
        "working_memory_scale": working_memory_scale,
        "history_scale": history_scale,
        "heard": heard,
        "recall_scale": recall_scale,
        "recalled": recalled,
        "messaged": messaged,
        "tied": shared,
    }


def _composed_limit(layout: Layout, synapses: int, asked: int | None, recall: bool) -> int:
    """The dense limit a composed brain takes: the one asked for, else the graph's 2048, and with
    the recall memory as wide as its blocks wherever at least half of their entries are synapses.
    The memory's regions are dense: over 2048 squared entries a sparse settle runs in Python, about
    30 times the cost of the compiled one, and the blocks hold no more than the sparse form does."""
    if asked is not None:
        return asked
    size = layout.size
    if recall and size > 2048 * 2048 and 2 * synapses >= size:
        return math.isqrt(size - 1) + 1
    return 2048


class Brain:
    """Senses, an association cortex, a motor cortex, basal ganglia and consolidating memory.

    ``connectome`` needs populations ``sensory`` (or ``visual/input`` for an image),
    ``association`` and ``motor``, ``prefrontal`` for a working memory, ``efference``
    (one neuron per motor neuron) for a copy of the issued command, ``history`` (one
    block of sensory width per entry of ``history_decays``) for the observations as heard
    and, with ``recall=True``, ``recall`` and ``next`` (one neuron per value coordinate each)
    for the index memory of the stream's moments, and with ``recall_heads=k`` also
    ``recall_h`` and ``next_h`` for each further head (with ``recall_action`` each of them
    with a ``<region>_action`` region of one neuron per motor neuron); ``Genome.composed`` lays
    one out. Without
    ``recall=True`` populations of those names are ordinary ones. ``Brain.compose`` builds
    the default brain with working memory, and with ``connectome`` gives a custom anatomy
    its founders.

    The memories key on the observation code, ``observation_code``: the observation itself,
    or with ``code=units`` the brain's own sparse code of it, ``units`` code neurons with
    positive weights that read each input through two rectified channels, ON ``max(x, 0)``
    and OFF ``max(-x, 0)``, and every channel twice at least (each channel is dealt two
    readers first, and each unit's 32 channels, more where 32 cannot read every channel
    twice, are filled at random from the seed after), the largest sums of one unit in ten
    kept (at least 24: too sparse a code leaves the cortex and the memory too little overlap
    between a question and the moment it asks for) and the code scaled to unit length. A
    signed observation reaches the code in both signs; a nonnegative one leaves the OFF
    channels silent. The code's seed is drawn from ``seed`` on a stream of its own
    (``SeedSequence([seed, 7103])``). Left unset, the memories key on the observation
    whatever its width. The code is a fixed random sparse code and learns nothing; it bounds
    the size of keys on wide observations. ``learned_code=units`` (opt-in, without ``code``)
    learns the code instead: a region of the brain's own neurons (``LearnedCode``) whose code the
    cortex reads and every memory keys on. With
    ``inputs`` (the width of the observations) the sensory region is the code: every
    observation is coded before the drive, and ``inputs`` must then be named beside a
    ``code`` of the region's width. ``cortex_reads`` (with ``code``) names what the cortex
    reads: ``"code"`` (with ``inputs``), ``"observation"`` (without ``inputs``: the sensory
    region holds the observation itself) or ``"both"`` (with ``inputs`` and a population named
    ``observation`` of one neuron per input, which holds the observation itself beside the
    code, ``observation_index``); unset, the code with ``inputs`` and the observation without.
    Every memory keys on the code whichever the cortex reads; ``"observation"`` refuses a held
    message, which hears what the sensory region holds. A population named ``observation`` is
    driven only with ``"both"``.
    ``sparse_code`` holds the ``PatternSeparator``, ``code_width`` the key width
    (``Genome.observation_width`` gives it before the brain is built, to size the ``recall`` and
    ``next`` regions of a custom anatomy). A memory keyed on the code numbers its key
    coordinates from zero (``pre``) and is never read from the drive; the code is its
    separation, so the episodic stores take no separator of their own.

    ``tied`` (opt-in) maps two populations ``(pre, post)`` to ``(blocks of pre, blocks of
    post)``: the populations are cut into that many equal blocks, the synapses from ``pre`` to
    ``post`` at one place in their blocks are one tie group of the learner, stepped by the mean
    of its members' steps, and the blocks start as copies of one block
    (``Projection(tied=...)``). ``Brain.compose(tied=...)`` builds such a projection.
    """

    def __deepcopy__(self, memo: dict[int, Any]) -> Brain:
        """An independent copy: every array, store, state and random generator copied, the
        immutable connectomes shared, the read-only reports copied as read-only reports."""
        twin = type(self).__new__(type(self))
        memo[id(self)] = twin
        for name, value in vars(self).items():
            if isinstance(value, MappingProxyType):
                value = MappingProxyType(deepcopy(dict(value), memo))
            else:
                value = deepcopy(value, memo)
            setattr(twin, name, value)
        return twin

    def __init__(
        self,
        connectome: Connectome,
        *,
        episodic: bool = True,
        consolidation: float = 0.05,
        memory_rate: float = 1.0,
        memory_amplitude: float = 1.0,
        memory_choice: bool = False,
        memory_context: float = 0.0,
        memory_extinction: float = 0.0,
        memory_context_hold: str | None = None,
        memory_fade: float = 0.0,
        memory_keep: float = 0.0,
        maturity: bool = False,
        maturity_scale: float = _MATURITY_FOUNDERS["maturity_scale"],
        maturity_recovery: float = _MATURITY_FOUNDERS["maturity_recovery"],
        working_memory_decay: float = 0.0,
        working_memory_amplitude: float = 3.0,
        efference_decay: float = 0.2,
        efference_amplitude: float = 0.0,
        history_decays: Sequence[float] = (),
        history_amplitude: float = 3.0,
        message: int | None = None,
        longterm: int | None = None,
        carried_gain: float = 0.0,
        recall: bool = False,
        learning: LearnerConfig | None = None,
        reward: ActorCriticConfig | None = None,
        slots: int | Sequence[int] = 1,
        arousal: ArousalConfig | Mapping[str, Any] | bool | None = None,
        seed: int = 0,
        backend: Backend = "cpu",
        device: str | None = None,
        precision: str | None = None,
        inputs: int | None = None,
        code: int | None = None,
        cortex_reads: str | None = None,
        learned_code: int | None = None,
        apical: float = 0.0,
        returns: float = 0.0,
        dense_limit: int | None = None,
        learned_fields: int | None = None,
        image: Sequence[int] | None = None,
        ports: int = 0,
        tied: Mapping[tuple[str, str], Sequence[int]] | None = None,
        surprise: bool | Mapping[str, Any] = False,
        **genes: Any,
    ) -> None:
        genes = settings_given(genes)
        populations = connectome.populations
        for name in ("association", "motor"):
            if name not in populations:
                raise ValueError(f"a generic brain needs a population named {name!r}")
        sensory = "sensory" if "sensory" in populations else "visual/input"
        if sensory not in populations:
            raise ValueError("a generic brain needs a 'sensory' or 'visual/input' population")
        self.connectome = connectome
        self.sensory_index = np.asarray(populations[sensory], dtype=np.int64)
        self.motor_index = np.asarray(populations["motor"], dtype=np.int64)
        self.association_index = np.asarray(populations["association"], dtype=np.int64)
        # the observation code the memories key on: the observation itself, or the brain's
        # sparse code of it, which with ``inputs`` the sensory region is
        if inputs is not None:
            inputs = _count("inputs", inputs, low=1)
        # learned receptive fields: the image is read through fields a local rule shapes,
        # and the sensory region holds their pooled responses
        features = _learned_fields_features(learned_fields)
        self.fields: LearnedFields | None = None
        self.ports = _count("ports", ports)  # the vector read beside the fields' pools
        if self.ports and not features:
            raise ValueError("ports are read beside learned fields: learned_fields=features")
        if features:
            shape = None if image is None else _image_shape(image)
            if shape is None:
                raise ValueError("learned fields need image=(height, width[, channels])")
            if code or learned_code:
                raise ValueError(
                    "learned fields are the image brain's code: code and learned_code are not "
                    "built beside them"
                )
            needed = _learned_fields_width(features) + self.ports
            if sensory != "sensory" or len(self.sensory_index) != needed:
                raise ValueError(
                    f"learned fields need a 'sensory' population of {needed} neurons, their "
                    "pooled responses and the ports; Brain.compose adds it"
                )
            self.fields = LearnedFields(*shape, features=features, seed=int(seed))
            inputs = self.fields.inputs + self.ports
        elif image is not None:
            raise ValueError("image names the picture learned fields read: learned_fields=features")
        self.inputs = len(self.sensory_index) if inputs is None else inputs
        self.coded_cortex = inputs is not None
        units = _code_units(code)
        if self.coded_cortex and self.fields is None and units != len(self.sensory_index):
            raise ValueError(
                f"with inputs the sensory region is the code: {len(self.sensory_index)} "
                f"neurons for a code of {units} units"
            )
        # what the cortex reads of a fixed code (``cortex_reads``): unset, the code where
        # ``inputs`` is named and the observation itself where it is not
        if cortex_reads is None:
            reads = "code" if self.coded_cortex else "observation"
        else:
            reads = _cortex_reads(cortex_reads)
            if not units or self.fields is not None or sensory != "sensory":
                raise ValueError(_cortex_reads_refusal(
                    reads, image=self.fields is not None or sensory != "sensory",
                    learned=bool(learned_code),
                ))
            if reads == "observation" and self.coded_cortex:
                raise ValueError(
                    'cortex_reads="observation" holds the observation itself in the sensory '
                    "region: pass no inputs"
                )
            if reads != "observation" and not self.coded_cortex:
                raise ValueError(
                    f'cortex_reads="{reads}" makes the sensory region the code: pass inputs, the '
                    "width of the observations"
                )
        self._cortex_reads = reads
        observed = populations.get(_OBSERVATION) if reads == "both" else None
        if reads == "both" and (observed is None or len(observed) != self.inputs):
            raise ValueError(
                f'cortex_reads="both" holds the observation itself in a population named '
                f"{_OBSERVATION!r} of {self.inputs} neurons beside the code; Brain.compose adds it"
            )
        # the neurons the observation drives: the sensory region, then with cortex_reads="both"
        # the observation region, which holds the observation itself beside the code
        self.observation_index = np.asarray(() if observed is None else observed, dtype=np.int64)
        self._sensed_index = (
            self.sensory_index if observed is None
            else np.concatenate([self.sensory_index, self.observation_index])
        )
        self.sparse_code: PatternSeparator | None = (
            _sparse_code(self.inputs, units, _code_seed(seed)) if units else None
        )
        self.code_width = units or self.inputs
        if self.fields is not None:
            self.code_width = self.fields.outputs + self.ports
        # the learned code: a region of the brain's own neurons that settles to a sparse
        # code of the observation; explicit acts and aroused live moments learn it
        learned = _learned_code_genes(learned_code, genes)  # its genes leave ``genes`` here
        if learned and self.sparse_code is not None:
            raise ValueError(_LEARNED_CODE_TOGETHER)
        if learned and sensory != "sensory":
            raise ValueError("a learned code needs a vector brain with a 'sensory' population")
        for name in ("code", "prefrontal") if learned else ():
            if name not in populations:
                raise ValueError(
                    f"learned_code needs a population named {name!r}; Brain.compose adds it"
                )
        if learned and len(populations["code"]) != learned["units"]:
            raise ValueError(
                f"the code population of {len(populations['code'])} neurons is not the "
                f"learned code of {learned['units']} units"
            )
        self.code_index = (
            np.asarray(populations["code"], dtype=np.int64) if learned else np.zeros(0, np.int64)
        )
        self.prefrontal_index = (
            np.asarray(populations["prefrontal"], dtype=np.int64)
            if "prefrontal" in populations
            else np.zeros(0, np.int64)
        )
        if learned:  # the key: the code, joined to an observation no wider than it
            joined = LearnedCode.joins(self.inputs, learned["units"])
            self.code_width = learned["units"] + (self.inputs if joined else 0)
        # whether the memories key on a code of the observation (fixed or learned) rather
        # than on the observation itself
        self._coded_keys = bool(units) or bool(learned) or self.fields is not None
        recalled = _recall_genes(recall, genes)  # the recall_* genes leave ``genes`` here
        messaged = _message_genes(message, genes)  # and the message_* genes here
        if messaged and cortex_reads == "observation":
            raise ValueError(
                'cortex_reads="observation" holds the observation itself in the sensory region, '
                "which a held message hears and long-term records key on: compose the brain with "
                'cortex_reads="both", whose sensory region and message hold the code'
            )
        for name in [name for name in genes if name.startswith("message_")]:
            del genes[name]
        kept_records = _longterm_genes(longterm, genes)  # and the longterm_* genes here
        for name in [name for name in genes if name.startswith("longterm_")]:
            del genes[name]
        # the gains read the declared tokens (``recall_gain``)
        if recalled.get("tokens") is not None and recalled.get("gain"):
            # the observation's own coordinates in the recall values: the observation itself,
            # or a learned code joined to it, after the code's units
            joined = bool(learned) and LearnedCode.joins(self.inputs, learned["units"])
            if sensory != "sensory":
                raise ValueError("recall_tokens need a vector brain with a 'sensory' population")
            if self.sparse_code is not None or (learned and not joined):
                raise ValueError(
                    "recall_tokens need the observation's own coordinates in the recall values: "
                    "a brain without a code, or a learned code joined to an observation no "
                    "wider than it"
                )
            if len(recalled["tokens"]) != len(self.motor_index):
                raise ValueError(
                    "recall_tokens name one observation coordinate per motor neuron "
                    f"({len(self.motor_index)})"
                )
            if max(recalled["tokens"]) >= self.inputs:
                raise ValueError(
                    f"recall_tokens name observation coordinates below {self.inputs}"
                )
        learning_genes, actor_genes, arousal_genes = split_genes(genes)
        learning = configured(_learning() if learning is None else learning, learning_genes,
                              "learning")
        reward = configured(_reward() if reward is None else reward, actor_genes, "actor")
        arousal = arousal_config(arousal, arousal_genes)
        if not isinstance(episodic, bool):
            raise ValueError("episodic must be boolean")
        consolidation = real("consolidation", consolidation, low=0, high=1)
        memory_rate = real("memory_rate", memory_rate, low=0, high=1)
        memory_amplitude = real("memory_amplitude", memory_amplitude)
        if not isinstance(memory_choice, bool):
            raise ValueError("memory_choice must be boolean")
        memory_context = real("memory_context", memory_context, low=0)
        if memory_context >= 1:
            raise ValueError("memory_context must lie in [0, 1)")
        memory_extinction = real("memory_extinction", memory_extinction, low=0, high=1)
        if memory_context_hold not in (None, "unchanged", "punished"):
            raise ValueError('memory_context_hold is None, "unchanged" or "punished"')
        if memory_context_hold is not None and not (memory_choice and memory_context):
            raise ValueError("memory_context_hold needs memory_choice and memory_context")
        if not isinstance(maturity, bool):
            raise ValueError("maturity must be boolean")
        maturity_scale = real("maturity_scale", maturity_scale, low=1e-12)
        maturity_recovery = real("maturity_recovery", maturity_recovery, low=1)
        if not maturity and {"maturity_scale": maturity_scale,
                             "maturity_recovery": maturity_recovery} != _MATURITY_FOUNDERS:
            raise ValueError("maturity_scale and maturity_recovery need maturity")
        # a brain with a fixed code keys its memories on that code as it is: the code is their
        # separation; the learned code's stores separate their keys as without it
        separated = memory_choice and not units
        if memory_choice and not episodic:
            raise ValueError("memory_choice needs the episodic memory")
        if not memory_choice and (memory_context or memory_extinction):
            raise ValueError("memory_context and memory_extinction need memory_choice")
        memory_fade = real("memory_fade", memory_fade, low=0, high=1)
        if memory_fade >= 1:
            raise ValueError("memory_fade must lie in [0, 1)")
        if memory_fade and not episodic:
            raise ValueError("memory_fade needs the episodic memory")
        memory_keep = real("memory_keep", memory_keep, low=0)
        if memory_keep and not memory_fade:
            raise ValueError("memory_keep keeps place records from the fade: it needs memory_fade")
        working_memory_decay = real("working_memory_decay", working_memory_decay, low=0)
        efference_decay = real("efference_decay", efference_decay, low=0)
        if working_memory_decay >= 1 or efference_decay >= 1:
            raise ValueError("working_memory_decay and efference_decay must lie in [0, 1)")
        working_memory_amplitude = real("working_memory_amplitude", working_memory_amplitude)
        efference_amplitude = _validate_efference_amplitude(efference_amplitude)
        history_decays = _history_decays(history_decays)
        history_amplitude = real("history_amplitude", history_amplitude, low=0)
        # the apical compartment (opt-in): the top-down half of every reciprocal pair between
        # regions, normalized to the bottom-up input of the region it lands on
        fraction = real("apical", apical, low=0)
        # held returns (opt-in, #394): the motor's one-way synapses onto the regions before it,
        # on the apical compartment, centred per slot and never taught
        returned = _returns(connectome, returns, fraction)
        compartment = _apical(connectome, fraction, returned) if fraction else None
        if compartment is not None and not compartment.synapses.any():
            raise ValueError("apical needs reciprocal pairs between regions; this anatomy has none")
        layout = make_layout(connectome)
        brain = NeuralGraph(
            connectome,
            learning_neuron_model(dt=1.0 if compartment is None else _APICAL_STEP),
            backend=backend,
            device=device,
            precision=precision,
            dense_limit=_composed_limit(layout, connectome.synapses, dense_limit, recall),
            layout=layout,
            apical=compartment,
            efficacy=None if returned is None else _centred_returns(
                connectome, returned, self.motor_index, slots),
        )
        self.returns = returned  # the held returns' synapses, or None
        self._composition: dict[str, Any] | None = None  # construction provenance, not parameters
        # a composed brain's backend, when the rule chose it (``placement``); ``_unplaced``: it
        # takes it at its first moment, when its rows are known
        self._placement: dict[str, Any] | None = None
        self._unplaced = False
        # ``attention`` is a compose-only recipe marker. Its behavior is fully represented by
        # the learned-code and Recall settings, but the marker keeps the user's construction
        # choice inspectable and round-trippable.
        self.attention = False
        # The learned code's tables are the brain's synapses and biases: the dictionary from
        # the sensory neurons, the lateral weights among the code units and the predictor
        # from the prefrontal region, with the thresholds as the units' biases. The region
        # installs them after its own local learning step, so the lesson's contrast and the
        # dopamine leave them alone.
        self.learned_code: LearnedCode | None = None
        self._code_synapses: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        # on torch: the region's synapses as one array, which the kernel indexes once
        self._code_region: np.ndarray | None = None
        # the neurons that read a learned code at unit length (``_learned_code_forward``)
        self._code_readers: np.ndarray = self.association_index
        plastic_synapses = plastic_neurons = None
        if learned:
            self.learned_code = LearnedCode(
                len(self.sensory_index), learned["units"], len(self.prefrontal_index),
                # the code's own phase keeps the full step whatever the brain's settle takes
                brain.neuron_model if compartment is None else learning_neuron_model(dt=1.0),
                seed=seed,
                **{name: learned[name] for name in LearnedCode.GENES},
            )
            kernel = brain._torch
            if kernel is not None and kernel.device.type != "mps":
                # on torch the region's own phase runs on the brain's device, in float64
                # whatever the brain's precision; MPS has no float64, and keeps it on the host
                self.learned_code.place(kernel.device)
            self._code_synapses = self._learned_code_synapses()
            self._code_forward = self._learned_code_forward()
            # the neurons that read the code read it alone (``_code_readers``, the first
            # module): no sensory synapse lands on them beside the code. To any other region an
            # anatomy of its own may project the sensory neurons one way (a reflex arc to the
            # motor region): ordinary synapses of the whole graph, plastic as in a brain
            # without the region, from neurons that hold the observation as a source there.
            # Nothing leads back into the sensory neurons (``_learned_code_synapses``), so the
            # region's phase reads the same activation with or without them.
            pre, post = np.asarray(connectome.pre), np.asarray(connectome.post)
            beside = np.isin(pre, self.sensory_index) & ~np.isin(post, self.code_index)
            if beside.any() and np.isin(post[beside], self._code_readers).any():
                raise ValueError(
                    "the neurons that read a learned code read the code alone: a sensory "
                    "projection beside the code goes one way to a region that does not read "
                    "the code"
                )
            brain = self._installed(brain)
            plastic_synapses = np.ones(connectome.synapses, dtype=bool)
            for synapses, _, _ in self._code_synapses.values():
                plastic_synapses[synapses] = False
            plastic_neurons = np.ones(connectome.n, dtype=bool)
            plastic_neurons[self.code_index] = False
        if returned is not None:  # the held returns: no lesson changes them
            if plastic_synapses is None:
                plastic_synapses = np.ones(connectome.synapses, dtype=bool)
            plastic_synapses[returned] = False
        # tied projections (opt-in): equal blocks of a projection's ends share one set of
        # synapses, which the learner steps as one group, by the mean of its members' steps
        self.tied = _tied_map(tied)
        shared = tie_groups(connectome, self.tied) if self.tied else None
        if shared is not None and plastic_synapses is not None and not bool(
            plastic_synapses[shared >= 0].all()
        ):
            raise ValueError(
                "a tied projection holds synapses no lesson teaches: a learned code's own "
                "projections take no tie"
            )
        self.learner = Learner(
            brain, list(self.motor_index), learning, slots=slots,
            plastic_synapses=plastic_synapses, plastic_neurons=plastic_neurons,
            tie_groups=shared,
        )
        if shared is not None and _tied_apart(self.learner):
            raise ValueError(
                "the blocks of a tied projection start as copies of one block, in their synapses' "
                "signs and contact counts: develop the connectome with Projection(tied=...)"
            )
        self.basal_ganglia = ActorCritic(
            self.learner, list(self._valued(reward)), reward, seed=seed
        )
        self._life_depth = 0  # the moments of life under way, nested (``_moment_of_life``)
        if maturity:  # the brain's maturity (#253): it scales the actor's steps
            self.basal_ganglia.maturity = Maturity(maturity_scale, maturity_recovery)
        self.working_memory: Trace | None = None
        if "prefrontal" in populations:
            self.working_memory = Trace(
                connectome,
                decay=working_memory_decay,
                amplitude=working_memory_amplitude,
                source="association",
                target="prefrontal",
            )
        self.efference: Efference | None = None
        if "efference" in populations:
            if len(populations["efference"]) != len(self.motor_index):
                raise ValueError("an efference population needs one neuron per motor neuron")
            self.efference = Efference(
                connectome,
                decay=efference_decay,
                amplitude=efference_amplitude,
                source="motor",
                target="efference",
            )
        self.history: History | None = None
        # the history hears what the cortex reads: the code region's code with a learned code
        heard_width = len(self.code_index) if learned else len(self.sensory_index)
        if "history" in populations:
            if not history_decays or len(populations["history"]) != len(history_decays) * (
                heard_width
            ):
                raise ValueError(
                    "a history population needs one block of sensory width per history decay"
                )
            self.history = History(
                connectome,
                decays=history_decays,
                amplitude=history_amplitude,
                source="code" if learned else sensory,
                target="history",
            )
        elif history_decays:
            raise ValueError("history_decays need a history population; Brain.compose adds it")
        # the held message (``message=units``): the stream's episode as phased unions of a
        # sparse code on a region of its own, and with ``message_read`` the read of one block
        self.message: HeldMessage | None = None
        if messaged:
            if learned or sensory != "sensory":
                raise ValueError(
                    "a message needs a vector brain without a learned code in this version"
                )
            wanted = ("message", "message_read") if messaged["read"] else ("message",)
            for name in wanted:
                if name not in populations:
                    raise ValueError(
                        f"message needs a {name!r} population; Brain.compose adds it"
                    )
            if messaged["boundary"] is not None and messaged["boundary"] >= heard_width:
                raise ValueError("message_boundary must be one of the brain's input channels")
            self.message = HeldMessage(
                heard_width, phases=messaged["phases"], units=messaged["units"],
                winners=messaged["winners"], fan_in=messaged["fan_in"], seed=seed,
                boundary=messaged["boundary"], boundary_holds=messaged["boundary_holds"],
                roles=messaged["roles"],
                connectome=connectome, amplitude=messaged["amplitude"], gains=messaged["gains"],
                read_amplitude=messaged["read_amplitude"], read_rate=messaged["read_rate"],
                read_temperature=messaged["read_temperature"],
                port="message_read" if messaged["read"] else "",
            )
        # the long-term records (``longterm=records``): each stream's records keyed by its held
        # message at the turn, read before the settle onto regions the association reads
        self.longterm: LongTermRecords | None = None
        if kept_records:
            self.longterm = LongTermRecords(
                connectome, self.message, kept_records["records"], heads=kept_records["heads"],
                amplitude=kept_records["amplitude"], match=kept_records["match"],
                revise=kept_records["revise"], seed=seed, turn=kept_records["turn"],
                rare=kept_records["rare"], distinct=kept_records["distinct"],
                best=kept_records["best"], rest=kept_records["rest"],
                pairs=kept_records["pairs"], expansion=kept_records["expansion"],
                winners=kept_records["winners"], candidates=kept_records["candidates"],
                fade=kept_records["fade"], attention=kept_records["attention"],
                motor=kept_records["motor"], strength=kept_records["strength"],
            )
        # The index memory of the stream's moments. Populations named ``recall`` and ``next``
        # without ``recall=True`` are ordinary ones: an instrument may name and drive its own.
        self.recall: Recall | None = None
        if recalled:
            for port in Recall.ports(recalled["heads"], recalled["next"]):
                for name in port:
                    if name not in populations:
                        raise ValueError(
                            f"recall=True needs a {name!r} population; Brain.compose adds it"
                        )
            # a memory on a code of the observation is given the code, not the observation;
            # with a coded cortex the sensory range is the code
            coded_memory = (self.sparse_code is not None and not self.coded_cortex) or bool(
                learned
            )
            self.recall = Recall(
                connectome, **recalled, source=sensory,
                inputs=self.code_width if coded_memory else 0,
                actions=len(self.motor_index),
                # the slots a lesson's nudge shares beta among: the gains' bound counts them
                motor_slots=self.learner.slot_count,
            )
            # with ``recall_address_reward`` the actor keeps the address map's eligibility
            self.basal_ganglia.memory = self.recall
            self.recall._actor = self.basal_ganglia
        self.hearing: Hearing | None = None
        self._carried_rate = real("carried_gain", carried_gain, low=0)
        if self.recall is not None and self.recall.drive_gain and not self._carried_rate:
            raise ValueError(
                "this recall memory's read is one of the routes carried_gain learns a gain for: "
                "it needs carried_gain above 0"
            )
        if self._carried_rate:
            self._wire_hearing()
        self.hippocampus: FastSynapses | None = None
        # ``memory_choice``: the episodic records that vote in the choice, the store's place
        # records and, with a temporal context, the same records keyed by the stream's
        # temporal context, the fading code of what it sensed and did
        self._episodic: EpisodicRecords | None = None
        if episodic:

            def store(keys: np.ndarray, offset: int) -> SynapticMemory:
                return SynapticMemory(
                    keys, self.motor_index, consolidation=consolidation,
                    decay=_MEMORY_DECAY, rate=memory_rate, amplitude=memory_amplitude,
                    separator=PatternSeparator(
                        len(keys), _MEMORY_EXPANSION, _MEMORY_WINNERS, seed=seed + offset
                    )
                    if separated
                    else None,
                )

            # keyed on the sensory neurons, or on the coordinates of the observation code
            coded = self._coded_keys
            places = np.arange(self.code_width) if coded else self.sensory_index
            self.hippocampus = records = store(places, 0)
            if memory_fade:  # records nobody uses fade, slower the deeper their use (#253)
                records.fade = memory_fade
                records.fade_depth = np.zeros(records.key_width)
                records.fade_recent = np.zeros(records.key_width)
                records.fade_keep = memory_keep  # used past this depth: kept for good (#336)
            if maturity:  # surprise-gated writes engaged by the same maturity, noise from zero
                records.gate_noise = np.zeros(records.consolidated.shape)
                records.maturity = self.basal_ganglia.maturity
            paid = None
            if memory_extinction:
                # where each action was paid directly: one lasting record every stream shares,
                # keyed and separated as the place records are (their separator, saved once
                # with them), so it is read as they are
                paid = SynapticMemory(
                    places, self.motor_index, consolidation=1.0, decay=_MEMORY_DECAY, rate=1.0,
                    amplitude=memory_amplitude, separator=self.hippocampus.separator,
                )
            if memory_choice:
                self._episodic = EpisodicRecords(
                    self.hippocampus,
                    store(
                        np.arange(self.code_width + len(self.motor_index))
                        if coded
                        else np.concatenate([self.sensory_index, self.motor_index]),
                        1,
                    )
                    if memory_context
                    else None,
                    width=self.code_width,
                    offsets=self.learner.slot_offsets,
                    share=memory_context,
                    paid=paid,
                    extinction=memory_extinction,
                    hold=memory_context_hold,
                    trust=(0.5, 0.5) if memory_context else (1.0,),
                )
        self.rng = np.random.default_rng(seed)
        self._settling = False  # a moment's own drive is being read: it stays where it rests
        # the validated observations a settle is being prepared for and their code, computed
        # once per moment: ``stimulus`` given that same array reads it, ``_choose`` takes it;
        # with a learned code also the code region's settled state, the whole graph's warm start
        self._coded_moment: (
            tuple[np.ndarray, np.ndarray, BrainState | None, np.ndarray, np.ndarray | None]
            | None
        ) = None
        self._moment: tuple[np.ndarray, np.ndarray] | None = None
        # with a learned code, the code the pending action was keyed on, settled at its moment
        self._moment_code: np.ndarray | None = None
        # with ``recall_consolidation``: the drive of the latest act without the recall memory's
        # read, one row per stream (``Recall.silenced``): what a paid act is judged and taught on
        self._quiet: np.ndarray | None = None
        # with it, how that act was drawn: the softmax temperature of each motor slot, zero for
        # a best guess (``_drawn``)
        self._heat: np.ndarray | None = None
        # and the share of the brain's acts on that moment, drawn so, that are the act it
        # issued (``_given`` on the act's own settle), one number per stream
        self._gave: np.ndarray | None = None
        self._quiet_vote: np.ndarray | None = None  # the other memory's vote, held in both reads
        self._code_settlement: dict[str, Any] | None = None  # the latest code phase's report
        self._prepared: np.ndarray | None = None  # the observations ``learn`` settled
        self.last_learning: dict[str, float] = {}
        self._last_settlement: Mapping[str, Any] | None = None
        # the settle a surprise lesson judged by, for an act on the same moment (``_read_judged``)
        self._judged: tuple[Any, ...] | None = None
        # ``live``: the arousal of the stream, and the action it issued that awaits an outcome
        # (observations, action, the value forecast made before the outcome, sampled?, its
        # free state, the brain's own best guess?, the code it was keyed on with a learned
        # code)
        self.arousal: Arousal | None = None if arousal is None else Arousal(arousal)
        self._lived: (
            tuple[np.ndarray, np.ndarray, float, bool, BrainState, bool, np.ndarray | None]
            | None
        ) = None
        self._last_arousal: Mapping[str, Any] | None = None
        # ``act``: its observations and the stream state it left, for the lesson-order warning
        self._acted: tuple[np.ndarray, BrainState | None] | None = None
        # ``wait``: the free state of the action whose outcome is awaited, and the state the
        # stream has sensed since; any operation that replaces that action's state ends it
        self._awaiting: tuple[BrainState, BrainState] | None = None
        # a terminal forecast's read of the recall memory, held once its end is committed
        self._forecast_read: tuple[Any, ...] | None = None
        # ``learning_rehearsal`` (#238): the latest moments the streams heard (one row per
        # stream each, as many as a replay reaches) and the moments each stream heard in its
        # current episode; the reservoir of lessons, each row with the moments of its episode
        # up to it, a uniform sample of every lesson row (``rehearsal_capacity``), and how many
        # rows were offered to it and how many draws were taken
        self._episode_moments: list[np.ndarray] = []
        self._episode_told = np.zeros(0, dtype=np.int64)
        self.rehearsal_moments: list[np.ndarray] = []
        self.rehearsal_labels = np.zeros(
            (0,) if self.learner.slot_count == 1 else (0, self.learner.slot_count),
            dtype=np.int64,
        )
        self.rehearsal_seen = 0
        self.rehearsal_draws = 0
        # ``recall_consolidation``: the paid acts a rest replays to the cortex (``rest``), one
        # row per observation, the latest paid last: the observations, the acts, how often each
        # paid, the drive of its latest paid moment without the recall memory's read, how
        # that act was drawn (the temperature of each motor slot, zero for a best guess) and
        # the share of the brain's acts on that moment, drawn so, that were the act; beyond
        # the recall bank's capacity the least recent leaves
        self.paid_moments = np.zeros((0, self.inputs))
        self.paid_drives = np.zeros((0, self.connectome.n))
        self.paid_heats = np.zeros((0, self.learner.slot_count))
        self.paid_shares = np.zeros(
            (0,) if self.learner.slot_count == 1 else (0, self.learner.slot_count)
        )
        self.paid_actions = np.zeros(
            (0,) if self.learner.slot_count == 1 else (0, self.learner.slot_count),
            dtype=np.int64,
        )
        self.paid_counts = np.zeros(0, dtype=np.int64)
        # the recall memory's key of each row's moment (``observation_code``): the journal
        # matches a moment told again on it (``_paid_matches``)
        self.paid_keys = np.zeros((0, 0))
        self._paid_votes: np.ndarray | None = None
        self.last_rest: dict[str, float] = {}  # the latest rest's report
        # a map of things this brain holds (``cadence.space.map.Map``, opt-in): a graph of its
        # own inside the brain object, saved and loaded with it
        self.space: Any = None
        # the senses by name (``compose(senses=...)``, a map in ``trained=``): the columns of
        # the observation each takes, and how many of them the brain reads from its map
        # itself; None for a brain whose observation is one row of numbers
        self._senses: dict[str, Any] | None = None
        # records of bound moments (``compose(bound=records)``, ``cadence.bound``; off unless
        # given): what the named senses held together, read back by a part; and the rows the
        # senses gave at the latest moment, before the records completed them
        self.bound: BoundRecords | None = None
        self._bound_given: tuple[np.ndarray, np.ndarray] | None = None
        # surprise and the one focus it draws (``cadence.surprise``, #337; off unless given):
        # each neuron's residual at the start of the moment's settle, against the neuron's usual
        # residual. It reads the carried state under the moment's drive and changes nothing else.
        self.surprise: Surprise | None = None
        self.orienting: Orienting | None = None
        self._places: np.ndarray | None = None  # the sensory neurons' places, for the focus
        # the residual read at a moment's first settle, until the moment is certain (the
        # observations, each neuron's size, the streams that carried a state); and the
        # observations of a moment in progress whose surprise has been observed
        self._surprise_read: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._surprise_seen: np.ndarray | None = None
        self._surprise_private = False  # a replay's moments are not the streams' own
        if surprise is not None and surprise is not False:
            if brain.backend != "cpu":
                raise ValueError(_SURPRISE_HOST)
            self._surprise_genes(surprise)

    @property
    def brain(self) -> NeuralGraph:
        """The current learned dynamics; learning can replace this NeuralGraph instance."""
        return self.learner.brain

    @property
    def memories(self) -> Memories:
        """The present memories by name, in the order the brain reads and writes them, each
        keeping one contract (``cadence.memories``): ``brain.memories["recall"]`` is
        ``brain.recall``; with ``memory_choice`` the episodic records are
        ``brain.memories["episodic"]``."""
        return Memories(
            {
                "working_memory": self.working_memory,
                "efference": self.efference,
                "history": self.history,
                "recall": self.recall,
                "message": self.message,
                "longterm": self.longterm,
                "hippocampus": self.hippocampus,
                "episodic": self._episodic,
            }
        )

    @property
    def senses(self) -> dict[str, Any]:
        """The brain's senses by name, in the order of the observation's columns: each sense's
        columns as a ``slice``, or for a sense with fields a dict of field to ``slice``. The
        senses declared with ``compose(senses=...)``, then ``space`` (``where`` and
        ``what``), which the brain reads from ``brain.space`` itself, then a hosted module's
        inputs under the module's name. Empty for a brain composed with ``inputs=`` alone."""
        held = self._senses
        if held is None:
            return {}
        return {
            name: {field: slice(*span) for field, span in columns.items()}
            if isinstance(columns, Mapping) else slice(*columns)
            for name, columns in held["named"].items()
        }

    @property
    def context_memory(self) -> SynapticMemory | None:
        """The episodic memory's context records (``memory_choice`` with a temporal
        context): ``brain.memories["episodic"].temporal``."""
        return None if self._episodic is None else self._episodic.temporal

    @property
    def memory_choice(self) -> bool:
        """Whether the episodic records vote in the choice."""
        return self._episodic is not None

    def _read_moment(self, x: np.ndarray, code: np.ndarray, place: Any = None) -> Moment:
        """What the memories read of a moment: the store reads under the place key with a
        code (computed here unless given, only where the store reads into the drive), the
        drive itself without one, and nothing under an episodic vote."""
        reads = self.hippocampus is not None and not self.memory_choice
        if reads and self._coded_keys and place is None:
            place = self._placed(x)
        return Moment(x, code, place if self._coded_keys else None, not self.memory_choice)

    @property
    def pending_feedback(self) -> bool:
        """Whether an issued action still owns the next real outcome.

        Includes greedy routine actions issued by ``live``, which have no
        sampled eligibility. ``wait`` keeps it. A later operation that replaces
        that action also replaces its feedback ownership. Inspect this after a
        refusal to decide whether to retry feedback or only the following action.
        """
        return self.basal_ganglia._pending is not None or (
            self._lived is not None and not self._lived[3]
            and self._lived[4] is self.basal_ganglia.state
        )

    @property
    def decision_id(self) -> int | None:
        """The identity of the ``live`` action that owns the next outcome, or None.

        It is the stream's ``arousal.age`` once ``live`` issued that action (its first
        action is 1), so every action ``live`` issues in a life has its own number;
        ``wait`` does not change it, ``reset`` keeps the age, and a saved brain keeps it.
        Actions that ``step`` or ``act`` issued have none. Pass it to
        ``live(..., decision_id=...)`` so that an outcome reported twice, or late for an
        action the stream has moved past, is refused instead of being credited to the
        action now awaiting one.
        """
        lived, arousal = self._lived, self.arousal
        if (
            arousal is None
            or lived is None
            or lived[4] is not self.basal_ganglia.state
            or not self.pending_feedback
        ):
            return None
        return int(arousal.age)

    @property
    def last_settlement(self) -> Mapping[str, Any] | None:
        """Immutable diagnostics for the latest completed free-answer solve, including refusal.

        ``operation`` is ``act``, ``wait`` or ``predict``; ``step`` uses ``act``, and
        ``accuracy``/``fit`` scores expose their last ``predict`` batch.
        ``qualified`` covers the whole batch; ``row_qualified`` and ``residual``
        are tuples in observation order. ``steps`` counts all free-solve sweeps,
        including damping: within ``budget``, or with a rescue (``rescue_steps``) within
        twice it. ``residual_checks`` counts extra equation transports and
        ``stagnation_checks`` complete-state comparisons, both solves' with a rescue.
        ``damping_halvings`` reports the final numerical halving.

        The scope is ``free_answer``: reward eligibility, feedback, teaching,
        imagination and memory work are excluded. These counts are neither
        total computation nor energy. Use ``record_settlements`` to inspect
        actual trajectories, including the separate finite eligibility phases.
        Invalid calls before a solve retain the previous report. Construction,
        ``reset`` and ``load`` start with None; diagnostics are not checkpointed.
        """
        return self._last_settlement

    @property
    def last_arousal(self) -> Mapping[str, Any] | None:
        """Immutable readings of the latest ``live`` moment, or None before the first.

        ``mode`` is ``routine`` or ``aroused``, the mode this moment's action was
        chosen in (``aroused`` at every moment at an arousal threshold of 0). ``error``
        is the unsigned temporal-difference error of the preceding action against the
        forecast made before its outcome, and
        ``surprise`` and ``want`` are what that outcome added to the arousal
        ``level``. ``temperature`` is the exploration temperature; ``temperatures``
        gives the actual temperature per motor slot. Both are None in routine.
        ``heated_slot`` names the one slot sampled hotter than the base policy,
        or None if there was no extra heating. ``learned`` says a feedback update
        ran for the preceding outcome; ``recorded`` that the outcome which woke
        the brain was written to its memory. ``sweeps`` counts the free-solve
        sweeps of this moment's forecast and answer; ``learning_sweeps`` the
        eligibility and feedback sweeps (a lesson given to the moment reports its own, as
        ``lesson`` does: ``last_learning["demonstration_total_steps"]``). These are counts
        of numerical work, not energy. Diagnostics are not checkpointed.
        """
        return self._last_arousal

    # -- the learned code's synapses

    def _learned_code_synapses(self) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """The three synapse groups of the learned code in the connectome, each as the
        synapse indices and the local coordinates of their ends: ``dictionary`` (sensory
        ``i`` to code ``j``), ``lateral`` (code ``j`` to code ``k``) and ``predictor``
        (prefrontal ``i`` to code ``j``). Every group must be complete, nothing else may
        lead into the code region, and the sensory and prefrontal neurons must receive no
        synapses, so that the region's fixed point is its own."""
        code = self.learned_code
        assert code is not None
        connectome = self.connectome
        pre, post = np.asarray(connectome.pre), np.asarray(connectome.post)

        def local(index: np.ndarray) -> np.ndarray:
            out = -np.ones(connectome.n, dtype=np.int64)
            out[index] = np.arange(len(index))
            return out

        sensory, codes, prefrontal = (
            local(self.sensory_index), local(self.code_index), local(self.prefrontal_index)
        )
        into = codes[post] >= 0
        groups = {
            "dictionary": (sensory[pre] >= 0) & into,
            "lateral": (codes[pre] >= 0) & into,
            "predictor": (prefrontal[pre] >= 0) & into,
        }
        expected = {
            "dictionary": code.inputs * code.units,
            "lateral": code.units * (code.units - 1),
            "predictor": code.context * code.units,
        }
        for name, mask in groups.items():
            if int(mask.sum()) != expected[name]:
                raise ValueError(
                    f"a learned code needs its complete {name} synapses: {expected[name]} "
                    f"where the connectome has {int(mask.sum())}; Brain.compose builds them"
                )
        if int(into.sum()) != sum(expected.values()):
            raise ValueError("only the sensory, code and prefrontal neurons may lead into the code")
        boundary = (sensory[post] >= 0) | (prefrontal[post] >= 0)
        if boundary.any():
            raise ValueError(
                "a learned code needs sensory and prefrontal neurons that receive no synapses"
            )
        out = {}
        for name, mask in groups.items():
            synapses = np.flatnonzero(mask)
            source = {"dictionary": sensory, "lateral": codes, "predictor": prefrontal}[name]
            out[name] = (synapses, source[pre[synapses]], codes[post[synapses]])
        return out

    def _learned_code_forward(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The synapses from the code units to the neurons that read them (``_code_readers``:
        the first module, which in a brain of one module is the association region): the
        synapse indices and the local coordinates of their ends (code ``j``, reader ``m``)."""
        connectome = self.connectome
        pre, post = np.asarray(connectome.pre), np.asarray(connectome.post)
        codes = -np.ones(connectome.n, dtype=np.int64)
        codes[self.code_index] = np.arange(len(self.code_index))
        forward = (codes[pre] >= 0) & (codes[post] < 0)  # every synapse leaving the region
        self._code_readers = self._code_reader_index(post[forward])
        targets = -np.ones(connectome.n, dtype=np.int64)
        targets[self._code_readers] = np.arange(len(self._code_readers))
        synapses = np.flatnonzero(forward)
        return synapses, codes[pre[synapses]], targets[post[synapses]]

    def _code_reader_index(self, reached: np.ndarray) -> np.ndarray:
        """The neurons that read the code: the region the code units' forward synapses land
        in, whole and in its own order (``Brain.compose`` projects the code to the first
        module alone), the smallest such region where several hold them; the neurons reached
        where no one region holds them all, and the association region where none is."""
        reached = np.unique(np.asarray(reached, dtype=np.int64))
        if not len(reached):
            return self.association_index
        holding = [
            np.asarray(members, dtype=np.int64)
            for name, members in self.connectome.populations.items()
            if "/" not in name and len(members) and np.isin(reached, members).all()
        ]
        return min(holding, key=len) if holding else reached

    def _unit_read(self, x: np.ndarray, drive: np.ndarray, *, memory: bool,
                   phase: BrainState | None = None) -> np.ndarray:
        """The drive with the code's terms from the moment's phase. The code units' drive is
        the phase's potential less their bias: nothing leads into them in the whole graph,
        so they sit at the phase's fixed
        point through the settle, a source to the cortex as the sensory neurons are. And
        the term on the neurons that read the code (``_code_readers``, the first module)
        that makes them read it as ``LearnedCode.code_of`` gives it, at unit length, in
        place of the code units' activations: the region's output gain per stream."""
        code = self.learned_code
        assert code is not None
        coded = self._coded_moment
        if phase is None:
            if coded is not None and coded[0] is x and coded[2] is not None:
                phase = coded[2]
            else:
                phase = self._settle_code(x, context=False, report=False).state
        s = np.atleast_2d(np.asarray(phase.activation, dtype=float))
        if len(s) != len(drive):
            return drive
        out = drive.copy()
        v = np.atleast_2d(np.asarray(phase.v, dtype=float))
        out[:, self.code_index] = v - self.brain.bias[self.code_index]
        unit = code.code_of(s)
        synapses, j, m = self._code_forward
        readers = self._code_readers
        shape = (len(readers), code.units)
        if self.brain.layout.parallel_synapses:
            weights = np.zeros(shape)
            np.add.at(weights, (m, j), self.brain.weights[synapses])
        else:  # one synapse per entry: the sum with zero that np.add.at would make, in one pass
            weights = _route_matrix(self.brain, synapses, m * shape[1] + j, shape)
            weights += 0.0
        out[:, readers] += (unit - s) @ weights.T
        return out

    def _installed(self, graph: NeuralGraph) -> NeuralGraph:
        """``graph`` with the learned code's thresholds as the code units' biases and the
        region's synapses at zero: the code is held as a source, and its dictionary, lateral
        weights and predictor act in the region's own phase."""
        code = self.learned_code
        assert code is not None
        kernel = graph._torch
        if kernel is not None:
            # on a torch device the parameters rest there and the kernel takes the new ones in
            # place, as it takes a lesson's: its plan and workspaces stay, and a state settled
            # on it continues on it
            torch = kernel.torch
            scale, placed = kernel.scale, kernel.bias_param.clone()
            placed[kernel.index_of(self.code_index)] = kernel._placed(-code.thresholds)
            region = self._code_region
            if region is None:
                region = self._code_region = np.concatenate(
                    [synapses for synapses, _, _ in self._code_synapses.values()]
                )
            index = kernel.index_of(region)
            # every one of the region's synapses +0.0: read as integers, a negative zero is not
            whole = torch.int64 if scale.dtype == torch.float64 else torch.int32
            moved = bool(scale[index].view(whole).any().item())
            if moved:
                scale = scale.clone()
                scale[index] = 0.0
            installed = graph._with_device_parameters(scale, placed)
            if not moved:  # the same synapses: what the host has read of them holds
                installed._efficacy, installed._weights_host = graph._efficacy, graph._weights_host
            return installed
        efficacy, bias = graph.efficacy, graph.bias.copy()
        bias[self.code_index] = -code.thresholds
        regions = [synapses for synapses, _, _ in self._code_synapses.values()]
        if not any(efficacy[s].view(np.int64).any() for s in regions):  # every one +0.0
            # the region's synapses already at zero: the graph keeps its weights and blocks
            return graph.with_parameters(bias=bias)
        efficacy = efficacy.copy()
        for synapses in regions:
            efficacy[synapses] = 0.0
        return graph.with_parameters(efficacy=efficacy, bias=bias)

    def _code_installed(self, graph: NeuralGraph) -> bool:
        """Whether ``graph`` holds what ``_installed`` gives it, entry for entry: the region's
        synapses at zero and the code units' biases the negated thresholds, as float64 holds them
        or as a float32 device does (a file a float32 brain saved, or a file read onto one). A
        read, on the host, of a graph on any backend; a loaded file's parameters are checked by
        it."""
        code = self.learned_code
        assert code is not None
        efficacy, bias = graph.efficacy, graph.bias
        if any(efficacy[synapses].any() for synapses, _, _ in self._code_synapses.values()):
            return False
        held, wanted = bias[self.code_index], -code.thresholds
        return bool(
            np.array_equal(held, wanted)
            or np.array_equal(held, wanted.astype(np.float32).astype(np.float64))
        )

    def _learn_code(self, state: BrainState) -> None:
        """The learned code's step from an accepted moment's settled ``state``: the sensory,
        code and prefrontal activations the settle holds, then the brain's graph takes the
        new tables."""
        code = self.learned_code
        assert code is not None
        s = np.atleast_2d(np.asarray(state.activation, dtype=float))
        coded = self._coded_moment  # the moment's context-free code: the share and the repair
        free = None if coded is None else coded[4]
        activation = s[:, self.code_index]
        last = code.last
        if last is not None and len(np.atleast_2d(last["activation"])) == len(s):
            # the code in context, with the prediction's pull, is what the region learns
            # from, whichever code the cortex reads
            activation = np.atleast_2d(np.asarray(last["activation"], dtype=float))
        if code.learn(
            s[:, self.sensory_index], activation, s[:, self.prefrontal_index], free=free,
        ):
            self.learner.brain = self._installed(self.brain)

    def _step_region(self, halvings: int) -> None:
        """The step of the code's phase: the region's sub-network alone (the rest of the
        brain keeps the model's step and its budgets)."""
        code = self.learned_code
        assert code is not None
        code.restep(halvings)

    @contextmanager
    def _code_attempt(self) -> Iterator[None]:
        """Publish a code phase's numerical policy only with its enclosing operation.

        Attempted settle work and refusal diagnostics remain observable. The previous
        moment, step and live phase are restored when preparation or its consumer refuses.
        """
        code, moment = self.learned_code, self._coded_moment
        held = None if code is None else (code.halvings, code.graph, code.last)
        try:
            yield
        except BaseException:
            self._coded_moment = moment
            if code is not None and held is not None:
                code.halvings, code.graph, code.last = held
            raise

    # -- construction

    @classmethod
    def compose(
        cls,
        inputs: int | Sequence[int] | None = None,
        actions: int | None = None,
        *,
        senses: Mapping[str, Any] | None = None,
        connectome: Connectome | None = None,
        modules: Sequence[int] = (64,),
        observers: Sequence[int] = (),
        lateral: float | None = None,
        teaching: str | None = None,
        scales: Mapping[str, float] | None = None,
        features: int = 8,
        field: int = 3,
        code: int | None = None,
        cortex_reads: str | None = "code",
        learned_code: int | None = None,
        attention: bool = False,
        seed: int = 0,
        slots: int | Sequence[int] = 1,
        learned_fields: int | None = None,
        ports: int = 0,
        tied: Mapping[tuple[str, str], Sequence[int]] | None = None,
        fields_motor: float = 0.0,
        trained: Any = None,
        **options: Any,
    ) -> Brain:
        """Compose one continuing brain: senses, reciprocal processing regions, a motor choice and
        its memories, settling together.

        ``senses={name: width, ...}`` (opt-in, in place of ``inputs``) declares the brain's
        senses by name: a sense is a width, or a mapping of field to width
        (``{"eyes": {"hue": 12, "shape": 30}, "ear": 64}``). The inputs are their sum in the
        declared order and ``brain.senses`` holds each sense's columns. Every operation that
        takes observations then also takes a mapping of sense to rows, a sense left out
        silent; rows of the summed width are taken as before. The brain is the brain of
        ``inputs=<the sum>`` with the names beside it; with ``code=units`` every field of
        every sense enters the fixed sparse code at unit length (docs/senses.md, senses by
        name).

        ``trained=[module, ...]`` (opt-in; ``cadence.modules``) builds the brain around trained
        modules: each module's regions stand beside the brain's own under the module's name
        (``name/region``), its inputs follow the brain's own in the observation, the first
        module region reads what it publishes through one-way synapses that start at zero, and
        its trained synapses are grafted in and held (``graft``, ``freeze=True``). A name in
        ``trained`` loads the module the library ships by it (``cadence.modules.load``). A
        map of things (``cadence.space.map.Map``, by name or as an object) becomes
        ``brain.space``, and its read (``where`` and ``what``) joins the brain's senses as
        the sense ``space``, after the brain's own inputs: the caller's observations do not
        carry it, and the brain reads its map itself at every operation that takes
        observations.

        ``inputs`` is a vector length or an image shape ``(height, width[, channels])``, whose
        sensory region is a ``visual_cortex`` of ``features`` maps of ``field`` by ``field``
        receptive fields. ``actions`` counts the motor neurons, grouped by ``slots`` into readouts
        that settle together, one softmax each: a count of equal groups, or one size per group.
        ``modules`` is a chain of reciprocal regions, the last the association cortex.
        ``observers`` (System 2, experimental) adds regions with reciprocal access to all of
        them, which settle with the rest and never override an answer. ``lateral`` is the weight
        between the motor neurons of a slot (unset: 0.0, no such synapses). ``scales`` names the
        initial magnitudes of the ``"sensory"`` and ``"trace"`` projections.

        ``code=units`` keys the memories on a fixed sparse code of the observation and, on a
        vector brain, makes the sensory region that code. ``cortex_reads`` (with ``code``, on a
        vector brain) is what the cortex reads: ``"code"`` (the founder), ``"both"`` (the code,
        and the observation itself in a region of one neuron per input, ``observation``, that
        projects into the first module beside it) or ``"observation"`` (the observation itself,
        the code keying the memories alone); every memory keys on the code whichever it reads.
        ``learned_code=units`` places a region
        between the senses and the first module that settles to a learned sparse code, which the
        cortex reads and the memories key on; ``attention=True`` is the recall recipe for it.
        ``learned_fields=features`` (an image brain) reads the image through that many receptive
        fields that a local rule shapes, pooled over overlapping regions, in place of the visual
        cortex: the first module reads the pools and the memories key on them. ``ports=k``
        beside them reads ``k`` further values per row (a body's own senses) after the flattened
        image, as sensory neurons beside the pools. ``fields_motor=scale`` (opt-in, with
        ``learned_fields``) adds a plastic projection from the pools to the motor region at that
        scale, beside the association's, taught by the same lessons.
        ``tied={(pre, post): (blocks of pre, blocks of post)}`` (opt-in) ties a projection of
        the layout across equal blocks of its regions: ``(k, 1)`` reads every block of ``pre``
        through one set of synapses, ``(1, k)`` writes every block of ``post`` through one, and
        ``(k, k)`` joins block i to block i through one. A lesson and a reward step a tied
        synapse by the mean of its copies' steps, and the copies hold one efficacy for the
        brain's life. With ``connectome`` it names two of the anatomy's populations, whose
        blocks start as copies (``Projection(tied=...)``, ``Genome.tied``).
        ``teaching`` is the teaching point of the lesson's learner (``"founder"``,
        ``"normalized"`` or ``"deep"``); ``learning=LearnerConfig(...)`` replaces the whole
        configuration instead. ``connectome`` wraps a custom anatomy with these founders;
        ``Genome.composed`` returns the layout developed here, to edit or evolve.

        A new brain holds the recall memory, up to 4,096 observation-code coordinates;
        ``recall=False`` builds it without one, and a custom anatomy holds one only by name.
        With no ``backend`` named a brain takes the fastest this machine has for its size and rows,
        in float32 on a device, at its first moment (``placement``, docs/backends.md). ``device``
        and ``precision`` name a place on torch; a run that must repeat names its backend.
        On an association wider than 64 it steps prefrontal to association, the association-motor
        pair and the read's address map at 64 over that width: ``recall_address``, a ``teaching``
        other than ``"deep"`` and ``learning=`` name rates that win over it, and
        ``brain.learner.synapse_rate`` holds the steps after that (docs/tune.md, wide brains).
        ``options`` takes the constructor's memory settings (``recall`` and its
        ``recall_<setting>``, ``episodic``, ``memory_choice`` and its settings,
        ``efference_amplitude``, ``history_decays``, ``working_memory_*``, ``message`` and its
        ``message_<setting>``) and every configuration
        field that is no constant of a composed brain (docs/tune.md) as ``learning_<field>``,
        ``actor_<field>`` or ``arousal_<field>``; ``temperature`` is the learner's softmax
        temperature. ``arousal=True`` enables the founder arousal, a
        mapping patches it, a configuration replaces it. A name the library retired is refused
        with one sentence saying what the brain does instead, and an unknown name with
        ``TypeError``.

        The guides own each part: docs/tune.md the founders and the layout, docs/memory.md the
        memories, docs/senses.md the codes, docs/teach.md the teaching points, docs/api.md every
        refusal.
        """

        parts: list[Any] = []
        if trained:
            lone = hasattr(trained, "record") or isinstance(trained, str) or _is_map(trained)
            parts = [trained] if lone else list(trained)
        if senses is not None or any(isinstance(m, str) or _is_map(m) for m in parts):
            # senses by name, a module by its name, a map whose read joins the senses
            return _compose_named(
                cls, inputs, actions, senses, parts,
                connectome=connectome, modules=modules,
                observers=observers, lateral=lateral, teaching=teaching, scales=scales,
                features=features, field=field, code=code, learned_code=learned_code,
                attention=attention, seed=seed, slots=slots, learned_fields=learned_fields,
                ports=ports, tied=tied, fields_motor=fields_motor, cortex_reads=cortex_reads,
                options=options,
            )
        if inputs is None or actions is None:
            raise TypeError(
                "Brain.compose() needs inputs (or senses=) and actions: "
                "Brain.compose(inputs=4, actions=2)"
            )
        for name in ("bound", "voice", "question"):
            if options.get(name) is not None:
                raise ValueError(
                    f"{name}= keeps records of what named senses hold together: compose the "
                    "brain with senses={...} and code=units"
                )
            options.pop(name, None)
        if parts:
            return _compose_trained(
                cls, inputs, actions, parts,
                connectome=connectome, modules=modules,
                observers=observers, lateral=lateral, teaching=teaching, scales=scales,
                features=features, field=field, code=code, learned_code=learned_code,
                attention=attention, seed=seed, slots=slots, learned_fields=learned_fields,
                ports=ports, tied=tied, fields_motor=fields_motor, cortex_reads=cortex_reads,
                options=options,
            )
        if not isinstance(attention, bool):
            raise ValueError("attention must be boolean")
        if attention:
            if not _learned_code_units(learned_code):
                raise ValueError("attention=True needs learned_code=units")
            if options.get("recall", True) is not True:
                raise ValueError("attention=True needs recall enabled")
            if options.get("recall_strength"):
                raise ValueError(
                    "recall_strength does not compose with attention=True: attention=True reads "
                    "a window of two events (recall_window=2), and a slot's strength holds over "
                    "single events; compose the brain with one of the two"
                )
            options.setdefault("recall", True)
            options.setdefault("recall_window", 2)
            options.setdefault("recall_next", True)
            # one head reads with its key alone; several heads learn their addresses, at a
            # temperature at which the address lesson does not lock onto a first selection
            single = options.get("recall_heads", 1) == 1
            options.setdefault("recall_address", 0.0 if single else 0.01)
            options.setdefault("recall_recency", 0.0)
            options.setdefault("recall_temperature", 0.1 if single else 0.25)
        if connectome is None and "recall" not in options:
            # a new brain holds the memory, up to the width where its map should not arrive silently
            width = _observation_width(inputs, code, learned_code, learned_fields, ports)
            if width > Recall.WIDE:
                raise ValueError(
                    "a new brain's recall memory keeps a map of about "
                    f"{8 * width**2 // 10**6:,} MB over {width:,} observation coordinates: pass "
                    "code=units to bound it, "
                    "recall=False to build without one, or recall=True to take it"
                )
            options["recall"] = True
        # the memory and the lessons a new brain composes, each an ordinary setting the
        # caller's overrides; the founder word takes none of them
        composes_memory = (
            options.get("recall", False) is True
            and not attention
            and not options.get("recall_founder", False)
        )
        if composes_memory:
            constants = options[HELD] = HeldConstants(held_constants(options))
            for name, value in Recall.composed(options).items():
                name = f"recall_{name}"  # a constant goes apart from the settings a caller names
                (constants if name in RETIRED else options).setdefault(name, value)
            for name, value in _COMPOSED_SETTINGS.items():
                if name == "history_decays" and connectome is not None:
                    continue  # an anatomy of its own holds a history by name alone
                if name == "memory_rate" and (
                    options.get("memory_choice") is True or options.get("episodic", True) is False
                ):
                    continue  # the episodic records keep their own rate; no store, no rate
                if not (name.startswith("learning_") and "learning" in options):
                    options.setdefault(name, value)
            if teaching is None and "learning" not in options:
                teaching = _COMPOSED_TEACHING

        genome, layout = _layout(
            inputs, actions, options, modules=modules, observers=observers, lateral=lateral,
            scales=scales, features=features, field=field, code=code,
            learned_code=learned_code, seed=seed, slots=slots, learned_fields=learned_fields,
            ports=ports, tied=None if connectome is not None else tied,
            fields_motor=fields_motor, cortex_reads=cortex_reads,
        )
        # the tied projections by the connectome's populations: the layout's own, or the ones
        # the caller names on a custom anatomy
        shared = genome.tied if connectome is None else _tied_map(tied)
        units, learned = layout["units"], layout["learned"]
        association = layout["widths"][-1]
        if composes_memory and association > _COMPOSED_WIDTH:  # a wide brain's read map steps less
            options.setdefault(
                "recall_address", Recall.founders()["address"] * _COMPOSED_WIDTH / association
            )
        if attention and (
            layout["recalled"]["window"] < 2 or not layout["recalled"]["next"]
        ):
            raise ValueError(
                "attention=True needs recall_window at least 2 and recall_next=True"
            )
        if teaching is not None:
            if "learning" in options:
                raise ValueError(
                    "teaching sets the teaching point of the composed founders and learning= "
                    "replaces the whole configuration: pass one of them"
                )
            options["learning"] = taught(teaching, _learning())
        if "episodic" in options and not isinstance(options["episodic"], bool):
            raise ValueError("episodic must be boolean")
        if options.get("episodic", True) and options.get("memory_choice") is True:
            for name, value in _EPISODIC_FOUNDERS.items():
                options.setdefault(name, value)
        custom = connectome is not None
        if connectome is None:
            connectome = develop(genome, seed=seed)
        else:
            # a custom anatomy brings its own layout; compose gives it the founders
            if (
                tuple(modules) != (64,)
                or tuple(observers) != ()
                or lateral is not None
                or scales is not None
                or (features, field) != (8, 3)
                or layout["fields_motor"]
            ):
                raise ValueError(
                    "a connectome brings its own layout: modules, observers, lateral, "
                    "scales, features, field and fields_motor are compose's layout settings"
                )
            populations = connectome.populations
            sensory = populations.get("sensory", populations.get("visual/input", ()))
            needed = units if layout["coded_cortex"] else layout["inputs"]
            if layout["fields"]:
                needed = _learned_fields_width(layout["fields"]) + layout["ports"]
            motor = len(populations.get("motor", ()))
            if len(sensory) != needed or motor != layout["actions"]:
                raise ValueError(
                    f"the connectome's sensory and motor populations hold {len(sensory)} and "
                    f"{motor} neurons, where these inputs need {needed} and these actions "
                    f"{layout['actions']}"
                )
        where = {name: options.pop(name) for name in ("backend", "device", "precision")
                 if name in options}

        def built(**place: Any) -> Brain:
            if layout["fields"]:  # the image the fields read; the sensory region is their pools
                place = {**place, "learned_fields": layout["fields"], "image": layout["image"],
                         "ports": layout["ports"]}
            if shared:
                place = {**place, "tied": shared}
            if layout["cortex_reads"] != "code":
                place = {**place, "cortex_reads": layout["cortex_reads"]}
            return cls(
                connectome, seed=seed, slots=slots, code=units,
                inputs=layout["inputs"] if layout["coded_cortex"] else None,
                learned_code=learned or None, **options, **place,
            )

        if where.get("backend", "auto") != "auto":
            result = built(**where)
        elif where.get("device") is not None:  # a device named names torch
            result = built(**{**where, "backend": "torch"})
        elif (run := _backend_of_the_run()) is not None:
            result = built(**_place_of(run, where.get("precision")))
            result._placement = {"chosen_by": "environment", "why": run.why, "refused": []}
        else:
            held: dict[str, Any] = {
                "chosen_by": "auto", "why": _PLACED_LATER, "refused": [],
                "precision_named": where.get("precision"),
            }
            # where a device is the fastest at one row it is at any rows: no second move, and the
            # brain is built once
            found: Brain | None = None
            for candidate in _fastest_backends(
                1, connectome.synapses, settling=int(np.unique(connectome.post).size),
                apical=bool(options.get("apical")), precision=where.get("precision"),
                learned_code=bool(learned),
            ):
                if candidate.backend == "cpu":
                    if held["refused"]:  # the devices the rule asks of have refused it
                        held["why"] = candidate.why
                    break
                try:
                    placed = built(**_place_of(candidate, None))
                except Exception as error:  # detection never fails a compose
                    held["refused"].append(f"{candidate.backend}: {error}")
                    continue
                placed._placement = {**held, "why": candidate.why}
                if placed._backends_at(1)[0].backend == candidate.backend:
                    found = placed  # and no option keeps the memories from it
                break
            result = found if found is not None else built()
            if found is None:
                result._placement = held
                result._unplaced = not held["refused"]
        result.attention = attention
        if custom:
            return result  # a custom anatomy records no composition
        if composes_memory and teaching == _COMPOSED_TEACHING:  # steps the caller did not name
            result.learner.synapse_rate = _width_rates(result.connectome)
        result._composition = {
            "inputs": layout["inputs"],
            "actions": layout["actions"],
            "modules": list(layout["widths"]),
            "observers": list(layout["observer_widths"]),
            "slots": [int(width) for width in result.learner.slot_sizes],
            "lateral": layout["lateral"],
            "sensory_scale": layout["sensory_scale"],
            "working_memory_scale": layout["working_memory_scale"],
            "seed": int(seed),
        }
        if layout["heard"]:
            result._composition["history_scale"] = layout["history_scale"]
        if layout["recalled"]:
            result._composition["recall_scale"] = layout["recall_scale"]
        if layout["image"] is not None:
            result._composition["image"] = list(layout["image"])
        if layout["coded_cortex"]:
            result._composition["code"] = units
        if layout["cortex_reads"] != "code":
            result._composition["cortex_reads"] = layout["cortex_reads"]
        if learned:
            result._composition["learned_code"] = learned
        if layout["fields"]:
            result._composition["learned_fields"] = layout["fields"]
        if layout["ports"]:
            result._composition["ports"] = layout["ports"]
        if layout["tied"]:
            result._composition["tied"] = _tied_rows(layout["tied"])
        if layout["fields_motor"]:
            result._composition["fields_motor"] = layout["fields_motor"]
        if attention:
            result._composition["attention"] = True
        if result.brain.apical is not None:
            result._composition["apical"] = result.brain.apical.fraction
        if result.returns is not None:
            result._composition["returns"] = real("returns", options["returns"], low=0)
        return result

    def retune(self, **genes: Any) -> Brain:
        """Change named settings together, preserving the acquired continuing brain.

        Uses the same ``learning_``, ``actor_`` and ``arousal_`` names as
        ``compose``, ``temperature``, the existing memory/trace settings and, for a brain
        composed with ``maturity``, ``maturity_scale`` and ``maturity_recovery``.
        ``arousal={...}`` patches the current arousal config; config objects supplied as
        ``learning``, ``reward`` or ``arousal`` replace their whole config before named
        overrides. Unspecified settings are retained, including bias rates; pass a bias rate
        of None to derive it from eta.

        Every value is validated before installation. Parameters, optimizer
        history, memories, traces, random state and pending feedback are kept.
        New settings apply to subsequent operations, including the next reward
        for an already issued action. Refused while sampled feedback is pending: a change of
        ``recall_address``, ``recall_address_reward``,
        ``recall_position_reward``, or ``recall_position_rate`` where reward trains the position
        maps, while that feedback holds the recall memory's address contrast, which belongs to
        the lesson's form and rates it was taken at. A change of ``recall_position_reward``
        that changes the eligibility's columns drops the read's trace; with neither
        ``recall_address_reward`` nor ``recall_position_reward`` the actor drops it, and the
        brain reports and saves as one composed at 0.

        Wiring, initialization and enabling/disabling components are construction
        choices. A ``learning_rehearsal`` retuned above zero keeps the streams' moments from then
        on, so an episode in progress is replayed from the moments heard after the retune; an
        expert configuration of a lower ``rehearsal_capacity`` cuts the reservoir at once.
        ``retune`` resets nothing; ``brain.arousal.reset()`` resets the arousal level
        and reward references and keeps its age and work counters. Returns this same brain.
        """
        options = dict(genes)
        refuse(options)
        for name in options:
            refusal = rescaled(name)
            if refusal is not None:
                raise ValueError(refusal)
            if name in _CONSTRUCTION:
                raise ValueError(f"{name} is a construction setting; retune preserves the brain")
        point = options.pop("teaching", None)
        if point is not None and "learning" in options:
            raise ValueError(
                "teaching sets the teaching point and learning= replaces the whole "
                "configuration: pass one of them"
            )
        learning = options.pop("learning", self.learner.config)
        # a teaching point's fields join the learning genes, so the configuration is checked
        # once with all of them (teaching="deep" with learning_nudged_steps=64 is valid)
        pointed = {} if point is None else teaching_fields(point)
        reward = options.pop("reward", self.basal_ganglia.config)
        current_arousal = None if self.arousal is None else self.arousal.config
        arousal = options.pop("arousal", current_arousal)
        if "arousal" in genes and (self.arousal is None or arousal is None):
            raise ValueError("retune cannot enable or disable arousal; compose it at construction")

        memory_fields = {
            "working_memory_decay": (self.working_memory, "decay"),
            "working_memory_amplitude": (self.working_memory, "amplitude"),
            "efference_decay": (self.efference, "decay"),
            "efference_amplitude": (self.efference, "amplitude"),
            "history_amplitude": (self.history, "amplitude"),
            "message_amplitude": (self.message, "amplitude"),
            "memory_rate": (self.hippocampus, "rate"),
            "memory_amplitude": (self.hippocampus, "amplitude"),
            "consolidation": (self.hippocampus, "consolidation"),
        }
        memory_changes: list[tuple[Any, str, float]] = []
        for name, (component, field) in memory_fields.items():
            if name not in options:
                continue
            if component is None or (field == "consolidation" and not isinstance(
                component, SynapticMemory
            )):
                raise ValueError(f"{name} requires its existing memory component")
            if isinstance(component, HeldMessage) and not component.direct:
                raise ValueError(
                    "message_amplitude needs the message's own synapses: this brain was "
                    "composed with message_amplitude=0.0 beside its read"
                )
            value = options.pop(name)
            if field == "decay":
                value = real(name, value, low=0, high=1)
                if isinstance(component, Trace) and value == 1:
                    raise ValueError(f"{name} must lie in [0, 1)")
            elif field == "rate":
                assert isinstance(component, FastSynapses)
                value = real(name, value, low=0, high=1 if component.rule == "delta" else np.inf)
            elif field == "consolidation":
                value = real(name, value, low=0, high=1)
            elif name in ("efference_amplitude", "history_amplitude", "message_amplitude"):
                value = real(name, value, low=0)
            else:
                value = real(name, value)
            memory_changes.append((component, field, value))
            if component is self.hippocampus and self.context_memory is not None:
                memory_changes.append((self.context_memory, field, value))
        for name, field, low in (
            ("maturity_scale", "scale", 1e-12), ("maturity_recovery", "recovery", 1.0)
        ):
            if name in options:  # the maturity's time constant and scale (``maturity``)
                if self.basal_ganglia.maturity is None:
                    raise ValueError(f"{name} requires a brain composed with maturity")
                memory_changes.append(
                    (self.basal_ganglia.maturity, field, real(name, options.pop(name), low=low))
                )
        for name in [name for name in options if name.startswith("recall_")]:
            setting = name[len("recall_"):]
            if setting in Recall.RETIRED:
                raise ValueError(Recall.removed(setting))
            if setting not in Recall.RUNTIME and setting not in Recall.OPTIONS:
                raise TypeError(f"unknown brain setting: {name!r}")
            if self.recall is None:
                raise ValueError(f"{name} requires its existing memory component")
            memory_changes.append(
                (self.recall, setting, Recall.setting(setting, options.pop(name)))
            )
        if self.recall is not None:
            retuned = {
                field: value for component, field, value in memory_changes
                if component is self.recall
            }
            # the pairings construction refuses
            Recall._rewarded(
                retuned.get("position_reward", self.recall.position_reward),
                self.recall.position,
                retuned.get("position_rate", self.recall.position_rate),
            )
            Recall._law(
                self.recall.strength, retuned.get("again", self.recall.again),
                self.recall.kept, self.recall.importance, self.recall.importance_most,
                retuned.get("consolidation", self.recall.consolidation), self.recall.sense,
                retuned.get("match", self.recall.match),
            )

        learning_genes, actor_genes, arousal_genes = split_genes(options)
        learning = configured(learning, {**pointed, **learning_genes}, "learning")
        reward = configured(reward, actor_genes, "actor")
        arousal = arousal_config(
            arousal, arousal_genes, current=current_arousal, retuning=True
        )
        if self.basal_ganglia._pending_memory is not None:
            # held with sampled feedback alone: the pending address contrast belongs to the
            # lesson's form and rates
            # the position rate shapes the contrast only where reward trains the position maps
            held = ["address", "address_reward", "position_reward"]
            recall = self.recall
            if recall is not None and recall.position_reward and recall.position_maps:
                held.append("position_rate")
            for component, field, value in memory_changes:
                if (
                    component is self.recall
                    and field in held
                    and value != getattr(component, field)
                ):
                    raise ValueError(
                        f"recall_{field} cannot change while sampled feedback with an address "
                        "contrast is pending"
                    )

        # Publication begins only after all validation. Never reconstruct a live
        # memory or optimizer to change its scalar settings.
        self.learner.config = learning
        self._trim_episodes()  # a smaller rehearsal capacity cuts the reservoir now
        agent = self.basal_ganglia
        agent.config = reward
        if len(agent.critic_index) != len(self._valued(reward)):
            agent.read(self._valued(reward))
        if self.arousal is not None:
            assert arousal is not None
            self.arousal.config = arousal
        # the columns of the read's reward eligibility, which position_reward sets
        columns = None if self.recall is None else self.recall.reward_columns
        blocks = None if self.recall is None else self.recall.reward_blocks
        if self.recall is not None:
            self.recall.leave_device()  # the settings shape what rests there
        for component, field, value in memory_changes:
            setattr(component, field, value)
        if self.recall is not None and agent.trace_memory is not None:
            assert blocks is not None
            agent.trace_memory = self.recall.reblocked_eligibility(agent.trace_memory, blocks)
        if self.recall is not None and self.recall.reward_columns != columns:
            # a trace of the old columns cannot continue (no contrast is pending: refused above)
            agent.trace_memory = None
        if self.recall is not None and not (
            self.recall.address_reward
            or (self.recall.position_reward and self.recall.position_maps)
            or self.recall.gain
        ):
            # reward leaves the read as it is: the actor keeps no eligibility of it, and the
            # brain reports and saves as one composed without it
            agent.trace_memory = agent._pending_memory = None
        return self

    def grow(self, **parts: Any) -> Brain:
        """This brain with new parts, as a new brain; this brain is unchanged.

        The parts: ``recall=True``, the recall memory, with any ``recall_*`` setting
        ``compose`` takes; ``recall_heads=k``, more read heads of the brain's recall memory;
        ``history_decays``, a heard history (with ``history_amplitude``) or the brain's
        decays followed by new ones; ``efference_amplitude``, an efference copy (with
        ``efference_decay``); ``slots``, the brain's slots followed by new ones. Several parts
        grow together.

        The grown brain is this brain's layout composed again from its recorded construction
        and its settings, the parts added, carrying every learned parameter, the optimizer's
        history, the memories' records and settings, the actor and the arousal. Every new synapse
        onto a neuron this brain has starts at zero, with its reciprocal partner, so the grown
        brain settles to the states this brain settles to after ``reset()`` and makes its
        greedy choices: bit for bit where the larger graph sums in the same order, within
        rounding where it does not. New slots draw random numbers of their own, so the sampled
        choices of the brain's slots follow other draws. The streams start afresh, and an
        outcome this brain awaits stays with this brain. The rehearsal reservoir
        (``learning_rehearsal``) and journal of paid acts (``recall_consolidation``) start empty.
        Learning gives the new synapses weight: a synapse moves on what its two neurons do in the
        free and nudged phases, not on its own weight. An association's width is fixed at birth,
        so the steps its width gave keep their rates: a new slot's synapses with the association
        take the pair's, every other new synapse steps at 1. A new memory's address map takes the
        step of a new memory at this width.

        Refused: a brain with a held message, bound records or learned fields; a brain that
        records no construction (a custom anatomy); a part inside the brain's
        loop (``modules``, ``observers``, a code), which learns nothing at zero and changes the
        brain at any other start; a setting that is not a part, which ``retune`` changes; new
        slots where a memory is laid out per action (``recall_action``, ``recall_tokens``,
        ``memory_choice``) or would join a deep brain's apical pool; tied synapses and rates set by
        hand. See ``docs/grow.md``.
        """
        if self.message is not None:
            raise ValueError("a brain with a message is not grown in this version")
        if self.bound is not None:
            raise ValueError(
                "a brain with bound records is not grown in this version: compose a new brain "
                "with the parts it needs"
            )
        if self.fields is not None:
            raise ValueError("grow and graft take a brain without learned fields in this version")
        return _grow(self, parts)

    def graft(
        self,
        donor: Brain,
        regions: Sequence[str] | Mapping[str, str] | None = None,
        *,
        into: str | None = None,
        joints: str = "zero",
        freeze: bool | None = None,
    ) -> Brain:
        """This brain with trained regions of another brain, as a new brain; both are unchanged.

        ``donor`` is a brain, or a trained module (``cadence.modules``): a module is grafted
        into the populations that hold its regions here (``name/region``, or the regions' own
        names), and a brain that lacks one is refused by that region's name. ``freeze`` is off
        for a brain and on for a module unless given.

        ``regions`` names populations of ``donor`` grafted into this brain's populations of the
        same names, or maps a donor population to one of this brain's (``{"association":
        "module_1"}``: a trained association becomes a module of a larger brain). ``into``
        grafts the whole donor into one population of this brain, its neurons in order (a
        measured connectome placed as one region of a larger anatomy). A grafted pair holds the
        same number of neurons, taken in order, and every synapse of the donor among the grafted
        neurons is a synapse of this brain. A module has no synapses inside it, so a graft takes
        the regions a trained pathway runs through together.

        The grafted neurons take the donor's biases and gains, the synapses among them the
        donor's contact counts, efficacies and plasticity masks, so they drive as they did in the
        donor; their signs, the construction their efficacies started from, stay this brain's,
        and the optimizer history starts afresh, as a new synapse's does. ``freeze=True`` stops
        them learning. A joint, a synapse of this brain between a grafted neuron and the rest,
        starts at zero with its reciprocal partner (``joints="zero"``), or keeps this brain's
        weight (``joints="kept"``); wiring of this brain among the grafted neurons that the donor
        lacks starts at zero. Held returns (``returns=``), which no lesson changes, keep this
        brain's weights wherever the donor brings none. With joints at zero the graft settles at
        first on what it reads from its own regions, and learning gives the joints weight.
        Everything else is this brain's: its other weights, its memories and their records, its
        settings, actor and arousal, so a whole donor grafted into a larger anatomy chooses as the
        donor does where those agree.
        Every synapse steps at this brain's rates, the grafted ones too; the donor's stay with the
        donor. The streams start afresh, as after ``reset()``.

        Refused: a held message, bound records or learned fields in either brain;
        populations either brain lacks or of different sizes; grafted regions that
        share no synapse; a donor synapse among the grafted neurons that this brain lacks, or a
        one-way donor synapse landing on half of one of this brain's reciprocal pairs; a
        different neuron model, apical compartment or apical role; a learned code's region, or
        a joint landing on it; tied synapses and rates set by hand. See ``docs/grow.md``.
        """
        from .modules import Module
        from .modules import host as _module_regions

        if isinstance(donor, Module):
            if regions is None and into is None:
                regions = _module_regions(donor, self)
            donor = donor.brain()
            freeze = True if freeze is None else freeze
        freeze = False if freeze is None else freeze
        if self.message is not None or getattr(donor, "message", None) is not None:
            raise ValueError("a brain with a message is not grafted in this version")
        if self.bound is not None or getattr(donor, "bound", None) is not None:
            raise ValueError(
                "a brain with bound records is not grafted in this version: compose a new brain "
                "with the parts it needs"
            )
        if self.fields is not None or getattr(donor, "fields", None) is not None:
            raise ValueError("grow and graft take a brain without learned fields in this version")
        return _graft(self, donor, regions, into, joints, freeze)

    def save_module(self, path: str | Path, *, name: str, inputs: Sequence[str],
                    published: Sequence[str], regions: Sequence[str] | None = None,
                    interface: Mapping[str, Any] | None = None,
                    card: Mapping[str, Any] | None = None) -> Path:
        """Write this brain's trained regions as a module file (``cadence.modules.save``): the
        populations ``regions``, of which ``inputs`` are driven by the module's own senses and
        ``published`` are read by a host, with the module's own ``interface`` record and its
        ``card``. This brain is unchanged."""
        from .modules import save as _save_module

        return _save_module(self, path, name=name, inputs=inputs, published=published,
                            regions=regions, interface=None if interface is None
                            else dict(interface), card=None if card is None else dict(card))

    def describe(self) -> dict[str, Any]:
        """Describe the brain without changing live state: four sections, and ``placement``, where
        it runs and why (``placement``), where that is not the CPU by name.

        - ``layout``: the inputs, actions, regions, slots, neurons, synapses and populations;
          ``code``, what the memories key on; ``learned_code``, a learned code's settings and
          counts; ``senses``, where the brain has senses by name, each one's columns of the
          observation ``[start, stop]`` or its fields';
          ``composition``, the construction choices of a composed brain (None for a
          custom anatomy), provenance rather than a description of learned weights; and
          ``projection_rates``, each projection's step other than 1 where the brain holds
          per-synapse rates.
        - ``genes``: every setting by the name ``compose`` and ``retune`` take, and a constant of
          the composed brain, by its old name, only where an expert configuration or an older
          file has another value (``learning=``, ``reward=`` and ``arousal=`` take the
          configurations', no argument a memory's), the teaching
          point as ``teaching`` (``"custom"`` for steps that ``learning=LearnerConfig(...)``
          set outside every point, whose six effective settings are then under ``learning``).
        - ``memories``: one entry per member of ``brain.memories``, its ``to_dict()``.
        - ``pending``: whether an issued action owns the next real outcome.

        The returned mapping is detached and JSON serializable. No lazy state is initialized,
        no random values are drawn and no settlement is performed.
        """
        config = self.learner.config
        learning = config.to_dict()
        actor = self.basal_ganglia.config.to_dict()
        arousal = None if self.arousal is None else self.arousal.config.to_dict()
        steps = {name: getattr(config, name) for name in POINT}
        teaching = teaching_point(config)
        # the nudge is a standalone Learner's choice, a composed brain's the cross-entropy; the
        # steps, their normalization and the floor are the teaching point's
        genes: dict[str, Any] = {"teaching": teaching}
        if self.hearing is not None:
            genes["carried_gain"] = self._carried_rate
        if teaching == "custom":
            genes["learning"] = steps
        # a constant of the composed brain (``CONSTANTS``) is no gene: it is described, by its
        # old name, only where an expert configuration moved it
        def moved(prefix: str, name: str, value: Any) -> bool:
            return name not in CONSTANTS[prefix] or value != CONSTANTS[prefix][name]

        genes.update(
            {
                ("temperature" if name == "temperature" else f"learning_{name}"): value
                for name, value in learning.items()
                if name != "nudge" and name not in steps and moved("learning", name, value)
            }
        )
        if self.brain.apical is not None:  # described where it differs from its founder, 0
            genes["apical"] = self.brain.apical.fraction
        if self.returns is not None:  # their scale is the composition's (or the anatomy's)
            genes["returns"] = (self._composition or {}).get("returns", True)
        genes.update(
            {f"actor_{name}": value for name, value in actor.items()
             if moved("actor", name, value)}
        )
        if arousal is not None:
            genes.update(
                {f"arousal_{name}": value for name, value in arousal.items()
                 if moved("arousal", name, value)}
            )
        for prefix, component, fields in (
            ("working_memory", self.working_memory, ("decay", "amplitude")),
            ("efference", self.efference, ("decay", "amplitude")),
            ("history", self.history, ("decays", "amplitude")),
            ("memory", self.hippocampus, ("rate", "amplitude")),
        ):
            if component is not None:
                genes.update({f"{prefix}_{field}": getattr(component, field) for field in fields})
        if isinstance(self.hippocampus, SynapticMemory):
            genes["consolidation"] = self.hippocampus.consolidation
            if self.hippocampus.fade:
                genes["memory_fade"] = self.hippocampus.fade
            if self.hippocampus.fade_keep:
                genes["memory_keep"] = self.hippocampus.fade_keep
        if self.message is not None:
            held = self.message
            genes.update(
                message=int(held.units), message_phases=int(held.phases),
                message_winners=int(held.winners), message_fan_in=int(held.separator.fan_in),
                message_amplitude=held.amplitude,
            )
            if held.gains > 1:
                genes["message_gains"] = int(held.gains)
            if held.boundary is not None:
                genes.update(message_boundary=int(held.boundary),
                             message_boundary_holds=bool(held.boundary_holds))
            if held.roles:
                genes["message_roles"] = [list(group) for group in held.roles]
            if held.reads:
                genes["message_read"] = True
        if self.longterm is not None:
            kept = self.longterm
            genes.update(longterm=kept.capacity, longterm_heads=kept.heads,
                         longterm_match=kept.match)
            if kept.turn is not None:
                genes["longterm_turn"] = kept.turn
            if kept.distinct is not None:
                genes["longterm_distinct"] = kept.distinct
            if kept.best:
                genes["longterm_best"] = True
            if kept.rest:
                genes["longterm_rest"] = True
            if kept.attention is not None:
                genes["longterm_attention"] = kept.attention
            if kept.motor:
                genes["longterm_motor"] = kept.motor
            genes.update({f"longterm_{name}": value for name, value in kept.address().items()
                          if name not in _LONGTERM_PAIRS})
        maturity = self.basal_ganglia.maturity
        if maturity is not None:
            genes.update(maturity=True, maturity_scale=maturity.scale,
                         maturity_recovery=maturity.recovery)
        if self.recall is not None:
            genes.update(
                {
                    f"recall_{name}": getattr(self.recall, name)
                    for name in (*Recall.RUNTIME, *Recall.CONSTRUCTION)
                }
            )
            # an option is described where it differs from its founder
            recalled = self.recall.to_dict()
            genes.update(
                {f"recall_{name}": recalled[name] for name in Recall.OPTIONS
                 if name in recalled and f"recall_{name}" not in RETIRED}
            )
        genes.update(self._moved_constants())
        learned = self.learned_code
        if learned is not None:
            genes.update({f"learned_code_{name}": value for name, value in learned.genes().items()})
        if self.attention:
            genes["attention"] = True
        if self._cortex_reads == "both" or (
                self._composition is not None and "cortex_reads" in self._composition):
            genes["cortex_reads"] = self._cortex_reads
        if self.surprise is not None and self.orienting is not None:
            genes["surprise"] = {**self.surprise.settings(), **self.orienting.settings()}
        if self.bound is not None:
            genes["bound"] = self.bound.capacity
            if self.bound.heard is not None:
                genes["voice"] = self.bound.heard
            if self.bound.question is not None:
                genes["question"] = self.bound.question
        populations = self.connectome.populations
        result = {
            "layout": {
                "inputs": int(self.inputs),
                "actions": len(self.motor_index),
                "modules": _region_widths(populations, "module_") + [len(self.association_index)],
                "observers": _region_widths(populations, "observer_"),
                "slots": self.learner.slot_sizes,
                "neurons": self.connectome.n,
                "synapses": self.connectome.synapses,
                "populations": {name: len(members) for name, members in populations.items()},
                # what the memories key on: the observation, the brain's sparse code of it or
                # its learned code, what the cortex reads, and the episodic separation of an
                # uncoded key
                "code": {
                    "kind": "learned" if learned is not None
                    else "fields" if self.fields is not None
                    else ("observation" if self.sparse_code is None else "code"),
                    "inputs": int(self.inputs),
                    "width": int(self.code_width),
                    "units": int(learned.units) if learned is not None
                    else (0 if self.sparse_code is None else int(self.sparse_code.expansion)),
                    "fan_in": 0 if self.sparse_code is None else int(self.sparse_code.fan_in),
                    "winners": 0 if self.sparse_code is None else int(self.sparse_code.winners),
                    "cortex": "both" if self._cortex_reads == "both"
                    else "code" if self.coded_cortex or learned is not None
                    else "observation",
                    "separator": None
                    if self.hippocampus is None or self.hippocampus.separator is None
                    else ("sparse" if self.hippocampus.separator.fan_in else "dense"),
                },
                **({} if learned is None else {"learned_code": learned.to_dict()}),
                **({} if self.fields is None else {"learned_fields": self.fields.to_dict()}),
                **({"ports": int(self.ports)} if self.ports else {}),
                **({"tied": self._tied_description()} if self.tied else {}),
                # the senses by name: each one's columns of the observation, or its fields'
                **({} if self._senses is None else {"senses": self._senses["named"]}),
                "composition": self._composition,
                **(
                    {} if self.learner.synapse_rate is None else {
                        "projection_rates": _projection_rates(
                            self.connectome, self.learner.synapse_rate
                        )
                    }
                ),
            },
            "genes": genes,
            "memories": {name: memory.to_dict() for name, memory in self.memories.items()},
            "pending": self.pending_feedback,
        }
        ran_on = self.placement
        if ran_on["backend"] != "cpu" or ran_on["chosen_by"] == "auto":
            result["placement"] = ran_on
        return dict(plain(result))

    def _moved_constants(self) -> dict[str, Any]:
        """The constants of this brain's memories that hold another value than a brain composed
        now with its settings: a saved brain's own, by their old names."""
        now = {name: value for name, (_, value, _) in RETIRED.items()}
        rows: list[tuple[str, Any, tuple[str, ...]]] = []
        if self.message is not None and self.message.reads:
            rows.append(("message", self.message,
                         ("read_amplitude", "read_rate", "read_temperature")))
        if self.longterm is not None:
            rows.append(("longterm", self.longterm, ("amplitude", "revise", "rare",
                                                     *_LONGTERM_PAIRS)))
            if self.longterm.pairs:
                now.update({f"longterm_{name}": size for name, size in _LONGTERM_PAIRS.items()})
        if self.recall is not None:
            rows.append(("recall", self.recall, ("drive_gain", "gain_next", "kept",
                                                 "importance_most")))
            # the read is a route where the brain carries gains, and the gains of its next ports,
            # where it has them, start at the constant when they are released late
            now["recall_drive_gain"] = self.hearing is not None
            if not (self.recall.gain_after and self.recall.next):
                now["recall_gain_next"] = 0.0
        held = {f"{prefix}_{name}": getattr(part, name) for prefix, part, names in rows
                for name in names if getattr(part, name) != now[f"{prefix}_{name}"]}
        # a saved brain that names no size of its address holds the store's own
        return {name: getattr(LongTermMemory, name.removeprefix("longterm_"))
                if value is None else value for name, value in held.items()}

    def _tied_description(self) -> list[dict[str, Any]]:
        """Each tied projection: its two populations, its blocks and the synapses it holds, each
        counted once."""
        populations = self.connectome.populations
        where = np.full(self.connectome.n, -1, dtype=np.int64)
        out = []
        for (pre, post), (blocks_pre, blocks_post) in self.tied.items():
            where[:] = -1
            where[np.asarray(populations[pre], dtype=np.int64)] = 0
            where[np.asarray(populations[post], dtype=np.int64)] = 1
            held = int(np.count_nonzero(
                (where[self.connectome.pre] == 0) & (where[self.connectome.post] == 1)
            ))
            out.append({
                "pre": pre, "post": post, "blocks": [int(blocks_pre), int(blocks_post)],
                "synapses": held // max(blocks_pre, blocks_post),
            })
        return out

    # -- stimulus

    def _observations(self, observations: Any, *, memory: bool = True) -> np.ndarray:
        """Observations as a nonempty finite batch of the brain's width, ``(rows, inputs)``.
        A brain with senses by name also takes them by name, and reads its map's part itself
        (``_sensed_rows``). Without ``memory`` (an independent sample: ``predict``,
        ``accuracy``, ``fit``, ``stimulus(memory=False)``) the bound records complete nothing:
        the senses left silent stay silent."""
        if self._senses is not None:
            observations = self._sensed_rows(observations, complete=memory)
        x = np.asarray(observations, dtype=float)
        if x.ndim < 2 or not x.shape[0] or not np.isfinite(x).all():
            raise ValueError(
                "observations must be a nonempty finite batch; use [observation] for one"
            )
        x = x.reshape(len(x), -1)
        if x.shape[1] != self.inputs:
            raise ValueError(f"observations need {self.inputs} values per row, got {x.shape[1]}")
        return x

    def _sensed_rows(self, observations: Any, complete: bool = True) -> Any:
        """What a brain with named senses is given, as rows of its whole width. A mapping of
        sense to rows (a brain composed with ``senses=``): each sense's rows in its columns,
        a sense left out silent, and no sense at all one silent row; with ``bound`` and
        ``complete`` the senses it leaves silent hold what the records bring back (rows of the
        whole width are taken as given). The map's read
        (``brain.space.observation()``) takes the columns of ``space`` in rows given
        without them; rows of the whole width are taken as they are, the map's part as
        given. An unknown sense, a wrong width and senses whose rows disagree are refused by
        name; anything else is returned for ``_observations`` to refuse."""
        held = self._senses
        assert held is not None
        named, tail = held["named"], int(held["space"])
        given = self.inputs - tail
        start = _sense_span(named[_SPACE])[0] if tail else given  # where the map's read lies
        if isinstance(observations, Mapping):
            if not held["declared"]:
                raise ValueError(
                    "this brain declares no senses by name (compose(senses=...)): it takes "
                    f"rows of {given} values"
                )
            parts: dict[str, np.ndarray] = {}
            for name, value in observations.items():
                if name not in named:
                    raise ValueError(
                        f"this brain has no sense {name!r}: its senses are "
                        + ", ".join(repr(known) for known in named)
                    )
                if tail and name == _SPACE:
                    raise ValueError(
                        f"the brain reads its sense {_SPACE!r} from its map itself "
                        "(brain.space): leave it out of the observation"
                    )
                rows = _sense_rows(f"sense {name!r}", value, named[name])
                if rows is not None:
                    parts[name] = rows
            counts = {len(rows) for rows in parts.values()}
            if len(counts) > 1:
                told = ", ".join(f"{name!r} {len(rows)}" for name, rows in parts.items())
                raise ValueError(f"the senses give different numbers of rows: {told}")
            whole = np.zeros((counts.pop() if counts else 1, self.inputs))
            for name, rows in parts.items():
                first, last = _sense_span(named[name])
                whole[:, first:last] = rows
            if tail:
                whole[:, start : start + tail] = self._map_read(tail)
            if self.bound is not None and complete:  # the records complete what is silent
                return self._bound_complete(whole)
            return whole
        if not tail:
            return observations
        try:
            x = np.asarray(observations, dtype=float)
        except (TypeError, ValueError):
            return observations
        if x.ndim < 2 or not x.shape[0]:
            return observations
        x = x.reshape(len(x), -1)
        if x.shape[1] == self.inputs:
            return x  # whole rows: the map's part as given
        if x.shape[1] != given:
            raise ValueError(
                f"observations need {given} values per row, got {x.shape[1]} (the brain reads "
                f"the {tail} of {_SPACE!r} from its map; a row of all {self.inputs} is taken "
                "as it is)"
            )
        read = np.broadcast_to(self._map_read(tail), (len(x), tail))
        return np.concatenate([x[:, :start], read, x[:, start:]], axis=1)

    def _bound_keyed(self, rows: np.ndarray) -> np.ndarray:
        """The code bound records key on (``bound``), of ``rows``, the map's read left out (the
        map is its own store). With a learned code (``learned_code``): the code the region
        settles to on the rows alone, from rest and without a context, at unit length
        (``observation_code``'s read, a function of the code's tables and the rows alone), so
        that the records are found by the meaning the brain has learned. With a fixed code
        (``code``): the sparse code of the rows with each sense at unit length and its fields
        alike within it (each field at unit length, scaled by one over the root of the sense's
        fields), so that a sense of one field and a sense of five weigh alike. A learned code
        reads the senses as the brain does, at the scale they are given in."""
        held = self._senses
        assert held is not None
        out = np.array(rows, dtype=float)
        for sense, columns in held["named"].items():
            spans = list(columns.values()) if isinstance(columns, Mapping) else [columns]
            if sense == _SPACE:
                for first, last in spans:
                    out[:, first:last] = 0.0
            elif self.learned_code is None:
                share = 1.0 / np.sqrt(len(spans))
                for first, last in spans:
                    out[:, first:last] = share * _unit_rows(out[:, first:last])
        if self.learned_code is not None:
            report = self._code_settlement  # the moment's report stays the moment's
            try:
                key, _ = self._independent_code(out)
            finally:
                self._code_settlement = report
            return np.asarray(_unit_rows(key), dtype=float)
        assert self.sparse_code is not None
        return np.asarray(_unit_rows(self.sparse_code.code(out)), dtype=float)

    def _bound_codes(self, rows: np.ndarray) -> np.ndarray:
        """The bound records' code of ``rows`` (``_bound_keyed``). With a learned code whose
        tables have moved since the records' keys were made (``_bound_moved``), every record is
        first keyed again from what it holds (``LongTermMemory.rekey``), in one read with
        ``rows``. The keys are an index of the records' values: a read that is refused later
        (an ``act`` whose settle is refused, ``imagine``) may leave them at the present code, as
        the next read would."""
        held, made = self.bound, self._bound_moved()
        if held is None or made is None:
            return self._bound_keyed(rows)
        n = int(held.store.count)
        both = self._bound_keyed(np.vstack([np.asarray(held.store.values[:n], dtype=np.float64),
                                            np.asarray(rows, dtype=np.float64)]))
        if n:
            held.store.rekey(np.arange(n), both[:n])
        held.keyed = made
        return both[n:]

    def _bound_moved(self) -> tuple[Any, ...] | None:
        """With a learned code: what the bound records' keys are read through, where it has
        changed since their keys were made (the code's dictionary or thresholds, replaced and
        never changed in place at each step that moves them, its top-down gain, or the biases of
        the sensory neurons the code reads); None where it has not, and for a fixed code, whose
        keys do not move. A code that learns its thresholds moves at every moment it learns, so
        the records are keyed again at each such moment, at a cost that grows with the records
        held."""
        held, region = self.bound, self.learned_code
        if held is None or region is None:
            return None
        sensory = np.array(self.brain.bias[self.sensory_index], dtype=float)
        made = held.keyed
        if (made is not None and made[0] is region.dictionary and made[1] is region.thresholds
                and made[2] == region.top_down and np.array_equal(made[3], sensory)):
            return None
        return (region.dictionary, region.thresholds, region.top_down, sensory)

    def _bound_complete(self, given: np.ndarray) -> np.ndarray:
        """``given`` rows completed by the brain's bound records: each field they leave silent
        holds what the records bring back for the moment (``cadence.bound``). The rows the
        senses gave are kept for the moment's own record."""
        assert self.bound is not None
        filled = self.bound.complete(given, self._bound_codes(given))
        self._bound_given = (filled.copy(), np.array(given, dtype=float))
        return filled

    def _bound_hear(self, x: np.ndarray, acted: bool) -> None:
        """The moment ``x`` the streams lived joins the bound records: what the senses gave
        (not what the records brought back), under its code, with the moment's surprise; a
        moment ``acted`` at is the one a reward pays."""
        held = self.bound
        assert held is not None
        given = self._bound_given
        rows = given[1] if given is not None and self._same(given[0], x) else x
        held.hear(rows, self._bound_codes(rows), surprise=self._moment_surprise(len(x), held),
                  acted=acted, code_of=None if self.learned_code is None else self._bound_keyed)

    def _map_read(self, width: int) -> np.ndarray:
        """What the brain reads of its map this moment (``brain.space.observation()``, the parts
        ``Map.reads`` names), ``width`` values; refused by name where ``brain.space`` holds no
        map of that read."""
        space = self.space
        read = None if space is None else np.asarray(space.observation(), dtype=float).ravel()
        if read is None or len(read) != width:
            raise ValueError(
                f"this brain reads its sense {_SPACE!r}, {width} values, from brain.space, "
                + ("which holds no map" if read is None else f"whose map reads {len(read)}")
            )
        return read

    def _bound_rows(self, observations: Any, what: str) -> np.ndarray:
        """Named senses as the rows they give, before the records complete them; refused for a
        brain without bound records (``what`` names the operation)."""
        if self.bound is None or self._senses is None:
            raise ValueError(
                f"{what} reads the brain's bound records: compose it with senses=, code= and "
                "bound=records"
            )
        if not isinstance(observations, Mapping):
            raise ValueError(f"{what} takes the senses by name: a mapping of sense to rows")
        rows = np.asarray(self._sensed_rows(observations, complete=False), dtype=float)
        if not np.isfinite(rows).all():
            raise ValueError("observations must be finite")
        return rows

    def complete(self, observations: Any) -> dict[str, Any]:
        """What the brain's bound records bring back for ``observations`` (the senses by name):
        each sense's rows (a sense with fields as a mapping of field to rows), zeros where
        nothing came back. A pure read: the records, the streams and every memory are as they
        were. The brain reads the same at every moment and settles on the senses its
        observation leaves silent filled with it (``compose(bound=records)``)."""
        rows = self._bound_rows(observations, "complete")
        held = self.bound
        assert held is not None and self._senses is not None
        codes = self._bound_codes(rows)
        back = np.zeros_like(rows)
        for i in range(len(rows)):
            for field, part in held.recall(rows[i], codes[i]).items():
                first, last = held.fields[field]
                back[i, first:last] = part
        out: dict[str, Any] = {}
        for sense, columns in self._senses["named"].items():
            if sense == _SPACE:
                continue
            if isinstance(columns, Mapping):
                out[sense] = {field: back[:, a:b].copy() for field, (a, b) in columns.items()}
            else:
                out[sense] = back[:, columns[0]:columns[1]].copy()
        return out

    def say(self, observations: Any) -> np.ndarray:
        """What the brain says at this moment, in the format of the sense its voice takes
        (``compose(voice=sense)``), one row a stream: what its bound records bind to what it
        senses (what it said and was paid for, else what it heard with it where it hears no
        sound now), else a sound drawn from the sounds its records hold; the last two pass over
        sounds said at moments like this one and not paid (``brain.bound.said_from`` names each
        choice). Pass it back under ``"voice"`` at the moment it is said, so the
        moment's record binds it, and a reward that follows deepens that record. Changes the
        records' draw count alone."""
        rows = self._bound_rows(observations, "say")
        held = self.bound
        assert held is not None
        if held.voice is None:
            raise ValueError(
                "say needs a voice: compose the brain with voice= naming the sense it hears in, "
                "such as voice=\"ear\""
            )
        return held.say(rows, self._bound_codes(rows))

    def observation_code(self, observations: Any) -> np.ndarray:
        """The code the memories key on, ``(batch, code_width)``: the observations themselves
        for a brain without a code, else their sparse code, the largest positive sums of one
        unit in ten kept and the row scaled to unit length; with a learned code the
        rectified code the region settles to on the observations alone, without a context,
        at unit length, the key of every memory."""
        x = self._observations(observations)
        if self.learned_code is None:
            return self._code(x)
        key, _ = self._independent_code(x)
        return key

    def _independent_code(self, x: np.ndarray) -> tuple[np.ndarray, BrainState]:
        """The learned key of observations and the code phase it is read from, for a read that
        owes nothing to a stream: the region settled once, from rest, at the step every state
        of it is stable under (``LearnedCode.rest``). Both are functions of the tables and the
        observations alone, whatever the stream last settled and whatever step it reached. The
        stream's step, sub-network and latest phase stay as they are; the report of the solve
        is the read's (``last_settlement``)."""
        region = self.learned_code
        assert region is not None
        held = region.halvings, region.graph, region.last
        try:
            region.rest()
            phase = self._settle_code(x, context=False, report=False, cold=True)
        finally:
            region.halvings, region.graph, region.last = held
        self._code_settlement = {
            "code_steps": int(phase.steps),
            "code_residual": float(np.max(phase.residual)),
        }
        return self._moment_key(x, region.code_of(phase.state.activation)), phase.state

    def _code(self, x: np.ndarray) -> np.ndarray:
        """The observation code of validated observations; the observations themselves,
        the same array, without a code. A learned code settles here on the observations
        alone: the cortex and the memories read the context-free code."""
        if self.fields is not None:
            pools = self.fields.code(x[:, : self.fields.inputs])
            if not self.ports:
                return pools
            return np.concatenate([pools, x[:, self.fields.inputs :]], axis=1)
        if self.learned_code is None:
            if self.sparse_code is None:
                return x
            return _unit_rows(self.sparse_code.code(self._equal_senses(x)))
        phase = self._settle_code(x, context=False)
        return self._moment_key(x, self.learned_code.code_of(phase.state.activation))

    def _equal_senses(self, x: np.ndarray) -> np.ndarray:
        """What the fixed sparse code expands. A brain composed with ``senses=`` gives it
        every field of every sense at unit length (a sense without fields is one field; a
        field with nothing in it stays zero), so each field moves the code alike whatever its
        width and the size of its values. Any other brain gives it the observations, the
        same array."""
        held = self._senses
        if held is None or not held["declared"]:
            return x
        out = np.array(x, dtype=float)
        for columns in held["named"].values():
            for first, last in columns.values() if isinstance(columns, Mapping) else [columns]:
                out[:, first:last] = _unit_rows(out[:, first:last])
        return out

    def _prepare(
        self, x: np.ndarray, *, context: bool = True, trace: Trace | None = None
    ) -> np.ndarray:
        """The code of the moment being settled, computed once and kept with the
        observations (``_coded_moment``): ``stimulus`` given that same array reads it, and
        with a learned code the region's settled state is the whole graph's warm start. A
        moment the region learns from settles twice: in the stream's context (the working
        trace, or ``trace``), the code the region learns from, and on the observations alone
        (reported as ``context_free_steps``), the code the cortex reads and every memory keys
        on; the record holds that key twice, as the moment's key and as its place key."""
        if self.learned_code is None:
            key = self._code(x)
            self._coded_moment = (x, key, None, key, None)
            return key
        code = self.learned_code
        phase = self._settle_code(x, context=context, trace=trace)
        key = self._moment_key(x, code.code_of(phase.state.activation))
        place, free_code, held = key, None, phase.state
        # the context-free code: what the cortex reads and every memory keys on, and what the
        # thresholds' share and the repair read at a moment the region learns from
        if context:
            free = self._settle_code(x, context=False, report=False)
            free_code = np.maximum(np.asarray(free.state.activation, dtype=float), 0.0)
            assert code.last is not None
            code.last["free"] = free_code
            place = self._moment_key(x, code.code_of(free_code))
            key, held = place, free.state
            assert self._code_settlement is not None
            self._code_settlement["context_free_steps"] = int(free.steps)
        self._coded_moment = (x, key, held, place, free_code)
        return key

    def _moment_key(self, x: np.ndarray, code: np.ndarray) -> np.ndarray:
        """The key the memories use for observations ``x`` whose learned code is ``code``
        (the rectified settled code at unit length): the code joined to the observation's
        own identity, ``unit([sqrt(1 - w) code, sqrt(w) unit(x)])`` with ``w`` the
        identity weight 0.9 (``LearnedCode.IDENTITY``), so that a binding stays readable by
        the identity part while the code part moves as the region learns; the code alone
        for an observation wider than the code (``LearnedCode.joins``). The key takes the
        norm the observation itself would have as a key: the recall's temperature reads the
        keys' dot products at that scale."""
        region = self.learned_code
        if region is None:
            return code
        key = np.atleast_2d(code)
        if region.identity:
            weight = region.identity
            identity = _unit_rows(np.atleast_2d(np.asarray(x, dtype=float)))
            key = _unit_rows(
                np.concatenate([np.sqrt(1.0 - weight) * key, np.sqrt(weight) * identity], axis=1)
            )
        key = key * np.linalg.norm(np.atleast_2d(np.asarray(x, dtype=float)), axis=1)[:, None]
        return np.asarray(key)

    def _settle_code(
        self, x: np.ndarray, *, context: bool = True, trace: Trace | None = None,
        report: bool = True, cold: bool = False,
    ) -> Equilibrium:
        """The code phase of a moment's settle: the learned code's region settled under the
        dictionary's read of the sensory activation the observations give and, with
        ``context``, the predictor's read of the prefrontal activation the working trace
        (or ``trace``, an imagined branch's) gives, warm from the stream's code, by the
        brain's solver policy to the learner's tolerance within its free budget. A phase
        that does not qualify is settled once more at the step the dictionary's coupling
        allows over every state (``LearnedCode.rest_stability``), and refuses the moment before
        anything changes when it does not qualify there either. With ``report``
        the phase is the moment's: it sets the brain's step and the settlement report."""
        code = self.learned_code
        assert code is not None
        cfg = self.learner.config
        if cfg.tolerance is None:
            raise ValueError("Brain answers require a finite residual tolerance")
        tolerance = float(cfg.tolerance)
        graph = self.brain
        model, bias = graph.neuron_model, graph.bias
        sensory = model.activation(x * model.stimulus_amplitude + bias[self.sensory_index])
        z = None
        if context:
            held = self.working_memory if trace is None else trace
            drive = np.zeros((len(x), len(self.prefrontal_index)))
            if held is not None and len(held.trace) == len(x):
                drive = held.amplitude * held.hearing * held.trace
            z = model.activation(drive + bias[self.prefrontal_index])
        warm = None
        current = None if cold else self._activity()
        if current is not None and len(np.atleast_2d(current.v)) == len(x):
            warm = BrainState(
                np.atleast_2d(current.v)[:, self.code_index].copy(),
                np.atleast_2d(current.activation)[:, self.code_index].copy(),
                np.atleast_2d(current.adaptation)[:, self.code_index].copy(),
                current.steps,
            )
        stimulus = code.stimulus(sensory, z)

        def budget() -> int:
            # the free budget at the phase's step: the region's phase scales its own
            return self.learner.config.free_steps << code.halvings

        phase = code.settle(stimulus, warm, budget=budget(), tolerance=tolerance)
        if not np.all(phase.qualified):
            # once more at the step the dictionary's coupling allows over every state the
            # region can reach; the step is left as it was when this fails too
            previous, rest = code.halvings, code.rest_stability()
            if rest > previous:
                self._step_region(rest)
                fallback = code.settle(stimulus, warm, budget=budget(), tolerance=tolerance)
                # Both attempts are work of this phase, even though the fallback starts
                # from the original warm state. Keep its actual final state and residual.
                phase = Equilibrium(
                    fallback.state, fallback.residual, phase.steps + fallback.steps,
                    fallback.tolerance,
                    residual_checks=phase.residual_checks + fallback.residual_checks,
                    damping_halvings=fallback.damping_halvings,
                    stagnation_checks=phase.stagnation_checks + fallback.stagnation_checks,
                )
                if not np.all(phase.qualified):
                    self._step_region(previous)
        if not np.all(phase.qualified):
            self._code_settlement = {
                "code_steps": int(phase.steps),
                "code_residual": float(np.max(phase.residual)),
            }
            raise RuntimeError(
                f"the code region did not settle within {budget()} steps: "
                f"residual={float(np.max(phase.residual)):.6g}, tolerance={tolerance:g}; "
                "no action issued"
            )
        if not report:
            return phase
        # the step the code's phase integrates at: the one the settled code's competition is
        # stable under (the code is held as a source, so the rest of the brain keeps its step)
        self._step_region(code.stability(phase.state.v))
        self._code_settlement = {
            "code_steps": int(phase.steps),
            "code_residual": float(np.max(phase.residual)),
        }
        code.last = {
            "sensory": sensory, "context": z, "activation": np.asarray(phase.state.activation),
            "prediction": None if z is None else code.prediction(z),
        }
        return phase

    def _warm(self, drive: np.ndarray, state: BrainState | None) -> BrainState | None:
        """The warm start of a settle under ``drive`` with the learned code's phase in it:
        ``state`` (rest without one) with the sensory and prefrontal potentials at the fixed
        points their drives give them and the code units at the phase's, so the code units
        receive the input they settled under from the first sweep; ``state`` itself without
        the region, or without a phase for this batch."""
        coded = self._coded_moment
        if (
            self.learned_code is None
            or coded is None
            or coded[2] is None
            or len(np.atleast_2d(coded[2].v)) != len(drive)
        ):
            return state
        batch, n = len(drive), self.connectome.n
        if state is None or len(np.atleast_2d(state.v)) != batch:
            v, a, steps = np.zeros((batch, n)), np.zeros((batch, n)), 0
        else:
            v = np.array(np.atleast_2d(state.v), dtype=float, copy=True)
            a = np.array(np.atleast_2d(state.adaptation), dtype=float, copy=True)
            steps = state.steps
        bias = self.brain.bias
        for index in (self.sensory_index, self.prefrontal_index):
            if _resident(drive):  # a drive on its device: these columns alone come to the host
                columns = _host_copy(drive[:, self.brain._torch.index_of(index)])
            else:
                columns = drive[:, index]
            v[:, index] = columns + bias[index]
        v[:, self.code_index] = np.atleast_2d(coded[2].v)
        a[:, self.code_index] = np.atleast_2d(coded[2].adaptation)
        return BrainState(v, self.brain.neuron_model.activation(v), a, steps)

    def _key_of(self, observations: np.ndarray, code: np.ndarray | None) -> np.ndarray:
        """The key a decision was taken under: its code as settled at its moment, or the
        observations' code where a fixed code gives the same at any moment."""
        return self._code(observations) if code is None else code

    def _sensed(self, x: np.ndarray, code: np.ndarray) -> np.ndarray:
        """What the neurons the observation drives are given (``_sensed_index``): the
        observations, or with a coded cortex their code, and with ``cortex_reads="both"`` the
        code followed by the observations themselves."""
        if len(self.observation_index):
            return np.concatenate([code, x], axis=1)
        return code if self.coded_cortex else x

    def _heard(self, x: np.ndarray, code: np.ndarray) -> np.ndarray:
        """What the heard history takes in: what the cortex reads, the observations or their
        code; with a learned code whose key joins the observation's identity, the key's
        code part at unit length (the identity part is the observation the history would
        hear without a code)."""
        region = self.learned_code
        if region is not None:
            part = np.atleast_2d(code)[:, : region.units] / np.sqrt(1.0 - region.identity)
            norm = np.linalg.norm(np.atleast_2d(np.asarray(x, dtype=float)), axis=1)
            return np.asarray(part / np.where(norm > 0.0, norm, 1.0)[:, None])
        return code if self.coded_cortex else x

    def _moment_surprise(self, rows: int, memory: Any) -> np.ndarray | None:
        """This moment's surprise per stream in tellings, for the writes of ``memory``, the
        brain's records (``longterm_strength``) or its recall memory (``recall_strength``,
        both #336), from the brain's one surprise signal
        (``brain.surprise.moment``, #337: the log of how many times its tolerated size the most
        surprised neuron's residual was): that ratio less one. A moment within what every
        neuron is used to adds nothing; one nine times the tolerated size counts as eight
        tellings more, which keeps its record or its slot at once. None for a memory without
        strength, without ``surprise``, or where the signal holds other streams than the
        moment's (a moment that began from rest reads none)."""
        if memory is None or not memory.strength or self.surprise is None:
            return None
        told = np.asarray(self.surprise.moment, dtype=float)
        if told.shape != (rows,) or not np.isfinite(told).all():
            return None
        return np.asarray(np.expm1(np.clip(told, 0.0, 50.0)))

    def stimulus(self, observations: Any, *, memory: bool = True) -> np.ndarray:
        """The drive of a batch of observations: the sensory neurons stimulated, plus the
        working memory, the efference copy, the heard history, the recall memory and the
        hippocampal recall when ``memory`` is set; with it the bound records also complete the
        senses an observation by name leaves silent, and without it they are not read. An
        episodic memory that votes in the choice (``memory_choice``) is not read into the
        drive. The recall memory addresses the moment here and keeps the address for the
        moment's write and lesson. Both memories read the observation code; a learned code
        settles on the observations alone, as the cortex reads it."""
        coded = self._coded_moment  # the moment's code, when this is its settle
        region = self.learned_code
        if not memory and region is not None:
            # Independent rows share neither live activity nor a step inherited from the stream.
            x = self._observations(observations, memory=False)
            key, phase = self._independent_code(x)
            drive = self._stimulus(x, key, memory=False, code_phase=phase)
        elif coded is not None and coded[0] is observations:
            drive = self._stimulus(coded[0], coded[1], memory=memory)
        else:
            x = self._observations(observations, memory=memory)
            drive = self._stimulus(x, self._code(x), memory=memory)
        return drive if self._settling or not _resident(drive) else _host_copy(drive)

    def _branch_stimulus(self, x: np.ndarray) -> np.ndarray:
        """The drive of an imagined moment without the memories, which its branch reads: the
        moment ``_prepare`` just coded, so a learned code enters as the phase the branch
        settled for it. An independent read (``stimulus(memory=False)``) settles the code from
        rest instead, as ``predict`` does."""
        coded = self._coded_moment
        assert coded is not None and coded[0] is x
        drive = self._stimulus(x, coded[1], memory=False)
        return drive if self._settling or not _resident(drive) else _host_copy(drive)

    @_operation
    def value(self, observations: Any) -> np.ndarray:
        """The critic's value of each row of ``observations``, ``(batch,)``: the value a
        truncated episode bootstraps from, ``step(..., done=done, bootstrap=brain.value(last))``.

        It is the value ``learn`` settles for the next state of a stream that goes on: the drive
        the brain reads for the row (its sensory part with the working trace, the efference
        copy, the heard history, the recall memory's slots and the place records as they
        stand), settled from the stream's activity, or from rest for a brain that has not
        acted, and read by the critic. The memories enter as they stand because the episode
        was cut, not ended: had it gone on, the next state would have read them. A pure read:
        the recall memory addresses the moment and writes nothing, the long-term records are
        read without crediting a record's use, and the streams, traces, pending action, records,
        parameters, the learned fields' counts of work and random generators are as they were.
        Once the brain has acted, the rows are its live streams; another batch is refused with
        ``ValueError``, as malformed observations are, before anything changes."""
        x = self._observations(observations)
        agent = self.basal_ganglia
        current = agent.state
        if current is not None and _batch_of(current) != len(x):
            raise ValueError("value reads the live streams: one row per stream")
        held = self._streams()
        recall = self.recall
        # what the recall memory's ports held at the latest read, for its route's lesson
        ports = None if recall is None else (recall._device or recall).__dict__.get("trace")
        # the long-term records read as an imagined branch reads them, crediting no record's use,
        # and the learned fields' count of work returns as it was
        kept = self.longterm
        work = None if self.fields is None else dict(self.fields.work)
        try:
            if kept is not None:
                self.longterm = kept._reader()
            with self._code_attempt():
                self._prepare(x)
                drive = self._moment_drive(x)
            warm = self._awaited()
            if self.learned_code is not None:
                warm = self._warm(drive, agent.state if warm is None else warm)
            elif warm is None:
                warm = agent.state
            return np.asarray(agent.value(self.learner.free(drive, warm=warm)), dtype=float)
        finally:
            self.longterm = kept
            self._resume(held)
            if recall is not None and ports is not None:
                (recall._device or recall).__dict__["trace"] = ports
            if self.fields is not None and work is not None:
                self.fields.work.clear()
                self.fields.work.update(work)

    def _moment_drive(self, x: np.ndarray) -> np.ndarray:
        """The drive a moment's settles read, ``stimulus`` where it rests. On a torch device it
        stays or goes there here, once: every settle of the moment and its checks read it there."""
        self._settling = True
        try:
            drive = self.stimulus(x)
        finally:
            self._settling = False
        kernel = self.brain._torch
        if kernel is None or _resident(drive) or os.environ.get("CADENCE_TORCH_MEMORY") == "0":
            return drive
        if not np.isfinite(drive).all():
            raise ValueError("drive must be finite and the brain must contain neurons")
        return cast(np.ndarray, kernel.observed(drive))

    def _compiled_moment(self) -> bool:
        """Whether the moment's work around the solve runs compiled (``learning_compiled_moment``):
        the option, on the CPU backend, for a brain without bound records (whose moments write
        on the general path)."""
        return (bool(self.learner.config.compiled_moment) and self.brain.backend == "cpu"
                and self.bound is None)

    def _compiled_drive(self, x: np.ndarray, code: np.ndarray) -> np.ndarray | None:
        """The drive of the compiled moment (``learning_compiled_moment``) on the host, written
        in one array: the sensory part, the working trace, the recall memory's compiled read and
        the place store's, each as ``memories.stimulus`` reads them in turn; None where the brain
        holds another memory or a part the compiled read does not take (``_stimulus`` then reads
        them in turn). A read of the same observations from the same memories as the latest read
        (a lesson's, and the act that follows a lesson that taught nothing) is that read's drive,
        and the memories hold that read."""
        recall, trace, store = self.recall, self.working_memory, self.hippocampus
        if recall is not None:
            recall.compiled_moment = True
        if (
            self.learned_code is not None or recall is None or type(recall) is not Recall
            or recall._device is not None or not recall._compiles(len(x))
            or self.efference is not None or self.memory_choice
            # a held message, long-term records and learned fields: the general path reads them
            or self.message is not None or self.longterm is not None or self.fields is not None
            or (self.history is not None and type(self.history) is not History)
            or (trace is not None and (type(trace) is not Trace or trace._device is not None))
            or (store is not None and (
                type(store) is not SynapticMemory or store._device is not None
                or store.separator is not None or self.memory_choice or self._coded_keys
            ))
        ):
            return None
        if self.hearing is not None:
            self.hearing.compiled_moment = True
        if store is not None:
            store.compiled_moment = True
        self.basal_ganglia.reside(None)
        key = self._read_key(x, code, recall, trace, store) if _moment.SHORTCUTS else None
        held = self.__dict__.get("_read_held")
        if (
            key is not None and held is not None and held[0] == key and recall.last is held[2]
            and recall._attended is held[3] and recall.trace is held[4]
        ):
            return cast(np.ndarray, held[1].copy())
        spans = (
            _moment.drive_spans(self)
            if _moment.SHORTCUTS and code is x and not self.coded_cortex else None
        )
        if spans is not None:  # every part in one pass, as the parts below read in turn
            drive = _moment.moment_drive(self, np.ascontiguousarray(x), spans)
        else:
            drive = np.zeros((len(x), self.connectome.n))
            drive[:, self._sensory_columns] = (
                self._sensed(x, code) * self.brain.neuron_model.stimulus_amplitude
            )
            if trace is not None:
                drive[:, trace._glow_columns] = (
                    trace.amplitude * trace.hearing * trace.trace if len(trace.trace) == len(x)
                    else 0.0
                )
            if self.history is not None:
                drive[:, self.history._glow_columns] = _moment.heard_drive(self.history, len(x))
            recall._stimulate_compiled(drive, x, inplace=True)
            if store is not None:
                drive[:, store._post_columns] += _moment.store_read(
                    store, np.ascontiguousarray(drive[:, store._pre_columns])
                )
        self.__dict__["_read_held"] = (
            key, drive.copy(), recall.last, recall._attended, recall.trace,
            self._read_named(recall, trace, store),
        )
        return drive

    @property
    def _sensory_columns(self) -> slice | np.ndarray:
        """The neurons the observation drives (``_sensed_index``) as a slice where they are one
        range (``stream.columns``)."""
        held = self.__dict__.get("_sensory_held")
        if held is None or held[0] is not self._sensed_index:
            from .stream import columns as contiguous

            held = (self._sensed_index, contiguous(self._sensed_index))
            self.__dict__["_sensory_held"] = held
        return held[1]

    def _read_key(
        self, x: np.ndarray, code: np.ndarray, recall: Recall, trace: Trace | None, store: Any
    ) -> tuple[Any, ...]:
        """What a compiled read reads, by value or by the identity of arrays the memories replace
        when they change: the observations and their code, the slots, the cortex of the moment
        before, the episode and the focus, the maps (``_moment.packed_maps``) and the settings,
        the working trace and the place store."""
        return (
            x.tobytes(), code is x or code.tobytes(), id(recall.keys), id(recall.values),
            id(recall.nexts), id(recall.held), id(recall.previous), id(recall.told),
            id(recall.focus), *map(id, _moment.packed_parts(recall)), recall.hearing,
            recall.amplitude,
            recall.heard, recall.temperature, recall.recency, recall.drive_gain,
            self.brain.neuron_model.stimulus_amplitude,
            # a trace's rows begin again in place (``Trace.reset``), so its values are the key
            None if trace is None else (trace.trace.tobytes(), trace.hearing, trace.amplitude),
            None if store is None else (
                id(store.strength), id(store.mass), id(store.consolidated), store.amplitude,
                store.mass.tobytes(), store.writes,
            ),
            # the heard history's values and gains, which a moment's write changes in place
            None if self.history is None else (
                self.history.trace.tobytes(), self.history.amplitude,
                None if self.history.hearing is None
                else np.asarray(self.history.hearing).tobytes(),
            ),
        )

    def _stimulus(self, x: np.ndarray, code: np.ndarray, *, memory: bool = True,
                  code_phase: BrainState | None = None) -> np.ndarray:
        """The drive of validated observations and their code."""
        kernel = self._memories_kernel(len(x)) if memory else None
        if memory and kernel is None and self._compiled_moment():
            fused = self._compiled_drive(x, code)
            if fused is not None:
                return fused
        drive: Any
        if kernel is not None:
            drive = self._resident_drive(kernel, x, code)
        else:
            drive = np.zeros((len(x), self.connectome.n))
            drive[:, self._sensed_index] = (
                self._sensed(x, code) * self.brain.neuron_model.stimulus_amplitude
            )
        region = self.learned_code
        if region is not None:
            drive = self._unit_read(x, drive, memory=memory, phase=code_phase)
        if memory:
            for held in (self.recall, self.working_memory, self.hippocampus):
                if held is not None:
                    held.reside(kernel)
            self.basal_ganglia.reside(kernel)
            if self.recall is not None:
                self.recall.place(self.brain._mlx)
                self.recall.compiled_moment = self._compiled_moment()
            if self.hippocampus is not None:
                self.hippocampus.compiled_moment = self._compiled_moment()
            if self.hearing is not None:
                self.hearing.compiled_moment = self._compiled_moment()
            # every memory in order; the recall memory's address, before the settle, reads the
            # stream's slots
            drive = self.memories.stimulus(drive, self._read_moment(x, code))
        # a drive made on the device from observations read finite and the memories' own reads:
        # the settles of the moment take it as read (a host array is returned as it is)
        return cast(np.ndarray, _trusted(drive))

    # -- where the brain runs

    @property
    def placement(self) -> dict[str, Any]:
        """Where this brain runs, and why: ``backend``, ``device`` and ``precision``; ``chosen_by``,
        ``"named"`` for a backend the caller named, ``"environment"`` for ``CADENCE_BACKEND`` and
        ``"auto"`` for the rule's choice; ``why``; ``refused``, the devices that refused it on the
        way; ``pending`` while it has not taken its backend (its first moment decides)."""
        graph, held = self.brain, self._placement or {}
        kernel = graph._torch
        precision = "float64" if graph.backend == "cpu" else "float32"
        if kernel is not None:
            precision = str(kernel.dtype).replace("torch.", "")
        out = {
            "backend": graph.backend,
            "device": None if kernel is None else str(kernel.device),
            "precision": precision,
            "chosen_by": held.get("chosen_by", "named"),
            "why": held.get("why", "the backend was named"),
            "refused": list(held.get("refused", ())),
            "pending": self._unplaced,
        }
        if "saved_on" in held:
            out["saved_on"] = held["saved_on"]
        return out

    def _memories_stay_on_host(self) -> bool:
        """Whether an option keeps the moment's memories on the host at every size: several heads,
        a window, the read of the command or of when, the gains, tokens, a slot's strength, a
        separator, a surprise gate, a fade, an episodic vote or a learned code."""
        recall, store = self.recall, self.hippocampus
        return bool(
            self._episodic is not None or self.learned_code is not None
            or self.message is not None or self.longterm is not None
            or (recall is not None and not recall.resides)
            or (store is not None and (store.separator is not None
                                       or getattr(store, "gate_noise", None) is not None
                                       or bool(getattr(store, "fade", 0.0))))
        )

    def _backends_at(self, rows: int) -> list[_Candidate]:
        connectome = self.connectome
        return _fastest_backends(
            rows, connectome.synapses,
            settling=int(np.unique(connectome.post).size),
            apical=self.brain.apical is not None,
            precision=(self._placement or {}).get("precision_named"),
            host_memory=self._memories_stay_on_host(),
            learned_code=self.learned_code is not None,
        )

    def _place_for(self, observations: Any) -> None:
        """Take the backend the rule chooses at the rows of a brain's first moment. Invalid
        observations are the operation's to refuse, and the next moment decides."""
        try:
            rows = len(self._observations(observations, memory=False))  # a count reads nothing
        except (TypeError, ValueError):
            return
        self._place_at(rows)

    def _place_at(self, rows: int) -> None:
        """The first candidate that takes this brain, in place of its host parts; nothing has been
        learned yet that a move could lose, and what a caller changed goes with the checkpoint. A
        device that refuses it is reported, and the CPU path takes every brain."""
        import tempfile

        self._unplaced = False
        held = self._placement = {**(self._placement or {}), "chosen_by": "auto"}
        refused = list(held.get("refused", ()))
        for candidate in self._backends_at(rows):
            if candidate.backend == "cpu":
                held.update(why=candidate.why, refused=refused)
                return
            if self.surprise is not None:  # read on the host: no device takes this brain
                refused.append(f"{candidate.backend}: {_SURPRISE_HOST}")
                continue
            try:
                with tempfile.TemporaryDirectory(prefix="cadence-place-") as folder:
                    path = self.save(Path(folder) / "brain.npz", compressed=False)
                    placed = type(self).load(path, **_place_of(candidate, None))
            except Exception as error:  # a device that refuses the brain is not its failure
                refused.append(f"{candidate.backend}: {error}")
                continue
            # a map the brain reads as a sense stays the object its caller holds
            space = self.space if self._senses is not None and self._senses["space"] else None
            self.__dict__.clear()
            self.__dict__.update(placed.__dict__)
            if space is not None:
                self.space = space
            self._placement = {**held, "why": candidate.why, "refused": refused}
            return

    def _memories_kernel(self, rows: int) -> Any:
        """The kernel whose device holds this brain's memories, its critic and its moments' drives
        at ``rows`` streams, where each of them has a device path and the moment's size pays for it
        (``_memory_on_device``); None otherwise: several heads, a window, the read of the command
        or of when, the gains, tokens, a separator, a surprise gate or an episodic vote keep the
        whole moment's memory on the host."""
        kernel = self.brain._torch if self.brain._torch is not None else self.brain._mlx
        if (
            kernel is None or not _memory_on_device(kernel, rows, self.code_width)
            or self._memories_stay_on_host()
        ):
            return None
        return kernel

    def _resident_drive(self, kernel: Any, x: np.ndarray, code: np.ndarray) -> Any:
        """The sensory part of a moment's drive on the device, where the memories add theirs to it
        and the settle reads it: nothing of it comes to the host."""
        xp = arrays_of(kernel)
        drive = xp.zeros((len(x), self.connectome.n))
        drive[:, xp.columns(kernel.index_of(self._sensed_index))] = kernel.observed(
            self._sensed(x, code)
        ) * self.brain.neuron_model.stimulus_amplitude
        return drive

    # -- independent-sample convenience operations (no mode switch)

    def fit(
        self,
        observations: Any,
        labels: Any,
        *,
        epochs: int = 30,
        batch: int = 32,
    ) -> list[float]:
        """Teach independent samples; return qualified training accuracy after each epoch.

        ``fit`` begins with ``reset(keep=("arousal",))``: every stream starts afresh and the
        arousal state stays as it is, since a control on independent samples does not change
        a life.

        With a learned code a row's drive reads the weights the lessons move (the code's
        projections onto its readers), so each minibatch's drive is made when its lesson
        begins, under the parameters of that step, as ``predict`` makes it. Without one the
        drive of a row is fixed and is made once for the whole fit."""
        coded = self.learned_code is not None
        x = self._observations(observations, memory=False)
        labels = self.learner._labels(np.asarray(labels))
        if len(labels) != len(x):
            raise ValueError("observations and labels must have the same batch size")
        for name, value, minimum in (("epochs", epochs, 0), ("batch", batch, 1)):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}")
        # every argument is valid before anything is read: a refused fit leaves the brain
        drive = None if coded else self.stimulus(x, memory=False)
        if self._unplaced:
            self._place_at(min(batch, len(labels)))
        # Supervision changes the parameters under any previously cached decision.
        self.reset(keep=("arousal",))
        history = []
        for _ in range(epochs):
            order = self.rng.permutation(len(labels))
            for start in range(0, len(labels), batch):
                rows = order[start : start + batch]
                taught = self.stimulus(x[rows], memory=False) if drive is None else drive[rows]
                self.learner.step(taught, labels[rows])
            history.append(self.accuracy(x, labels))
        return history

    def _equilibrate(
        self, drive: np.ndarray, state: BrainState | None, *, budget: int, tolerance: float,
        live_code: bool = True,
    ) -> Equilibrium:
        """One bounded free solve, with underrelaxation if fast repair does not qualify.

        Finite learners retain the one half-step fallback. Qualified learners
        use their declared damping count, with identical model equations and
        parameters, within the caller's exact total sweep budget.
        This numerical fallback is independent of optional observer wiring.
        """
        from .brain import _copy_state

        cfg = self.learner.config
        brain = self.brain
        if live_code:
            state = self._warm(drive, state)  # the continuing moment owns this phase
        if cfg.qualified:
            return brain.equilibrate(
                drive,
                state=_copy_state(state),
                budget=budget,
                tolerance=tolerance,
                damping=cfg.damping,
            )
        first_budget = budget if budget < 2 else (budget + 1) // 2
        # on the host a solve copies what it continues from, and MLX never writes an array; a
        # torch state stays apart, as it is
        own = type(brain).equilibrate is not NeuralGraph.equilibrate  # a subclass's own solve
        options: dict[str, Any] = {"fast": True} if cfg.fast_settle and not own else {}
        phase = None
        if options and _moment.SHORTCUTS and self._compiled_moment():
            phase = brain._fast_equilibrate(drive, state, first_budget, tolerance)
        if phase is None:
            phase = brain.equilibrate(
                drive, state=state if brain.backend != "torch" else _copy_state(state),
                budget=first_budget, tolerance=tolerance, **options,
            )
        if np.all(phase.qualified) or phase.steps >= budget:
            return phase
        if not all(
            np.isfinite(value).all()
            for value in (phase.state.v, phase.state.activation, phase.state.adaptation)
        ):
            return phase
        # the graph's own numerical copy at the half step (a subclass's override aside): on torch
        # it settles on the kernel of that step the live kernel keeps
        damped = NeuralGraph._with_dt(brain, brain.neuron_model.dt / 2)
        following = damped.equilibrate(
            drive, state=_copy_state(phase.state), budget=budget - phase.steps, tolerance=tolerance
        )
        residual = brain.residual(drive, following.state)
        return Equilibrium(
            following.state,
            residual,
            phase.steps + following.steps,
            tolerance,
            residual_checks=phase.residual_checks + following.residual_checks + 1,
            damping_halvings=1,
        )

    def _read_judged(
        self, drive: np.ndarray, state: BrainState | None, operation: str
    ) -> BrainState | None:
        """The settle a surprise lesson judged by, when this solve is the same one: its drive
        and its warm state to the bit, under the same parameters and settings. A solve is a
        function of these, so its state and its report are the ones a second solve makes: a
        lesson that taught no row costs the act that follows no settle of its own. The report
        states the sweeps the state took. It is read once."""
        held, self._judged = self._judged, None
        if held is None:
            return None
        graph = self.brain
        if (
            held[0] is graph
            and held[1] is graph._efficacy
            and held[2] is graph._bias
            and held[3] is self.learner.config
            and held[4] == operation
            and held[5] is state
            and held[6] == drive.tobytes()
            and (state is None or held[7] == (state.v.tobytes(), state.adaptation.tobytes()))
        ):
            self._last_settlement = MappingProxyType(held[9])
            return cast(BrainState, held[8])
        return None

    def _settlement(
        self, operation: str, residual: np.ndarray, steps: int, checks: int, row_sweeps: int
    ) -> dict[str, Any]:
        """The report of a fast solve that qualified every row (``last_settlement``)."""
        cfg = self.learner.config
        rows = tuple(residual.tolist())
        assert cfg.tolerance is not None
        return {
            "operation": operation,
            "qualified": True,
            "row_qualified": (True,) * len(rows),
            "residual": rows,
            "max_residual": max(rows),
            "steps": int(steps),
            "budget": int(cfg.free_steps),
            "tolerance": float(cfg.tolerance),
            "residual_checks": int(checks),
            "damping_halvings": 0,
            "stagnation_checks": 0,
            "row_sweeps": int(row_sweeps),
        }

    def _one_call(self, rows: int, begun: bool = True) -> bool:
        """Whether a greedy act and a lesson's judgment of ``rows`` streams each run as one
        compiled call (``_moment.one_call``): the compiled moment's brain as ``_compiled_drive``,
        ``_lean_qualified``, ``_moment.free_solve`` and ``_greedy_choice`` take it, each of its
        memories on the host. Without ``begun`` the streams may begin at this moment: the recall
        memory then holds no slot of this batch, reads silence and is begun by its write."""
        recall, trace, store = self.recall, self.working_memory, self.hippocampus
        agent, cfg, graph = self.basal_ganglia, self.learner.config, self.brain
        model = graph.neuron_model
        if (
            recall is None or type(recall) is not Recall or recall._device is not None
            or self.learned_code is not None or self.sparse_code is not None
            or self.efference is not None or self.memory_choice
            or self.message is not None or self.longterm is not None or self.fields is not None
            or (self.history is not None and type(self.history) is not History)
            or self._episodic is not None or self.coded_cortex
            or cfg.tolerance is None or cfg.qualified or not cfg.fast_settle or cfg.rehearsal
            or self.learner.slot_count != 1 or type(agent).act is not ActorCritic.act
            or type(graph).equilibrate is not NeuralGraph.equilibrate
            or model.adaptation is not None or model.dt != 1.0
            or (trace is not None and (type(trace) is not Trace or trace._device is not None))
            or (store is not None and (
                type(store) is not SynapticMemory or store._device is not None
                or store.separator is not None or self._coded_keys
            ))
        ):
            return False
        recall.compiled_moment = True
        if not recall._compiles(rows, begun) or not graph._solves_compiled():
            return False
        if self.hearing is not None:
            self.hearing.compiled_moment = True
        if store is not None:
            store.compiled_moment = True
        agent.reside(None)
        return True

    def _unjudged(self, state: BrainState | None) -> bool:
        """Before a one-call solve: whether no solve a lesson judged by can be this one, as
        ``_read_judged`` finds it, short of comparing the drive. A kept solve of another graph,
        setting or warm state is dropped, as ``_read_judged`` drops it; one only its drive
        decides stays for the passes in turn to read (False)."""
        held = self._judged
        if held is None:
            return True
        graph = self.brain
        if (
            held[0] is graph and held[1] is graph._efficacy and held[2] is graph._bias
            and held[3] is self.learner.config and held[4] == "act" and held[5] is state
        ):
            return False
        self._judged = None
        return True

    def _act_compiled(self, x: np.ndarray) -> np.ndarray | None:
        """A greedy act of the compiled moment in one compiled call (``_moment.one_call``): the
        read, the free solve, the choice, the working trace's step and the write. The same
        action, state, report and memories to the bit as ``_settled`` and ``_greedy_choice`` in
        turn; None where the brain, the moment or the solve takes those (nothing of the stream
        has changed then). An act on what the latest read read (after a lesson) reads that
        read's drive and the lesson's solve, as those do."""
        rows = len(x)
        if not self._one_call(rows, begun=False):
            return None
        recall, trace, agent = self.recall, self.working_memory, self.basal_ganglia
        assert recall is not None
        spans, after = _moment.drive_spans(self), _moment.after_spans(self)
        if spans is None or after is None:
            return None
        state = self._activity()
        held = self.__dict__.get("_read_held")
        if held is not None and recall.last is held[2]:
            # the latest read may be this one: its drive, and the solve a lesson judged by
            key = self._read_key(x, x, recall, trace, self.hippocampus)
            if held[0] == key and recall._attended is held[3] and recall.trace is held[4]:
                free = self._read_judged(held[1], state, "act")
                if free is None:
                    return None
                # the read's own observations, which these equal to the bit (the key): the
                # write then takes the read's moment as it is, in the choice's pass
                if held[2] is not None:
                    x = held[2].event
                self._coded_moment = (x, x, None, x, None)
                return self._greedy_choice(x, held[1], free)
        if not self._unjudged(state):
            return None
        found = _moment.one_call(self, x, state, 0, spans, after)
        if found is None or found[3][0] != 0:
            return None
        c, rooms, _, out, begun = found
        (_, drive, key, q, attention, ports, v, a, s, residual, used, checks, taken, row_sweeps,
         action, clear, stepped, source, cortex, focus) = out
        if begun:
            attention.flags.writeable = False
            recall._attended = attention
        else:  # streams that begin read nothing
            recall._attended = None
        recall._head_reads = None
        if recall.drive_gain:
            recall.trace = ports
        free = BrainState(v=v, activation=s, adaptation=a, steps=taken)
        self._last_settlement = MappingProxyType(
            self._settlement("act", residual, used, checks, row_sweeps)
        )
        self._coded_moment = (x, x, None, x, None)
        agent._free = free
        agent._free_brain = self.brain
        agent._drive = drive
        self._prepared = None
        self._awaiting = None
        agent._pending = None
        agent._pending_memory = None
        agent._pending_hearing = None
        agent._pending_entropy = None
        if not clear:
            action = np.argmax(agent.probabilities(free, None, bias=None), axis=-1)
        chosen: np.ndarray = np.asarray(action, dtype=np.int64)
        if trace is not None:
            if len(trace.cold) != rows:  # a trace of another batch began at zero
                trace.cold = np.ones(rows, dtype=bool)
            trace.trace = stepped
            trace.last = source
            trace.cold[:] = False
        if self.history is not None:
            # the observation acted on joins the heard past, as ``_choose`` hears it
            self.history.hear(self._heard(x, x))
        if rooms is not None:
            _moment.written(recall, rooms, rows, focus, cortex)
        else:  # the general write: it begins the streams, or makes the room behind the slots
            recall.last = _Moment(x, c, q, key, x) if begun else None
            recall.witness(x, free, None)
        if self._episode_moments:
            self._episode_moments, self._episode_told = [], np.zeros(0, dtype=np.int64)
        self._moment = None
        self._moment_code = None
        return chosen

    def _judge_compiled(
        self, x: np.ndarray, labels: np.ndarray, whole: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None] | None:
        """A surprise lesson's read and judging solve of the compiled moment in one compiled
        call (``_moment.one_call``): the drive, the brain's own answer, each row's most
        active motor neuron on the settle its act reads, and the rows whose answer differs from
        their ``labels`` (None for labels of another kind than the answer's). The same drive,
        answer, report and kept solve to the bit as ``_compiled_drive`` and ``_qualified`` in
        turn; None where the brain, the moment or the solve takes those (nothing has changed
        then). With ``whole`` a lesson that teaches a row runs in one call next
        (``_moment.taught_lesson``): it changes what the read and the solve were made from, so
        neither is kept for the act that follows, which makes its own."""
        rows = len(x)
        recall, trace, store = self.recall, self.working_memory, self.hippocampus
        if (
            not self.learner.config.surprise or not self._one_call(rows)
            or recall is None or recall.tokens is not None
        ):
            return None
        spans, motor = _moment.drive_spans(self), _moment.motor_spans(self)
        if spans is None or motor is None:
            return None
        state = self._activity()
        held = self.__dict__.get("_read_held")
        if held is not None and recall.last is held[2]:
            return None  # the latest read may be this one: the passes in turn read it
        if not self._unjudged(state):
            return None
        found = _moment.one_call(self, x, state, 1, spans, motor)
        if found is None or found[3][0] != 0:
            return None
        c, _, _, out, _ = found
        _, drive, key, q, attention, ports, v, a, s, residual, used, checks, taken = out[:13]
        row_sweeps, answer = out[13:15]
        recall.last = _Moment(x, c, q, key, x)
        attention.flags.writeable = False
        recall._attended = attention
        recall._head_reads = None
        if recall.drive_gain:
            recall.trace = ports
        report = self._settlement("act", residual, used, checks, row_sweeps)
        self._last_settlement = MappingProxyType(report)
        self._coded_moment = (x, x, None, x, None)
        differs = None
        if (
            isinstance(labels, np.ndarray) and labels.dtype == np.int64
            and labels.shape == answer.shape
        ):
            differs = answer != labels  # ``Learner._differs`` of one slot
            if whole and differs.any():
                return drive, answer, differs
        self.__dict__["_read_held"] = (
            self._read_key(x, x, recall, trace, store), drive.copy(), recall.last,
            recall._attended, recall.trace, self._read_named(recall, trace, store),
        )
        free = BrainState(v=v, activation=s, adaptation=a, steps=taken)
        graph = self.brain
        self._judged = (
            graph, graph._efficacy, graph._bias, self.learner.config, "act", state,
            drive.tobytes(),
            None if state is None else (state.v.tobytes(), state.adaptation.tobytes()),
            free, report,
        )
        return drive, answer, differs

    def _read_named(self, recall: Recall, trace: Trace | None, store: Any) -> Any:
        """What ``_read_key`` names by identity, held with the key so that an identity is never
        a freed object's."""
        return (
            recall.keys, recall.values, recall.nexts, recall.held, recall.previous, recall.told,
            recall.focus, _moment.packed_parts(recall), None if trace is None else trace.trace,
            None if store is None else (store.strength, store.mass, store.consolidated),
            None if self.history is None else self.history.trace,
        )

    def _lean_qualified(
        self, drive: np.ndarray, state: BrainState | None, operation: str, judges: bool = False
    ) -> BrainState | None:
        """``_qualified`` of the compiled moment where its first solve qualifies every row, in
        the calls its compiled path makes (``_moment.free_solve``): the same state, report and
        bits; None where the solve takes another path or a row needs the rescue (the caller
        then qualifies the drive, whose first solve is this one)."""
        cfg = self.learner.config
        graph = self.brain
        if (
            cfg.tolerance is None or cfg.qualified or not cfg.fast_settle
            or self.learned_code is not None
            or type(graph).equilibrate is not NeuralGraph.equilibrate
        ):
            return None
        read = self._read_judged(drive, state, operation)
        if read is not None:
            return read
        budget = cfg.free_steps
        phase = _moment.free_solve(
            graph, drive, state, budget if budget < 2 else (budget + 1) // 2, cfg.tolerance
        )
        if phase is None or not (phase.residual <= phase.tolerance).all():
            return None
        report = self._settlement(
            operation, phase.residual, phase.steps, phase.residual_checks, phase.row_sweeps
        )
        self._last_settlement = MappingProxyType(report)
        if judges:
            self._judged = (
                graph, graph._efficacy, graph._bias, cfg, operation, state, drive.tobytes(),
                None if state is None else (state.v.tobytes(), state.adaptation.tobytes()),
                phase.state, report,
            )
        return cast(BrainState, phase.state)

    def _qualified(
        self, drive: np.ndarray, state: BrainState | None = None, *, operation: str = "answer",
        judges: bool = False,
    ) -> BrainState:
        """Check the complete current graph before publishing an answer. A solve that does not
        qualify within ``free_steps`` continues once from where it stopped on the damping
        ladder: another ``free_steps`` sweeps in equal shares at the full step and at
        successively halved steps (the learner's ``damping`` halvings, at least one); only then
        is the answer refused. A solve that ended with a value that is not finite, or a budget
        of no sweeps, is refused without one. The rescue changes nothing where the first solve
        qualifies; the report counts its sweeps (``rescue_steps``) and sums both solves' sweeps
        and checks. A solve that ``judges`` a lesson is kept for the same solve next
        (``_read_judged``)."""
        from .brain import _copy_state

        cfg = self.learner.config
        if cfg.tolerance is None:
            raise ValueError("Brain answers require a finite residual tolerance")
        if _moment.SHORTCUTS and self._compiled_moment():
            lean = self._lean_qualified(drive, state, operation, judges)
            if lean is not None:
                return lean
        read = self._read_judged(drive, state, operation)
        if read is not None:
            return read
        if operation == "predict" and self.learned_code is not None:
            phase = self._equilibrate(drive, state, budget=cfg.free_steps, tolerance=cfg.tolerance,
                                      live_code=False)
        else:
            phase = self._equilibrate(drive, state, budget=cfg.free_steps, tolerance=cfg.tolerance)
        rescue, rescued = 0, False
        # a budget of no sweeps has no rescue of as many
        if cfg.free_steps > 0 and not phase.qualified.all() and all(
            np.isfinite(np.asarray(value)).all()
            for value in (phase.state.v, phase.state.activation, phase.state.adaptation)
        ):
            before = phase
            phase = self.brain.equilibrate(
                drive,
                state=_copy_state(phase.state),
                budget=cfg.free_steps,
                tolerance=cfg.tolerance,
                damping=max(int(cfg.damping), 1),
            )
            rescue, rescued = int(phase.steps), True
            # the work of both solves; the halvings are the rescue's, whose ladder decided
            phase = replace(
                phase,
                steps=int(before.steps) + rescue,
                residual_checks=int(before.residual_checks) + int(phase.residual_checks),
                stagnation_checks=int(before.stagnation_checks) + int(phase.stagnation_checks),
            )
        rows = tuple(phase.qualified.tolist())
        residual = tuple(phase.residual.tolist())
        report: dict[str, Any] = {
            "operation": operation,
            "qualified": all(rows),
            "row_qualified": rows,
            "residual": residual,
            "max_residual": max(residual),
            "steps": int(phase.steps),
            "budget": int(cfg.free_steps),
            "tolerance": float(phase.tolerance),
            "residual_checks": int(phase.residual_checks),
            "damping_halvings": int(phase.damping_halvings),
            "stagnation_checks": int(phase.stagnation_checks),
        }
        if rescue:
            report["rescue_steps"] = rescue
        if phase.row_sweeps is not None:
            report["row_sweeps"] = int(phase.row_sweeps)
        if self.learned_code is not None and self._code_settlement is not None:
            report.update(self._code_settlement)  # the code phase this settle started from
        self._last_settlement = MappingProxyType(report)
        if not all(rows):
            raise RuntimeError(
                f"brain did not settle within {cfg.free_steps} steps"
                + (" and a rescue of as many" if rescued else "")
                + f": residual={float(np.max(phase.residual)):.6g}, "
                f"tolerance={cfg.tolerance:g}; no action issued"
            )
        graph = self.brain
        if judges and graph.backend == "cpu" and self.learned_code is None:
            self._judged = (
                graph, graph._efficacy, graph._bias, cfg, operation, state, drive.tobytes(),
                None if state is None else (state.v.tobytes(), state.adaptation.tobytes()),
                phase.state, report,
            )
        return phase.state

    def _choices(self, state: BrainState) -> np.ndarray:
        """The most active motor neuron per output slot: ``(batch,)`` for one slot,
        ``(batch, slots)`` when the motor neurons split into several readouts."""
        out = state.part(self.motor_index)
        learner = self.learner
        if learner.slot_count > 1 and learner.slot_size == 0:  # unequal slots: one argmax each
            choice = [
                np.argmax(out[:, offset : offset + size], axis=1)
                for offset, size in zip(learner.slot_offsets, learner.slot_sizes, strict=True)
            ]
            return np.asarray(np.stack(choice, axis=1), dtype=np.int64)
        if learner.slot_count > 1:
            out = out.reshape(len(out), learner.slot_count, learner.slot_size)
        return np.asarray(np.argmax(out, axis=-1), dtype=np.int64)

    def predict(self, observations: Any) -> np.ndarray:
        """Qualified independent observations, without reading or changing live memory.

        One choice per output slot: ``(batch,)`` for one slot, ``(batch, slots)``
        when ``slots`` split the motor neurons, matching ``act`` and ``step``."""
        with self._code_attempt():
            state = self._qualified(self.stimulus(observations, memory=False), operation="predict")
        return self._choices(state)

    def accuracy(self, observations: Any, labels: Any) -> float:
        x = self._observations(observations, memory=False)
        expected = self.learner._labels(np.asarray(labels))
        if len(expected) != len(x):
            raise ValueError("observations and labels must have the same batch size")
        hits = 0
        for start in range(0, len(x), 256):
            predicted = self.predict(x[start : start + 256])
            wanted = expected[start : start + 256]
            hits += int(np.sum(predicted == wanted.reshape(predicted.shape)))
        return hits / expected.size

    # -- ongoing interaction

    @_moment_of_life
    @_operation
    def step(
        self,
        observations: Any,
        *,
        reward: Any = None,
        done: Any = None,
        teacher: Any = None,
        salience: Any = None,
        bootstrap: Any = None,
        rest: Any = None,
    ) -> np.ndarray:
        """One operating mode: observe, learn from the last outcome, and act again.

        Reward/done describe the preceding action; an omitted reward means no
        reward event on a real transition (zero), not an unknown outcome. Wait for
        the issued action to finish before the next call. ``teacher`` labels the
        current observation. The reward is credited to the action ``step`` issued.
        Where a teacher's or caregiver's action ran in its place, the issued action has
        no outcome: replace it with ``act(observations, greedy=True)``, which learns
        nothing from it, and teach the shown action with
        ``lesson(observations, labels)``; the next ``step`` then takes no reward.
        Reported to ``step``, the shown action's reward, or the zero of an omitted one,
        would credit an action that did not run. A moment in which a teacher acts can
        also be taught with ``lesson`` followed by a greedy ``act``, in place of
        ``step``. The first call has no previous action to reward. Later calls retain
        the batch's row identities; call ``reset`` before starting different streams.
        Salience is nonnegative, per row, and defaults to absolute reward for consolidation.
        There is no training/inference switch. For a frozen measurement use a
        separate instance's ``predict``/greedy ``act``. If the next action fails
        to settle, already accepted feedback remains learned. Retry with ``act``
        after adjusting the solver; do not submit that outcome a second time.

        ``rest`` takes a rest (``rest()``, with ``recall_consolidation``) at its place in the
        moment, after the preceding action's outcome is learned and before the moment's act,
        where no action awaits an outcome: True for a rest as ``rest()`` takes it, a count
        for at most that many lessons, or a mapping of ``rest``'s arguments. Its report is
        ``last_rest``.
        """
        x = self._observations(observations)
        batch = len(x)
        resting = self._rest_arguments(rest)
        current = self.basal_ganglia.state
        if current is not None and _batch_of(current) != batch:
            raise ValueError("action batch must match the live streams; reset for new streams")
        r = np.zeros(batch) if reward is None else np.asarray(reward, dtype=float)
        ended = np.zeros(batch, bool) if done is None else np.asarray(done)
        if r.shape != (batch,) or not np.isfinite(r).all():
            raise ValueError("reward must be a finite vector matching the observation batch")
        if ended.shape != (batch,) or ended.dtype != np.bool_:
            raise ValueError("done must be a boolean vector matching the observation batch")
        importance = SynapticMemory.salience_vector(
            np.abs(r) if salience is None else salience, batch
        )
        labels = None if teacher is None else self.learner._labels(np.asarray(teacher), open=True)
        if labels is not None and len(labels) != batch:
            raise ValueError("teacher must match the observation batch")
        if labels is not None:
            self._open_labels(labels)
        if bootstrap is not None:
            bootstrap = np.asarray(bootstrap, dtype=float)
            if bootstrap.shape != (batch,) or not np.isfinite(bootstrap).all():
                raise ValueError("bootstrap must be a finite vector matching the batch")
        pending = self.basal_ganglia._pending is not None
        if not pending and (reward is not None or done is not None or bootstrap is not None):
            raise RuntimeError("feedback needs a preceding action; start with step(observations)")
        # All feedback and demonstrations are checked before changing any state.
        if pending:
            supplied = None if salience is None else importance
            self.last_learning = self.learn(r, ended, x, bootstrap=bootstrap, salience=supplied)
            if self.bound is not None and reward is not None:  # the record of the moment paid
                self.bound.pay(r)
        else:
            self.last_learning = {}
        if resting is not None:  # the outcome is learned and nothing is pending
            self.rest(**resting)
        if labels is not None:
            self._lesson(x, labels)
        return self.act(x)

    @_operation
    def lesson(
        self,
        observations: Any,
        labels: Any = None,
        *,
        targets: Any = None,
        weights: Any = None,
        record_demo: Any = True,
    ) -> dict[str, float]:
        """Teach the labels of the present observations without acting on them.

        This is the lesson ``step(..., teacher=labels)`` gives before its act: the drive reads
        every memory the act reads, the free phase starts from the stream's activity the act
        settles from (rest after ``reset`` and for streams that have not acted), under
        ``learning_surprise`` the rows are judged by the act the brain would issue, its
        complete greedy choice on the settle the act reads (with ``memory_choice`` the readout
        with the episodic vote), and with a recall memory the address lesson follows at the
        taught rows. A row the brain would answer as shown is
        no surprise and gets no lesson, also where its episodic memory turns a wrong cortical
        answer into the right act: consolidating the cortex under an answer the memory
        supports is another objective than teaching by surprise, and a lesson-only curriculum
        leaves the cortex untaught on those rows. An episodic memory that remembers
        demonstrations records the taught rows. Returns the teaching report (with a
        recall memory, ``address_rows``, ``address_error`` and ``address_refused`` too, and
        with its position term ``position_rows`` and ``position_refused``; with several heads
        the rows and refusals are summed over them), which
        ``last_learning`` holds with the ``demonstration_`` prefix; a refused phase raises
        ``LearningPhaseError`` and leaves the parameters and memories as they were. The next
        ``act`` settles afresh under the changed parameters and writes the moment. The streams
        are the live ones; an action whose sampled outcome is pending is refused, since its
        eligibility belongs to the parameters before the lesson: report the outcome first
        (``step`` or ``learn``).

        With several motor slots a label of -1 (``cadence.learning.OPEN``) leaves that slot
        open at that row: the lesson neither judges the slot nor pulls it (its target in the
        nudged phases is what the slot says in the lesson's own free phase), so a row that has
        no answer for a slot teaches the slot nothing. A row labels at least one slot.
        ``recall_tokens`` requires every slot's label. With ``memory_choice=True``, every row
        offered to the episodic demonstration store also requires a complete action.
        ``record_demo=False`` excludes this lesson from that store. A boolean per row selects
        which complete actions may be recorded. The cortex and the recall heads still receive
        the lesson, and the episodic vote still participates in its surprise judgment and in
        subsequent choices. Outcomes of issued actions follow their ordinary reward path.

        ``targets``, in place of ``labels``, teaches a distribution over the actions per row,
        ``(rows, actions)`` (with several motor slots each slot's columns side by side, each
        slot's summing to one): the nudged phases pull the motor neurons toward it as they pull
        toward a label, and a one-hot row teaches as its label does. Its use is distillation:
        a search's visit shares, or a teacher brain's motor activations made a distribution. A
        distribution has no single answer to agree with, so under ``learning_surprise`` every
        row of targets is taught; an episodic memory records no demonstration from them, and
        a brain with ``recall_tokens`` or ``learning_rehearsal`` refuses them. ``weights``, one
        nonnegative number per row, scales each row's pull, and with it the row's share of the
        update: a weight of one is the lesson without weights, a weight of zero teaches the row
        nothing. Its use is balance: rare classes or critical positions weigh more. The
        rehearsal replays its rows at weight one, so a brain with ``learning_rehearsal``
        refuses weights other than one.
        """
        x = self._observations(observations)
        if isinstance(record_demo, (bool, np.bool_)):
            record_demo = bool(record_demo)
        else:
            record_demo = np.asarray(record_demo)
            if record_demo.shape != (len(x),) or record_demo.dtype != np.bool_:
                raise ValueError("record_demo must be a boolean or one boolean per observation")
        recording = _demo_options(record_demo)
        labels, targets, weights = self._lesson_arguments(x, labels, targets, weights, **recording)
        current = self.basal_ganglia.state
        if current is not None and _batch_of(current) != len(x):
            raise ValueError("lesson batch must match the live streams; reset for new streams")
        if self.basal_ganglia._pending is not None:
            raise RuntimeError(
                "a sampled action awaits its outcome; report it with step or learn first"
            )
        acted = self._acted
        if (
            self.recall is not None
            and acted is not None
            and acted[1] is current
            and np.array_equal(acted[0], x)
        ):
            warnings.warn(
                "lesson on the observations the brain just acted on: the act already wrote "
                "this moment to the recall memory, so the lesson reads the moment itself, its "
                "successor still empty. Teach before acting, as step(..., teacher=labels) "
                "orders them. A world whose next moment looks the same as this one is already "
                "in that order, and this does not apply to it.",
                RuntimeWarning,
                stacklevel=3,  # the caller, past the operation wrapper
            )
        self.last_learning = {}
        return self._given_lesson(x, labels, targets, weights, **recording)

    def _live_lesson(self, x: np.ndarray, lesson: Any) -> tuple[np.ndarray, Any]:
        """``live``'s ``lesson=(targets, weights)``, validated as ``lesson`` takes them: the
        targets and the weights (a number is the row's)."""
        try:
            targets, weights = lesson
        except (TypeError, ValueError):
            raise ValueError("lesson is a pair (targets, weights)") from None
        if weights is not None:
            weights = np.asarray(weights, dtype=float).reshape(-1)
        _, targets, weights = self._lesson_arguments(x, None, targets, weights)
        assert targets is not None
        return targets, weights

    def _given_lesson(
        self, x: np.ndarray, labels: np.ndarray | None, targets: np.ndarray | None,
        weights: np.ndarray | None, *, record_demo: Any = True,
    ) -> dict[str, float]:
        """A lesson of validated arguments at the moment ``x``, the fields learning from its
        frames: ``lesson``'s, and ``live``'s with ``lesson=``."""
        report = dict(self._lesson(x, labels, targets=targets, weights=weights,
                                   **_demo_options(record_demo)))
        if self.fields is not None:  # a row of weight zero supplies no training frame
            frames = x[:, : self.fields.inputs]
            if weights is not None:
                frames = frames[weights > 0]
            if len(frames):
                self.fields.learn(frames)
        return report

    def _lesson_arguments(
        self, x: np.ndarray, labels: Any, targets: Any, weights: Any, *, record_demo: Any = True
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """A lesson's labels or targets and its weights for the moment ``x``, validated as
        ``lesson`` takes them, refused before anything changes; a weight of one everywhere is
        the lesson without weights."""
        if (labels is None) == (targets is None):
            raise ValueError("a lesson takes labels or targets, one of the two")
        cfg = self.learner.config
        if labels is not None:
            labels = self.learner._labels(np.asarray(labels), open=True)
            if len(labels) != len(x):
                raise ValueError("labels must match the observation batch")
            self._open_labels(labels, **_demo_options(record_demo))
        else:
            targets = np.asarray(targets, dtype=float)
            self.learner.soft_targets(targets)  # refused before anything changes
            if len(targets) != len(x):
                raise ValueError("targets must match the observation batch")
            if cfg.rehearsal:
                raise ValueError(
                    "learning_rehearsal replays the labels of lessons; teach targets to a brain "
                    "without it"
                )
            if self.recall is not None and self.recall.tokens is not None:
                raise ValueError(
                    "recall_tokens judges a lesson's rows by their labels; teach targets to a "
                    "brain without declared tokens"
                )
        if weights is not None:
            weights = np.asarray(weights, dtype=float)
            if weights.shape != (len(x),) or not np.isfinite(weights).all() or (
                weights < 0
            ).any():
                raise ValueError("weights must be one finite nonnegative number per row")
            if np.all(weights == 1.0):
                weights = None  # the lesson without weights, to the bit
            elif cfg.rehearsal:
                raise ValueError(
                    "learning_rehearsal replays its rows at weight one; weigh the lessons of a "
                    "brain without it"
                )
        return labels, targets, weights

    def _lesson(
        self,
        x: np.ndarray,
        labels: np.ndarray | None,
        *,
        targets: np.ndarray | None = None,
        weights: np.ndarray | None = None,
        record_demo: Any = True,
    ) -> dict[str, float]:
        """The lesson of validated observations and labels (or targets, and weights);
        ``last_learning`` takes its report with the ``demonstration_`` prefix."""
        if self.learned_code is None:  # ``_code_attempt`` without a code: the moment alone
            moment = self._coded_moment
            try:
                return self._teach(x, labels, targets=targets, weights=weights,
                                   **_demo_options(record_demo))
            except BaseException:
                self._coded_moment = moment
                raise
        with self._code_attempt():
            return self._teach(x, labels, targets=targets, weights=weights,
                               **_demo_options(record_demo))

    def _open_labels(self, labels: np.ndarray, *, record_demo: Any = True) -> bool:
        """Whether a lesson's labels leave a motor slot open (a label of -1, with several
        slots): refused, before anything changes, where a memory keeps or judges every slot of
        a shown action (``recall_tokens``, the episodic records' demonstrations)."""
        if labels.ndim != 2 or not labels.size or labels.min() >= 0:
            return False
        if self.recall is not None and self.recall.tokens is not None:
            raise ValueError(
                "recall_tokens judges a lesson's rows by every slot's label; label every slot "
                "of a brain with declared tokens"
            )
        episodic = self._episodic
        if (episodic is not None and episodic.demonstrations
                and np.any(record_demo & np.any(labels < 0, axis=1))):
            raise ValueError(
                "the episodic records keep a shown action's every slot; label every slot of a "
                "brain with an episodic memory"
            )
        return True

    def _token_rows(self, labels: np.ndarray) -> np.ndarray | None:
        """Per row, whether a label names an action that is a token (``recall_tokens``), or
        None for a brain without declared tokens. With several output slots a row is a token
        row where any slot's label is one."""
        recall = self.recall
        if recall is None or recall.tokens is None:
            return None
        tokens = np.asarray(recall.tokens) >= 0
        sizes = np.asarray(self.learner.slot_sizes)
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        chosen = np.asarray(labels, dtype=np.int64).reshape(len(labels), -1) + starts[None, :]
        return np.asarray(tokens[chosen].any(axis=1))

    def _teach(
        self,
        x: np.ndarray,
        labels: np.ndarray | None,
        *,
        replayed: bool = False,
        targets: np.ndarray | None = None,
        weights: np.ndarray | None = None,
        record_demo: Any = True,
    ) -> dict[str, float]:
        """The provisional code phase and the local demonstration consuming it. A ``replayed``
        lesson (``learning_rehearsal``) teaches the cortex and the recall read as any lesson
        does; the episodic records take no demonstration from it, since nothing was shown
        again, and it rehearses nothing. ``targets`` (with ``labels`` None) teach every row
        and show no single action; ``weights`` scale the rows' pulls (``lesson``)."""
        from .learning import LearningPhaseError

        batch = len(x)
        drive = None
        judged = None
        if (
            _moment.SHORTCUTS and self.learned_code is None and self.sparse_code is None
            and self.fields is None and self._compiled_moment()
        ):  # the compiled moment's read without the general path's layers (``_settled``)
            # a lesson by slot (``learning_surprise_slots``) leaves agreeing slots open, which
            # the general path's phases do: no lesson of several slots in one call then
            by_slot = self.learner.config.surprise_slots and self.learner.slot_count > 1
            if _moment.ONE_CALL and labels is not None and not (labels.size and labels.min() < 0):
                # with the judging solve, in one call (the general path judges open slots)
                judged = self._judge_compiled(
                    x, labels, _moment.ONE_LESSON and weights is None and not by_slot
                )
            if judged is not None:
                drive = judged[0]
            else:
                self._coded_moment = (x, x, None, x, None)
                drive = self._compiled_drive(x, x)
        if drive is None:
            self._prepare(x)
            drive = self._moment_drive(x)
        code = self._coded(x)
        place = self._placed(x)
        key = self._decision_key(code)  # of the decision the lesson is shown for
        answer = None
        tokens = None if labels is None else self._token_rows(labels)
        matched = 0.0  # the slots, over every row, the judging answer gives as shown
        if judged is not None:
            answer = judged[1]
            matched = _matched_slots(answer, labels)
        elif self.learner.config.surprise and labels is not None:
            # the brain's own answer, the act it would issue: its complete greedy choice on the
            # settle its act reads, warm from the stream, with the episodic vote under the
            # decision's own key; a row that answer already gives as shown is no surprise
            answer = self._greedy(
                self._qualified(drive, self._activity(), operation="act", judges=True), place, key
            )
            if tokens is not None and not tokens.all():
                # with declared tokens, a row whose answer is no token (a yes or a no, a
                # count) is taught at every lesson: judged only where wrong, the lessons of a
                # judgment between two classes carry one class at a time and never the
                # comparison that separates them
                answer = np.where(
                    tokens.reshape((-1,) + (1,) * (np.ndim(answer) - 1)), answer, -1
                )
            # after the mask: a row taught at every lesson counts no agreed slot
            matched = _matched_slots(answer, labels)
        agreed = None
        whole = None
        differs = None if judged is None else judged[2]
        if differs is not None:
            # the one call judged every row: where none differs the lesson is the learner's
            # lesson of no row (``Learner.step`` returns it for these validated labels)
            if not differs.any():
                agreed = self.learner._untaught(differs)
            elif (_moment.ONE_LESSON and weights is None and labels is not None
                  and not (self.learner.config.surprise_slots and self.learner.slot_count > 1)):
                # the rows that differ are taught in one call, from the phases to the written
                # efficacies, the read's maps and the carried gains
                report = _moment.taught_lesson(self, drive, self._activity(), labels, differs)
                if report is not None:
                    whole = (LearnedState(None, None, None, differs), report)
        try:
            # the lesson's free phase starts where the act settles: warm from the stream's activity
            # (rest after a reset, and for streams that have not acted), with a learned code's
            # phase in it. A graph with several fixed points for one drive would otherwise learn
            # at the one rest reaches while it acts at the one the stream reaches
            # the options only where named: a learner whose step predates them teaches as it did
            options: dict[str, Any] = {}
            if weights is not None:
                options["weight"] = weights
            if targets is not None:
                options["targets"] = targets
            lesson, teaching = agreed or whole or self.learner.step(
                drive, labels, warm=self._warm(drive, self._activity()), answer=answer, **options
            )
        except LearningPhaseError as error:
            self.last_learning.update(
                {"demonstration_" + name: value for name, value in error.report.items()}
            )
            self.last_learning["demonstrations"] = 0.0
            raise
        # a lesson in one call taught the read's maps and the carried gains too
        if whole is None and self.recall is not None:
            # the address lesson: the slots scored against the lesson's movement step the map,
            # with declared tokens at the rows whose answer is one
            teaching.update(self.recall.learn(self.learner.brain, lesson, tokens))
            # the gains' lesson (``recall_gain``): the motor's movement steps them
            teaching.update(self.recall.learn_gain(lesson))
        if whole is None and self.hearing is not None:
            self.hearing.compiled_moment = self._compiled_moment()
            self.hearing.learn(self.learner.brain, lesson, self.learner.config.beta)
        if self.message is not None and self.message.reads:
            # the read's lesson: the message's blocks scored against the lesson's movement
            teaching.update(self.message.learn(self.learner.brain, lesson))
        if self.longterm is not None and self.longterm.attended is not None:
            # the heads' lesson: each head's choice of record scored against the movement
            teaching.update(self.longterm.attended.learn(self.learner.brain, lesson))
        if lesson.opposite is not None:
            teaching.update(self.learner._scheduled_credit(drive))
        # a row of several motor slots agrees only where every slot does, so beside the rows
        # the report counts the slots: zero where the lesson does not judge its rows
        teaching["agreed_slots"] = matched
        named = self.__dict__.get("_agreed_report") if agreed is not None else None
        if named is None or named[0] != teaching:
            named = (
                dict(teaching),
                {"demonstration_" + name: value for name, value in teaching.items()},
            )
            if agreed is not None:  # a lesson of no row reports the same at every such lesson
                self.__dict__["_agreed_report"] = named
        self.last_learning.update(named[1])
        # A demonstration teaches the slow policy, not an invented reward value. An
        # episodic memory also records the shown action for the situation it was shown in,
        # under the observation code; under the learner's surprise rule, for the rows the
        # lesson taught, those whose complete answer differed from the label.
        shown = np.ones(batch, bool) if lesson.taught is None else lesson.taught
        if weights is not None:  # a row of weight zero shows nothing
            shown = shown & (np.asarray(weights) > 0)
        episodic = self._episodic
        if episodic is not None and record_demo is not True:
            shown = shown & record_demo
        if (
            episodic is not None and episodic.demonstrations and shown.any() and not replayed
            and labels is not None
        ):
            value = np.full(batch, episodic.demonstrations)
            episodic.remember(place, key, labels, value, shown)
        self._prepared = None
        self.basal_ganglia._drive = None
        if not replayed and labels is not None:
            # with ``learning_rehearsal``, rows of earlier lessons are replayed with their
            # episodes on fresh streams that leave the live ones as they are, and this lesson's
            # rows join the reservoir they are drawn from
            rehearsed = self._rehearse(x, labels)
            if rehearsed is not None:
                self.last_learning.update(
                    {"rehearsal_" + name: value for name, value in rehearsed.items()}
                )
        self.last_learning["demonstrations"] = float(batch)
        return teaching

    def _valued(self, config: ActorCriticConfig) -> np.ndarray:
        """The neurons the critic reads: every one but the motor's, so that a value resting on a
        sense, a working trace or a memory is told by it directly. The critic of a brain saved
        before 0.110.0 (``centred`` False) reads the association region alone."""
        if not config.centred:
            return self.association_index
        valued = np.ones(self.connectome.n, dtype=bool)
        valued[self.motor_index] = False
        return np.flatnonzero(valued)

    def _wire_hearing(self) -> None:
        """One learned gain per carried route (``carried_gain``): the working trace, the
        efference copy, every block of the heard history and the recall memory's read over
        every port (``Recall.drive_gain``), each at its working value."""
        hearing = Hearing(
            self._carried_rate, self.connectome, self.association_index, self.brain.neuron_model
        )
        for name, trace in (("trace", self.working_memory), ("efference", self.efference)):
            if trace is not None:
                hearing.add(name, trace, None, 0, len(trace.glow), trace.glow)
        if self.history is not None:
            self.history.hearing = np.ones(len(self.history.decays))
            width = self.history.width
            for k in range(len(self.history.decays)):
                hearing.add(
                    f"history_{k}", self.history, k, k * width, (k + 1) * width,
                    self.history.glow[k * width:(k + 1) * width],
                )
        if self.message is not None and self.message.direct:
            # one gain per block, or per group of a block's neurons (``message_gains``)
            groups, width = int(self.message.gains), int(self.message.units)
            width //= groups
            for k in range(self.message.blocks):
                for g in range(groups):
                    slot = k * groups + g
                    hearing.add(
                        f"message_{k}" if groups == 1 else f"message_{k}_{g}", self.message,
                        slot, slot * width, (slot + 1) * width,
                        self.message.glow[slot * width:(slot + 1) * width],
                    )
        recall = self.recall
        if recall is not None and recall.drive_gain:
            # the read can quiet and stays at or below its amplitude
            hearing.add("read", recall, None, 0, len(recall.port_neurons), recall.port_neurons,
                        bound=1.0)
        self.hearing = hearing
        self.basal_ganglia.hearing = hearing

    def _take_gains(self, saved: Mapping[str, Any]) -> None:
        """The learned gains a checkpoint holds, by route; a route it does not name starts at
        its working value (a part ``grow`` added)."""
        hearing = self.hearing
        assert hearing is not None
        for k, route in enumerate(hearing.routes):
            if route["name"] in saved["gains"]:
                hearing.set(route, float(saved["gains"][route["name"]]))
                hearing.second[k] = float(saved["second"][route["name"]])
        hearing.count = int(saved["count"])

    @property
    def carried_gains(self) -> dict[str, float]:
        """Every carried route's learned gain by name (``carried_gain``); empty without it."""
        return {} if self.hearing is None else self.hearing.gains()

    # -- rehearsal: the lessons' episodes replayed (``learning_rehearsal``, #238)

    def _episode_reach(self) -> int:
        """The most moments a replayed episode holds, its taught moment among them: as many as
        the recall memory keeps slots (its ``capacity``), ``_EPISODE_REACH`` without one."""
        return _EPISODE_REACH if self.recall is None else int(self.recall.capacity)

    def _hear_episode(self, x: np.ndarray, acted: bool = True) -> None:
        """With ``learning_rehearsal`` above zero: the moment ``x`` the streams heard (an act,
        or a moment ``wait`` sensed) joins their episodes; the latest moments a replay reaches
        are kept. At zero nothing is kept, so a rate retuned above zero keeps the moments heard
        from then on. With ``bound`` the moment joins the bound records (a replay's moments
        are not the streams' own and write none)."""
        if self.bound is not None and not self._surprise_private:
            self._bound_hear(x, acted)
        if not self.learner.config.rehearsal:
            if self._episode_moments:
                self._episode_moments, self._episode_told = [], np.zeros(0, dtype=np.int64)
            return
        if len(self._episode_told) != len(x):
            self._episode_moments, self._episode_told = [], np.zeros(len(x), dtype=np.int64)
        self._episode_moments.append(np.array(x, dtype=float, copy=True))
        excess = len(self._episode_moments) - (self._episode_reach() - 1)
        if excess > 0:
            del self._episode_moments[:excess]
        self._episode_told = self._episode_told + 1

    def _begin_episodes(self, rows: np.ndarray) -> None:
        """The streams the boolean ``rows`` mark begin their next episode, no moment heard."""
        if len(self._episode_told) == len(rows) and rows.any():
            self._episode_told = np.where(rows, 0, self._episode_told)

    def _episodes(self, x: np.ndarray) -> list[np.ndarray]:
        """Each stream's episode up to the moment ``x`` it is taught on: the moments it heard
        since its episode began (the latest a replay reaches), then ``x``; ``(moments,
        inputs)`` per stream."""
        heard = self._episode_moments if len(self._episode_told) == len(x) else []
        episodes = []
        for row in range(len(x)):
            count = min(int(self._episode_told[row]), len(heard)) if heard else 0
            earlier = [moment[row] for moment in heard[len(heard) - count:]]
            episodes.append(np.stack([*earlier, x[row]]))
        return episodes

    def _rehearse(self, x: np.ndarray, labels: np.ndarray) -> dict[str, float] | None:
        """After a lesson of ``x`` and ``labels``, with ``rehearsal`` above zero: replay that
        many times the lesson's rows (at least one), drawn from the reservoir of earlier
        lessons' rows (``_replayed``); then this lesson's rows, each with its episode, join the
        reservoir, a uniform sample of every row offered (``rehearsal_capacity``). Returns the
        replay's report, or None at a rate of zero (the reservoir then stays as it is) or before
        any row is kept."""
        cfg = self.learner.config
        if not cfg.rehearsal:
            return None
        episodes = self._episodes(x)
        self._trim_episodes()
        report: dict[str, float] | None = None
        kept = len(self.rehearsal_moments)
        if kept:
            count = max(1, int(round(cfg.rehearsal * len(x))))
            index = _reservoir_draws(self.rehearsal_draws, count, kept)
            self.rehearsal_draws += count
            report = self._replayed(
                [self.rehearsal_moments[row] for row in index], self.rehearsal_labels[index]
            )
        moments, kept_labels = list(self.rehearsal_moments), list(self.rehearsal_labels)
        for row, episode in enumerate(episodes):
            slot = _reservoir_slot(self.rehearsal_seen, len(moments), cfg.rehearsal_capacity)
            self.rehearsal_seen += 1
            if slot == len(moments):
                moments.append(episode)
                kept_labels.append(labels[row])
            elif slot is not None:
                moments[slot], kept_labels[slot] = episode, labels[row]
        self.rehearsal_moments = moments
        self.rehearsal_labels = np.asarray(kept_labels, dtype=np.int64).reshape(
            len(moments), *self.rehearsal_labels.shape[1:]
        )
        return report

    def _replayed(self, moments: list[np.ndarray], labels: np.ndarray) -> dict[str, float]:
        """Replay kept lesson rows, ``moments`` each its episode up to its taught moment, and
        their ``labels``: the rows of equally long episodes together on fresh streams (as
        after ``reset``), which hear each moment before the last as a greedy act hears it
        (without a learned code's step) and are taught at the last as a lesson teaches, the
        recall read's address lesson with the cortex. Every stream then returns to the state
        it was in: the live streams continue as they would have without the replay, under the
        parameters the replay taught. A refused act or lesson ends the replay; what it taught
        before stays, and the report says so (``refused``)."""
        presentations = (
            "attempted_presentations", "accepted_presentations", "agreed_presentations"
        )
        report = dict.fromkeys(("rows", "moments", *presentations), 0.0)
        lengths = [len(episode) for episode in moments]
        held = self._streams()
        records = self.longterm
        private, self._surprise_private = self._surprise_private, True  # no moment of the streams
        try:
            if records is not None:
                self.longterm = records.branch()
            for length in dict.fromkeys(lengths):
                rows = [row for row, count in enumerate(lengths) if count == length]
                episode = np.stack([moments[row] for row in rows], axis=1)
                self.reset()
                for x in episode[:-1]:
                    drive, free = self._settled(x)
                    self._choose(x, drive, free, greedy=True, learn_code=False)
                taught = self._teach(episode[-1], labels[rows], replayed=True)
                report["rows"] += len(rows)
                report["moments"] += len(rows) * length
                for name in presentations:
                    report[name] += float(taught.get(name, 0.0))
        except RuntimeError:  # a refused settle, or a refused lesson (LearningPhaseError)
            report["refused"] = 1.0
        finally:
            self._surprise_private = private
            self.longterm = records
            self._resume(held)
        return report

    def _held_traces(self) -> _HeldTraces:
        """The stream traces, including turns and unfinished questions, for
        ``_restore_traces`` after settling a moment that is not the stream's own."""
        held: _HeldTraces = [
            (trace, {name: value.copy() for name, value in trace.arrays().items()})
            for trace in (self.working_memory, self.efference, self.history)
            if trace is not None
        ]
        if self.message is not None:  # its streams; the read's maps keep what they learn
            held.append(
                (self.message, {n: v.copy() for n, v in self.message.streams().items()})
            )
        if self.longterm is not None:  # its turns; the records keep what was written
            held.append((self.longterm, self.longterm.snapshot()))
        return held

    def _streams(self) -> tuple[Any, ...]:
        """Every stream's state, for ``_resume`` after a replay: the actor's (its free phase,
        drive, pending action and eligibility), each memory's streams (the recall memory's
        slots, ``told`` and ``focus`` among them, with its latest read and count of writes),
        the learned code's phase and the brain's records of its streams' moments. A replay
        replaces what it changes, starting from ``reset``; what an operation could write into
        in place is copied."""
        agent, recall, episodic, region = (
            self.basal_ganglia, self.recall, self._episodic, self.learned_code
        )
        records = {name: getattr(self, name) for name in _STREAM_RECORDS}
        records["last_learning"] = dict(self.last_learning)
        records["_episode_moments"] = list(self._episode_moments)
        return (
            {name: getattr(agent, name) for name in _STREAM_ACTOR},
            self._held_traces(),
            None if recall is None else (recall.snapshot(), recall.reading(), recall.writes),
            None if episodic is None else (
                {name: deepcopy(getattr(episodic, name)) for name in EpisodicRecords._STATE},
                [list(path) for path in episodic.paths],
            ),
            None if region is None else (
                region.halvings, region.graph, region.last, dict(region.work)
            ),
            records,
            self._surprise_streams(),
        )

    def _resume(self, held: tuple[Any, ...]) -> None:
        """Return every stream to the state ``_streams`` held."""
        actor, traces, recalled, episode, phase, records, surprised = held
        if surprised is not None and self.surprise is not None and self.orienting is not None:
            self.surprise.last, self._surprise_read, self._surprise_seen, competition = surprised
            self.orienting.resume(competition)
        for name, value in actor.items():
            setattr(self.basal_ganglia, name, value)
        _restore_traces(traces)
        recall = self.recall
        if recall is not None:
            snapshot, reading, writes = recalled
            recall.restore(snapshot)
            recall.hold(reading)
            recall.writes = writes
            recall._contents, recall._content_keys = [], None
        episodic = self._episodic
        if episodic is not None:
            state, episodic.paths = episode
            for name, value in state.items():
                setattr(episodic, name, value)
        region = self.learned_code
        if region is not None:
            region.halvings, region.graph, region.last, work = phase
            region.work.clear()
            region.work.update(work)
        for name, value in records.items():
            setattr(self, name, value)

    def _trimmed_episodes(self) -> tuple[list[np.ndarray], np.ndarray]:
        """The rehearsal's reservoir cut to ``rehearsal_capacity`` (its rows' episodes and
        labels), the brain unchanged: within the capacity the reservoir as it is; above it a
        uniform choice of its rows keyed by the count of rows seen (so the same after a
        checkpoint), in their order."""
        kept = len(self.rehearsal_moments)
        index = _reservoir_cut(self.rehearsal_seen, kept, self.learner.config.rehearsal_capacity)
        if len(index) == kept:
            return self.rehearsal_moments, self.rehearsal_labels
        return [self.rehearsal_moments[row] for row in index], self.rehearsal_labels[index]

    def _trim_episodes(self) -> None:
        """Cut the rehearsal's reservoir to ``rehearsal_capacity`` (``_trimmed_episodes``)."""
        self.rehearsal_moments, self.rehearsal_labels = self._trimmed_episodes()

    @_moment_of_life
    @_operation
    def live(
        self, observations: Any, *, reward: Any = None, done: Any = None,
        salience: Any = None, decision_id: Any = None, lesson: Any = None, rest: Any = None,
    ) -> np.ndarray:
        """One moment of a continuing life: routine while outcomes match, repair when not.

        ``reward`` and ``done`` describe the preceding action, as in ``step``. The
        brain's ``arousal`` decides what this moment costs. Calm, it answers with
        the greedy choice of one qualified settle: no eligibility phases, no
        learning, no write to the associative memory, no parameter changes; the
        eligibility of earlier sampled actions fades by one step, as time passes. The
        working trace, the heard history and the recall memory's slots advance at every
        accepted moment, calm or aroused; the recall memory's address map changes in lessons
        and, with ``recall_address_reward``, by the outcomes of sampled actions. Its
        forecast for the preceding action was the critic's value when it acted; the outcome
        is measured against it with the value of the present state, and a surprising outcome
        or a reward below what life usually pays raises the arousal (``Arousal`` gives the
        law). Only the outcome of the
        brain's own best guess can surprise it: the act it would issue greedily, read when the
        action is issued, with ``memory_choice`` the readout with the episodic vote, so a
        greedy act the vote decided is its own. Aroused, the brain samples its
        action from its policy. Want raises the temperature of one uniformly chosen
        motor slot; the other slots keep the base temperature. It keeps eligibility and
        learns from the outcome as ``step`` does: an aroused moment is ``learn`` on the
        preceding outcome followed by an ``act`` sampled at those temperatures. At an arousal
        threshold of 0 every moment is aroused. The actor's rates govern the actor and the
        critic; with ``memory_choice`` a reward or a punishment is also written to the episodic
        records, whose vote joins the next choice. The outcome that woke a calm
        brain is written to its memory for the situation it was chosen in; the
        actor and critic learn from the outcomes that follow, while it is awake.

        This follows one stream: pass one observation row. An action that
        ``step`` or ``act`` sampled is adopted, so a bootstrapped brain continues
        here without a reset. The mood follows the outcomes ``live`` receives.
        If the forecast settle refuses, nothing has changed and the same call can
        be retried. If the answer refuses after the outcome was taken, the
        outcome stays learned and counted: retry with ``live(observations)``
        without reward, done or salience. Readings of the moment are in ``last_arousal``.

        An omitted reward is a zero outcome, not a missing one. When the outcome
        comes later than the next observations, sense them with ``wait`` and report
        the outcome here once it is observed: it is measured against the forecasts
        made when the action was chosen, and credited to that action's eligibility and
        situation as an immediate outcome would be. ``decision_id`` names the action
        the outcome belongs to (``Brain.decision_id``); any other value is refused
        with ``ValueError`` before anything changes.

        ``salience`` is an optional nonnegative one-row importance of that actual outcome,
        as in ``step``. When the outcome is learned, a positive mark makes even a zero
        outcome known to the episodic records without changing its reward or closing replay.
        It also sets consolidation's importance when an outcome wakes a routine brain.
        A mark does not itself wake the brain or permit a calm write. It needs a preceding
        action and is validated before feedback or forecasting changes anything.

        ``lesson``, an optional pair ``(targets, weights)``, teaches the moment as ``lesson``
        does (``targets`` one row of the outputs, each slot's summing to one; ``weights`` its
        row's weight, a number or one row, or None), at its place in the moment: after the
        preceding action's outcome is taken and before the moment's act, which settles afresh
        under the taught parameters. There no outcome is pending, so a lesson a world gives
        each moment (a young one watching a parent) is taken where ``lesson`` before ``live``
        is refused while a sampled action awaits its outcome. It is validated with the
        feedback, before anything changes.

        ``rest`` takes a rest (``rest()``, with ``recall_consolidation``) at the same place,
        before any lesson of the moment: True for a rest as ``rest()`` takes it, a count for
        at most that many lessons, or a mapping of ``rest``'s arguments. A calm brain learns
        nothing while it lives, and a rest is where the paid acts of its routine reach the
        cortex. Its report is ``last_rest``.
        """
        arousal = self.arousal
        if arousal is None:
            raise ValueError(
                "live needs arousal genes; construct the brain with arousal=True"
            )
        x = self._observations(observations)
        agent = self.basal_ganglia
        current = agent.state
        if len(x) != 1 or (current is not None and _batch_of(current) != 1):
            raise ValueError("live follows one continuing stream; reset before changing streams")
        lived = self._lived
        if lived is not None and current is not lived[4]:
            lived = None  # another operation acted since; the brain's own pending action governs
        sampled = agent._pending is not None
        routine = lived is not None and not lived[3] and not sampled
        if decision_id is not None:
            self._owned(decision_id)
        if not sampled and not routine and (
            reward is not None or done is not None or salience is not None
        ):
            raise RuntimeError("feedback needs a preceding action; start with live(observations)")
        r = np.zeros(1) if reward is None else np.asarray(reward, dtype=float)
        ended = np.zeros(1, bool) if done is None else np.asarray(done)
        if r.shape != (1,) or not np.isfinite(r).all():
            raise ValueError("reward must be one finite value for the stream")
        if ended.shape != (1,) or ended.dtype != np.bool_:
            raise ValueError("done must be one boolean for the stream")
        importance = (
            None if salience is None else SynapticMemory.salience_vector(salience, 1)
        )
        shown = None if lesson is None else self._live_lesson(x, lesson)
        resting = self._rest_arguments(rest)
        answer: tuple[np.ndarray, BrainState] | None = None
        error = surprise = want = 0.0
        sweeps = learning_sweeps = 0
        learned = recorded = False
        if sampled:
            report = self.learn(r, ended, x, salience=importance)
            self._lived = None  # accepted feedback must never become pending again
            self.last_learning = report
            error = float(report["td_error"])
            learning_sweeps += int(report["free_steps"])
            learned = True
        elif routine:
            assert lived is not None
            answer = self._forecast(x, bool(ended[0]))
            assert self._last_settlement is not None
            sweeps += int(self._last_settlement["steps"])
            following = 0.0 if ended[0] else float(agent.value(answer[1])[0])
            error = abs(float(r[0]) + agent.config.gamma * following - lived[2])
            self.last_learning = {}
        if sampled or routine:
            # Only the brain's own best guess can surprise it; every actual reward
            # enters its income. An adopted action has no record and counts as its own.
            own = True if lived is None else lived[5]
            try:
                surprise, want = arousal.outcome(error, float(r[0]), own=own, learned=sampled)
            except ValueError as exc:
                if sampled:
                    raise ValueError(
                        "feedback was accepted but arousal could not update; "
                        "retry live(observations) without reward or done or salience"
                    ) from exc
                self._surprise_read = None  # the forecast's residual goes with the forecast
                raise
            if routine and r[0] > 0:  # a calm act that paid: a rest may teach it to the cortex
                assert lived is not None
                self._noted(lived[0], lived[1], self._quiet, self._heat, self._gave,
                            vote=self._quiet_vote)
            self._lived = None  # this outcome is taken, exactly once
            self._awaiting = None  # and the stream continues from where it settled
            if self.bound is not None and reward is not None:  # the record of the moment paid
                self.bound.pay(r)
            if routine and self.surprise is not None:
                self._surprised(x)  # the moment is certain: what follows reads its surprise
            if routine:
                if ended[0] and self.working_memory is not None:
                    self.working_memory.reset(1, rows=np.array([0]))
                if ended[0] and self.efference is not None:
                    self.efference.reset(1, rows=np.array([0]))
                if ended[0] and self.history is not None:
                    self.history.reset(1, rows=np.array([0]))
                if ended[0] and self.message is not None:
                    self.message.reset(1, rows=np.array([0]))
                if ended[0] and self.longterm is not None:
                    self.longterm.reset(1, rows=np.array([0]))
                if ended[0] and self.recall is not None:
                    # the forecast read the stream as this end leaves it; once the end is
                    # committed that read is the moment's, for the act's eligibility and write
                    self.recall.reset(1, rows=np.array([0]))
                    if self._forecast_read is not None:
                        self.recall.hold(self._forecast_read)
                self._forecast_read = None
                self._begin_episodes(ended)
                # a moment without eligibility has passed: the credit of earlier sampled
                # actions fades as it does between two outcomes that are learned from
                agent.fade(ended)
                if self._episodic is not None:
                    self._episodic.fade(agent.config.decay, ended)
            if routine and arousal.aroused and self.hippocampus is not None:
                assert lived is not None
                if not self.memory_choice:
                    self._record(
                        self._key_of(lived[0], lived[6]), lived[1], r,
                        SynapticMemory.salience_vector(
                            np.abs(r) if importance is None else importance, 1
                        ),
                    )
                    recorded = True
                else:
                    # the outcome that woke the brain surprised it: known at any reward
                    assert self._episodic is not None
                    self._episodic.outcome(
                        self._key_of(lived[0], lived[6]), lived[1], r, ended,
                        np.ones(1, bool), gamma=agent.config.gamma, woken=True,
                        salience=importance,
                    )
                    recorded = True
                if recorded and not self.memory_choice:
                    assert answer is not None
                    # the record can change this moment's recall: settle again under it, warm
                    agent._free, agent._free_brain, agent._drive = (
                        answer[1], self.brain, answer[0]
                    )
                    answer = None
            episodic = self._episodic
            if routine and episodic is not None:
                episodic.received(r)  # a calm outcome joins the path; replay may value it later
                if ended[0]:  # the next attempt begins with no context and no path
                    episodic.reset(1, rows=np.flatnonzero(ended))
        if resting is not None:
            # the moment's rest, its outcome taken and nothing pending: the act below settles
            # afresh under what the rest taught
            self.rest(**resting)
            answer = None
        if shown is not None:
            # the moment's lesson, its outcome taken and nothing pending: the act below
            # settles afresh under the taught parameters
            if agent._pending is not None:
                raise RuntimeError(
                    "a sampled action awaits its outcome; report it with step or learn first"
                )
            self._given_lesson(x, None, *shown)
            answer = None
        aroused = arousal.aroused
        temperature = self.learner.config.temperature * arousal.heat if aroused else None
        # Validate before qualification; invalid heating must draw nothing.
        if temperature is not None:
            agent._temperature(temperature)
        if answer is None:
            answer = self._settled(x)
            assert self._last_settlement is not None
            sweeps += int(self._last_settlement["steps"])
        # Extra exploration perturbs one motor slot at a time. The other slots
        # still sample their learned policy; one-slot sampling is unchanged.
        temperatures: float | np.ndarray | None = temperature
        heated_slot = None
        if temperature is not None and temperature > self.learner.config.temperature:
            slot_count = self.learner.slot_count
            heated_slot = int(agent.rng.integers(slot_count)) if slot_count > 1 else 0
            if slot_count > 1:
                temperatures = np.full(slot_count, self.learner.config.temperature)
                temperatures[heated_slot] = temperature
        code = self._coded(x)  # computed by the settle of this moment
        place = self._placed(x)
        # the brain's own best guess, read at issue time before the decision moves the
        # temporal context on: the act it would issue greedily, the readout with the episodic
        # vote under the decision's own key, one choice per slot
        guessed = self._greedy(answer[1], place, self._decision_key(code))
        best = [int(choice) for choice in np.atleast_1d(guessed[0])]
        action = self._choose(
            x, *answer, greedy=not aroused, temperature=temperatures, learn_code=aroused
        )
        state = agent.state
        assert state is not None
        if agent._pending is not None:
            learning_sweeps += int(agent._pending[1].steps) + int(agent._pending[2].steps)
        chosen = [int(choice) for choice in np.atleast_1d(action[0])]
        self._lived = (
            x.copy(),
            action.copy(),
            float(agent.value(state)[0]),
            aroused,
            state,
            best == chosen,
            place.copy() if self.learned_code is not None else None,
        )
        self._last_arousal = MappingProxyType(
            {
                "mode": arousal.mode,
                "level": float(arousal.level),
                "error": float(error),
                "surprise": float(surprise),
                "want": float(want),
                "temperature": None if temperature is None else float(temperature),
                "temperatures": None
                if temperatures is None
                else tuple(
                    float(value)
                    for value in np.broadcast_to(temperatures, (self.learner.slot_count,))
                ),
                "heated_slot": heated_slot,
                "learned": learned,
                "recorded": recorded,
                "sweeps": int(sweeps),
                "learning_sweeps": int(learning_sweeps),
            }
        )
        arousal.lived(sweeps, learning_sweeps)
        return action

    @_operation
    def wait(self, observations: Any) -> None:
        """One moment of the stream while its issued action's outcome is still to come.

        The brain settles the present observation from its current activity, reading its
        working trace, the copy of its last command, its heard history, its recall memory and
        its associative memory; its working trace advances to that state, its heard history
        takes in the observation and its recall memory writes the moment. It issues no
        action and takes no outcome:
        the awaited action keeps the forecasts made before it, its eligibility and the
        situation it was chosen in, and ``live`` later credits its actual outcome to it
        once. Parameters, the critic, eligibility traces, associative memory, random
        state, the command copy and the arousal state stay as they were. A learned code
        follows the issued action's mode: routine ``live`` waits keep its tables still,
        and other waits take its local learning step. Eligibility,
        arousal, its age and youth advance with outcomes and live moments, and one
        outcome is one temporal-difference step however many moments were waited. The
        settle is reported by ``last_settlement`` with ``operation`` ``wait``; like the
        work of a refused attempt, it is not part of ``arousal``'s counts.

        This follows the stream of ``live``: one observation row and arousal genes
        (``ValueError`` otherwise), and an action awaiting its outcome (``RuntimeError``
        otherwise). The caller decides which moments are waited; the brain does not
        choose to wait. There is no deadline. An outcome that will never come is not a
        zero reward: ``act`` replaces the action without learning from it (``step``
        would take a sampled action's omitted reward as a zero outcome), and ``reset``
        begins a new stream. A refused settle raises ``RuntimeError`` and changes
        nothing but ``last_settlement``.
        """
        if self.arousal is None:
            raise ValueError(
                "wait needs arousal genes; construct the brain with arousal=True"
            )
        x = self._observations(observations)
        current = self.basal_ganglia.state
        if len(x) != 1 or (current is not None and _batch_of(current) != 1):
            raise ValueError("wait follows one continuing stream; reset before changing streams")
        if current is None or not self.pending_feedback:
            raise RuntimeError(
                "wait needs an issued action awaiting its outcome; start with live(observations)"
            )
        with self._code_attempt():
            self._prepare(x)
            drive = self._moment_drive(x)
            state = self._qualified(drive, self._activity(), operation="wait")
        if self.surprise is not None:  # a sensed moment is the stream's own: read here, anew
            self._surprise_read, self._surprise_seen = None, None
            self._read_surprise(x, drive, self._activity())
            self._surprised(x)
        code = self._coded(x)
        lived = self._lived
        routine = lived is not None and lived[4] is current and not lived[3]
        if self.learned_code is not None and not routine:
            self._learn_code(state)  # routine live moments keep the region's tables still
        if self.fields is not None and not routine:
            self.fields.learn(x[:, : self.fields.inputs])
        if self.working_memory is not None:
            self.working_memory.update(state)
        if self.history is not None:
            self.history.hear(self._heard(x, code))  # what was sensed joins the heard past
        if self.message is not None:
            self.message.hear(
                self._heard(x, code),
                None if self.working_memory is None else self.working_memory.last,
            )
        if self.longterm is not None:  # a turn held, a statement written
            self.longterm.hear(
                self._heard(x, code), surprise=self._moment_surprise(len(x), self.longterm)
            )
        if self.recall is not None:
            # the sensed moment joins the stream's slots
            self.recall.witness(
                code, state, surprise=self._moment_surprise(len(x), self.recall)
            )
        self._hear_episode(x, acted=False)  # sensed, not acted at: no reward pays it
        if self._episodic is not None:
            self._episodic.sense(code)  # what was sensed enters the temporal context
        self._awaiting = (current, state)
        self._surprise_seen = None  # the stream has moved on

    # -- surprise and the focus it draws (``cadence.surprise``)

    @property
    def places(self) -> np.ndarray | None:
        """With ``surprise``: the place of each sensory neuron ``(sensory neurons, d)`` in the
        frame of the focus (a map's plane), set by the caller as its body moves; None, the
        default, leaves the senses out of the focus."""
        return self._places

    @places.setter
    def places(self, value: Any) -> None:
        if value is None:
            self._places = None
            return
        if self.surprise is None:
            raise ValueError("places are read by the focus: compose the brain with surprise=True")
        try:
            places = np.array(value, dtype=np.float64)
        except (TypeError, ValueError):
            places = np.zeros(0)
        if places.ndim != 2 or len(places) != len(self.sensory_index) or not places.shape[1] or (
            not np.isfinite(places).all()
        ):
            raise ValueError(
                f"places holds one finite place a sensory neuron, {len(self.sensory_index)} rows"
            )
        held = self.space
        frame = getattr(getattr(held, "surprise", None), "size", None) and np.shape(
            getattr(held, "centers", np.zeros((0, places.shape[1]))))[1]
        if frame and frame != places.shape[1]:
            raise ValueError(
                f"places share one frame with the map's cells: {frame} coordinates a place"
            )
        self._places = places

    @property
    def focus(self) -> Focus | None:
        """With ``surprise``: the one place attended (``cadence.surprise.Focus``), drawn at each
        moment among the sensory neurons that have ``places`` and the cells of a held map with
        surprise (``space``), by the first stream's surprise; None with no focus."""
        return None if self.orienting is None else self.orienting.focus

    def _surprise_genes(self, surprise: Any) -> None:
        """Build the brain's surprise and its orienting from ``surprise``: True, or the genes of
        ``Surprise`` and ``Orienting`` by name."""
        if surprise is True:
            genes: dict[str, Any] = {}
        elif isinstance(surprise, Mapping):
            genes = dict(surprise)
        else:
            raise ValueError(
                "surprise is True or a mapping of the genes of cadence.surprise.Surprise and "
                "Orienting by name"
            )
        unknown = set(genes) - set(Surprise.GENES) - set(Orienting.GENES)
        if unknown:
            raise ValueError(f"unknown surprise gene: {sorted(map(str, unknown))[0]}")
        self.surprise = Surprise(
            self.connectome.n, **{k: v for k, v in genes.items() if k in Surprise.GENES}
        )
        self.orienting = Orienting(**{k: v for k, v in genes.items() if k in Orienting.GENES})

    def _residual_read(
        self, x: np.ndarray, drive: Any, carried: BrainState | None,
        rows: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """A moment's residual: each neuron's size of the potential equation's error at the
        state the streams carried into the moment, under the moment's ``drive`` and the present
        synapses, before a settle repairs it (``NeuralGraph.residual(per_unit=True)``), with
        the observations and the streams that carried a state (``rows``; every stream unless
        given, none with no carried state). Nothing is changed."""
        held = self.surprise
        assert held is not None
        batch = len(x)
        if carried is None or _batch_of(carried) != batch:
            return x.copy(), np.zeros((batch, held.size)), np.zeros(batch, dtype=bool)
        sizes = np.abs(self.brain.residual(drive, carried, per_unit=True))
        if not np.isfinite(sizes).all():
            sizes = np.nan_to_num(sizes, nan=0.0, posinf=np.finfo(np.float64).max)
        return x.copy(), sizes, np.ones(batch, dtype=bool) if rows is None else rows.copy()

    @staticmethod
    def _same(held: np.ndarray | None, x: np.ndarray) -> bool:
        return held is not None and held.shape == x.shape and bool(np.array_equal(held, x))

    def _read_surprise(self, x: np.ndarray, drive: Any, carried: BrainState | None) -> None:
        """Read the moment's residual (``_residual_read``) at a settle that qualified. It is
        read once a moment, at the first settle from the carried state: a later settle of the
        same observations before the stream moves on (the act after ``learn``, the settle
        ``live`` repeats under a new record) starts from that settle's own answer and reads
        nothing new. Kept until the moment is certain (``_surprised``)."""
        if self.surprise is None or self._surprise_private or self._same(self._surprise_seen, x):
            return
        read = self._surprise_read
        if read is None or not self._same(read[0], x):
            self._surprise_read = self._residual_read(x, drive, carried)

    def _surprised(self, x: np.ndarray) -> None:
        """The moment of the observations ``x`` is certain (its outcome is learned or taken, or
        its answer is being issued or sensed): its residual (``_read_surprise``) becomes the
        streams' surprise against each neuron's usual residual, which learns from it, and draws
        the focus among the sensory neurons that have ``places`` and the cells of a held map
        with surprise (``space``). Once a moment: a later call for the same moment changes
        nothing, so whatever the moment does next (a lesson, a memory's write) reads its
        surprise. A moment with no residual read reads no surprise."""
        held = self.surprise
        if held is None or self.orienting is None or self._surprise_private:
            return
        read, self._surprise_read = self._surprise_read, None
        if read is not None and self._same(read[0], x):
            held.observe(read[1], carried=read[2])
        elif self._same(self._surprise_seen, x):
            return  # observed where the moment became certain
        else:
            held.observe(np.zeros((len(x), held.size)), carried=np.zeros(len(x), dtype=bool))
        self._surprise_seen = x.copy()
        sources: dict[str, Any] = {}
        if self._places is not None:
            sources["senses"] = (held.last[0][self.sensory_index], self._places)
        mapped = getattr(self.space, "surprise", None)
        if isinstance(mapped, Surprise):
            sources["map"] = (mapped.last[0], self.space.centers)
        named = self._bound_named(x)
        if named is not None:
            sources["named"] = named
        if sources:
            self.orienting.attend(sources)

    def _bound_named(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """The salience a heard name gives the things on the map (``bound`` with a voice and a
        map with values): the records read by the heard sense of the first stream alone bring
        back a thing's fields, and each thing the map holds whose values hold them alike takes
        a salience in the focus's competition at its place (``BoundRecords.salience``); None
        where nothing is heard, nothing comes back or no thing matches."""
        held, space = self.bound, self.space
        if held is None or held.heard is None or space is None or not hasattr(space, "things"):
            return None
        given = self._bound_given
        rows = given[1] if given is not None and self._same(given[0], x) else x
        template = held.named(np.asarray(rows[0], dtype=float), self._bound_codes)
        if not template:
            return None
        things = [t for t in space.things() if t.get("place") is not None and len(t["cells"])]
        if not things:
            return None
        read = []
        for thing in things:
            cells = np.zeros(space.count, dtype=bool)
            cells[np.asarray(thing["cells"], dtype=np.intp)] = True
            whole = space.thing_at(None, cells=cells)
            read.append({"codes": {} if whole is None else whole["values"]})
        salience = held.salience(template, read)
        if not salience.any():
            return None
        return salience, np.array([t["place"] for t in things], dtype=float)

    def _surprise_streams(self) -> tuple[Any, ...] | None:
        """The surprise's stream state, for ``_resume``: the latest surprise, the residual read
        for a moment in progress and the competition's state. What each neuron is used to is
        learned and stays."""
        if self.surprise is None or self.orienting is None:
            return None
        return (self.surprise.last, self._surprise_read, self._surprise_seen,
                self.orienting.streams())

    def _owned(self, decision_id: Any) -> None:
        """Refuse an outcome reported for an action other than the one awaiting it."""
        if (
            isinstance(decision_id, (bool, np.bool_))
            or not isinstance(decision_id, (int, np.integer))
            or decision_id < 1
        ):
            raise ValueError(
                "decision_id must be a positive integer read from Brain.decision_id"
            )
        awaited = self.decision_id
        if awaited is None:
            raise ValueError(
                f"decision_id {int(decision_id)} does not own an outcome: no action that "
                "live issued awaits one; after an outcome was taken and the answer "
                "refused, retry with live(observations) alone"
            )
        if int(decision_id) != awaited:
            raise ValueError(
                f"decision_id {int(decision_id)} does not own the next outcome; "
                f"the awaited action is decision_id {awaited}"
            )

    def _awaited(self) -> BrainState | None:
        """The state sensed by ``wait`` while the current action's outcome is awaited."""
        awaiting = self._awaiting
        if (
            awaiting is None
            or awaiting[0] is not self.basal_ganglia.state
            or not self.pending_feedback
        ):
            return None
        return awaiting[1]

    def _activity(self) -> BrainState | None:
        """The stream's current activity, warm start of its next settle."""
        awaited = self._awaited()
        return self.basal_ganglia.state if awaited is None else awaited

    def _forecast(self, x: np.ndarray, ended: bool) -> tuple[np.ndarray, BrainState]:
        """Read the next value without changing the stream. A finished episode's
        forecast starts from rest and fresh traces; accepting its outcome commits
        that reset, so a refused forecast or arousal update preserves feedback. The
        recall memory's read of the ended stream is kept for ``live`` to hold once the
        end is committed (``Recall.hold``): the act the forecast decides keeps the read's
        eligibility, and a refused outcome leaves the read cleared with the restore."""
        agent = self.basal_ganglia
        if not ended:
            return self._settled(x)
        kept = (agent._free, agent._free_brain, agent._drive)
        traces = self._held_traces()
        recalled = None if self.recall is None else self.recall.snapshot()
        self._forecast_read = None
        try:
            for trace, _ in traces:
                trace.reset(1, rows=np.array([0]))
            if self.recall is not None:
                self.recall.reset(1, rows=np.array([0]))
            agent._free = None
            answer = self._settled(x)
            if self.recall is not None:
                # of the ended stream, as the forecast read it; live holds it once the
                # outcome is accepted and the end committed, so a refusal leaves no read
                self._forecast_read = self.recall.reading()
            return answer
        finally:
            agent._free, agent._free_brain, agent._drive = kept
            _restore_traces(traces)
            if self.recall is not None and recalled is not None:
                self.recall.restore(recalled)

    # -- lower-level interaction operations

    def imagine(
        self,
        observations: Sequence[Any],
        *,
        budget: int = 1024,
    ) -> tuple[Equilibrium, ...]:
        """Privately settle responses to a supplied sequence of possible observations.

        Each item is a batch, with the same stream identities throughout. A
        private trace advances along the imagined branch; durable memory is read
        without writes (bound records on a learned code are first keyed to the present code
        where it has moved, as any read keys them; no record's value changes). The recall
        memory's live slots are read and none is written; the cortex of the moment before and
        the history follow the branch privately.
        Parameters, live activity, random generators and pending
        real outcomes are unchanged, and so are a learned code's step, work counts and
        latest phase. Each phase settles to the learner's tolerance (``learning_tolerance``,
        the one tolerance an answer is held to) within ``budget`` sweeps. Motor responses
        are at ``motor_index`` in
        each returned state's activation. A refused phase ends the branch and
        remains in the result; inspect ``qualified`` before using a response.

        After each imagined moment the branch issues, privately, the act the brain would
        issue on it, its complete greedy choice; the branch's efference copy takes it in.
        With ``memory_choice`` that act includes the
        episodic vote, read under the branch's own temporal context, which the branch's acts
        move on as the stream's acts move the stream's. The vote joins the readout after the
        settle, so a returned state holds the cortex's response; a greedy ``act`` on a loaded
        copy reads the complete act on a supplied observation.

        This imagines the brain's responses, not an unobserved environment's
        dynamics.
        """
        from .brain import _copy_state

        if (
            isinstance(budget, (bool, np.bool_))
            or not isinstance(budget, (int, np.integer))
            or budget < 0
        ):
            raise ValueError("budget must be a nonnegative integer")
        tolerance = self.learner.config.tolerance
        if tolerance is None:
            raise ValueError("Brain answers require a finite residual tolerance")
        region = self.learned_code
        counted = None if region is None else dict(region.work)
        try:
            sequence = tuple(self._observations(value) for value in observations)
        finally:  # the bound records' key of the senses is read, not counted, as the branch is
            if region is not None and counted is not None:
                region.work.clear()
                region.work.update(counted)
        if not sequence:
            return ()
        batch = len(sequence[0])
        if any(len(value) != batch for value in sequence):
            raise ValueError("imagined observations must preserve the batch's stream identities")
        current = _copy_state(self._activity())
        if current is not None and len(np.atleast_2d(current.v)) != batch:
            raise ValueError("imagined batch must match the live streams; reset for new streams")
        # every memory's private branch: the traces and the history follow the branch, the
        # recall memory reads the live slots and writes none, the stores are read
        branch = Memories({name: memory.branch() for name, memory in self.memories.items()})
        trace, echo = branch.get("working_memory"), branch.get("efference")
        heard, recalled = branch.get("history"), branch.get("recall")
        told = branch.get("message")
        kept = branch.get("longterm")
        if kept is not None:
            kept.message = told  # the branch's records are read under the branch's own key
        # the branch issues the act the brain would issue where the act is heard, by the copy
        # of the command or by a recall memory that keeps it; the episodic vote is read under
        # the branch's own temporal context, the stream's moved on privately by the branch's
        # acts
        issues = echo is not None or (recalled is not None and recalled.action)
        episodic = branch.get("episodic")
        # the learned code's live state stays as it was: an imagined moment settles the region
        # as a real one does, at the step its competition needs, and the branch leaves the
        # region's step, its work counts and its latest phase, and the moment's code, as it
        # found them
        moment, settlement = self._coded_moment, self._code_settlement
        held = None if region is None else (
            region.halvings, region.graph, region.last, dict(region.work)
        )
        phases = []
        try:
            for value in sequence:
                self._prepare(value, trace=trace)  # a learned code in the branch's own context
                drive = self._branch_stimulus(value)
                code = self._coded(value)
                place = self._placed(value)
                drive = branch.stimulus(drive, self._read_moment(value, code, place))
                phase = self._equilibrate(
                    drive, current, budget=budget, tolerance=float(tolerance)
                )
                phases.append(phase)
                if not np.all(phase.qualified):
                    break
                current = _copy_state(phase.state)
                if trace is not None:
                    trace.update(phase.state)
                command = None
                if issues:
                    # the imagined branch issues, privately, the act the brain would issue: its
                    # complete greedy choice, the readout with the episodic vote under the branch's
                    # own key, after which the branch's context moves on
                    key = None if episodic is None else episodic.key(code)
                    choice = self._greedy(phase.state, place, key)
                    if episodic is not None and key is not None:
                        episodic.issue(key, choice, code)  # keyed as the stream keys its own
                    command = self._command(choice)
                if echo is not None:
                    assert command is not None
                    echo.issue(command)
                if heard is not None:
                    # the imagined observation, as the cortex read it, joins the private history
                    heard.hear(self._heard(value, code))
                if told is not None:
                    told.hear(self._heard(value, code), None if trace is None else trace.last)
                if kept is not None:
                    kept.hear(self._heard(value, code))  # its turns move on; nothing written
                if recalled is not None:
                    # the branch's cortex moves on, and with ``recall_action`` its command
                    recalled.witness(code, phase.state, command if recalled.action else None)
        finally:
            self._coded_moment, self._code_settlement = moment, settlement
            if region is not None and held is not None:
                region.halvings, region.graph, region.last, work = held
                region.work.clear()
                region.work.update(work)
        return tuple(phases)

    @_operation
    def act(
        self,
        observations: Any,
        *,
        greedy: bool = False,
        temperature: float | Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Qualify the whole graph and choose an action for each continuing stream.

        ``learning.free_steps`` bounds repair, with one rescue of as many sweeps on the
        damping ladder; ``learning.tolerance`` checks the full potential/adaptation
        equations, including optional observers.
        Exhaustion raises ``RuntimeError`` before changing activity, memory,
        random state or pending feedback. A cached state is always checked anew.
        Reward eligibility retains its separate finite nudged-phase contract.
        ``temperature`` samples the settled motor state at another softmax
        temperature than the learner's, or one per motor slot. Eligibility credits
        the policy that actually sampled the action at those temperatures.
        """
        x = self._observations(observations)
        current = self.basal_ganglia.state
        if current is not None and _batch_of(current) != len(x):
            raise ValueError("action batch must match the live streams; reset for new streams")
        if temperature is not None:
            temperature = self.basal_ganglia._temperature(temperature)
        compiled = (
            greedy and temperature is None and _moment.SHORTCUTS and self._compiled_moment()
        )
        action: np.ndarray | None = (
            # the one compiled call keeps no carried state apart from its solve: a brain with
            # surprise takes the same calls in turn, where the residual is read
            self._act_compiled(x) if compiled and _moment.ONE_CALL and self.surprise is None
            else None
        )
        if action is None:
            drive, free = self._settled(x)
            if compiled:
                action = self._greedy_choice(x, drive, free)
            if action is None:
                action = self._choose(x, drive, free, greedy=greedy, temperature=temperature)
        self._acted = (x.copy(), self.basal_ganglia.state)
        return action

    def _greedy_choice(
        self, x: np.ndarray, drive: np.ndarray, free: BrainState
    ) -> np.ndarray | None:
        """``_choose(x, drive, free, greedy=True)`` of the compiled moment in the calls it makes
        for a brain of one motor slot without an episodic vote, a learned code, learned fields,
        an efference copy, a held message, long-term records, a heard history or rehearsal: the
        same action and state to the bit; None for any other brain (the caller then chooses)."""
        agent = self.basal_ganglia
        if (
            self._episodic is not None or self.learned_code is not None
            or self.efference is not None
            # a held message and long-term records hear the moment, learned fields learn from
            # it: ``_choose`` takes them
            or self.message is not None or self.longterm is not None or self.fields is not None
            or (self.history is not None and type(self.history) is not History)
            or self.learner.slot_count != 1 or self.learner.config.rehearsal
            or type(agent).act is not ActorCritic.act or _resident(drive)
            or not np.isfinite(drive).all()
        ):
            return None
        agent._free = free
        agent._free_brain = self.brain
        agent._drive = drive.copy()
        self._prepared = None
        self._awaiting = None
        if self.surprise is not None:
            self._surprised(x)  # before the memories write: they read the moment's surprise
        code = self._coded(x)
        # the actor's greedy act on the free state it holds (``ActorCritic.act``)
        agent._pending = None
        agent._pending_memory = None
        agent._pending_hearing = None
        agent._pending_entropy = None
        spans = (
            _moment.after_spans(self)
            if self.recall is not None and not self.recall.action and code is x
            and self.recall._compiles(len(x)) and isinstance(free.activation, np.ndarray)
            and (self.working_memory is None or self.working_memory._device is None)
            else None
        )
        action: Any
        if spans is not None:  # the choice, the trace's step and the write in one pass
            action, clear = _moment.act_after(self, x, free, spans)
            if not clear:
                action = np.argmax(agent.probabilities(free, None, bias=None), axis=-1)
            action = np.asarray(action, dtype=np.int64)
        else:
            cleared = agent._clear_greedy(free)
            if cleared is None:
                cleared = np.argmax(agent.probabilities(free, None, bias=None), axis=-1)
            action = np.asarray(cleared, dtype=np.int64)
            if self.working_memory is not None:
                self.working_memory.update(free)
            if self.recall is not None:
                self.recall.witness(
                    code, free, self._command(action) if self.recall.action else None,
                    surprise=self._moment_surprise(len(x), self.recall),
                )
        if self.history is not None:
            # the observation acted on joins the heard past, as ``_choose`` hears it
            self.history.hear(self._heard(x, code))
        if self._episode_moments:
            self._episode_moments, self._episode_told = [], np.zeros(0, dtype=np.int64)
        self._moment = None
        self._moment_code = None
        if not self._surprise_private:
            self._surprise_seen = None  # the stream has moved on
        return cast(np.ndarray, action)

    def _settled(self, x: np.ndarray) -> tuple[np.ndarray, BrainState]:
        """The drive of validated observations and its qualified free state, warm from the
        stream's last state; the observations' code is computed here once for the moment.
        Refusal raises before anything changes."""
        if (
            _moment.SHORTCUTS and self.learned_code is None and self.sparse_code is None
            and self.fields is None and self._compiled_moment()
        ):
            # the compiled moment's read and solve without the general path's layers: the code
            # of the moment is the observations, and the drive the compiled read's
            held = self._coded_moment
            self._coded_moment = (x, x, None, x, None)
            try:
                drive = self._compiled_drive(x, x)
                if drive is not None:
                    free = self._qualified(drive, self._activity(), operation="act")
                    if self.surprise is not None:
                        self._read_surprise(x, drive, self._activity())
                    return drive, free
            except BaseException:
                self._coded_moment = held
                raise
        with self._code_attempt():
            self._prepare(x)
            drive = self._moment_drive(x)
            free = self._qualified(drive, self._activity(), operation="act")
            if self.surprise is not None:
                self._read_surprise(x, drive, self._activity())
            return drive, free

    def _coded(self, x: np.ndarray) -> np.ndarray:
        """The observation code of the moment being acted on, computed by ``_settled``; of any
        other observations, computed here."""
        coded = self._coded_moment
        return coded[1] if coded is not None and coded[0] is x else self._code(x)

    def _fade_key(self, x: Any) -> np.ndarray | None:
        """The place key a fading store's records are cued by this moment (``memory_fade``):
        the observation code where the store keys on it, else the observations."""
        try:
            x = _on_host(x)
            if self._senses is not None:  # the moment's rows, as the moment itself read them
                x = self._sensed_rows(x)
            raw = np.atleast_2d(np.asarray(x, dtype=float))
            return np.atleast_2d(np.asarray(self._code(raw))) if self._coded_keys else raw
        except (TypeError, ValueError):  # no key of this moment: it cues no record
            return None

    def _placed(self, x: np.ndarray) -> np.ndarray:
        """The code the place stores key on (the associative store, the episodic place
        records): the moment's, kept by ``_prepare``; of any other observations, the
        context-free code with a learned code, else their observation code."""
        coded = self._coded_moment
        if coded is not None and coded[0] is x:
            return coded[3]
        return self._code(x)

    def _choose(
        self,
        x: np.ndarray,
        drive: np.ndarray,
        free: BrainState,
        *,
        greedy: bool,
        temperature: float | Sequence[float] | np.ndarray | None = None,
        learn_code: bool = True,
    ) -> np.ndarray:
        """Issue the action of a qualified free state: the stream advances to it.

        ``live`` holds the code's tables still in routine; explicit acts keep its local
        learning rule, including greedy acts.
        """
        self.basal_ganglia._free = free
        self.basal_ganglia._free_brain = self.brain
        self.basal_ganglia._drive = _held_drive(drive)
        settled = self._last_settlement
        if (
            not greedy and settled is not None and settled.get("rescue_steps")
            and self.basal_ganglia.config.eta > 0
        ):
            # the sampled act's nudged phases start from this state and run their sweeps
            # undamped (``nudged_steps``), where the free solve needed the damping
            warnings.warn(
                "a sampled act settled only under the damping rescue: its reward step reads "
                "nudged phases that run undamped from that state, so it can read an "
                "oscillation rather than a settled contrast and drive the weights to their "
                "rails. A negative lateral on a slot of many actions is the usual cause; see "
                "docs/tune.md, 'Operating point and motor competition'.",
                RuntimeWarning,
                stacklevel=2,
            )
        recall = self.recall
        # with ``recall_consolidation``: the moment as the brain has it without the read
        self._quiet = (
            recall.silenced(drive) if recall is not None and recall.consolidation else None
        )
        self._heat = None if self._quiet is None else self._drawn(greedy, temperature)
        self._gave = None
        self._quiet_vote = None
        self._prepared = None
        self._awaiting = None
        if self.surprise is not None:
            self._surprised(x)  # before the memories write: they read the moment's surprise
        code = self._coded(x)  # the memories key on the observation code
        place = self._placed(x)  # the place stores on the place key
        episodic = self._episodic
        key = bias = reads = None
        if episodic is not None:
            key = episodic.key(code)
            reads = episodic.reads(place, key)
            bias = episodic.weigh(reads)
        action = self.basal_ganglia.act(drive, greedy=greedy, temperature=temperature, bias=bias)
        if episodic is not None and reads is not None:
            self._scored(reads, action, bias, greedy, temperature)
        if self._heat is not None:  # how often the brain gives this act on this moment
            self._quiet_vote = bias
            self._gave = (self._whole(len(action)) if greedy
                          else self._given(free, action, self._heat, vote=bias))
        state = self.basal_ganglia.state
        if learn_code and self.learned_code is not None and state is not None:
            self._learn_code(state)  # the region's step at every accepted moment
        if learn_code and self.fields is not None:
            # the fields' step from every frame of an accepted moment
            self.fields.learn(x[:, : self.fields.inputs])
        if self.working_memory is not None and state is not None:
            self.working_memory.update(state)
        if self.efference is not None:
            self.efference.issue(self._command(action))
        if self.history is not None:
            # the observation acted on, as the cortex read it, joins the heard past; the next
            # drive holds the present
            self.history.hear(self._heard(x, code))
        if self.message is not None:
            # the moment acted on joins the message, and its settled cortex addresses the
            # next moment's read of it
            self.message.hear(
                self._heard(x, code),
                None if self.working_memory is None else self.working_memory.last,
            )
        if self.longterm is not None:
            # after the message: a turn it holds from this moment, or the moment after a turn
            # written where it says more than the record its key finds
            self.longterm.hear(
                self._heard(x, code), surprise=self._moment_surprise(len(x), self.longterm)
            )
        if self.recall is not None:
            # the moment acted on joins the stream's slots, with ``recall_action`` with the
            # command executed on it; its settled cortex enters the next moment's address
            self.recall.witness(
                code, free, self._command(action) if self.recall.action else None,
                surprise=self._moment_surprise(len(x), self.recall),
            )
        self._hear_episode(x)  # with ``learning_rehearsal``, the moment joins its episode
        if episodic is not None:
            guess = None
            if episodic.steps:
                assert state is not None
                # how far the choice was the brain's best guess: the chosen action's
                # probability under its own policy, without the heat of exploration, over the
                # most probable action's (1 for the best guess), averaged over the slots
                p = self.basal_ganglia.probabilities(state, bias=bias)
                rows = np.arange(len(action))
                if action.ndim == 2:
                    slots = np.arange(action.shape[1])
                    picked = p[rows[:, None], slots[None, :], action]
                    guess = (picked / np.maximum(p.max(axis=-1), 1e-12)).mean(axis=1)
                else:
                    guess = p[rows, action] / np.maximum(p.max(axis=-1), 1e-12)
                guess = np.minimum(guess, 1.0)
            # what the stream did joins its temporal context after what it saw, and with replay
            # the decision its path
            episodic.decide(place, key, action, guess, code)
        self._moment = None if greedy else (x.copy(), action.copy())
        if self.recall is not None:  # with ``recall_importance``, the read the outcome will pay
            self.recall.mark(not greedy)
        # with a learned code the place key the decision was taken under, settled at this moment
        self._moment_code = (
            None if greedy or self.learned_code is None else np.array(place, copy=True)
        )
        if not self._surprise_private:
            self._surprise_seen = None  # the stream has moved on
        return action

    def _scored(
        self, reads: list[np.ndarray], action: np.ndarray, bias: np.ndarray | None,
        greedy: bool, temperature: float | Sequence[float] | np.ndarray | None,
    ) -> None:
        """What the act just issued says of each read of the episodic memory
        (``EpisodicRecords.chose``), under the policy that drew it and at the scale of the
        actor's own eligibility (``ActorCritic._nudged_groups``): the learner's temperature, or
        a colder one the act was drawn at, over the temperature of each slot."""
        episodic, agent = self._episodic, self.basal_ganglia
        assert episodic is not None
        if greedy or episodic.trust is None:
            episodic.chose(reads, action, None)
            return
        state = agent.state
        assert state is not None
        heat = self._drawn(False, temperature)
        base = min(float(self.learner.config.temperature), float(heat.min()))
        episodic.chose(
            reads, action, agent.probabilities(state, temperature, bias=bias), base / heat
        )

    def _greedy(self, state: BrainState, code: np.ndarray, key: np.ndarray | None) -> np.ndarray:
        """The brain's complete greedy choice on a settled state: the action a greedy act on it
        issues, one per output slot, ``(batch,)`` or ``(batch, slots)``. With
        ``memory_choice`` the records' vote for the observation ``code`` under ``key``, the
        decision's own temporal key (``_decision_key``, read before the decision moves the
        context on), joins the readout before each slot's softmax and the most probable
        action is taken, as ``_choose`` and ``ActorCritic.act`` do for a greedy act; without
        it the choice is the most active motor neuron of every slot, the readout's argmax,
        which differs from a greedy act's softmax argmax only at an exact tie
        of two motor activations. Pure: the records are read and nothing changes. The
        surprise lesson judges by this choice, ``live`` decides from it whether an issued
        action was the brain's own best guess, and an imagined branch issues it."""
        episodic = self._episodic
        if episodic is None:
            return self._choices(state)
        p = self.basal_ganglia.probabilities(state, bias=episodic.vote(code, key))
        return np.asarray(np.argmax(p, axis=-1), dtype=np.int64)

    def _decision_key(self, code: np.ndarray) -> np.ndarray | None:
        """The temporal key of a decision taken now on this observation code, before the
        decision moves the stream's context on; None without context records."""
        return None if self._episodic is None else self._episodic.key(code)

    def _command(self, action: np.ndarray) -> np.ndarray:
        """The ``(batch, motor)`` one-hot of an issued action: one per row, or one per slot."""
        return command(action, len(self.motor_index), self.learner.slot_offsets)

    @_moment_of_life
    def learn(
        self,
        reward: Any,
        done: Any,
        next_observations: Any,
        *,
        bootstrap: Any = None,
        salience: Any = None,
    ) -> dict[str, float]:
        """Dopamine from the reward of the last action; ``done`` rows start a new episode.

        A ``done`` row's working trace, efference copy, heard history, held message and
        long-term records' turn begin afresh, and its recall memory's slots are emptied; the
        long-term records themselves stay.
        The hippocampus records the reward of the chosen action for the situation it was
        chosen in, and the next choice in that situation reads the record. A refused
        feedback update preserves that pending action and both memories; retry this
        outcome after adjusting its numerical configuration. After ``wait`` the next
        state settles from the state the stream sensed last; the critic's eligibility
        still belongs to the state the action was chosen in. With a positive
        ``recall_address_reward`` the recall memory's address map steps on its own trace by
        the same dopamine, and the report names the step (``address_reward_step``).
        With bound records ``learn`` pays and refuses no record: a reward reaches the record of
        the acted moment through ``step`` and ``live``.
        """
        following = self._observations(next_observations)
        # Preflight without reading or resetting memories: invalid input must not write an episode.
        # Only the next drive's shape is needed here; computing it would already settle code.
        shape = np.broadcast_to(0.0, (len(following), self.connectome.n))
        reward, done, _, bootstrap = self.basal_ganglia._validated_transition(
            reward, done, shape, bootstrap
        )
        importance = SynapticMemory.salience_vector(
            np.abs(reward) if salience is None else salience, len(following)
        )
        judged = self._judged_alone(reward)  # with ``recall_consolidation``
        heat, gave, vote = self._heat, self._gave, self._quiet_vote
        with self._code_attempt():
            report = self._learn_outcome(
                reward, done, following, bootstrap, importance, salience is not None,
                needed=None if judged is None else judged[2],
            )
        if judged is not None:
            report.update(self._consolidate(*judged[:5], reward=reward, keys=judged[5]))
            self.last_learning.update(
                {name: value for name, value in report.items() if name.startswith("consolid")}
            )
            recall = self.recall
            assert recall is not None
            # the paid acts the brain does not give without its read
            rows = (judged[2] >= recall.USED) & (reward > 0)
            self._noted(judged[0][rows], judged[1][rows], judged[3][rows], heat,
                        None if gave is None else gave[rows],
                        vote=None if vote is None else vote[rows], decided=judged[4][rows],
                        keys=judged[5][rows])
        return report

    def _drawn(
        self, greedy: bool, temperature: float | Sequence[float] | np.ndarray | None = None
    ) -> np.ndarray:
        """How an act is drawn, per motor slot: the softmax temperature of a sampled act (the
        learner's unless one is given), zero for a best guess."""
        slots = self.learner.slot_count
        if greedy:
            return np.zeros(slots)
        drawn = np.asarray(self.basal_ganglia._temperature(temperature), dtype=float)
        return np.array(np.broadcast_to(drawn, (slots,)))

    def _given(
        self, state: BrainState, action: np.ndarray, heat: np.ndarray, *,
        vote: np.ndarray | None = None,
    ) -> np.ndarray:
        """The share of the brain's acts on a settled ``state`` that give each motor slot the
        choice ``action`` gives it, per row and slot, shaped as the acts are (``(rows,)`` with
        one slot, ``(rows, slots)`` with several), for acts drawn as ``heat`` says (``_drawn``:
        one row for every row of the state, or a row each): the probability its policy gives
        the slot's choice at the slot's temperature; for a best guess (a heat of zero) one
        where the policy's greedy choice in the slot is the act's, zero elsewhere. The slots
        are drawn apart, so the share of the whole act is their product. An episodic vote
        enters both readings."""
        rows, slots = len(action), self.learner.slot_count
        acts = np.asarray(action).reshape(rows, slots)
        heat = np.broadcast_to(np.asarray(heat, dtype=float).reshape(-1, slots), (rows, slots))
        sampled = (heat > 0).all(axis=1)
        given = np.zeros((rows, slots))
        if (~sampled).any():
            best = (self._choices(state) if vote is None else
                    self.basal_ganglia.probabilities(state, bias=vote).argmax(axis=-1))
            given = np.asarray(best.reshape(rows, slots) == acts, dtype=float)
        for drawn in np.unique(heat[sampled], axis=0):
            at = sampled & (heat == drawn).all(axis=1)
            p = self.basal_ganglia.probabilities(state, drawn, bias=vote).reshape(rows, slots, -1)
            given[at] = np.take_along_axis(p, acts[:, :, None], axis=2)[:, :, 0][at]
        return given[:, 0] if slots == 1 else given

    def _whole(self, rows: int) -> np.ndarray:
        """The shares of a best guess on its own settle (``_given``): one in every slot."""
        slots = self.learner.slot_count
        return np.ones(rows) if slots == 1 else np.ones((rows, slots))

    def _rise(self, gave: np.ndarray, without: np.ndarray) -> np.ndarray:
        """How much more often each motor slot gives the act's choice with the recall
        memory's read than without it (``gave`` and ``without`` as ``_given`` gives them),
        never below zero, ``(rows, slots)``. An act's need is the most any of its slots
        rises: a read that decides one slot of several is needed for the act."""
        rows, slots = len(gave), self.learner.slot_count
        rise = np.reshape(gave, (rows, slots)) - np.reshape(without, (rows, slots))
        return np.asarray(np.maximum(rise, 0.0), dtype=float)

    def _decided(self, action: np.ndarray, decided: np.ndarray) -> np.ndarray:
        """The labels of a consolidation lesson: the act's choice in each motor slot the read
        decided (``decided``, ``(rows, slots)``), and with several slots ``OPEN`` in the
        others, which the lesson leaves as they are."""
        from .learning import OPEN

        slots = self.learner.slot_count
        if slots == 1:
            return np.asarray(action)
        acts = np.asarray(action).reshape(len(action), slots)
        return np.where(decided, acts, OPEN)

    def _same_act(
        self, held: np.ndarray, act: np.ndarray, decided: np.ndarray | None = None
    ) -> bool:
        """Whether a journal row's act ``held`` is ``act``: in every motor slot, or with
        ``decided`` in the slots the read decided."""
        if decided is None:
            return bool(np.array_equal(held, act))
        mask = np.reshape(decided, -1)
        return bool(np.array_equal(np.reshape(held, -1)[mask], np.reshape(act, -1)[mask]))

    def _judged_alone(
        self, reward: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        """With ``recall_consolidation``, at an outcome that paid a sampled act: the
        observations the act was chosen on, the act, per stream how far the read was needed,
        the drive of the act without the recall memory's read (``Recall.silenced``: the
        working trace, the heard history and the copy of the last command as the act had
        them), the motor slots the read decided, ``(streams, slots)``, and the recall
        memory's key of the act's moment (``_journal_keys``). A slot's rise is how
        much more often the brain gives the slot's choice with the read than without it: its
        share of the brain's acts on the act's own settle (``_gave``) less that share on the
        settle of the drive without the read, for acts drawn as the paid act was
        (``_given``), never below zero (``_rise``). The need is the most any slot rises, and
        the read decided the slots that rise ``Recall.USED`` or more. With one slot the need
        is how much more often the brain gives the paid act with the read than without it.
        None without the option, without a paid act, or where the solve or the settle of the
        moment's key is refused (the outcome is then learned as without the option). Pure:
        nothing is read from or written to the memories."""
        recall = self.recall
        if (
            recall is None or not recall.consolidation or self._moment is None
            or not np.any(reward > 0)
        ):
            return None
        x, action = self._moment
        quiet, heat, gave = self._quiet, self._heat, self._gave
        if (
            len(x) != len(reward) or quiet is None or heat is None or gave is None
            or len(quiet) != len(x) or len(gave) != len(x)
        ):
            return None
        try:
            state = self._qualified(quiet, operation="predict")
            keys = self._journal_keys(x)
        except RuntimeError:
            return None
        rise = self._rise(gave, self._given(state, action, heat, vote=self._quiet_vote))
        return (x, action, rise.max(axis=1), quiet, rise >= recall.USED, keys)

    def _journal_keys(self, x: np.ndarray) -> np.ndarray:
        """The recall memory's key of observations ``x`` (``observation_code``), for the
        journal of paid acts: the observations themselves without a code, their fixed code, or
        their learned code settled from rest on the observations alone; the moment's own
        report of its code stays the moment's."""
        rows = np.asarray(x, dtype=float)
        if self.learned_code is None:
            return np.array(self._code(rows), dtype=float)
        report = self._code_settlement
        try:
            key, _ = self._independent_code(rows)
        finally:
            self._code_settlement = report
        return np.array(key, dtype=float)

    def _paid_matches(self, keys: np.ndarray, *, advance: bool) -> list[int]:
        """The journal row each moment pays again, or -1: the row whose key lies most alike
        the moment's key (``keys``, the recall memory's, ``_journal_keys``) at a cosine of the
        memory's ``again`` or above, the latest among equals; keys of no length (a blank
        moment) are one moment. The journal reads a moment told
        again as the memory's strength law does, on what the brain makes of its senses: the
        observations themselves for a brain without a code, else their code. Lessons use the
        old journal; recording also sees earlier payments in this batch, in order, each in
        place of the row it paid again."""
        recall = self.recall
        assert recall is not None
        keys = np.asarray(keys, dtype=float)
        held = self.paid_keys if len(self.paid_counts) else np.zeros((0, keys.shape[1]))
        pool = np.concatenate([held, keys]) if advance else held
        live = np.zeros(len(pool), dtype=bool)
        live[: len(held)] = True
        lengths = np.linalg.norm(pool, axis=1)
        matches = []
        for index, key in enumerate(keys):
            length = lengths * np.linalg.norm(key)
            if np.linalg.norm(key) > 0:
                alike = np.where(length > 0, (pool @ key) / np.where(length > 0, length, 1.0), 0.0)
            else:  # keys of no length are one moment, and like no other
                alike = np.where(lengths > 0, 0.0, 1.0)
            found = np.flatnonzero(live & (alike >= recall.again))[::-1]
            previous = int(found[np.argmax(alike[found])]) if len(found) else -1
            matches.append(previous)
            if advance:
                if previous >= 0:
                    live[previous] = False
                live[len(held) + index] = True
        return matches

    def _paid_before(
        self, x: np.ndarray, action: np.ndarray, decided: np.ndarray | None = None, *,
        keys: np.ndarray | None = None,
    ) -> np.ndarray:
        """How often each row's act paid before on its moment, as the journal of paid acts
        holds it (``paid_counts``, ``_paid_matches`` on the moments' keys ``keys``,
        ``_journal_keys`` of ``x`` when None): zero for a moment it does not hold, or holds
        with another act; with ``decided`` the act in the motor slots the read decided."""
        before = np.zeros(len(x))
        if not len(x) or not len(self.paid_counts):
            return before
        keys = self._journal_keys(x) if keys is None else keys
        for row, previous in enumerate(self._paid_matches(keys, advance=False)):
            if previous >= 0 and self._same_act(
                self.paid_actions[previous], action[row],
                None if decided is None else decided[row],
            ):
                before[row] = self.paid_counts[previous]
        return before

    def _consolidate(
        self, x: np.ndarray, action: np.ndarray, needed: np.ndarray, quiet: np.ndarray,
        decided: np.ndarray, *, reward: np.ndarray, keys: np.ndarray | None = None,
    ) -> dict[str, float]:
        """With ``recall_consolidation``, after an outcome is learned and before its act joins
        the journal: the cortex takes one lesson of each paid act the brain does not give
        without its read (``needed``, the most a motor slot's share rises with the read, at
        least ``Recall.USED``) that paid before on its observation with the same choices in
        the slots the read decided (``decided``, ``_paid_before``), on the moment without the
        read (``quiet``); the lesson teaches those slots and leaves the others open. The step
        is ``consolidation`` times a lesson's step times that need (the mean over the rows
        taught), given by ``_consolidation_lesson``. ``keys`` are the recall memory's keys of
        the moments (``_journal_keys`` when None). Returns the rows paid, the need summed over
        them and the rows taught."""
        recall = self.recall
        assert recall is not None
        paid = reward > 0
        rows = paid & (needed >= recall.USED)
        rows[rows] = self._paid_before(
            x[rows], action[rows], decided[rows], keys=None if keys is None else keys[rows]
        ) > 0
        report = {
            "consolidation_paid": float(paid.sum()),
            "consolidation_needed": float(needed[paid].sum()),
            "consolidation_taught": 0.0,
        }
        if not rows.any():
            return report
        rate = float(recall.consolidation) * float(needed[rows].mean())
        report.update(self._consolidation_lesson(
            quiet[rows], self._decided(action[rows], decided[rows]), rate
        ))
        return report

    def _consolidation_lesson(
        self, drive: np.ndarray, action: np.ndarray, rate: float,
    ) -> dict[str, float]:
        """One consolidation lesson: the cortex is taught the acts ``action`` on ``drive``, the
        moments without the recall memory's read, at ``rate`` times a lesson's step, every row
        (also one whose best guess is the act: the lesson moves the policy toward it), and
        with several motor slots none of a row's ``OPEN`` slots (``_decided``); with
        ``learning_rehearsal`` a replay of earlier lessons' rows follows (the lesson's own rows
        join no reservoir). A refused phase teaches nothing. Returns the rows taught and
        rehearsed."""
        from .learning import LearningPhaseError

        report = {"consolidation_taught": 0.0}
        learner = self.learner
        config = learner.config
        try:
            with self._code_attempt():
                learner.config = replace(  # every row is taught: no option of a surprise lesson
                    config, eta=config.eta * rate, surprise=False, surprise_share=False,
                    surprise_slots=False,
                    eta_bias=None if config.eta_bias is None else config.eta_bias * rate,
                )
                try:
                    learner.step(drive, learner._labels(action, open=True))
                finally:
                    learner.config = config
        except LearningPhaseError:
            return report
        report["consolidation_taught"] = float(len(drive))
        self._prepared = None  # the next act settles under the taught synapses
        self.basal_ganglia._drive = None
        if config.rehearsal and len(self.rehearsal_moments) and report["consolidation_taught"]:
            count = max(1, int(round(config.rehearsal * report["consolidation_taught"])))
            index = _reservoir_draws(self.rehearsal_draws, count, len(self.rehearsal_moments))
            self.rehearsal_draws += count
            replay = self._replayed(
                [self.rehearsal_moments[row] for row in index], self.rehearsal_labels[index]
            )
            report["consolidation_rehearsed"] = float(replay.get("rows", 0.0))
        return report

    def _noted(
        self, x: np.ndarray, action: np.ndarray, quiet: np.ndarray | None,
        heat: np.ndarray | None, gave: np.ndarray | None, *, vote: np.ndarray | None = None,
        decided: np.ndarray | None = None, keys: np.ndarray | None = None,
    ) -> None:
        """With ``recall_consolidation``: paid acts join the acts a rest replays
        (``paid_moments``, ``paid_actions``, ``paid_counts``, ``paid_drives``,
        ``paid_heats``, ``paid_shares``), one row per observation, with ``quiet``, the drive of
        each paid moment without the recall memory's read, ``heat``, how the acts were drawn
        (``_drawn``), and ``gave``, the share of the brain's acts on each moment that gave each
        motor slot the act's choice (``_given``), and ``keys``, the recall memory's key of each
        moment (``paid_keys``; ``_journal_keys`` when None, and nothing joins where that
        settle is refused). An observation paid again
        (``_paid_matches``, on those keys) for the same act, with ``decided`` the same choices
        in the slots the read decided, counts once more and keeps its latest observation, key,
        act, drive, heat and share; paid for another act it begins anew with that act.
        The latest paid is last, and beyond the recall bank's capacity the least recent
        leaves."""
        recall = self.recall
        if (
            recall is None or not recall.consolidation or not len(x)
            or quiet is None or heat is None or gave is None
            or len(quiet) != len(x) or len(gave) != len(x)
        ):
            return
        moments, actions, counts = self.paid_moments, self.paid_actions, self.paid_counts
        drives, heats, shares = self.paid_drives, self.paid_heats, self.paid_shares
        if keys is None:
            try:
                keys = self._journal_keys(x)
            except RuntimeError:  # a key's settle refused: the payment joins no row
                return
        keys = np.asarray(keys, dtype=float)
        held = self.paid_keys if len(counts) else np.zeros((0, keys.shape[1]))
        votes = self._paid_votes
        if votes is None and vote is not None:
            votes = np.zeros((len(counts), vote.shape[1]))
        if votes is not None and vote is None:
            vote = np.zeros((len(x), votes.shape[1]))
        drawn = np.broadcast_to(np.asarray(heat, dtype=float).reshape(1, -1),
                                (len(x), heats.shape[1]))
        start = len(counts)
        actions = np.concatenate([actions, np.asarray(action, np.int64)])
        counts = np.concatenate([counts, np.ones(len(x), dtype=np.int64)])
        latest = np.ones(len(counts), dtype=bool)
        limit = np.iinfo(counts.dtype).max
        for row, previous in enumerate(self._paid_matches(keys, advance=True), start=start):
            if previous >= 0:
                latest[previous] = False
                if self._same_act(actions[previous], actions[row],
                                  None if decided is None else decided[row - start]):
                    counts[row] = min(int(counts[previous]) + 1, limit)
        keep = np.flatnonzero(latest)[-recall.capacity:]
        old = keep[keep < start]
        new = keep[keep >= start] - start

        def joined(held: np.ndarray, added: np.ndarray) -> np.ndarray:
            return np.concatenate([held if len(old) == start else held[old],
                                   added if len(new) == len(x) else added[new]])

        self.paid_moments = joined(moments, x)
        self.paid_keys = joined(held, keys)
        self.paid_actions, self.paid_counts = actions[keep], counts[keep]
        self.paid_drives = joined(drives, np.asarray(quiet, dtype=float))
        self.paid_heats = joined(heats, drawn)
        self.paid_shares = joined(shares, np.asarray(gave, dtype=float))
        if votes is not None and vote is not None:
            self._paid_votes = joined(votes, vote)

    def _rest_arguments(self, rest: Any) -> dict[str, Any] | None:
        """``step``'s and ``live``'s ``rest=``, as ``rest``'s arguments, refused before
        anything changes: None or False for no rest, True for a rest as ``rest()`` takes it,
        a count for at most that many lessons, or the arguments by name."""
        if rest is None or rest is False:
            return None
        arguments: dict[str, Any] = {}
        if isinstance(rest, Mapping):
            arguments = dict(rest)
        elif rest is not True:
            arguments["lessons"] = rest
        self._rest_checked(**arguments)
        return arguments

    def _rest_checked(self, lessons: Any = None) -> None:
        """``rest``'s argument and its brain, refused before anything changes."""
        recall = self.recall
        if recall is None or not recall.consolidation:
            raise ValueError(
                "a rest teaches the cortex the paid acts of a memory with "
                "recall_consolidation: this brain has none"
            )
        if lessons is not None and (
            isinstance(lessons, (bool, np.bool_)) or not isinstance(lessons, (int, np.integer))
            or lessons < 0
        ):
            raise ValueError("lessons must be a nonnegative integer, or None for no bound")

    @staticmethod
    def _rest_order(counts: np.ndarray, need: np.ndarray) -> np.ndarray:
        """The journal's rows in the order a rest teaches them: by how often the act paid
        times its need, the most first and the latest paid among equals."""
        return np.lexsort((-np.arange(len(counts)), -(counts * need)))

    @_operation
    def rest(self, *, lessons: int | None = None) -> dict[str, float]:
        """A rest: the cortex is taught the day's paid acts the brain does not give without
        its recall memory's read (``recall_consolidation``, cadence#420).

        Under ``live`` a calm brain answers and learns nothing, so what its memory is used
        for in routine moves nowhere while it lives. The brain keeps the acts that were paid
        (``paid_moments``: a calm act that paid, and a sampled act that paid and that the
        brain did not give without its read), one row per observation with how often it paid,
        the drive of its latest paid moment without the read (``paid_drives``: the senses,
        the working trace, the heard history and the copy of the last command as the act had
        them), how that act was drawn (``paid_heats``: its softmax temperature, zero for a
        calm act, the brain's best guess) and the share of its acts on that moment that gave
        each motor slot the act's choice (``paid_shares``: one for a calm act). A rest judges
        every row on that drive, as a paid outcome is judged: a slot's rise is how much more
        often the brain gave the slot's choice at its paid moment than it gives it there, for
        acts drawn as the paid act was (for a calm act one or zero: its best guess there is
        another choice, or the act's), and the need of a row is the most any slot rises. An
        act the brain gives there (a need below ``Recall.USED``) has moved: its row leaves,
        and where the brain follows one
        stream the slots a read of its observation attends give up their depth by their share,
        as a paid read that was not needed releases them. An act the brain does not give there
        and that paid more than once is taught to the cortex in the motor slots that rise
        ``Recall.USED`` or more, the others left open, one consolidation lesson a row at
        ``recall_consolidation`` times a lesson's step times its need, each followed by its
        rehearsal replay as at the moment of use; a first paid use teaches nothing, and its
        row stays.

        ``lessons`` bounds the lessons of this rest (None for every row that needs one). The
        rows take them by how often their act paid times its need, the most first and the
        latest paid among equals. Nothing of the streams changes but the synapses they settle
        under: no moment is written.
        ``step(..., rest=True)`` and ``live(..., rest=True)`` rest at their place in a moment,
        after the preceding action's outcome is taken and before the moment's act.

        Refused while a sampled action awaits its outcome, and for a brain without
        ``recall_consolidation``. Returns the rows held (``rest_acts``), those the brain did
        not give without its read (``rest_needed``), the lessons taught and the rows rehearsed
        (``rest_taught``, ``rest_rehearsed``) and the rows that left (``rest_moved``).
        ``last_rest`` holds this report."""
        self._rest_checked(lessons)
        recall = self.recall
        assert recall is not None
        if self.basal_ganglia._pending is not None:
            raise RuntimeError(
                "a sampled action awaits its outcome: rest with step(..., rest=True) or "
                "live(..., rest=True), which take the outcome first"
            )
        count = len(self.paid_counts)
        report = dict.fromkeys(
            ("rest_acts", "rest_needed", "rest_taught", "rest_rehearsed", "rest_moved"), 0.0
        )
        self.last_rest = report
        report["rest_acts"] = float(count)
        if not count:
            return report
        x, action, counts = self.paid_moments, self.paid_actions, self.paid_counts
        drives, heats, shares = self.paid_drives, self.paid_heats, self.paid_shares
        try:
            state = self._qualified(drives, operation="predict")
        except RuntimeError:
            report["refused"] = 1.0
            return report
        votes = self._paid_votes
        rise = self._rise(shares, self._given(state, action, heats, vote=votes))
        need = rise.max(axis=1)
        needed = need >= recall.USED  # the acts the brain does not give without the read
        report["rest_needed"] = float(needed.sum())
        # the rows that take a lesson, in their order: paid before, and not given without the
        # read
        ranked = [
            int(row) for row in self._rest_order(counts, need)
            if needed[row] and counts[row] > 1
        ]
        for row in ranked if lessons is None else ranked[:lessons]:
            one = slice(row, row + 1)
            taught = self._consolidation_lesson(
                drives[one], self._decided(action[one], rise[one] >= recall.USED),
                float(recall.consolidation) * float(need[row]),
            )
            report["rest_taught"] += taught["consolidation_taught"]
            report["rest_rehearsed"] += taught.get("consolidation_rehearsed", 0.0)
        moved = ~needed
        if moved.any():
            if recall.streams == 1 and recall.slots:  # release from the one live bank
                code_report = self._code_settlement
                try:
                    code = (self._code(x[moved]) if self.learned_code is None
                            else self._independent_code(x[moved])[0])
                except RuntimeError:  # the independent code did not qualify for a cache read
                    report["release_refused"] = 1.0
                else:
                    for key in code:
                        attention = recall.attention_of(key[None, :])
                        if attention is not None:
                            recall.release(attention)
                finally:
                    self._code_settlement = code_report
            self.paid_moments, self.paid_actions, self.paid_counts = (
                x[needed], action[needed], counts[needed]
            )
            self.paid_keys = self.paid_keys[needed]
            self.paid_drives, self.paid_heats, self.paid_shares = (
                drives[needed], heats[needed], shares[needed]
            )
            if votes is not None:
                self._paid_votes = votes[needed]
            report["rest_moved"] = float(moved.sum())
        return report

    def _learn_outcome(
        self, reward: np.ndarray, done: np.ndarray, following: np.ndarray,
        bootstrap: np.ndarray | None, importance: np.ndarray, supplied_salience: bool,
        needed: np.ndarray | None = None,
    ) -> dict[str, float]:
        """Apply a validated outcome, retaining pending feedback on numerical refusal. With
        ``recall_consolidation`` ``needed`` marks the streams whose read the paid act needed
        (``_judged_alone``): the others' reads earn no worth and are released."""
        self._prepare(following)
        memory = self.hippocampus
        # Synaptic writes replace arrays, so retain their old references rather
        # than copying a potentially large persistent matrix for every outcome.
        memory_values = {} if memory is None else memory.held_values()
        separator_mean = (
            None if memory is None or memory.separator is None else memory.separator.mean
        )
        trace = self.working_memory
        trace_values = (
            {}
            if trace is None or not done.any()
            else {name: getattr(trace, name).copy() for name in ("trace", "last", "cold")}
        )
        echo = self.efference
        echo_values = (
            {}
            if echo is None or not done.any()
            else {name: getattr(echo, name).copy() for name in ("trace", "last", "cold")}
        )
        heard = self.history
        heard_trace = None if heard is None or not done.any() else heard.trace.copy()
        told = self.message
        told_streams = (
            None if told is None or not done.any()
            else {name: value.copy() for name, value in told.streams().items()}
        )
        kept = self.longterm
        kept_streams = None if kept is None or not done.any() else kept.snapshot()
        recalled = self.recall
        recalled_state = None if recalled is None or not done.any() else recalled.snapshot()
        # with ``recall_importance``: the worth and the marked read, as the outcome found them
        worth_state = (
            None if recalled is None or not recalled.importance
            else (recalled.worth, recalled.worth_stats, recalled._acted_credit,
                  recalled._acted_attention, recalled.depth)
        )
        episodic = self._episodic  # its context records, temporal contexts and paths
        episode_values = None if episodic is None else episodic.snapshot()
        read: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None  # with surprise
        try:
            if memory is not None and self._moment is not None:
                keys, action = self._moment
                if episodic is None:
                    self._record(self._key_of(keys, self._moment_code), action, reward, importance)
                else:
                    episodic.received(reward)
                    episodic.outcome(
                        self._key_of(keys, self._moment_code), action, reward, done,
                        np.ones(len(action), bool), gamma=self.basal_ganglia.config.gamma,
                        salience=importance if supplied_salience else None,
                    )
            if episodic is not None and done.any():
                # the streams whose attempt ended begin the next with no context and no path
                episodic.reset(len(done), rows=np.flatnonzero(done))
            if trace is not None and done.any():
                trace.reset(len(done), rows=np.flatnonzero(done))
            if echo is not None and done.any():
                echo.reset(len(done), rows=np.flatnonzero(done))
            if heard is not None and done.any():
                heard.reset(len(done), rows=np.flatnonzero(done))
            if told is not None and done.any():
                told.reset(len(done), rows=np.flatnonzero(done))
            if kept is not None and done.any():
                # the streams whose episode ended hold no turn; every record stays
                kept.reset(len(done), rows=np.flatnonzero(done))
            if recalled is not None:
                # with ``recall_importance`` the read the act was chosen on is paid the outcome's
                # salience, before the episodes end and the next moment is read; with
                # ``recall_consolidation`` only where the brain gave another act without the read
                if needed is None:
                    recalled.paid(importance)
                else:  # the read's need only qualifies credit from a positive outcome
                    paid = reward > 0
                    recalled.paid(importance * np.where(paid, needed, 1.0),
                                  released=paid & (needed < recalled.USED))
            if recalled is not None and done.any():
                recalled.reset(len(done), rows=np.flatnonzero(done))
            next_drive = self._moment_drive(following)
            warm = self._awaited()
            # with surprise: the state the streams carry into this moment, whose first settle is
            # the next state's; a stream whose episode ended begins from rest
            carried = self.basal_ganglia.state if warm is None else warm
            if self.learned_code is not None:
                # the next state settles warm from the stream's state with the code's phase
                warm = self._warm(next_drive, self.basal_ganglia.state if warm is None else warm)
            if self.surprise is not None and not self._surprise_private:
                # under the synapses that settle starts from, before the outcome moves them
                read = self._residual_read(following, next_drive, carried, ~done)
            agent = self.basal_ganglia
            pace = None if episodic is None else agent._pace()  # before the outcome adds to its use
            report = agent.learn(reward, done, next_drive, bootstrap, warm=warm)
            if episodic is not None:  # the dopamine that stepped the actor steps the trust too
                assert agent.dopamine is not None and pace is not None
                episodic.learn_trust(
                    agent.dopamine, done, rate=agent.config.eta * pace, decay=agent.config.decay
                )
        except Exception:
            if memory is not None:
                memory.take_values(memory_values)
                if memory.separator is not None and separator_mean is not None:
                    memory.separator.mean = separator_mean
            if trace is not None:
                for name, value in trace_values.items():
                    setattr(trace, name, value)
            if echo is not None:
                for name, value in echo_values.items():
                    setattr(echo, name, value)
            if heard is not None and heard_trace is not None:
                heard.trace = heard_trace
            if told is not None and told_streams is not None:
                for name, value in told_streams.items():
                    setattr(told, name, value)
            if kept is not None and kept_streams is not None:
                kept.resume(kept_streams)
            if recalled is not None and recalled_state is not None:
                recalled.restore(recalled_state)
            if recalled is not None and worth_state is not None and recalled_state is None:
                (recalled.worth, recalled.worth_stats, recalled._acted_credit,
                 recalled._acted_attention, recalled.depth) = worth_state
            if episodic is not None and episode_values is not None:
                episodic.restore(episode_values)
            raise
        self._moment = None
        self._moment_code = None
        self._prepared = following.copy()
        self._awaiting = None
        if read is not None:
            # the outcome is learned and the stream is at this moment: its surprise is observed
            # here, for the lesson and the act that follow
            self._surprise_read, self._surprise_seen = read, None
            self._surprised(following)
        self._begin_episodes(done)  # the streams whose attempt ended begin an episode
        return report

    def _record(
        self, keys: np.ndarray, action: np.ndarray, reward: np.ndarray, importance: np.ndarray
    ) -> None:
        """Write the outcome of a chosen action into the associative store for the situation
        it was chosen in, every stream."""
        assert self.hippocampus is not None
        record_action(
            self.hippocampus, keys, action, reward, importance, None, self.learner.slot_offsets
        )

    def reset(self, *, keep: Any = ("arousal",)) -> None:
        """Start every stream afresh; the stores' records are kept. By default a brain with
        arousal carries its arousal state into the new stream (``keep=("arousal",)``).
        ``keep`` names what carries over, a name or a sequence of names; ``keep=()`` keeps
        neither:

        - ``"slots"``: the recall memory's slots. Each stream ends an episode there
          (``Recall.end``), its slots read by the next streams of the same batch, and
          everything else starts afresh; a brain without a recall memory resets as without it.
        - ``"arousal"``: the arousal state as it is. Its level, its recent and long-run
          reward, its usual errors, its reward scale, their counts, its age and its work
          counts carry into the new stream, as when the state saved before the reset
          (``state = brain.arousal.to_dict()``) is restored after it
          (``brain.arousal = Arousal.from_dict(state)``); a brain that was aroused when it
          was reset begins the new stream aroused. A brain without arousal resets as without
          it.

        After a reset that does not keep ``"arousal"`` (``keep=()`` or ``keep=("slots",)``),
        the arousal begins calm with its references cleared and its age kept, as after
        ``brain.arousal.reset()``: an adult brain (its youth over) has no income or error
        references and no reward scale, so at ``need=0`` it has no want, and the scaled need
        wants nothing until outcomes enter the new stream's scale; only a surprise at its own
        forecasts can rouse it, and a world that stops paying may leave it calm on a lapsed
        habit (``docs/start.md#reset-and-save``)."""
        names = (keep,) if isinstance(keep, str) else keep
        try:
            kept = set(names)
        except TypeError as exc:
            raise ValueError("keep names 'slots' and 'arousal'") from exc
        if not all(isinstance(name, str) for name in kept) or kept - {"slots", "arousal"}:
            raise ValueError("keep names 'slots' and 'arousal'")
        self.basal_ganglia.reset()
        for name, memory in self.memories.items():
            if name == "hippocampus":
                # the records stay, and so does each stream's fast residual: a stream of
                # another batch reads the baseline
                continue
            if name == "recall" and "slots" in kept:
                memory.end(memory.streams)  # each stream ends an episode and keeps its slots
            else:
                memory.reset(0)  # the streams begin afresh
        self._moment = None
        self._moment_code = None
        self._quiet = None
        self._heat = None
        self._gave = None
        self._quiet_vote = None
        self._coded_moment = None
        self._code_settlement = None
        if self.learned_code is not None:
            self.learned_code.last = None  # the tables stay, as the weights do
        self._prepared = None
        self.last_learning = {}
        self._last_settlement = None
        self._lived = None
        self._last_arousal = None
        self._acted = None
        self._awaiting = None
        self._episode_moments, self._episode_told = [], np.zeros(0, dtype=np.int64)
        if self.surprise is not None and self.orienting is not None and (
            not self._surprise_private
        ):
            # the streams begin afresh: no surprise read and no focus; each neuron's usual
            # residual is learned and stays
            self.surprise.reset()
            self.orienting.reset()
            self._surprise_read = self._surprise_seen = None
        if self.arousal is not None and "arousal" not in kept:
            self.arousal.reset()

    def parameters(self) -> int:
        """Actor/critic and consolidated weights (the episodic records' paid store with
        ``memory_extinction`` and the trust in each read of their vote), the recall memory's
        address and position maps and the maps of its options (anchor, relative, slope, gain), a
        learned code's tables, the maps of a message's read, and with ``maturity`` its use and
        the place records' noise scales, with ``memory_fade`` the records' depths and recent
        traces; per-stream transient storage is additional."""
        recall = self.recall
        paid = None if self._episodic is None else self._episodic.paid
        return (
            self.basal_ganglia.parameters()
            + (
                self.hippocampus.consolidated.size
                + (0 if self.hippocampus.gate_noise is None else self.hippocampus.gate_noise.size)
                + (2 * self.hippocampus.key_width if self.hippocampus.fade else 0)
                if isinstance(self.hippocampus, SynapticMemory)
                else 0
            )
            + (0 if self.context_memory is None else self.context_memory.consolidated.size)
            + (0 if paid is None else paid.consolidated.size)
            + (
                0 if self._episodic is None or self._episodic.trust is None
                else self._episodic.trust.size
            )
            + (
                0 if recall is None
                else sum(sum(a.size for a in recall.head_map(h)) for h in range(recall.heads))
                + sum(
                    a.size
                    for maps in (
                        *recall.position_maps, *recall.anchor_maps, *recall.relative_maps,
                        *recall.slope_maps, *recall.grid_maps,
                    )
                    for a in maps
                )
                + recall.gains.size
            )
            + (0 if self.learned_code is None else self.learned_code.parameters())
            + (0 if self.fields is None else self.fields.parameters())
            + (0 if self.hearing is None else len(self.hearing.routes))
            + (
                0 if self.message is None
                else sum(int(np.asarray(a).size) for maps in self.message.maps for a in maps)
            )
            + (
                0 if self.longterm is None or self.longterm.attended is None
                else self.longterm.attended.parameters
            )
        )

    def save(self, path: str | Path, *, compressed: bool = True) -> Path:
        """Save the complete composition, including an action awaiting its real outcome.

        The file is ``cadence-brain/1`` (with maturity ``cadence-brain/2``, which adds the
        maturity and the store's noise scales; with ``memory_fade`` ``cadence-brain/3``, which
        adds the records' depths and recent traces, beside a maturity where the brain has
        one; with ``longterm`` ``cadence-brain/4``, which adds every stream's long-term records
        and turns under ``memories/longterm/``): the learner's checkpoint, the actor (its config,
        critic, eligibility and random generator), the brain's random generator, the free
        phase, a pending action's nudged states, the state ``wait`` sensed since that action
        was chosen, the arousal, the observation code or the learned code, and one group
        ``memories/<name>/...`` per present memory (``working_memory``, ``efference``,
        ``history``, ``recall``, ``hippocampus``, ``episodic``) with the memory's settings
        under ``memories`` in the metadata; with ``learning_rehearsal`` the reservoir of lessons
        with their episodes and the streams' episodes (``rehearsal/...``, the counts under
        ``rehearsal``); with a map of things (``space``, a ``cadence.space.map.Map``) its record
        under ``space`` and its codes and carried state under ``space/``; with senses by name
        (``compose(senses=...)``, a map in ``trained=``) their columns under ``senses`` in the
        metadata. ``Learner.save`` saves the slow learned response alone.
        ``compressed=False`` writes a plain archive, as ``cadence.checkpoint.save`` does: larger
        on disk, and a large brain's is written in a small part of the time deflating takes.
        Returns the path written: ``path`` itself, or with ``.npz`` added where it does not end
        in it. ``Brain.load`` takes the path returned, and the path given where no other file is
        at it.
        """
        from .checkpoint import _has_learning_credit, _learner_data, _write
        from .receipts import canonical_json

        if self._senses is not None and int(self._senses["space"]):
            # a brain that reads its map itself is saved with that map: one that is gone, or
            # reads another width, would write a file no load continues
            self._map_read(int(self._senses["space"]))
        agent = self.basal_ganglia
        data = _learner_data(self.learner)
        memories: dict[str, Any] = {}
        store = self.hippocampus
        fading = isinstance(store, SynapticMemory) and bool(store.fade)
        features = []  # what a reader must hold beyond 0.99.1's (``FEATURES_FORMAT``)
        credit = _has_learning_credit(self.learner.config)
        if credit:
            features.append("learning_credit")
        by_slot = bool(self.learner.config.surprise_slots)
        if by_slot:
            features.append("learning_surprise_slots")
        held_map = self.space
        if held_map is not None and (
                getattr(held_map, "values", None) or getattr(held_map, "surprise", None)
                is not None):
            features.append("map")
        if held_map is not None and getattr(held_map, "read", "settled") != "settled":
            features.append("map_read")
        if self.returns is not None:
            features.append("returns")
        if self.surprise is not None:
            features.append("surprise")
        if self.bound is not None:
            features.append("bound")
            if self.learned_code is not None:
                features.append("bound_learned_code")
            if self.bound.question is not None:
                features.append("bound_question")
        # what the cortex reads, where a file must name it: beside the code, and in place of it
        # in a composed brain (a brain of an anatomy of its own that reads the observation is
        # the brain of code=units without inputs, which the formats before read)
        reads = self._cortex_reads if self._cortex_reads == "both" or (
            self._composition is not None and "cortex_reads" in self._composition) else None
        if reads is not None:
            features.append("cortex_reads")
        if self.longterm is not None and (
                self.longterm.attention is not None or self.longterm.motor):
            features.append("heads")
        if self.recall is not None and self.recall.strength:
            features.append("recall_strength")
        if self.recall is not None and self.recall.key_norm:
            features.append("recall_key_norm")
        if self.recall is not None and self.recall.importance:
            features.append("recall_importance")
        if self.recall is not None and self.recall.sense:
            features.append("recall_sense")
        if self.recall is not None and self.recall.match:
            features.append("recall_cache")
        if len(self.paid_counts):
            features.append("paid_keys")
        if self._episodic is not None and self._episodic.trust is not None:
            features.append("memory_trust")
        if (self.longterm is not None and self.longterm.strength) or (
                isinstance(store, SynapticMemory) and bool(store.fade_keep)):
            features.append("strength")
        features.sort()
        metadata: dict[str, Any] = {
            "format": FEATURES_FORMAT if features
            else LONGTERM_FORMAT if self.longterm is not None
            else FADE_FORMAT if fading
            else BRAIN_FORMAT if agent.maturity is None else MATURITY_FORMAT,
            "actor": _actor_record(agent.config),
            "rng": self.rng.bit_generator.state,
            "actor_rng": agent.rng.bit_generator.state,
            "updates": agent.updates,
            "b_critic": agent.b_critic,
            "free_steps": None if agent.state is None else agent.state.steps,
            "free_current": agent._free_brain is self.brain,
            "pending": agent._pending is not None,
            "last_learning": self.last_learning,
            "memories": memories,
        }
        if features:
            metadata["features"] = features
        if credit:
            metadata["learning_credit"] = True
        if by_slot:
            metadata["learning_surprise_slots"] = True
        if reads is not None:
            metadata["cortex_reads"] = reads
        # what it ran on, where that is not the CPU by name: such a file keeps its bytes
        ran_on = self.placement
        if ran_on["backend"] != "cpu" or ran_on["chosen_by"] == "auto":
            metadata["placement"] = ran_on
        if agent.usual is not None:  # the count of outcomes the usual activity is the mean of
            metadata["usual_count"] = int(agent.usual_count)
        if self._composition is not None:
            metadata["composition"] = plain(self._composition)
        if self.tied:  # the tied projections; the learner's checkpoint holds their groups
            metadata["tied"] = _tied_rows(self.tied)
        if self.returns is not None:  # the held returns; the checkpoint holds their roles
            metadata["returns"] = True
        if self.attention:
            metadata["attention"] = True
        if agent.maturity is not None:
            metadata["maturity"] = agent.maturity.to_dict()
        hearing = self.hearing
        if hearing is not None:  # the carried routes' learned gains, and only with them
            metadata["carried_gain"] = {
                "rate": hearing.rate,
                "gains": hearing.gains(),
                "second": {r["name"]: float(s) for r, s in zip(hearing.routes, hearing.second,
                                                                strict=True)},
                "count": hearing.count,
            }
            if agent.trace_hearing is not None:
                data["hearing/trace"] = agent.trace_hearing
            if agent._pending is not None and agent._pending_hearing is not None:
                data["hearing/pending"] = agent._pending_hearing
        if self.arousal is not None:
            metadata["arousal"] = self.arousal.to_dict()
            lived = self._lived
            if lived is not None and agent.state is not lived[4]:
                lived = None  # another operation acted since live issued its action
            if lived is not None:
                data["lived/observations"], data["lived/action"] = lived[0], lived[1]
                metadata["lived"] = {
                    "forecast": float(lived[2]),
                    "sampled": bool(lived[3]),
                    "own": bool(lived[5]),
                }
                if lived[6] is not None:  # the code the lived action was keyed on
                    data["lived/code"] = lived[6]
        awaited = self._awaited()
        if awaited is not None:  # what the stream sensed while its outcome is awaited
            metadata["awaiting"] = {"steps": int(awaited.steps)}
            data.update(_state_arrays("awaiting/", awaited))
        if self.sparse_code is not None:
            # the records have the code's width and the keys read its tables
            metadata["code"] = {**self.sparse_code.to_dict(), "cortex": self.coded_cortex}
            tables = self.sparse_code.arrays()
            data["code/index"], data["code/weight"] = tables["index"], tables["weight"]
        if self.fields is not None:
            # the fields read the frames and give the sensory region and the keys their pools
            metadata["learned_fields"] = self.fields.to_dict()
            if self.ports:
                metadata["ports"] = int(self.ports)
            for name, value in self.fields.arrays().items():
                data["learned_fields/" + name] = value
        if self.learned_code is not None:
            # its tables are the brain's synapses and the memories' keys
            metadata["learned_code"] = self.learned_code.to_dict()
            for name, value in self.learned_code.arrays().items():
                data["learned_code/" + name] = value
        if agent._pending is not None:
            kind, plus, minus, value = agent._pending
            if kind != "states":
                raise ValueError("Brain checkpoints require its standard action states")
            data["pending/value"] = value
            if agent._pending_entropy is not None:  # the act's surprise (``actor_entropy``)
                data["pending/surprise"], data["pending/entropy"] = agent._pending_entropy
            for name, phase in (("plus", plus), ("minus", minus)):
                metadata["pending_" + name + "_steps"] = phase.steps
                data.update(_state_arrays(f"pending/{name}/", phase))
            if self._moment is not None:
                data["moment/observations"], data["moment/action"] = self._moment
                if self._moment_code is not None:  # the code the decision was keyed on
                    data["moment/code"] = self._moment_code
        if self._quiet is not None and self._heat is not None and self._gave is not None:
            # with ``recall_consolidation``: the latest act's moment without the recall's read,
            # which its outcome is judged and taught on, how the act was drawn and how often
            # the brain gave it
            data["quiet/drive"] = self._quiet
            data["quiet/heat"] = self._heat
            data["quiet/gave"] = self._gave
            if self._quiet_vote is not None:
                data["quiet/vote"] = self._quiet_vote
        agent._host_trace()
        for name in _REWARD_ARRAYS:
            value = getattr(agent, name)
            if value is not None:
                data["actor/" + name] = _host_copy(value) if _resident(value) else np.asarray(value)
        if agent._trace_device is not None:  # in the brain's precision: 256 streams at the speech
            for name, tensor in zip(("trace", "trace_bias"), agent._trace_device, strict=True):
                data["actor/" + name] = tensor.detach().cpu().numpy()  # size are 6 GB in float32
        if agent.state is not None:
            data.update(_state_arrays("free/", agent.state))
        if self._prepared is not None:
            data["prepared"] = self._prepared
        for name, (settings, arrays) in self._saved_memories().items():
            memories[name] = settings
            for array, value in arrays.items():
                data[f"memories/{name}/{array}"] = value
        if self.rehearsal_moments or self._episode_moments:
            # the rehearsal's reservoir (#238) within its capacity (the next lesson trims to the
            # same rows), its counts and the streams' episodes; kept while rehearsal is retuned
            # off, and a brain that never rehearsed holds none
            moments, labels = self._trimmed_episodes()
            metadata["rehearsal"] = {"seen": self.rehearsal_seen, "draws": self.rehearsal_draws}
            data["rehearsal/heard"] = (
                np.stack(self._episode_moments) if self._episode_moments
                else np.zeros((0, len(self._episode_told), self.inputs))
            )
            data["rehearsal/told"] = self._episode_told
            data["rehearsal/lengths"] = np.array([len(m) for m in moments], dtype=np.int64)
            data["rehearsal/moments"] = (
                np.concatenate(moments) if moments else np.zeros((0, self.inputs))
            )
            data["rehearsal/labels"] = labels
        if len(self.paid_counts):
            # the paid acts a rest replays (``recall_consolidation``): a brain that holds none
            # saves none
            metadata["rest_acts"] = len(self.paid_counts)
            metadata["rest_keyed"] = True
            data["rest/moments"] = self.paid_moments
            data["rest/keys"] = self.paid_keys
            data["rest/actions"] = self.paid_actions
            data["rest/counts"] = self.paid_counts
            data["rest/drives"] = self.paid_drives
            data["rest/heats"] = self.paid_heats
            data["rest/shares"] = self.paid_shares
            if self._paid_votes is not None:
                data["rest/votes"] = self._paid_votes
        if self.space is not None:  # a map of things: its record and its carried state
            record, arrays = self.space.parts()
            metadata["space"] = record
            data.update({f"space/{name}": value for name, value in arrays.items()})
        if self._senses is not None:  # the senses by name; a brain without them saves none
            metadata["senses"] = plain(self._senses)
        if self.bound is not None:  # records of bound moments: their settings and the store
            metadata["bound"] = self.bound.to_dict()
            data.update({f"bound/{name}": value for name, value in self.bound.arrays().items()})
        if self.surprise is not None and self.orienting is not None:
            # what each neuron is used to, the latest surprise, the focus and the observations
            # of a moment in progress whose surprise is observed (#337)
            competition, placed = self.orienting.parts()
            metadata["surprise"] = {**self.surprise.to_dict(), "orienting": competition}
            kept = self.surprise.arrays()
            if agent.state is None:  # no stream lives: ``last`` is a fresh stream's
                del kept["last"]
            kept.update(placed)
            if self._places is not None:
                kept["places"] = self._places
            if self._surprise_seen is not None:
                kept["seen"] = self._surprise_seen
            data.update({f"surprise/{name}": value for name, value in kept.items()})
        data["brain"] = np.array(canonical_json(metadata))
        return _write(data, path, compressed=compressed)

    def _saved_memories(self) -> dict[str, tuple[Any, dict[str, np.ndarray]]]:
        """Each present memory's settings and arrays, in the order the brain reads them."""
        agent = self.basal_ganglia
        out: dict[str, tuple[Any, dict[str, np.ndarray]]] = {
            name: (memory.to_dict(), memory.arrays()) for name, memory in self.memories.items()
        }
        if "recall" in out:
            # the actor's eligibility of the address map, and the pending action's contrast
            arrays = out["recall"][1]
            recall = self.recall
            assert recall is not None
            if agent.trace_memory is not None:
                arrays.update(recall.saved_eligibility("trace", agent.trace_memory))
            if agent._pending is not None and agent._pending_memory is not None:
                arrays.update(recall.saved_eligibility("pending", agent._pending_memory))
        return out

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        backend: Backend | Literal["auto"] | None = None,
        device: str | None = None,
        precision: str | None = None,
    ) -> Brain:
        """Resume a complete saved brain. With no ``backend`` named, a brain whose backend the rule
        chose takes it again at its first moment (``backend="auto"``), and any other runs on the
        CPU, portable inference and learning.

        Reads ``cadence-brain/1``, ``cadence-brain/2`` (a brain with maturity) and
        ``cadence-brain/3`` (a brain whose store fades, ``memory_fade``) and ``cadence-brain/4``
        (a brain with long-term records, ``longterm``), the formats
        of 0.85.0 on, and refuses the earlier ``cadence-generic/1`` to ``/10`` by name: cadence
        0.94.0 loads those and saves ``cadence-brain/1``. Keep the saved batch row identities, or
        call ``reset`` for new episodes. Cross-backend results are subject to floating-point
        differences. ``path`` is the path ``save`` returned, or the path it was given: ``save``
        adds ``.npz`` to a path that does not end in it, a file at the path given is the file
        read, and with none there the path with ``.npz`` added is read.
        """
        import json

        from .checkpoint import _learner_from_arrays, _written

        path = _written(path)
        with np.load(path, allow_pickle=False) as archive:
            data: Mapping[str, Any] = archive
            if "generic" in archive.files:
                raise ValueError(
                    "this checkpoint is a cadence-generic file, which 0.84.3 and earlier wrote: "
                    "cadence 0.94.0 loads it and saves the format this version reads"
                )
            if "brain" not in archive.files:
                raise ValueError("not a Brain checkpoint; use Learner.load for a learner")
            saved = json.loads(str(archive["brain"]))
            readable = (
                BRAIN_FORMAT, MATURITY_FORMAT, FADE_FORMAT, LONGTERM_FORMAT, FEATURES_FORMAT
            )
            found = saved.get("format") if isinstance(saved, dict) else None
            if found not in readable:
                from . import __version__ as _version
                raise ValueError(
                    f"unsupported Brain checkpoint format {found!r}: cadence-net "
                    f"{_version} reads {', '.join(readable)}; a file of a later format is "
                    "read by the cadence-net release that wrote it, or a newer one"
                )
            saved_memories = saved.get("memories")
            with_records = isinstance(saved_memories, dict) and "longterm" in saved_memories
            named = saved.get("features", [])
            if not isinstance(named, list) or not all(isinstance(f, str) for f in named):
                raise ValueError("a checkpoint's features are names")
            unknown = sorted(set(named) - FEATURES)
            if unknown:
                raise ValueError(
                    f"this checkpoint needs the feature {unknown[0]!r}, which this version of "
                    "cadence does not hold"
                )
            strong = saved["format"] == FEATURES_FORMAT
            if named != _saved_features(saved) or strong != bool(named):
                raise ValueError(
                    f"the features of checkpoint format {FEATURES_FORMAT} must be named "
                    "and match the saved settings"
                )
            if not strong and (saved["format"] == LONGTERM_FORMAT) != with_records:
                raise ValueError(
                    f"long-term records belong to checkpoint format {LONGTERM_FORMAT}"
                )
            fading = _saved_fade(saved)
            if not strong and not with_records and (saved["format"] == FADE_FORMAT) != fading:
                raise ValueError(f"a fading store belongs to checkpoint format {FADE_FORMAT}")
            # a file with records or a fading store holds a maturity or none; any other file is
            # named by it
            if (
                not strong and not with_records and not fading
                and (saved["format"] == MATURITY_FORMAT) != ("maturity" in saved)
            ):
                raise ValueError(
                    f"a brain's maturity belongs to checkpoint format {MATURITY_FORMAT}"
                )
            meta, data = _flat_layout(saved, archive)
            arousal = Arousal.from_dict(meta["arousal"]) if "arousal" in meta else None
            ran_on = meta.get("placement")
            chosen = isinstance(ran_on, dict) and ran_on.get("chosen_by") == "auto"
            asked: str = backend if backend is not None else ("auto" if chosen else "cpu")
            place_later = asked == "auto"
            if place_later:
                run = _backend_of_the_run()
                asked = "cpu" if run is None else run.backend
                device = None if run is None else run.device
                place_later = run is None
            learner = _learner_from_arrays(
                data, backend=cast(Backend, asked), device=device, precision=precision
            )
            if "learning_credit" in named:
                from .checkpoint import _has_learning_credit

                if not _has_learning_credit(learner.config):
                    raise ValueError("the checkpoint named learning_credit without its settings")
            if ("learning_surprise_slots" in named) != bool(learner.config.surprise_slots):
                raise ValueError(
                    "the checkpoint's learning_surprise_slots feature and its learner's "
                    "setting disagree"
                )
            if learner.config.nudge != "cross_entropy":
                raise ValueError(
                    removed_on_load("learner", "nudge", learner.config.nudge, "learning_nudge")
                )
            composition = _load_composition(meta.get("composition"), learner)
            populations = learner.brain.connectome.populations
            if not np.array_equal(learner.output_index, populations.get("motor", ())):
                raise ValueError("saved learner outputs must match the motor population in order")
            code = _load_code(
                meta, data, len(populations.get("sensory", populations.get("visual/input", ())))
            )
            # what the cortex reads beside or in place of the code, where the file names it
            reads = meta.get("cortex_reads")
            if reads is not None and (
                reads not in ("both", "observation") or code is None
                or code[2] != (reads == "both")
            ):
                raise ValueError("invalid saved cortex_reads")
            if composition is not None and composition.get("cortex_reads") not in (None, reads):
                raise ValueError("saved cortex_reads disagrees with composition provenance")
            learned = _validate_learned_code(meta, data, learner)
            fields = _load_fields(
                meta, data, len(populations.get("sensory", populations.get("visual/input", ())))
            )
            try:
                _validate_life_state(meta, data, learner, code, learned, fields)
            except (KeyError, TypeError, OverflowError) as exc:
                raise ValueError("invalid or incomplete saved continuation state") from exc
            # a memory keyed on the code numbers its key coordinates from zero: the code's
            # width bounds them, with the motor neurons after it for the context records
            neurons = learner.brain.connectome.n
            coded: int | None
            if learned:  # the key width: the units, joined to the observation's identity
                coded = learned + len(populations["sensory"])
            elif fields is not None:
                coded = fields[0].outputs + fields[1]
            else:
                coded = None if code is None else code[1].expansion
            memory = _load_memory(meta["hippocampus"], data, neurons, keys=coded, gate=True)
            heard = meta.get("history")
            told = meta.get("message")
            kept = meta.get("longterm")
            recalled = meta.get("recall")
            attention = meta.get("attention", False)
            if not isinstance(attention, bool):
                raise ValueError("invalid saved attention marker")
            if attention and (
                not learned
                or recalled is None
                or recalled.get("window", Recall.options()["window"]) < 2
                or not recalled.get("next", Recall.founders()["next"])
            ):
                raise ValueError(
                    "saved attention needs a learned code and contextual successor recall"
                )
            if composition is not None and attention != bool(composition.get("attention", False)):
                raise ValueError("saved attention disagrees with composition provenance")
            tied = _saved_tied(meta.get("tied"))
            result = cls(
                learner.brain.connectome,
                episodic=False,
                reward=_actor_config(meta["reward"]),
                slots=[int(k) for k in learner.slot_sizes],
                code=0 if code is None else code[1].expansion,
                inputs=code[0] if code is not None and code[2] else None,
                cortex_reads=reads,
                learned_code=learned or None,
                learned_fields=None if fields is None else fields[0].features,
                image=None if fields is None else (
                    fields[0].height, fields[0].width, fields[0].channels
                ),
                ports=0 if fields is None else fields[1],
                tied=tied,
                **(
                    {}
                    if not learned
                    else {
                        f"learned_code_{name}": meta["learned_code"][name]
                        for name in LearnedCode.GENES
                    }
                ),
                **(
                    {}
                    if heard is None
                    else {
                        "history_decays": heard["decays"],
                        "history_amplitude": heard["amplitude"],
                    }
                ),
                **apart(_saved_memories(told, kept, recalled, data)),
                # the read's route is one of the carried gains (validated above)
                **(
                    {"carried_gain": meta["carried_gain"]["rate"]}
                    if recalled is not None and recalled.get("drive_gain")
                    else {}
                ),
            )
            if code is not None:
                # the saved code as validated, its settings, seed and tables: the construction
                # above drew a code from the default seed
                result.sparse_code = code[1]
            if fields is not None:  # the saved fields, never ones drawn anew
                result.fields = fields[0]
            if learned:
                # the saved tables, never ones drawn anew, and the saved synapses must be the
                # ones the tables give (the learner below carries them)
                region = result.learned_code
                assert region is not None
                region.seed = int(meta["learned_code"]["seed"])
                region.take(
                    data["learned_code/dictionary"], data["learned_code/weights"],
                    data["learned_code/thresholds"],
                )
                region.work.update(
                    {k: int(v) for k, v in meta["learned_code"]["work"].items() if k in region.work}
                )
                if not result._code_installed(learner.brain):
                    raise ValueError(
                        "the saved learned code tables disagree with the saved synapses and "
                        "biases of the code region"
                    )
                kernel = learner.brain._torch
                if kernel is not None and kernel.device.type != "mps":
                    region.place(kernel.device)  # the region's phase where the loaded brain runs
                # the region's phase at the step it was saved at, and its two switches
                region.restep(int(meta["learned_code"]["stepping"]))
                region.learning = bool(meta["learned_code"]["learning"])
                region.top_down = float(meta["learned_code"]["top_down"])
            if heard is not None:
                assert result.history is not None  # validated above: the population is there
                result.history.trace = data["history/trace"].astype(float)
            if told is not None:
                # the message's code is drawn from its saved seed, its streams and maps taken
                built = result.message
                assert built is not None  # validated above: the population is there
                message = HeldMessage(
                    built.inputs, phases=built.phases, units=built.units,
                    winners=built.winners, fan_in=int(told["fan_in"]), seed=int(told["seed"]),
                    boundary=built.boundary, boundary_holds=built.boundary_holds,
                    roles=built.roles,
                    connectome=built.connectome, amplitude=built.amplitude, gains=built.gains,
                    read_amplitude=built.read_amplitude, read_rate=built.read_rate,
                    read_temperature=built.read_temperature, port=built.port,
                )
                message.trace = data["message/trace"].astype(float)
                message.told = data["message/told"].astype(np.int64)
                message.held = data["message/held"].astype(bool)
                if message.roles:
                    message.counts = data["message/counts"].astype(np.int64)
                else:  # without roles every count is zero and none is saved: as the streams
                    message.counts = np.zeros((len(message.trace), message.groups),
                                              dtype=np.int64)
                message.previous = data["message/previous"].astype(float)
                if message.reads:
                    message.maps = [
                        tuple(data[f"message/{kind}_{name}"].astype(float)
                              for name in ("x", "c", "b"))
                        for kind in ("content", "turn")
                    ]
                result.message = message
                if result.hearing is not None:
                    result._wire_hearing()
            if kept is not None:
                # every stream's records and turns, keyed on the message just taken
                taken = result.longterm
                assert taken is not None and result.message is not None  # validated above
                taken.message = result.message
                taken.seed = int(kept["seed"])
                taken.take(
                    {name[len("longterm/"):]: value for name, value in data.items()
                     if name.startswith("longterm/")},
                    len(kept["records"]), kept,
                )
            if recalled is not None:
                recall = result.recall
                assert recall is not None  # validated above: the populations are there
                for name in ("keys", "values", "nexts", "previous"):
                    setattr(recall, name, data["recall/" + name].astype(float))

                def saved_maps(kind: str) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
                    # every head's three maps of one kind (validated above)
                    maps: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
                    for h in range(recall.heads):
                        x, c, b = (data["recall/" + name].astype(float)
                                   for name in Recall.map_names(kind, h))
                        maps.append((x, c, b))
                    return maps

                recall.head_maps = saved_maps("address")
                recall.held = data["recall/held"].astype(bool)
                streams = len(recall.keys)
                recall.ended = (
                    data["recall/ended"].astype(bool)
                    if "recall/ended" in data
                    else np.zeros(streams, dtype=bool)
                )
                # the episodes' counts and the reads' focus start afresh, and a kind of maps
                # saved with its option (validated above) loads with the state it reads
                recall.told = np.zeros(streams, dtype=np.int64)
                recall.focus = np.full(streams, -1, dtype=np.int64)
                for kind, read in Recall._KINDS:
                    if getattr(recall, f"{kind}_maps"):
                        setattr(recall, f"{kind}_maps", saved_maps(kind))
                        if read:
                            setattr(recall, read, data["recall/" + read].astype(np.int64))
                if recall.gain:  # the gains (validated above)
                    recall.gains = data["recall/gains"].astype(float)
                if recall.strength:  # each slot's depth (validated above)
                    recall.depth = data["recall/depth"].astype(float)
                if recall.importance:  # the learned worth (validated above)
                    recall.worth = data["recall/worth"].astype(float)
                    recall.worth_stats = data["recall/worth_stats"].astype(float)
                    recall._acted_credit = (  # and the read a pending outcome will pay
                        data["recall/mark"].astype(float) if "recall/mark" in data else None
                    )
                    recall._acted_attention = (
                        data["recall/mark_attention"].astype(float)
                        if "recall/mark_attention" in data else None
                    )
                if recall.window > 1:  # validated above: saved with the window
                    recall.past = data["recall/past"].astype(float)
                if recall.action:  # validated above: saved with the command
                    recall.acted = data["recall/acted"].astype(float)
                recall.writes = int(recalled["writes"])
                recall.gain_lessons = int(recalled.get("gain_lessons", 0))
            laid = result.learner.tie_groups  # the groups the tied projections give
            if tied and (
                learner.tie_groups is None
                or laid is None
                or not np.array_equal(learner.tie_groups, laid)
                or _tied_apart(learner)
            ):
                # the saved groups are the connectome's own, each of one efficacy
                raise ValueError(
                    "the saved tied projections disagree with the saved synapses: a tied "
                    "projection's copies form the learner's tie groups and hold one efficacy"
                )
            result.learner = learner
            result.returns = _saved_returns(meta.get("returns"), learner)
            result._composition = composition
            result.attention = attention
            agent = result.basal_ganglia
            agent.learner = learner
            for name in _REWARD_ARRAYS:
                if "actor/" + name in data:
                    value = data["actor/" + name]  # read for this load alone: no second array
                    if "actor/" + name not in _UNFINISHED_ARRAYS and not np.isfinite(value).all():
                        raise ValueError(f"nonfinite saved actor state: {name}")
                    if value.dtype != np.float64 and learner.brain._torch is None:
                        value = value.astype(np.float64)  # the host's steps add in float64
                    setattr(agent, name, value)
            agent.updates, agent.b_critic = int(meta["updates"]), float(meta["b_critic"])
            agent.usual_count = int(meta.get("usual_count", 0))
            if "maturity" in meta:  # the brain's maturity, and the store's gate it engages
                agent.maturity = _load_maturity(meta["maturity"])
                if isinstance(memory, SynapticMemory):
                    if memory.gate_noise is None:
                        raise ValueError("a saved maturity requires the store's noise scales")
                    memory.maturity = agent.maturity
            elif isinstance(memory, SynapticMemory) and memory.gate_noise is not None:
                raise ValueError("a saved surprise gate requires the brain's maturity")
            result.rng.bit_generator.state = meta["rng"]
            agent.rng.bit_generator.state = meta["actor_rng"]
            if meta["free_steps"] is not None:
                agent._free = _saved_state(data, "free/", meta["free_steps"])
                agent._free_brain = learner.brain if meta.get("free_current", False) else None
            result._prepared = data["prepared"].copy() if "prepared" in data else None
            result.last_learning = meta.get("last_learning", {})
            if isinstance(ran_on, dict):
                here = result.placement
                moved = any(
                    ran_on.get(name) != here[name] for name in ("backend", "device", "precision")
                )
                result._placement = (
                    {"chosen_by": "named", "why": "the backend was named at load", "refused": [],
                     "saved_on": ran_on}
                    if moved else
                    {"chosen_by": ran_on.get("chosen_by", "named"), "why": ran_on.get("why", ""),
                     "refused": list(ran_on.get("refused", ()))}
                )
            if place_later:
                result._placement = {
                    **(result._placement or {}), "chosen_by": "auto",
                    "precision_named": precision, "why": _PLACED_LATER, "refused": [],
                }
                result._unplaced = True
            recalled_memory = result.recall
            if recalled_memory is not None:
                recalled_memory.took_eligibility(*(
                    data[name] for name in ("recall/trace", "recall/pending") if name in data
                ))
                recalled_memory.took_kept_eligibility(*(
                    data[name] for name in ("recall/trace_kept", "recall/pending_kept")
                    if name in data
                ))
            if meta.get("pending", False):
                phases = [
                    _saved_state(data, f"pending/{name}/", meta["pending_" + name + "_steps"])
                    for name in ("plus", "minus")
                ]
                agent._pending = ("states", phases[0], phases[1], data["pending/value"].copy())
                if "pending/surprise" in data:  # the act's surprise (``actor_entropy``)
                    agent._pending_entropy = (
                        data["pending/surprise"].astype(float),
                        data["pending/entropy"].astype(float),
                    )
                if "recall/pending" in data:  # validated above: a pending action's contrast
                    assert recalled_memory is not None
                    agent._pending_memory = recalled_memory.kept_eligibility(
                        data["recall/pending"].astype(float)
                    )
                elif "recall/pending_kept" in data:
                    agent._pending_memory = data["recall/pending_kept"].astype(float)
                if "moment/observations" in data:
                    result._moment = (
                        data["moment/observations"].copy(),
                        data["moment/action"].copy(),
                    )
                    if "moment/code" in data:
                        result._moment_code = data["moment/code"].astype(float)
            if "recall/trace" in data:
                assert recalled_memory is not None
                agent.trace_memory = recalled_memory.kept_eligibility(
                    data["recall/trace"].astype(float)
                )
            elif "recall/trace_kept" in data:
                agent.trace_memory = data["recall/trace_kept"].astype(float)
            working = meta["working_memory"]
            result.working_memory = None
            if working is not None:
                result.working_memory = Trace(
                    result.connectome,
                    **{
                        name: working[name]
                        for name in ("decay", "amplitude", "source", "target")
                    },
                )
                for name in ("trace", "last", "cold"):
                    setattr(result.working_memory, name, data["working/" + name].copy())
            echo = meta.get("efference")
            result.efference = None
            if echo is not None:
                result.efference = Efference(
                    result.connectome,
                    **{name: echo[name] for name in ("decay", "amplitude", "source", "target")},
                )
                for name in ("trace", "last", "cold"):
                    setattr(result.efference, name, data["efference/" + name].copy())
            if memory is not None:
                # the place records are keyed on the brain's observation code: its coordinates
                # from zero with a code, the sensory neurons without
                expected = (
                    np.arange(result.code_width) if result._coded_keys else result.sensory_index
                )
                if len(memory.pre) != result.code_width:
                    raise ValueError(
                        f"the saved place records are keyed on {len(memory.pre)} coordinates "
                        f"where the brain's observation code has {result.code_width}"
                    )
                if not np.array_equal(memory.pre, expected):
                    raise ValueError(
                        "the saved place records are keyed on other coordinates than the "
                        f"brain's {result.code_width}: a coded brain numbers them from zero "
                        "and an uncoded one keys on its sensory neurons"
                    )
            saved_gains = meta.get("carried_gain")
            if saved_gains is not None:
                result._carried_rate = real("saved carried_gain", saved_gains["rate"], low=0)
                result._wire_hearing()
                result._take_gains(saved_gains)
                if "hearing/trace" in data:
                    agent.trace_hearing = data["hearing/trace"].astype(float)
                if "hearing/pending" in data:
                    agent._pending_hearing = data["hearing/pending"].astype(float)
            result.hippocampus = memory
            episodic = meta.get("episodic")
            if episodic is not None:
                assert memory is not None  # validated above: the place records are there
                temporal = _load_memory(
                    episodic["context_memory"], data, neurons, "temporal/",
                    keys=None if coded is None else coded + len(result.motor_index),
                )
                if temporal is not None and not isinstance(temporal, SynapticMemory):
                    raise ValueError("an episodic memory's context records consolidate")
                if temporal is not None and not np.array_equal(
                    temporal.pre,
                    np.arange(result.code_width + len(result.motor_index))
                    if result._coded_keys
                    else np.concatenate([result.sensory_index, result.motor_index]),
                ):
                    raise ValueError(
                        "the saved context records are keyed on other coordinates than the "
                        "brain's observation code and its motor neurons"
                    )
                paid = _load_memory(
                    episodic.get("paid_memory"), data, neurons, "paid/", keys=coded,
                    shared=memory.separator,
                )
                if paid is not None and (
                    not isinstance(paid, SynapticMemory) or not np.array_equal(paid.pre, memory.pre)
                ):
                    raise ValueError(
                        "the saved direct payments are keyed on other coordinates than the "
                        "place records"
                    )
                records = EpisodicRecords(
                    memory,
                    temporal,
                    width=result.code_width,
                    offsets=result.learner.slot_offsets,
                    share=float(episodic["context"]),
                    paid=paid,
                    extinction=float(episodic.get("extinction", 0.0)),
                    hold=episodic.get("hold"),
                    trust=data["episode/trust"] if "trust" in episodic else None,
                )
                result._episodic = records
                for name in EpisodicRecords._STATE:
                    if "episode/" + name in data:
                        setattr(records, name, data["episode/" + name].astype(float))
                if "episode/path/lengths" in data:
                    lengths = data["episode/path/lengths"]
                    keys = data.get("episode/path/keys")
                    actions = data["episode/path/actions"]
                    observations = data["episode/path/observations"]
                    rewards, received = data["episode/path/rewards"], data["episode/path/received"]
                    guesses = data["episode/path/guess"]
                    records.paths = [
                        [
                            (
                                None if keys is None else keys[row, index].astype(float),
                                np.array(actions[row, index], dtype=np.int64),
                                observations[row, index].astype(float),
                                float(rewards[row, index]),
                                bool(received[row, index]),
                                float(guesses[row, index]),
                            )
                            for index in range(int(lengths[row]))
                        ]
                        for row in range(len(lengths))
                    ]
            result.arousal = arousal
            if "lived" in meta:
                state = agent._free  # validated above: a lived action has its free state
                assert state is not None
                result._lived = (
                    data["lived/observations"].copy(),
                    data["lived/action"].copy(),
                    float(meta["lived"]["forecast"]),
                    bool(meta["lived"]["sampled"]),
                    state,
                    bool(meta["lived"]["own"]),
                    data["lived/code"].astype(float) if "lived/code" in data else None,
                )
            if "awaiting" in meta:
                acted = agent._free  # validated above: the awaited action has its free state
                assert acted is not None
                sensed = _saved_state(data, "awaiting/", meta["awaiting"]["steps"])
                result._awaiting = (acted, sensed)
            if "rehearsal" in meta or any(name.startswith("rehearsal/") for name in data):
                _load_episodes(result, meta, data)
            if ("rest_acts" in meta or "rest_keyed" in meta
                    or any(name.startswith("rest/") for name in data)):
                _load_paid_acts(result, meta, data)
            if any(name.startswith("quiet/") for name in data):
                quiet, recalled = data.get("quiet/drive"), result.recall
                heat, gave = data.get("quiet/heat"), data.get("quiet/gave")
                vote = data.get("quiet/vote")
                if (
                    recalled is None or not recalled.importance or quiet is None or quiet.ndim != 2
                    or quiet.shape[1] != result.connectome.n or quiet.dtype.kind != "f"
                    or not np.isfinite(quiet).all() or heat is None or gave is None
                    or heat.shape != (result.learner.slot_count,) or heat.dtype.kind != "f"
                    or not np.isfinite(heat).all() or (heat < 0).any()
                    or ((heat == 0).any() and (heat > 0).any())
                    or gave.shape not in {(len(quiet),),
                                          (len(quiet), result.learner.slot_count)}
                    or (result.learner.slot_count == 1 and gave.ndim != 1)
                    or gave.dtype.kind != "f"
                    or not np.isfinite(gave).all() or (gave < 0).any() or (gave > 1).any()
                    or (vote is not None and (
                        not result.memory_choice
                        or vote.shape != (len(quiet), len(result.motor_index))
                        or vote.dtype.kind != "f" or not np.isfinite(vote).all()
                    ))
                ):
                    raise ValueError("invalid saved drive without the recall memory's read")
                result._quiet = quiet.astype(float)
                result._heat = heat.astype(float)
                result._gave = _slot_shares(gave.astype(float), result.learner.slot_count)
                result._quiet_vote = None if vote is None else vote.astype(float)
            if "space" in meta:  # a map of things held in the brain object
                from .space.map import Map

                result.space = Map.from_parts(meta["space"], {
                    name[len("space/"):]: data[name] for name in data
                    if name.startswith("space/")})
            if "senses" in meta:  # the senses by name, and the map's read among them
                result._senses = _load_senses(
                    meta["senses"], int(result.inputs), result.space is not None
                )
            if "bound" in meta:  # records of bound moments (``compose(bound=records)``)
                if result._senses is None:
                    raise ValueError("saved bound records require the senses by name")
                result.bound = BoundRecords.from_parts(
                    result._senses["named"], int(result.code_width), int(result.inputs),
                    meta["bound"], {name[len("bound/"):]: data[name] for name in data
                                    if name.startswith("bound/")})
                result.bound.by_content = result.learned_code is not None
            elif any(name.startswith("bound/") for name in data):
                raise ValueError("saved bound arrays require the bound records' record")
            if "surprise" in meta:  # what each neuron is used to, and the focus (#337)
                _load_surprise(result, meta["surprise"], {
                    name[len("surprise/"):]: data[name] for name in data
                    if name.startswith("surprise/")})
            elif any(name.startswith("surprise/") for name in data):
                raise ValueError("saved surprise arrays require the surprise's record")
        return result


def _load_surprise(brain: Brain, told: Any, arrays: Mapping[str, Any]) -> None:
    """Give a loaded ``brain`` its saved surprise: the genes and each neuron's usual residual,
    the latest surprise, the competition with its focus, the sensory neurons' places and the
    observations of a moment in progress whose surprise is observed."""
    if brain.brain.backend != "cpu":
        raise ValueError(_SURPRISE_HOST)
    if not isinstance(told, dict) or not isinstance(told.get("orienting"), dict) or (
        "usual" not in arrays
    ):
        raise ValueError("a saved surprise holds its genes, its orienting and its usual residuals")
    held = Surprise.from_dict(told, arrays)
    if held.size != brain.connectome.n:
        raise ValueError("a saved surprise holds one usual residual a neuron")
    state = brain.basal_ganglia.state
    if state is not None and len(held.last) != _batch_of(state) and "last" in arrays:
        raise ValueError("a saved surprise holds one row a stream")
    brain.surprise = held
    brain.orienting = Orienting.from_parts(told["orienting"], arrays)
    if "places" in arrays:
        brain.places = arrays["places"]
    if "seen" in arrays:
        brain._surprise_seen = brain._observations(arrays["seen"])


# -- growing a trained brain (``Brain.grow``)
#
# The trained brain's layout is composed again from its recorded construction and its settings,
# with the new parts; the trained brain's checkpoint is carried onto the template's, every new
# synapse onto a trained neuron at zero with its reciprocal partner. The parts grow at the edges
# of the brain's loop: sources the association region reads (the recall ports, the history, the
# efference copy) and outputs it drives (a new slot of motor neurons, nudged by its own teacher).

_GROW_PARTS = (
    "recall=True, recall_heads, history_decays, efference_amplitude or slots "
    "(the brain's slots followed by new ones)"
)
# settings of the brain's own loop: a new part there cannot start invisible and learn
_GROW_TOKENS = (
    "recall_tokens are laid out per motor neuron and per read port: grow adds no recall memory "
    "with tokens and no heads to a brain with them"
)
_GROW_EPISODIC = frozenset({"episodic", *_EPISODIC_SETTINGS})
_GROW_LOOP = frozenset(
    {
        "inputs",
        "actions",
        "modules",
        "observers",
        "lateral",
        "scales",
        "features",
        "field",
        "code",
        "cortex_reads",
        "learned_code",
        "attention",
        "apical",
        "seed",
        "connectome",
        "backend",
        "device",
    }
)
# per neuron and per synapse arrays of a learner checkpoint, carried by the neuron and synapse
# maps; the layout arrays come from the grown layout
_GROW_NEURON = ("bias", "log_gain", "plastic_neurons", "velocity_bias", "second_moment_bias")
_GROW_SYNAPSE = ("count", "sign", "efficacy", "plastic_synapses", "velocity", "second_moment")
_GROW_LAYOUT = (
    "pre",
    "post",
    "outputs",
    "tie_groups",
    "synapse_rate",
    "meta",
    "brain",
    "apical_synapses",
    "apical_groups",
)
# the fields of a memory's settings that follow the grown layout
_GROWN_FIELDS = frozenset({"post", "persistent_parameters", "neurons", "heads", "decays"})


def _grow(brain: Brain, settings: Mapping[str, Any]) -> Brain:
    """``brain`` with the parts ``settings`` add (``Brain.grow``); ``brain`` is unchanged."""
    import tempfile

    from .checkpoint import _write

    changes = _grow_parts(brain, settings)
    inputs, actions, composed = _composed_again(brain)
    # a region that grows: the blocks a tied projection cuts it into would change
    larger = {"motor"} if "slots" in changes else set()
    if "history_decays" in changes and brain.history is not None:
        larger.add("history")
    for ends, blocks in brain.tied.items():
        for name, count in zip(ends, blocks, strict=True):
            if count > 1 and name.partition("/")[0] in larger:
                raise ValueError(
                    f"grow adds no neurons to {name.partition('/')[0]!r}: a tied projection cuts "
                    "it into equal blocks that share their synapses"
                )
    grown = int(sum(changes["slots"])) if "slots" in changes else actions
    template = type(brain).compose(inputs, grown, backend="cpu", **{**composed, **changes})
    if brain.learner.synapse_rate is not None:  # the rates its width gave it, on the grown layout
        template.learner.synapse_rate = _width_rates(template.connectome)
    gains = None
    if brain.hearing is not None:
        gains = {
            "gains": brain.hearing.gains(), "count": brain.hearing.count,
            "second": {r["name"]: float(s) for r, s in zip(brain.hearing.routes,
                                                           brain.hearing.second, strict=True)},
        }
    graph = brain.brain
    device = None if graph._torch is None else str(graph._torch.device)
    with tempfile.TemporaryDirectory(prefix="cadence-grow-") as folder:
        root = Path(folder)
        # the trained brain's checkpoint as after reset(): the grown brain starts its streams
        # afresh
        _saved_afresh(brain, root / "trained.npz")
        template.save(root / "template.npz", compressed=False)
        returns = template.returns
        del template
        with (
            np.load(root / "trained.npz", allow_pickle=False) as old,
            np.load(root / "template.npz", allow_pickle=False) as new,
        ):
            data = _grown_checkpoint(
                {name: old[name] for name in old.files},
                {name: new[name] for name in new.files},
                (actions, grown),
                returns,
            )
        _write(data, root / "grown.npz", compressed=False)
        result = type(brain).load(
            root / "grown.npz", backend=graph.backend, device=device, precision=graph.precision
        )
        if gains is not None:
            result._take_gains(gains)
        return result


def _saved_afresh(brain: Brain, path: Path) -> None:
    """``brain``'s checkpoint as after ``reset()``, and ``brain`` as it was: its streams are taken
    aside and returned, as a replay does, so a brain of many streams is not read back from its file
    only to drop them (at 256 streams of a wide brain that read held 12.9 GB on the host)."""
    held = brain._streams()
    try:
        brain.reset()
        brain.save(path, compressed=False)
    finally:
        brain._resume(held)


def _grow_parts(brain: Brain, settings: Mapping[str, Any]) -> dict[str, Any]:
    """The compose settings of the parts ``settings`` add to ``brain``, validated against it."""
    names = dict(settings)
    refuse(names)
    if not names:
        raise ValueError(f"grow needs a part to add: {_GROW_PARTS}")
    changes: dict[str, Any] = {}
    recall = brain.recall
    if "recall" in names:
        if names.pop("recall") is not True:
            raise ValueError("grow adds the recall memory with recall=True; it removes nothing")
        if recall is not None:
            raise ValueError(
                "the brain has its recall memory; grow adds read heads to it with recall_heads"
            )
        changes["recall"] = True
        # the new memory's settings, every one compose takes; compose validates them
        changes.update(
            {name: names.pop(name) for name in list(names) if name.startswith("recall_")}
        )
        if changes.get("recall_tokens") is not None:
            raise ValueError(_GROW_TOKENS)
    elif "recall_heads" in names:
        heads = names.pop("recall_heads")
        if recall is None:
            raise ValueError(
                "recall_heads needs the recall memory: grow(recall=True, recall_heads=k)"
            )
        if recall.tokens is not None:
            raise ValueError(_GROW_TOKENS)
        if isinstance(heads, (bool, np.bool_)) or not isinstance(heads, (int, np.integer)):
            raise ValueError("recall_heads must be an integer")
        if heads <= recall.heads:
            raise ValueError(
                f"recall_heads must exceed the brain's {recall.heads}: grow adds heads, "
                "it removes none"
            )
        changes["recall_heads"] = int(heads)
    for name in names:
        if name.startswith("recall_") and recall is None:
            raise ValueError(f"{name} is a setting of the recall memory: grow it with recall=True")
        if name.startswith("recall_"):
            raise ValueError(
                f"{name}: the brain's recall memory keeps its construction; grow adds read heads "
                "(recall_heads) and retune changes its runtime settings"
            )
    if "history_decays" in names:
        value = names.pop("history_decays")
        if (
            isinstance(value, (str, bytes, Mapping))
            or not isinstance(value, (Sequence, np.ndarray))
            or np.ndim(value) != 1
        ):
            raise ValueError("history_decays must be a sequence of decays")
        decays = tuple(value)
        had = () if brain.history is None else tuple(brain.history.decays)
        if len(decays) <= len(had) or decays[: len(had)] != had:
            raise ValueError(
                f"history_decays must extend the brain's {list(had)}: its decays first, "
                "then the new ones"
            )
        changes["history_decays"] = decays
        if "history_amplitude" in names and brain.history is None:
            changes["history_amplitude"] = names.pop("history_amplitude")
    if "efference_amplitude" in names:
        if brain.efference is not None:
            raise ValueError("the brain has its efference copy; retune changes its amplitude")
        amplitude = names.pop("efference_amplitude")
        if (
            isinstance(amplitude, (bool, np.bool_))
            or not isinstance(amplitude, (int, float, np.integer, np.floating))
            or not amplitude > 0
        ):
            raise ValueError("efference_amplitude above zero adds an efference copy")
        changes["efference_amplitude"] = amplitude
        if "efference_decay" in names:
            changes["efference_decay"] = names.pop("efference_decay")
    if "slots" in names:
        changes["slots"] = _grow_slots(brain, names.pop("slots"))
    for name, part in (("history_amplitude", "history"), ("efference_decay", "efference")):
        if name in names:
            if getattr(brain, part) is not None:
                raise ValueError(f"{name} is the brain's own; retune changes it")
            raise ValueError(
                f"{name} sets a new {part}: grow it with "
                f"{'history_decays' if part == 'history' else 'efference_amplitude'}"
            )
    for name in names:
        if name == "tied":
            raise ValueError(
                "tied is a construction choice: the blocks of a tied projection share their "
                "synapses from birth; compose the brain with it"
            )
        if name in _GROW_LOOP:
            raise ValueError(
                f"{name} changes the brain's own loop, where a new part learns nothing at zero "
                f"and changes the brain at any other start; grow adds {_GROW_PARTS}"
            )
        if name == "arousal" or (name.startswith("arousal_") and brain.arousal is None):
            raise ValueError(
                f"{name}: arousal is a construction choice grow does not add; compose the brain "
                "with arousal=True"
            )
        if name == "maturity" or (
            name.startswith("maturity_") and brain.basal_ganglia.maturity is None
        ):
            raise ValueError(
                f"{name}: maturity is a construction choice grow does not add; compose the brain "
                "with maturity=True"
            )
        if name in _GROW_EPISODIC:
            raise ValueError(
                f"{name}: the hippocampus and its episodic memory are a construction choice grow "
                "does not add or change; compose the brain with them"
            )
        if name == "trained":
            raise ValueError(
                "trained is a construction choice grow does not add; compose the brain with "
                "it, or graft a module into a brain that holds its regions (graft(module))"
            )
        if name in _CONSTRUCTION:
            raise ValueError(
                f"{name} is a construction choice grow does not add; compose the brain with it"
            )
        raise ValueError(f"{name} is not a part; retune changes a living brain's settings")
    return changes


def _grow_slots(brain: Brain, value: Any) -> tuple[int, ...]:
    """New output slots after the brain's own, as compose takes ``slots``."""
    have = tuple(int(k) for k in brain.learner.slot_sizes)
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, (Sequence, np.ndarray)):
        raise ValueError(f"slots must list the brain's slots {list(have)} followed by the new ones")
    sizes = tuple(value)
    if any(isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) for k in sizes):
        raise ValueError("slot sizes must be positive integers")
    if len(sizes) <= len(have) or tuple(int(k) for k in sizes[: len(have)]) != have:
        raise ValueError(
            f"slots must list the brain's slots {list(have)} followed by the new ones; "
            "an existing slot keeps its actions, which compete in one choice"
        )
    recall = brain.recall
    if recall is not None and (recall.action or recall.tokens is not None):
        raise ValueError(
            "a recall memory that keeps the executed command (recall_action) or declares "
            "tokens (recall_tokens) is laid out per action; grow adds no slots to it"
        )
    if brain.memory_choice:
        raise ValueError(
            "episodic records key on the commands of every slot; grow adds no slots to a "
            "brain with memory_choice"
        )
    return tuple(int(k) for k in sizes)


def _composed_again(brain: Brain) -> tuple[Any, int, dict[str, Any]]:
    """The inputs, actions and settings with which ``Brain.compose`` lays out this brain again:
    its recorded construction, its genes and its configurations."""
    composition = brain._composition
    if composition is None:
        raise ValueError(
            "grow needs a brain that records its construction: a custom anatomy "
            "(compose(connectome=...)) records none, nor does a checkpoint saved without it"
        )
    if (brain.learner.tie_groups is not None and not brain.tied) or _rated_by_hand(brain):
        # a composed tie (``tied``) is laid out again with the brain; any other is not
        raise ValueError(
            "grow takes a composed brain without tied synapses or rates set by hand: set the "
            "rates on the grown brain"
        )
    genes = brain.describe()["genes"]
    settings: dict[str, Any] = {
        name: value
        for name, value in genes.items()
        if not name.startswith(("learning_", "actor_", "arousal_"))
        and name not in ("teaching", "learning", "temperature", "apical", "attention")
    }
    settings.update(
        modules=tuple(composition["modules"]),
        observers=tuple(composition["observers"]),
        slots=tuple(composition["slots"]),
        lateral=composition["lateral"],
        seed=composition["seed"],
        learning=brain.learner.config,
        reward=brain.basal_ganglia.config,
    )
    settings["scales"] = {
        "sensory": composition["sensory_scale"], "trace": composition["working_memory_scale"],
    }
    # the gains the brain has, whatever a new brain's memory composes
    settings.setdefault("carried_gain", 0.0)
    if brain.arousal is not None:
        settings["arousal"] = brain.arousal.config
    if brain.efference is not None and not settings.get("efference_amplitude"):
        # a copy retuned to zero keeps its region: lay it out, the brain's own amplitude
        # comes back with the brain's settings
        settings["efference_amplitude"] = 1.0
    settings["recall"] = brain.recall is not None
    if brain.recall is not None:
        # the brain's own settings, whatever a new brain's memory composes
        settings["recall_founder"] = True
        settings["recall_drive_gain"] = brain.recall.drive_gain
    if brain.hippocampus is None:
        settings["episodic"] = False
    if brain._episodic is not None:
        hippocampus = brain.hippocampus
        assert hippocampus is not None  # memory_choice makes the hippocampus episodic
        separator = hippocampus.separator
        if brain.sparse_code is None and (
            separator is None or separator.expansion != _MEMORY_EXPANSION or separator.fan_in
        ):
            raise ValueError(
                "grow lays an episodic brain out again with the separation of 1,024 dense cells "
                "every such brain holds; this one was saved with another: cadence 0.94.0 "
                "grows it"
            )
        settings.update(
            memory_choice=True,
            memory_context=brain._episodic.share,
            memory_extinction=brain._episodic.extinction,
            memory_context_hold=brain._episodic.hold,
        )
    inputs: Any = composition["inputs"]
    if "image" in composition:
        inputs = tuple(composition["image"])
        settings["features"], settings["field"] = _visual_genes(brain.connectome, inputs)
    if "code" in composition:
        settings["code"] = composition["code"]
    elif brain.sparse_code is not None:  # an image brain's memories key on the code alone
        settings["code"] = int(brain.sparse_code.expansion)
    if "cortex_reads" in composition:  # what the cortex reads beside or in place of the code
        settings["cortex_reads"] = composition["cortex_reads"]
    for name in ("learned_code", "apical"):
        if name in composition:
            settings[name] = composition[name]
    if "tied" in composition:
        settings["tied"] = _saved_tied(composition["tied"])
    if composition.get("attention"):
        settings["attention"] = True
    return inputs, int(composition["actions"]), apart(settings)


def _visual_genes(connectome: Connectome, image: Sequence[int]) -> tuple[int, int]:
    """The feature maps and the receptive field of a composed visual cortex: every map neuron
    reads one ``field`` by ``field`` window of every channel, at stride one."""
    height, width = image[0], image[1]
    channels = image[2] if len(image) > 2 else 1
    maps = connectome.populations["visual/output"]
    fan_in = int(np.bincount(connectome.post, minlength=connectome.n)[maps[0]])
    field = int(round(np.sqrt(fan_in / channels)))
    return len(maps) // ((height - field + 1) * (width - field + 1)), field


def _grown_checkpoint(
    old: Mapping[str, np.ndarray],
    new: Mapping[str, np.ndarray],
    actions: tuple[int, int],
    returns: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """The checkpoint of the grown brain: the template's layout ``new`` carrying the trained
    brain ``old`` (both saved by ``Brain.save``) on every neuron and synapse it has; ``returns``
    marks the template's held returns."""
    import json

    from .receipts import canonical_json

    meta_old, meta_new = json.loads(str(old["meta"])), json.loads(str(new["meta"]))
    n = int(meta_new["n"])
    index = _grown_neurons(meta_old["populations"], meta_new["populations"], int(meta_old["n"]))
    known = np.zeros(n, dtype=bool)
    known[index] = True
    # a connectome orders its synapses by (post, pre): every trained synapse has its place
    key = np.asarray(new["post"], dtype=np.int64) * n + np.asarray(new["pre"], dtype=np.int64)
    trained = index[old["post"]] * n + index[old["pre"]]
    at = np.searchsorted(key, trained)
    if (at >= len(key)).any() or not np.array_equal(key[np.minimum(at, len(key) - 1)], trained):
        raise RuntimeError("grow could not lay this brain out again: a trained synapse is missing")
    kept = np.zeros(len(key), dtype=bool)
    kept[at] = True
    if old["synapse_rate"].size and not np.array_equal(
        new["synapse_rate"][at], old["synapse_rate"]
    ):
        raise RuntimeError("grow could not lay this brain out again: a synapse's rate moved")
    data = dict(new)
    for name in _GROW_SYNAPSE:
        values = np.array(new[name])
        values[at] = old[name]
        data[name] = values
    for name in _GROW_NEURON:
        values = np.array(new[name])
        values[index] = old[name]
        data[name] = values
    # a new synapse onto a neuron the brain had starts at zero, and so does its reciprocal
    # partner, which shares its efficacy
    silent = ~kept & known[np.asarray(new["post"], dtype=np.int64)]
    if meta_new["reciprocal"]:
        reverse = np.asarray(new["pre"], dtype=np.int64) * n + np.asarray(
            new["post"], dtype=np.int64
        )
        partner = np.minimum(np.searchsorted(key, reverse), len(key) - 1)
        paired = silent & (key[partner] == reverse)
        if kept[partner[paired]].any():
            raise RuntimeError("grow could not lay this brain out again: a trained pair splits")
        silent[partner[paired]] = True
    if returns is not None:
        # held returns from a new slot keep the template's centred efficacies: the slot's new
        # neurons start alike (their reciprocal pair with the association starts at zero), and
        # a centred return from neurons alike drives nothing until lessons part them
        silent &= ~(returns & ~known[np.asarray(new["pre"], dtype=np.int64)])
    data["efficacy"][silent] = 0.0
    if "apical_synapses" in old:
        flags = np.array(new["apical_synapses"])
        flags[at] = old["apical_synapses"]
        data["apical_synapses"] = flags
        groups = np.asarray(new["apical_groups"])
        if not np.array_equal(groups[index], old["apical_groups"]):
            raise RuntimeError("grow could not lay this brain out again: its apical pools moved")
        pools = old["apical_groups"][old["apical_groups"] >= 0]
        if np.isin(groups[~known], pools).any():
            raise ValueError(
                "a new neuron would join a trained apical pool, whose normalization reads the "
                "whole pool: grow adds no slots to a deep brain whose motor region is a pool "
                "(observers above it)"
            )
    # the learner: the grown layout, the trained configuration and history
    meta = dict(meta_new)
    for name in (
        "format",
        "config",
        "neuron_model",
        "reciprocal",
        "updates",
        "contrast_updates",
        "backend",
        "precision",
        "dense_limit",
        "apical",
        "numerical_policy",
    ):
        if name in meta_old:
            meta[name] = meta_old[name]
    # a limit no smaller than the graph's own follows the blocks that grew, as compose takes it
    apical = meta.get("apical")
    if apical is not None and "pool_fractions" in apical:
        old_groups = np.asarray(old["apical_groups"])
        new_groups = np.asarray(data["apical_groups"])
        fractions = dict(zip(np.unique(old_groups[old_groups >= 0]), apical["pool_fractions"],
                             strict=True))
        seen_groups = np.unique(new_groups[new_groups >= 0])
        meta["apical"] = {**apical, "pool_fractions": [
            fractions.get(group, apical["fraction"]) for group in seen_groups
        ]}
    if meta_old.get("dense_limit", 0) >= 2048:
        meta["dense_limit"] = max(meta_old["dense_limit"], meta_new.get("dense_limit", 0))
    data["meta"] = np.array(canonical_json(meta))
    life_old, life_new = json.loads(str(old["brain"])), json.loads(str(new["brain"]))
    if set(life_old["memories"]) - set(life_new["memories"]):
        raise RuntimeError("grow could not lay this brain out again: a memory is missing")
    life = dict(life_old)
    life["composition"] = life_new["composition"]
    life["memories"] = {
        name: _grown_settings(life_old["memories"].get(name), settings)
        for name, settings in life_new["memories"].items()
    }
    voted = life_old["memories"].get("episodic")
    if voted is not None and "trust" not in voted:  # saved before 0.110.1: its vote stays the mean
        life["memories"]["episodic"].pop("trust", None)
        data.pop("memories/episodic/trust", None)
    # the reservoir of episodes starts afresh, as the rows' does, and the paid acts of a rest;
    # so does each neuron's usual activity, which the new neurons have none of, with the usual
    # outcome counted beside it: the critic's constant keeps what that one is worth
    life.pop("usual_count", None)
    life.pop("rehearsal", None)
    life.pop("rest_acts", None)
    life.pop("rest_keyed", None)
    if "rehearsal" in life_new:
        life["rehearsal"] = life_new["rehearsal"]
    # a feature the grown memories hold (a slot's strength added by grow) names the file's format
    features = _saved_features(life)
    if features:
        life["format"], life["features"] = FEATURES_FORMAT, features
    data["brain"] = np.array(canonical_json(life))
    for name, value in old.items():
        if name in _GROW_NEURON + _GROW_SYNAPSE + _GROW_LAYOUT:
            continue
        if name in ("actor/usual", "actor/usual_outcome") or name.startswith(
            ("rehearsal/", "rest/", "quiet/")
        ):
            continue  # the reservoir's labels may lack a new slot: the grown brain starts afresh
        if name.startswith("space/"):  # a map of things the brain holds goes with it as it is
            data[name] = value
            continue
        if name.startswith("surprise/"):
            # each neuron's usual residual on the neuron it was (a new neuron's is zero); the
            # sensory neurons' places as they are; the streams start afresh
            if name == "surprise/usual":
                usual = np.array(new[name])
                usual[index] = value
                data[name] = usual
            elif name == "surprise/places":
                data[name] = value
            continue
        if name not in new:
            raise RuntimeError(f"grow could not lay this brain out again: {name} is missing")
        if name == "actor/w_critic":  # each weight on the neuron it reads; a new neuron's is zero
            if _actor_config(life_old["actor"]).centred:
                weights = np.zeros(n)
                weights[index[_outside_motor(meta_old)]] = value
                value = weights[_outside_motor(meta_new)]
            data[name] = value
            continue
        target = new[name]
        if name.endswith(("/pre", "/post")):  # a memory's ends: neurons, or key coordinates
            if not (
                np.array_equal(value, target) or np.array_equal(index[value], target[: len(value)])
            ):
                raise RuntimeError(f"grow could not lay this brain out again: {name} moved")
            continue
        data[name] = _grown_array(name, value, target, actions)
    return data


def _outside_motor(meta: Mapping[str, Any]) -> np.ndarray:
    """The neurons a saved brain's critic reads (``Brain._valued``): all but the motor's."""
    return np.setdiff1d(np.arange(int(meta["n"])), meta["populations"]["motor"])


def _grown_neurons(
    old: Mapping[str, Sequence[int]], new: Mapping[str, Sequence[int]], count: int
) -> np.ndarray:
    """Where each trained neuron lies in the grown layout: every region of the trained brain is
    the start of the grown brain's region of that name."""
    index = np.full(count, -1, dtype=np.int64)
    regions = [name for name in old if "/" not in name]
    for name in [*regions, *(name for name in old if "/" in name)]:
        members = np.asarray(old[name], dtype=np.int64)
        grown = np.asarray(new.get(name, ()), dtype=np.int64)[: len(members)]
        if len(grown) < len(members) or ("/" in name and not np.array_equal(index[members], grown)):
            raise RuntimeError(f"grow could not lay this brain out again: region {name} moved")
        if "/" not in name:
            index[members] = grown
    if (index < 0).any() or len(np.unique(index)) != count:
        raise RuntimeError("grow could not lay this brain out again: its regions overlap")
    return index


def _grown_settings(old: Mapping[str, Any] | None, new: Mapping[str, Any]) -> dict[str, Any]:
    """A memory's settings in the grown brain: the trained memory's own, with the fields that
    follow the layout taken from the grown one; a setting the trained memory lacks is a new
    option at its founder. The arrays carry the layout's check: a field that shapes them and
    differs leaves an array that does not fit."""
    if old is None:
        return dict(new)
    out = dict(old)
    for name, value in new.items():
        if name not in old or name in _GROWN_FIELDS:
            out[name] = value
        elif isinstance(value, Mapping) and isinstance(old[name], Mapping):
            out[name] = _grown_settings(old[name], value)
    return out


def _grown_array(
    name: str, value: np.ndarray, target: np.ndarray, actions: tuple[int, int]
) -> np.ndarray:
    """A memory's or the actor's array in the grown brain: the trained one, its streams kept
    (a newborn has none) and an axis of motor neurons extended with zeros for new slots."""
    if value.shape == target.shape:
        return value
    if value.size == 0:  # an empty array of streams: nothing to carry
        return target
    if value.ndim != target.ndim:
        raise RuntimeError(f"grow could not lay this brain out again: {name} changed rank")
    shape = []
    for axis, (have, want) in enumerate(zip(value.shape, target.shape, strict=True)):
        if have == want or (axis == 0 and want == 0):
            shape.append(have)
        elif (have, want) == actions:
            shape.append(want)
        else:
            raise RuntimeError(f"grow could not lay this brain out again: {name} changed shape")
    out = np.zeros(shape, dtype=value.dtype)
    out[tuple(slice(0, k) for k in value.shape)] = value
    return out


# -- grafting trained regions of one brain into another (``Brain.graft``)


def _compose_named(
    cls: type[Brain], inputs: Any, actions: Any, senses: Any, trained: list[Any], *,
    connectome: Connectome | None, options: dict[str, Any], seed: int, **layout: Any,
) -> Brain:
    """``Brain.compose(senses={...})`` and ``trained=`` with a module's name or a map: the brain
    of the summed width, composed as ``inputs=`` composes it, with the senses' names beside it.
    The observation's columns: the brain's own inputs (the declared senses in their order),
    the read of a map (``space``: ``where`` and ``what``), which the brain reads from
    ``brain.space`` itself and its own sensory region holds, and each trained module's inputs
    under the module's name."""
    from . import modules as shipped

    options = dict(options)
    records, voice = options.pop("bound", None), options.pop("voice", None)
    question = options.pop("question", None)
    declared = None if senses is None else _declared_senses(senses)
    if records is not None or voice is not None or question is not None:
        declared = _bound_senses(declared, records, voice, layout.get("code"),
                                 layout.get("learned_code"), question)
    if declared is not None and inputs is not None:
        raise ValueError(
            "senses= declares the brain's inputs by name and inputs= counts them: pass one of "
            "the two"
        )
    if (declared is None and inputs is None) or actions is None:
        raise TypeError(
            "Brain.compose() needs inputs (or senses=) and actions: "
            "Brain.compose(senses={'touch': 8}, actions=2)"
        )
    parts = [shipped.load(part) if isinstance(part, str) else part for part in trained]
    maps = [part for part in parts if _is_map(part)]
    hosted = [part for part in parts if not _is_map(part)]
    if len(maps) > 1:
        raise ValueError(
            f"a brain holds one map of things (brain.space): trained= names {len(maps)}"
        )
    held = maps[0] if maps else None
    if declared is None and held is None:  # trained modules by name: the brain around them
        return _compose_trained(
            cls, inputs, actions, hosted, connectome=connectome, options=options, seed=seed,
            **layout,
        )
    for name in ("learned_fields", "ports"):
        if layout.get(name):
            raise ValueError(
                f"named senses and a map's read are vector inputs: {name} reads an image "
                "(inputs=(height, width[, channels])) in this version"
            )
    if declared is not None:
        own = int(sum(
            width for spec in declared.values()
            for width in (spec.values() if isinstance(spec, Mapping) else [spec])
        ))
    elif isinstance(inputs, (int, np.integer)):
        own = _count("inputs", inputs, low=1)
    else:
        raise ValueError(
            "a map's read joins the senses of a vector brain in this version: inputs is a "
            "count (or senses=), not an image shape"
        )
    # the map's read (``Map.reads``): ``where``, one value a cell, and ``what``, one a unit of
    # its sheet (the kinds' units and, with ``values``, the value units after them); or with
    # ``Map(read="sheet")`` every unit's picture of the plane, and with ``overlap`` the
    # pictures through overlapping fields
    read: dict[str, int] = (
        {} if held is None else {name: int(width) for name, width in held.reads().items()}
    )
    tail = int(sum(read.values()))
    named: dict[str, Any] = {} if declared is None else _sense_columns(declared, 0)[0]
    if held is not None:
        named.update(_sense_columns({_SPACE: read}, own)[0])
    for module in hosted:  # refused before anything is composed
        if getattr(module, "name", None) in named:
            raise ValueError(f"a sense and the module {module.name!r} share one name")
    if hosted:
        brain = _compose_trained(
            cls, own + tail, actions, hosted, connectome=connectome, options=options,
            seed=seed, **layout,
        )
    else:
        brain = cls.compose(
            own + tail, actions, connectome=connectome, seed=seed, **layout, **options
        )
    # a hosted module's inputs, a sense under the module's name: the columns its input regions
    # take (a brain's k-th input is the k-th of its sensory neurons, ascending), a field a
    # region where it has several
    populations = brain.connectome.populations
    column = {int(neuron): k for k, neuron in enumerate(np.asarray(brain.sensory_index))}
    for module in hosted:
        spans = {}
        for region in module.inputs:
            taken = sorted(column[int(n)] for n in populations[f"{module.name}/{region}"])
            if taken != list(range(taken[0], taken[0] + len(taken))):
                raise ValueError(
                    f"the inputs {region!r} of the module {module.name!r} are not one run of "
                    "the observation's columns, so they take no name: compose the brain with "
                    "inputs= and without a map, and give them by module.columns(brain)"
                )
            spans[region] = [taken[0], taken[-1] + 1]
        spans = dict(sorted(spans.items(), key=lambda span: span[1][0]))
        named[module.name] = next(iter(spans.values())) if len(spans) == 1 else spans
    assert _sense_span(list(named.values())[-1])[1] == brain.inputs
    if held is not None:
        brain.space = held
    brain._senses = {"named": named, "declared": declared is not None, "space": tail}
    if records is not None:
        brain.bound = BoundRecords(
            named, int(brain.code_width), int(brain.inputs), records,
            voice=None if voice is None else _VOICE, heard=voice, seed=seed,
            question=question,
        )
        # under a learned code two events of one meaning share a key: a record is a moment
        # told again only where it holds what the moment holds
        brain.bound.by_content = brain.learned_code is not None
    return brain


_VOICE = "voice"  # the sense a brain with a voice hears what it says under


def _bound_senses(declared: dict[str, Any] | None, records: Any, voice: Any, code: Any,
                  learned_code: Any, question: Any = None) -> dict[str, Any]:
    """The declared senses of a brain with records of bound moments (``bound``) and a voice:
    with ``voice=sense`` a sense ``voice`` of that sense's layout after the declared ones.
    Refused by name: records without named senses or without a code (``learned_code`` or
    ``code``), a voice without records, a voice that names no declared sense, a declared
    sense named ``voice``, and a ``question`` without a voice or that names no declared sense
    of one field."""
    if declared is None:
        raise ValueError(
            "bound= keeps records of what named senses hold together: compose the brain with "
            "senses={...} and learned_code=units (or code=units)"
        )
    if question is not None and (voice is None or not isinstance(question, str)
                                 or question not in declared
                                 or isinstance(declared[question], Mapping)):
        raise ValueError(
            "question names the declared sense of one field that holds what a brain with a "
            "voice is asked: compose it with voice= too, such as question=\"asked\" with "
            "voice=\"ear\" and bound=4096"
        )
    if records is None:
        raise ValueError(
            "voice= says what the brain's records hold: compose it with bound=records too, "
            "such as bound=4096"
        )
    if isinstance(records, bool) or not isinstance(records, (int, np.integer)) or records < 1:
        raise ValueError(
            "bound is how many records the brain keeps: pass a positive integer, such as "
            "bound=4096"
        )
    if code is None and not _learned_code_units(learned_code):
        raise ValueError(
            "bound records key on the brain's code where the senses meet: compose the brain "
            "with learned_code=units (the code it learns) or code=units (a fixed code)"
        )
    if _VOICE in declared:
        raise ValueError(f"a brain with bound records hears what it says as {_VOICE!r}: "
                         "name the declared sense otherwise")
    if voice is None:
        return declared
    if not isinstance(voice, str) or voice not in declared:
        raise ValueError(
            "voice names the declared sense whose format the brain speaks in: one of "
            + ", ".join(repr(name) for name in declared)
        )
    if isinstance(declared[voice], Mapping):
        raise ValueError(
            f"voice speaks in the format of a sense of one field, and {voice!r} has fields: "
            f"declare it by its width, such as senses={{{voice!r}: 640}}"
        )
    return {**declared, _VOICE: declared[voice]}


def _compose_trained(
    cls: type[Brain], inputs: Any, actions: int, trained: list[Any], *,
    connectome: Connectome | None, options: dict[str, Any], seed: int, **layout: Any,
) -> Brain:
    """``Brain.compose(..., trained=[module, ...])``: the composed layout with every module's
    regions beside it as ``name/region``, the modules' inputs after the brain's own in the
    observation, one-way synapses from what a module publishes to the first module region, and
    the modules grafted in, held."""
    from .modules import Module

    if connectome is not None:
        raise ValueError("trained modules join a composed layout: graft them into an anatomy "
                         "of your own with graft(module)")
    for name in ("code", "learned_code", "learned_fields", "tied"):
        if layout.get(name):
            raise ValueError(f"trained modules take a vector brain without {name} in this version")
    if isinstance(inputs, bool) or not isinstance(inputs, (int, np.integer)) or layout.get("ports"):
        raise ValueError("trained modules take a vector brain in this version: inputs is a count")
    if inputs < 1:
        raise ValueError("a brain around a module holds one input of its own or more")
    if not trained or any(not isinstance(m, Module) for m in trained):
        raise ValueError("trained is a list of trained modules (cadence.load_module of a file "
                         "save_module wrote), maps of things (cadence.space.map.Map) and names "
                         "of modules the library ships (cadence.modules.names)")
    held = [m.name for m in trained]
    if len(set(held)) != len(held):
        raise ValueError("two trained modules share one name")
    options = dict(options)
    if "recall" not in options:
        options["recall"] = True  # the memory a new brain holds
    if options["recall"] is True and not options.get("recall_founder", False):
        options.setdefault("history_decays", _COMPOSED_SETTINGS["history_decays"])
    total = int(inputs) + sum(m.width for m in trained)
    shape = {k: v for k, v in layout.items() if k not in ("teaching", "attention")}
    genome = Genome.composed(total, actions, seed=seed, **shape, **options)
    first = next(p.post for p in genome.projections if p.pre == "sensory")
    scale = next(p.scale for p in genome.projections if p.pre == "sensory")
    regions = [Region("sensory", int(inputs)) if r.name == "sensory" else r
               for r in genome.regions]
    projections = list(genome.projections)
    donors = [m.brain() for m in trained]
    for module, donor in zip(trained, donors, strict=True):
        if module.name in {r.name for r in regions}:
            raise ValueError(f"a region of this brain is named {module.name!r} as the module is")
        regions.append(Region(module.name, circuit=donor.connectome))
        projections.extend(Projection(f"{module.name}/{region}", first, scale=scale,
                                      reciprocal=False) for region in module.published)
    anatomy = develop(Genome(tuple(regions), tuple(projections), label=genome.label), seed=seed)
    populations = anatomy.populations
    sensory = list(populations["sensory"])
    for module in trained:
        for region in module.inputs:
            sensory.extend(populations[f"{module.name}/{region}"])
    anatomy = anatomy.with_populations(sensory=sensory)
    # the anatomy holds the layout the caller named (modules, observers, lateral, scales)
    brain = cls.compose(total, actions, connectome=anatomy, seed=seed, slots=layout["slots"],
                        teaching=layout["teaching"], attention=layout["attention"], **options)
    for module, donor in zip(trained, donors, strict=True):
        brain = brain.graft(donor, into=module.name, freeze=True)
    return brain


def _graft(
    host: Brain,
    donor: Brain,
    regions: Sequence[str] | Mapping[str, str] | None,
    into: str | None,
    joints: str,
    freeze: bool,
) -> Brain:
    """``host`` with the trained regions of ``donor`` (``Brain.graft``); both are unchanged."""
    import tempfile

    from .checkpoint import _write

    if not isinstance(donor, Brain):
        raise TypeError("graft takes a Brain to graft from")
    if not isinstance(freeze, bool):
        raise ValueError("freeze must be boolean")
    if joints not in ("zero", "kept"):
        raise ValueError("joints is 'zero' or 'kept'")
    source, target = _graft_pairs(donor.connectome, host.connectome, regions, into)
    if _rated_by_hand(host) or _rated_by_hand(donor):
        raise ValueError(
            "graft takes brains without tied synapses or rates set by hand: set the rates on the "
            "grafted brain"
        )
    for brain, index, whose in ((donor, source, "the donor's"), (host, target, "this brain's")):
        code = brain.connectome.populations.get("code", ()) if brain.learned_code else ()
        if np.isin(index, code).any():
            raise ValueError(
                f"{whose} learned code lives in its tables as well as its synapses; graft takes "
                "no learned code region"
            )
    # a joint onto a learned code would change it outside its tables
    untouchable = host.connectome.populations.get("code", ()) if host.learned_code else ()
    graph = host.brain
    device = None if graph._torch is None else str(graph._torch.device)
    with tempfile.TemporaryDirectory(prefix="cadence-graft-") as folder:
        root = Path(folder)
        _saved_afresh(host, root / "host.npz")  # the grafted brain starts its streams afresh
        donor.save(root / "donor.npz", compressed=False)
        with (
            np.load(root / "host.npz", allow_pickle=False) as mine,
            np.load(root / "donor.npz", allow_pickle=False) as theirs,
        ):
            data = _grafted_checkpoint(
                {name: mine[name] for name in mine.files},
                {name: theirs[name] for name in theirs.files},
                source,
                target,
                joints,
                freeze,
                np.asarray(untouchable, dtype=np.int64),
                held=host.returns,
            )
        _write(data, root / "grafted.npz", compressed=False)
        return type(host).load(
            root / "grafted.npz", backend=graph.backend, device=device, precision=graph.precision
        )


def _graft_pairs(
    donor: Connectome,
    host: Connectome,
    regions: Sequence[str] | Mapping[str, str] | None,
    into: str | None,
) -> tuple[np.ndarray, np.ndarray]:
    """The grafted neurons: each donor neuron and the neuron of this brain it becomes."""
    if (regions is None) == (into is None):
        raise ValueError("graft takes the donor's regions, or into= for the whole donor")
    if into is not None:
        if into not in host.populations:
            raise ValueError(f"this brain has no population {into!r}")
        members = np.asarray(host.populations[into], dtype=np.int64)
        if len(members) != donor.n:
            raise ValueError(
                f"population {into!r} holds {len(members)} neurons; the donor has {donor.n}"
            )
        return np.arange(donor.n, dtype=np.int64), members
    if regions is None or isinstance(regions, (str, bytes)):
        raise ValueError("regions must list population names or map them, not be one name")
    pairs = dict(regions) if isinstance(regions, Mapping) else {name: name for name in regions}
    if not pairs:
        raise ValueError("graft needs at least one region")
    where = np.full(donor.n, -1, dtype=np.int64)
    for theirs, mine in pairs.items():
        if not isinstance(theirs, str) or not isinstance(mine, str):
            raise ValueError("regions are population names")
        if theirs not in donor.populations:
            raise ValueError(f"the donor has no population {theirs!r}")
        if mine not in host.populations:
            raise ValueError(f"this brain has no population {mine!r}")
        source = np.asarray(donor.populations[theirs], dtype=np.int64)
        target = np.asarray(host.populations[mine], dtype=np.int64)
        if len(source) != len(target):
            raise ValueError(
                f"the donor's {theirs!r} holds {len(source)} neurons and this brain's {mine!r} "
                f"{len(target)}"
            )
        if ((where[source] >= 0) & (where[source] != target)).any():
            raise ValueError("the grafted regions overlap differently in the two brains")
        where[source] = target
    source = np.flatnonzero(where >= 0)
    target = where[source]
    if len(np.unique(target)) != len(target):
        raise ValueError("two donor neurons would graft onto one neuron of this brain")
    return source, target


def _grafted_checkpoint(
    host: Mapping[str, np.ndarray],
    donor: Mapping[str, np.ndarray],
    source: np.ndarray,
    target: np.ndarray,
    joints: str,
    freeze: bool,
    untouchable: np.ndarray,
    held: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """The checkpoint of the grafted brain: ``host`` carrying the donor's neurons ``source`` on
    its neurons ``target`` and the donor's synapses among them (both saved by ``Brain.save``);
    no joint may land on the neurons ``untouchable``. ``held`` marks this brain's held returns,
    which keep their weights where the donor has none."""
    import json

    from .receipts import canonical_json

    meta_host, meta_donor = json.loads(str(host["meta"])), json.loads(str(donor["meta"]))
    if meta_host["neuron_model"] != meta_donor["neuron_model"]:
        raise ValueError("the donor's neuron model differs from this brain's")
    if meta_host.get("apical") != meta_donor.get("apical"):
        raise ValueError("the donor's apical compartment differs from this brain's")
    for checkpoint in (host, donor):
        if checkpoint["tie_groups"].size:
            raise ValueError(
                "graft takes brains without tied synapses or rates set by hand: set the rates on "
                "the grafted brain"
            )
    n = int(meta_host["n"])
    where = np.full(int(meta_donor["n"]), -1, dtype=np.int64)
    where[source] = target
    pre = np.asarray(donor["pre"], dtype=np.int64)
    post = np.asarray(donor["post"], dtype=np.int64)
    inner = (where[pre] >= 0) & (where[post] >= 0)
    if not inner.any():
        raise ValueError(
            "the grafted regions share no synapse, so nothing the donor learned would carry: "
            "graft the regions they connect to as well"
        )
    key = np.asarray(host["post"], dtype=np.int64) * n + np.asarray(host["pre"], dtype=np.int64)
    wanted = where[post[inner]] * n + where[pre[inner]]
    at = np.searchsorted(key, wanted)
    if (at >= len(key)).any() or not np.array_equal(key[np.minimum(at, len(key) - 1)], wanted):
        raise ValueError(
            "the donor has a synapse among the grafted neurons that this brain lacks: wire the "
            "grafted regions as the donor wires them"
        )
    copied = np.zeros(len(key), dtype=bool)
    copied[at] = True
    host_pre = np.asarray(host["pre"], dtype=np.int64)
    host_post = np.asarray(host["post"], dtype=np.int64)
    if meta_host["reciprocal"]:  # a synapse and its reverse share one efficacy here
        reverse = host_pre[at] * n + host_post[at]
        partner = np.minimum(np.searchsorted(key, reverse), len(key) - 1)
        if ((key[partner] == reverse) & ~copied[partner]).any():
            raise ValueError(
                "a one-way synapse of the donor would land on half of a reciprocal pair of this "
                "brain: graft regions that the two brains wire alike"
            )
    if "apical_synapses" in host and not np.array_equal(
        np.asarray(host["apical_synapses"])[at], np.asarray(donor["apical_synapses"])[inner]
    ):
        raise ValueError(
            "the grafted synapses' apical roles differ in the two brains: graft the regions in "
            "the order the donor stacks them"
        )
    # what the grafted neurons usually do is not known yet: each neuron's usual activity is counted
    # afresh, as after ``grow``, and the critic's constant keeps what a usual moment is worth
    data = {k: v for k, v in host.items() if k not in ("actor/usual", "actor/usual_outcome")}
    life = json.loads(str(host["brain"]))
    if life.pop("usual_count", None) is not None:
        data["brain"] = np.array(canonical_json(life))
    # the donor's contact counts, efficacies and plasticity masks, so a grafted synapse drives
    # its neuron as it did in the donor; this brain's signs, the construction its efficacies
    # started from; an optimizer
    # history afresh, as a new synapse's: the donor's moments belong to the donor's count of
    # lessons
    for name in ("count", "efficacy", "plastic_synapses"):
        values = np.array(host[name])
        values[at] = donor[name][inner]
        data[name] = values
    for name in ("bias", "log_gain", "plastic_neurons"):
        values = np.array(host[name])
        values[target] = donor[name][source]
        data[name] = values
    for name in ("velocity", "second_moment"):
        data[name] = np.array(host[name])
        data[name][at] = 0.0
    for name in ("velocity_bias", "second_moment_bias"):
        data[name] = np.array(host[name])
        data[name][target] = 0.0
    grafted = np.zeros(n, dtype=bool)
    grafted[target] = True
    joint = grafted[host_pre] ^ grafted[host_post]
    if (joint & np.isin(host_post, untouchable)).any():
        raise ValueError(
            "this brain's learned code lives in its tables as well as its synapses; a graft "
            "whose joints land on its code region is refused"
        )
    # wiring of this brain among the grafted neurons that the donor lacks is not the donor's:
    # it starts at zero; a joint starts at zero, or keeps this brain's weight
    silent = (grafted[host_pre] & grafted[host_post] & ~copied) | (joint & (joints == "zero"))
    if held is not None:
        # a held return learns nothing: one set to zero here would stay zero, so this brain's
        # returns keep their centred weights where the donor brings none
        silent &= ~(np.asarray(held, dtype=bool) & ~copied)
    for name in ("efficacy", "velocity", "second_moment"):
        data[name][silent] = 0.0
    if freeze:
        data["plastic_synapses"][at] = False
        data["plastic_neurons"][target] = False
    return data

