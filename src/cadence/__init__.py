"""Experimental brains built from local state, memory and repair.

Use ``Brain.compose`` for the default System 1 brain, adding ``observers`` for
experimental System 2 feedback in the same neural graph. ``NeuralGraph`` exposes
lower-level neuronal dynamics. See ``docs/contracts.md`` for the numerical and
learning boundaries.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import checkpoint as checkpoint  # ``cadence.checkpoint`` after ``import cadence``
from . import regions
from .arousal import ArousalConfig
from .brain import Brain as NeuralGraph
from .brain import BrainState, available_backends
from .certificate import certificate, ep_structure, lipschitz_constant, row_mass
from .code import LearnedCode
from .connectome import Connectome
from .generic import Brain
from .genome import Genome, Projection, develop, evolve, genes
from .learning import (
    Learner,
    LearnerConfig,
    LearningPhaseError,
    calibrate_bias,
    layered,
    learning_neuron_model,
    naive_efficacy,
    preflight,
    seam_report,
)
from .lives import Lives
from .longterm import LongTermMemory, LongTermRead
from .memory import SynapticMemory
from .modules import load_file as load_module
from .neuron import NeuronModel
from .plasticity import ActorCritic, ActorCriticConfig
from .receipts import Receipt, canonical_json
from .recording import record_settlements
from .reference import conformance
from .regions import Region
from .stream import FastSynapses, Message, PatternSeparator, Trace
from .tuning import PopulationCode

__all__ = [
    "ArousalConfig",
    "certificate",
    "ep_structure",
    "lipschitz_constant",
    "row_mass",
    "PatternSeparator",
    "PopulationCode",
    "ActorCritic",
    "ActorCriticConfig",
    "Region",
    "Brain",
    "Lives",
    "regions",
    "Projection",
    "Genome",
    "Trace",
    "Message",
    "LearnedCode",
    "FastSynapses",
    "SynapticMemory",
    "LongTermMemory",
    "LongTermRead",
    "NeuronModel",
    "Learner",
    "LearnerConfig",
    "LearningPhaseError",
    "Receipt",
    "record_settlements",
    "NeuralGraph",
    "BrainState",
    "Connectome",
    "available_backends",
    "canonical_json",
    "conformance",
    "develop",
    "evolve",
    "genes",
    "layered",
    "learning_neuron_model",
    "calibrate_bias",
    "naive_efficacy",
    "preflight",
    "seam_report",
    "load_module",
]

# The parts a program seldom builds by hand live in their modules alone: asked for here, each
# name says where it is.
_MOVED = {
    "Adaptation": "neuron",
    "Apical": "brain",
    "Arousal": "arousal",
    "Certificate": "certificate",
    "Efference": "stream",
    "embedded": "learning",
    "EPStructure": "certificate",
    "Equilibrium": "brain",
    "GraphHolder": "learning",
    "History": "stream",
    "load": "checkpoint",
    "Maturity": "plasticity",
    "Nudge": "brain",
    "Recall": "stream",
    "save": "checkpoint",
    "SettlementRecord": "recording",
}

if not TYPE_CHECKING:  # a type checker finds these names unknown here

    def __getattr__(name: str) -> object:
        if name in _MOVED:
            raise AttributeError(
                f"cadence.{name} left the top level in 1.0.0rc1: "
                f"from cadence.{_MOVED[name]} import {name}"
            )
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__version__ = "1.0.0rc1"
