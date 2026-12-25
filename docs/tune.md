# Tune and read a living brain

`describe()` says what a brain is: its layout, its genes, its memories and whether an action
awaits its outcome. `retune(...)` changes named settings within the same life.
`last_settlement`, `last_arousal` and `last_learning` report the latest moment's work. The
arousal law that decides when a `live` brain learns is in
[routine and repair](life.md#routine-and-repair-live).

`Brain.compose` builds a whole brain; [the default brain](modules.md#the-default-brain) lists
what it holds. Every setting has a name, and a brain says what it is and what its last moment did:

```python
import cadence as cd
import numpy as np
from cadence import Brain

brain = Brain.compose(inputs=4, actions=2, arousal=True, temperature=0.1)  # a setting by name
observation = np.array([[1.0, 0.0, 0.0, 0.0]])
action = brain.live(observation)
assert brain.describe()["genes"]["temperature"] == 0.1                    # what the brain is
brain.retune(temperature=0.2)
assert brain.describe()["genes"]["temperature"] == 0.2
assert brain.last_settlement["qualified"]                                  # what the last moment did
```

`live` takes one stream's observation of shape `(1, inputs)` and returns one action index
([a continuing life](life.md) covers `live`, `step` and saving).

## What to use

| You want | Use | Section |
| --- | --- | --- |
| To know what a brain is | `describe()`: its layout, its genes, its memories, the pending outcome | [defaults](#defaults-and-expert-overrides) |
| To know what the last moment did and cost | `last_settlement`, `last_arousal`, `last_learning` | [the API](api.md#attributes) |
| Another value from a brain's first moment | the setting's name at `compose` | [defaults](#defaults-and-expert-overrides) |
| Another value in a life under way | `retune(...)` | [retune the same life](#retune-the-same-life) |
| A new part on a trained brain | `grow(...)`, `graft(...)` | [grow and combine brains](grow.md) |
| An action with parts (kind, pitch, octave) | `slots=(3, 2, ...)` | [motor competition](#operating-point-and-motor-competition) |
| The next `k` actions settled together | `actions=k * menu, slots=k` | [a planning window](#a-planning-window) |
| Vector senses and several motors, a brain in a body | one motor slot per motor, `live` and `retune` across stages | [motor competition](#operating-point-and-motor-competition), [retune the same life](#retune-the-same-life) |
| Pixels and a teacher | image `inputs`, teaching through `step` | [wide inputs](senses.md#image-inputs) |
| Features of features | several `modules`, `apical`, `teaching="deep"` | [deep brains](#deep-brains) |
| Modules of several hundred neurons | a new brain's rates follow its width; surprise lessons with `learning_surprise_share=True` | [wide brains](#wide-brains) |
| To time a body's own moments | `act` and `learn` | [one experience step by hand](#one-experience-step-by-hand) |
| To draw what a brain does | `record_settlements` | [the brain in a browser page](#the-brain-in-a-browser-page) |
| Which memory to use | the table of the memory guide | [memory](memory.md#which-memory-should-i-use) |
| Fewer sweeps, stricter lessons, another teaching step | the settle and learning settings | [which settle and learning options](#which-settle-and-learning-options) |

## Which settle and learning options?

Every answer is a settle, and every lesson is three. These settings trade speed, strictness and
step size. The defaults of a new brain suit most work; change one at a time and compare.

| You want | Setting | In a new brain | What changes |
| --- | --- | --- | --- |
| Fewer neuron updates per answer, the same equations | `learning_fast_settle=True` | on (off with `recall=False`) | rows stop apart and the activation vectorizes; other bits than the ordinary solve ([settling](settling.md#settling-and-equilibrium)) |
| The ordinary solve | `learning_fast_settle=False` | | every row runs to the slowest row's check |
| The work around each solve compiled, the same equations | `learning_compiled_moment=True` | off | a greedy act in one compiled call on the CPU, a lesson's judgment in one and its phases in one more; other bits than the ordinary path ([the compiled moment](#the-compiled-moment-opt-in)) |
| Fewer sweeps, looser answers | `learning_tolerance=0.01` | `0.003` | about a fifth fewer sweeps per act ([what a moment costs](#what-a-moment-costs)) |
| Lessons refused unless every phase satisfies the equations | `learning_qualified=True, learning_nudged_steps=1024` | off | stricter and slower lessons ([qualified teaching](settling.md#qualified-teaching-budgets)) |
| Larger or smaller lesson steps | `teaching="founder"`, `"normalized"` or `"deep"` | `"deep"` (`"founder"` with `recall=False`) | the size and form of each lesson's step ([which teaching point](teach.md#which-teaching-point)) |
| Lessons only on rows answered wrong | `learning_surprise=True` | on (off with `recall=False`) | right rows are skipped ([surprise lessons](teach.md#lessons-only-where-the-answer-differs)) |
| A surprise lesson's step in proportion to its wrong rows | `learning_surprise_share=True` | off | steadier wide brains ([in proportion](teach.md#in-proportion-to-the-surprise)) |
| Lessons of many motor slots that pull only the slots answered wrong | `learning_surprise_slots=True` | off | the slots a row had right are left open ([by slot](teach.md#lessons-only-where-the-answer-differs)) |
| Earlier lessons replayed beside new ones | `learning_rehearsal=1.0` | off | types taught in sequence are kept ([rehearsal](teach.md#teach-several-types-in-sequence-rehearsal)) |
| A sharper or softer choice | `temperature` | `0.2` | both the sampled policy and the lesson's softmax |

```python
fast = Brain.compose(4, 2, seed=0)                                   # the fast solve, by default
assert fast.describe()["genes"]["learning_fast_settle"] is True
ordinary = Brain.compose(4, 2, seed=0, learning_fast_settle=False)   # the ordinary solve
looser = Brain.compose(4, 2, seed=0, learning_tolerance=0.01)        # fewer sweeps per answer
strict = Brain.compose(4, 2, seed=0, learning_qualified=True, learning_nudged_steps=1024)
ordinary.retune(learning_fast_settle=True, temperature=0.1)          # these change in a life
```

## Brain

The composed graph, in the order its regions are developed:

| Region | Neurons | Wiring | Home |
| --- | --- | --- | --- |
| `sensory`, or `visual` for an image | `inputs` (with `senses=` their sum, and after them the read of a map in `trained=`), the `code=units` code, or the visual cortex | Projects to the first module (to `code` with a learned code); initial scale `scales["sensory"]` | [image inputs](senses.md#image-inputs) |
| `code` | `learned_code` units | With `learned_code=units`: the dictionary from `sensory`, lateral inhibition through its Gram matrix, the predictor from `prefrontal`; projects to the first module at `scales["sensory"]` | [the learned code](senses.md#the-learned-code) |
| `module_0` ... | `modules[:-1]` | A chain of reciprocal projections | this page |
| `association` | `modules[-1]` | Reciprocal with `motor` | this page |
| `prefrontal` | one per association neuron | The working trace of the settled association, held at `working_memory_amplitude` 3.0, read through a plastic projection of initial scale `scales["trace"]` 1.2 | [memory](memory.md#working-trace) |
| `motor` | `actions`, in `slots` | Lateral inhibition within a slot | [motor competition](#operating-point-and-motor-competition) |
| `observer_0` ... | `observers` | Reciprocal with every module, `motor` and earlier observers | below |
| `efference` | `actions` | With `efference_amplitude` above 0 | [memory](memory.md#efference-copy) |
| `history` | sensory width per decay | With a nonempty `history_decays` | [memory](memory.md#heard-history) |
| `recall`, `next` | observation-code width | With `recall=True`; `next` unless `recall_next=False` | [recall memory](memory.md#the-recall-memory-in-full) |
| `recall_action`, `next_action` | `actions` each | With `recall_action=True`, one per read port region; synapses into the association start at zero | [its own actions](memory.md#its-own-actions-in-the-slots-opt-in) |
| `recall_when`, `recall_1_when` ... | 2 each, 4 with `recall_anchor` | With `recall_when=True`, one per head; synapses into the association start at zero | [when a read item happened](memory.md#when-a-read-item-happened-opt-in) |

The hippocampus is a `SynapticMemory` from the observation code to the motor drive; with
`memory_choice=True` it is the
[episodic memory](memory.md#episodic-memory-what-happened-in-this-situation-before), and with
`episodic=False` it is absent. The default `modules=(64,)` is one region settling recurrently
with the others; in `modules=(16, 8)` the last entry is the association region and sets the
working trace's width. An action is issued only from a state, observers included, that meets
the full-equation tolerance ([qualification and refusal](life.md#qualification-and-refusal)).

```python
recursive = Brain.compose(
    inputs=4, actions=2, modules=(16, 8), observers=(8, 4), seed=7, arousal=True,
)
assert recursive.live(observation).shape == (1,)
```

Observers are experimental ([what is measured so far](life.md#add-optional-observers)). They
contribute to the same solve that produces the action. A
[wiring test](../tests/test_observers_compat.py) uses planted weights and paired interventions to
show that an observer's reciprocal loop can change the settled motor choice on the same cue and
recall read. The [confidence chamber](../benchmarks/system2/README.md) tests a learned policy
using a specialized observer. The observer reads System 1 and the memory's own read match
(`recall_sense`), feeds a second motor slot and is taught whether the first slot answered
correctly. It improved abstention over controls that lacked the sense, and a fixed threshold
given the same match scored .684 against the observer's .686. Two of three ablation gates missed,
and the reward-only runs did not learn selective abstention. The chamber sets the observer's
returns into the processing regions and the first slot to zero and freezes them
(`learner.plastic_synapses`) after construction.

### Tied projections (opt-in)

Some observations hold the same kind of thing in several places: three positions of a board,
four slots that each hold one word, the rows of a pooled image. A brain that reads each place
through synapses of its own learns each place apart, and a place the lessons seldom fill is
read from synapses that few lessons taught. `tied` gives the places one set of synapses:

```python
import numpy as np
from cadence import Brain

# twelve inputs: three places of four values each, read through one set of 4 by 64 synapses
shared = Brain.compose(inputs=12, actions=3, seed=0, recall=False,
                       tied={("sensory", "association"): (3, 1)})
plain = Brain.compose(inputs=12, actions=3, seed=0, recall=False)
print(plain.parameters() - shared.parameters())    # 512: two of the three copies of 256
print(shared.describe()["layout"]["tied"])
rng = np.random.default_rng(0)
shared.lesson(rng.random((4, 12)), rng.integers(3, size=4))
read = shared.brain.dense()[np.ix_(shared.sensory_index, shared.association_index)]
assert np.array_equal(read[:4], read[4:8]) and np.array_equal(read[:4], read[8:])
```

`tied` maps a projection of the layout, named by its two regions as in the table above, to
`(blocks of pre, blocks of post)`. Each region is cut into that many equal blocks in neuron
order:

| Blocks | What shares one set of synapses |
| --- | --- |
| `(k, 1)` | every block of `pre` onto the whole of `post`: `post` reads each block alike |
| `(1, k)` | the whole of `pre` onto every block of `post`: each block is written alike |
| `(k, k)` | block i of `pre` onto block i of `post`, with no synapse between two different blocks |

What a tie holds:

- **One efficacy per tied synapse.** Its copies start equal and stay equal to the bit through
  every lesson and reward, a checkpoint, `grow` and each backend (`cpu`, `torch`, `mlx`).
- **The mean step.** A lesson or a reward steps a tied synapse by the mean of the steps its
  copies would take untied: each copy's own step, from its own contrast and its own optimizer
  history, then the mean over the copies, as `Learner(tie_groups=...)` steps a group
  ([the learning rule](settling.md#learning-the-freenudged-rule)). A place no lesson fills
  moves with the places the lessons fill. A reciprocal projection's reverse synapses join the
  group of their forward partners.
- **Counted once.** `parameters()` counts a tied synapse once, and `describe()` lists the tie
  under `layout["tied"]`. A sweep of the settle sums over every copy, so its
  multiply-accumulates are the untied brain's.
- **The same draws.** Development draws a tied projection as the untied one of that seed and
  repeats its first block, so every other projection starts as it does beside the untied one.
- **Synapses, and no bias.** Each neuron of a block keeps a bias of its own.

Limits: a tied brain's updates take the general path (the [compiled moment](#the-compiled-moment-opt-in)
and the update that stays on the MLX device hand the step to the host). `Lives` and `graft`
refuse a tied brain, `grow` adds no neurons to a region a tie cuts into blocks, and a learned
code's own projections and the sensory region of `learned_fields` with `ports` take no tie.
Unset, the brain is the brain without the option, to the bit. An anatomy of your own declares
the tie on its projection ([tied projections in a genome](anatomy.md#tied-projections)).

One reading: an image brain's pooled fields lie in three rows, and a read tied across them
answers objects in a band of places no lesson showed at .977 against .947, at half the
parameters ([learned receptive fields](senses.md#learned-receptive-fields)).

## Defaults and expert overrides

Set only the values you intend to change; the rest keep their composed founders, which are the
control for any change you measure.

```python
tuned = Brain.compose(
    inputs=4, actions=2, arousal=True,
    scales={"sensory": 2.0}, temperature=0.1, arousal_youth=30,
)
settings = tuned.describe()
assert settings["genes"]["temperature"] == 0.1
assert settings["layout"]["composition"]["sensory_scale"] == 2.0
```

`describe()` returns JSON-safe sections: `layout` (the regions; `code`, what the memories
key on; `composition`, the construction choices, not current weights; `projection_rates` where
the brain steps some synapses at other rates), `genes` (every setting by the name `compose` and
`retune` take, `teaching` among them; a brain that holds [a constant](#defaults-and-expert-overrides) at
another value, from an expert configuration, an older version, `recall_founder=True` or `attention=True`, states it by its old name), `memories` (each member of `brain.memories` with its
settings and counts), `pending` (whether an issued action owns the next outcome) and
`placement` (where the brain runs and why), which a brain placed on the CPU by name leaves out. For an expert `LearnerConfig` outside the named teaching points,
`genes["teaching"]` is `"custom"` and `genes["learning"]` gives its effective `eta`, `eta_bias`,
`normalize` and `normalize_floor`.

Every setting a new brain takes, with its value there (generated by
`tools/settings_table.py` and checked by `tests/test_settings_table.py`):

<!-- settings-table:begin -->
| Setting | In a new brain | Changed at | Guide |
| --- | --- | --- | --- |
| `actions` | the count of motor neurons | construction | [start here](start.md#1-a-brain-has-senses-and-actions) |
| `inputs` | a width, or an image shape `(height, width)` | construction | [start here](start.md#1-a-brain-has-senses-and-actions) |
| `senses` | unset (`{name: width}` declares senses by name, in place of `inputs`) | construction | [start here](start.md#1-a-brain-has-senses-and-actions) |
| `seed` | `0` | construction | [start here](start.md#1-a-brain-has-senses-and-actions) |
| `lateral` | unset, which is `0.0`: no lateral synapses | construction | [motor competition](#operating-point-and-motor-competition) |
| `slots` | `1` | construction | [motor competition](#operating-point-and-motor-competition) |
| `connectome` | unset: the composed layout | construction | [the brain's layout](#brain) |
| `apical`, `modules`, `observers`, `returns`, `scales` | `0.0`; `(64,)`; `()`; `0.0`; unset | construction | [the brain's layout](#brain) |
| `tied` | unset | construction | [the brain's layout](#brain) |
| `features`, `field`, `fields_motor`, `learned_fields`, `ports` | `8`; `3`; `0.0`; unset; `0` | construction | [image inputs](senses.md#image-inputs) |
| `code` | unset: the observation itself | construction | [codes](senses.md#the-observation-code) |
| `cortex_reads` | `"code"`: with `code=units` the cortex reads the code (`"both"` adds the senses beside it, `"observation"` reads them in its place) | construction | [codes](senses.md#the-observation-code) |
| `attention`, `learned_code`, `learned_code_fields` | `False`; unset; unset | construction | [codes](senses.md#the-observation-code) |
| `trained` | unset (module names, module files or a map) | construction | [modules](modules.md#modules-parts-that-arrive-as-files) |
| `learning` | the composed learner (a `LearnerConfig` replaces it whole) | retune | [teaching](teach.md#choosing-rates-and-steps) |
| `teaching` | `"deep"` (`"founder"` with `recall=False`) | retune | [teaching](teach.md#choosing-rates-and-steps) |
| `learning_compiled_moment`, `learning_credit_calibration`, `learning_credit_transport`, `learning_credit_window`, `learning_damping` | `False`; `0`; `0.0`; `0`; `3` | retune | [teaching](teach.md#choosing-rates-and-steps) |
| `learning_drive_budget`, `learning_fast_settle`, `learning_free_steps`, `learning_nudged_steps`, `learning_qualified` | `0.0`; `True`; `1024`; `32`; `False` | retune | [teaching](teach.md#choosing-rates-and-steps) |
| `learning_rehearsal`, `learning_surprise`, `learning_surprise_share`, `learning_surprise_slots`, `learning_tolerance` | `0.0`; `True`; `False`; `False`; `0.003` | retune | [teaching](teach.md#choosing-rates-and-steps) |
| `temperature` | `0.2` | retune | [teaching](teach.md#choosing-rates-and-steps) |
| `reward` | the composed actor (an `ActorCriticConfig` replaces it whole) | retune | [reward](reward.md#settings) |
| `actor_consolidation`, `actor_entropy`, `actor_eta`, `actor_eta_bias`, `actor_eta_critic` | `0.0`; `0.0`; `0.1`; `0.01`; `0.3` | retune | [reward](reward.md#settings) |
| `actor_gamma`, `actor_hold`, `actor_keep`, `actor_lam` | `0.9`; unset; `0.0`; `0.8` | retune | [reward](reward.md#settings) |
| `arousal` | off (`True` is the founders, a mapping patches them) | construction | [routine and repair](life.md#routine-and-repair-live) |
| `arousal_heat`, `arousal_need`, `arousal_threshold`, `arousal_youth` | `2.0`; `0.0`; `0.2`; `100` | retune | [routine and repair](life.md#routine-and-repair-live) |
| `maturity` | `False` | construction | [maturity](reward.md#maturity-opt-in) |
| `maturity_recovery`, `maturity_scale` | `200000.0`; `10.0` | retune | [maturity](reward.md#maturity-opt-in) |
| `surprise` | off (`True` is the founders, a mapping names genes) | construction | [surprise](life.md#surprise-and-the-focus-it-draws-opt-in) |
| `carried_gain` | `0.01` | construction | [the working trace](memory.md#working-trace) |
| `working_memory_amplitude`, `working_memory_decay` | `3.0`; `0.0` | retune | [the working trace](memory.md#working-trace) |
| `history_decays` | `(0.0,)`: the moment before (`()` builds none) | construction | [the heard history](memory.md#heard-history) |
| `history_amplitude` | `3.0` | retune | [the heard history](memory.md#heard-history) |
| `efference_amplitude` | `0.0`: none (a positive amplitude at construction adds the copy) | retune | [the efference copy](memory.md#efference-copy) |
| `efference_decay` | `0.2` | retune | [the efference copy](memory.md#efference-copy) |
| `recall` | on up to 4,096 code coordinates (`False` builds none) | construction | [the recall memory](memory.md#recall-settings) |
| `recall_founder` | unset (`True` takes the memory's own founders) | construction | [the recall memory](memory.md#recall-settings) |
| `recall_action`, `recall_anchor`, `recall_capacity`, `recall_cortex_norm`, `recall_gain` | `False`; `True`; `128`; `False`; `0.0` | construction | [the recall memory](memory.md#recall-settings) |
| `recall_gain_after`, `recall_grid`, `recall_heads`, `recall_importance`, `recall_key_norm` | `0`; `(7, 8, 9, 11)`; `1`; `False`; `False` | construction | [the recall memory](memory.md#recall-settings) |
| `recall_next`, `recall_position`, `recall_relative`, `recall_sense`, `recall_slope` | `True`; `32`; `True`; `0`; `0.1` | construction | [the recall memory](memory.md#recall-settings) |
| `recall_strength`, `recall_tokens`, `recall_when`, `recall_window` | `False`; unset; `False`; `1` | construction | [the recall memory](memory.md#recall-settings) |
| `recall_address`, `recall_address_reward`, `recall_again`, `recall_amplitude`, `recall_boundary` | `0.01`; `0.0`; `0.95`; `3.0`; `True` | retune | [the recall memory](memory.md#recall-settings) |
| `recall_consolidation`, `recall_match`, `recall_position_rate`, `recall_position_reward`, `recall_recency` | `0.0`; `0.0`; `0.01`; `4.0`; `0.0` | retune | [the recall memory](memory.md#recall-settings) |
| `recall_temperature` | `0.25` | retune | [the recall memory](memory.md#recall-settings) |
| `episodic` | `True` (`False` builds no associative store) | construction | [the associative and episodic memory](memory.md#associative-store-the-hippocampus) |
| `memory_choice`, `memory_context`, `memory_context_hold`, `memory_extinction`, `memory_fade` | `False`; `0.0`; unset; `0.0`; `0.0` | construction | [the associative and episodic memory](memory.md#associative-store-the-hippocampus) |
| `memory_keep` | `0.0` | construction | [the associative and episodic memory](memory.md#associative-store-the-hippocampus) |
| `consolidation`, `memory_amplitude`, `memory_rate` | `0.05`; `1.0`; `0.2` | retune | [the associative and episodic memory](memory.md#associative-store-the-hippocampus) |
| `message`, `message_boundary`, `message_boundary_holds`, `message_fan_in`, `message_gains` | unset; unset; `False`; `16`; `1` | construction | [the held message](memory.md#held-message) |
| `message_phases`, `message_read`, `message_roles`, `message_winners` | `4`; `False`; `()`; `5` | construction | [the held message](memory.md#held-message) |
| `message_amplitude` | `1.5` | retune | [the held message](memory.md#held-message) |
| `longterm`, `longterm_attention`, `longterm_best`, `longterm_distinct`, `longterm_fade` | unset; unset; `False`; unset; `True` | construction | [long-term records](memory.md#long-term-records) |
| `longterm_heads`, `longterm_match`, `longterm_motor`, `longterm_pairs`, `longterm_rest` | `1`; `0.75`; `0.0`; `0`; `False` | construction | [long-term records](memory.md#long-term-records) |
| `longterm_strength`, `longterm_turn` | `False`; unset | construction | [long-term records](memory.md#long-term-records) |
| `bound` | unset (a count of records, with `senses=` and `learned_code=` or `code=`) | construction | [records of bound moments](memory.md#records-of-bound-moments-opt-in) |
| `question` | unset (a declared sense, with `voice=`) | construction | [records of bound moments](memory.md#records-of-bound-moments-opt-in) |
| `voice` | unset (a declared sense, with `bound=`) | construction | [records of bound moments](memory.md#records-of-bound-moments-opt-in) |
| `backend` | `"auto"`: chosen by size at the first moment | construction | [backends](backends.md#which-backend-should-i-use) |
| `dense_limit` | unset: 2,048, or the blocks' width in a brain with the memory | construction | [backends](backends.md#which-backend-should-i-use) |
| `device`, `precision` | unset; unset | construction | [backends](backends.md#which-backend-should-i-use) |
<!-- settings-table:end -->

**Constants.** What every brain takes at one value is a constant and no setting: its name is refused
with a sentence that gives the value, and `describe()` names one only where a brain holds another.

| Part | Its constants | Moved by |
| --- | --- | --- |
| Learner | the nudge `beta` 0.1, `momentum` 0.9, the efficacies' bound `scale_cap` 8.0, the rehearsal's reservoir of 512 lesson rows | `learning=LearnerConfig(...)` |
| Actor | the dopamine cap 10, eligibility phases of 12 sweeps, the step about the usual activity (`centred`) | `reward=ActorCriticConfig(...)` |
| Arousal | `decay` 0.9, `tolerance` 2.0, `floor` 0.1, `fast` 0.05, `slow` 0.005, `value_surprise` 1.0, `need_scale` 0.1 | `arousal=ArousalConfig(...)` |
| Recall memory | the read among the learned gains (`recall_founder=True` and `attention=True` leave it out); with `recall_gain_after` the next ports' gains from 10; a slot kept whole from a depth of 8; importance worth 6 tellings at most | none |
| Associative and episodic memory | decay 0.9, replay of 8 decisions, demonstration strength 1.0, an episodic separation of 1,024 cells with 24 winners per key | none |
| Held message | its read's drive 3.0, rate 0.01 and temperature 0.25 | none |
| Long-term records | drive 3.0, a record told again from a cosine of .999, a rare unit on in at most 3% of the moments; with `longterm_pairs` 16,384 units, 256 winners and 4,096 candidates | none |
| Projections | `history` and `recall` at scale 1.2 | none |

A configuration replaces its part whole, so an expert who moves one constant of a living brain starts
from the configuration it has:

```python
from dataclasses import replace

tuned.retune(learning=replace(tuned.learner.config, scale_cap=4.0))
assert tuned.describe()["genes"]["learning_scale_cap"] == 4.0
```

A brain that 0.110.1 saved with one of these at another value loads and keeps it.

Override rules:

- Every field of `LearnerConfig`, `ActorCriticConfig` and `ArousalConfig` is a
  `learning_<field>`, `actor_<field>` or `arousal_<field>` name, except the fields a teaching
  point sets (`eta`, `eta_bias`, `normalize`, `normalize_floor`, `normalize_relative`,
  `nudged_fixed`) and the constants above: their names raise `ValueError`, as does a retired
  setting, with a message naming what replaced it ([CHANGELOG](../CHANGELOG.md)).
- `temperature` sets both the teaching softmax and the sampled policy.
- Unknown names and the ambiguous bare `eta` or `eta_bias` raise `TypeError`.
- `arousal=True` uses the founders, a mapping such as `arousal={"heat": 1.0}` patches them, an
  `ArousalConfig` replaces them, and `arousal_*` names need one of the three. Without
  `arousal`, `live` raises `ValueError`.
- A changed actor rate keeps the existing bias rate; `actor_eta_bias=None` derives one tenth of
  the new rate.
- A setting for an absent component, such as `memory_rate` with `episodic=False`, has no
  effect; `describe()` omits it and `retune` refuses it.
- `learning=LearnerConfig(...)`, `reward=ActorCriticConfig(...)` and
  `arousal=ArousalConfig(...)` replace the whole configuration, constants included, and a fresh
  config replaces every founder: `LearnerConfig()` has `eta=0.2`, `momentum=0`, `normalize=0`
  (raw steps), budgets `100/50` and tolerance `1e-4`; `ActorCriticConfig()` has `gamma=0.99`,
  `lam=0.9` and rates `0.5/0.05/0.05`. Use named overrides for a one-field edit.

## Retune the same life

`retune` changes named settings on a living brain, for example from practice to ordinary
interaction:

```python
tuned.retune(
    arousal={"need": 0.0, "heat": 0.0},
    temperature=0.2,
    actor_eta=0.03, actor_eta_bias=0.003,
)
```

It takes the same names, validates the whole request before installing anything, runs no
moment and returns the same brain. Parameters, optimizer history, activity, traces, records,
random state and pending feedback are kept, and new rates apply from the next learned outcome.
It raises `ValueError` for a construction setting and for a missing component (arousal
included). While a sampled action awaits its outcome with the recall memory's address contrast
(a `recall_address_reward` or `recall_position_reward` above zero), it also refuses a change of
`recall_address`, `recall_address_reward`, `recall_position_reward` and, where reward trains the
position maps, `recall_position_rate`: report the outcome first
([recall memory](memory.md#the-recall-memory-in-full)). To add a part
that a construction setting adds (the recall memory or more of its heads, a heard history, an
efference copy, new output slots) to a trained brain, use `grow`, which returns a new brain;
`graft` puts trained regions of another brain into it ([grow and combine brains](grow.md)).

A teaching point (`teaching=`) sets the lesson's steps together, so `retune` refuses one of them by
name (`learning_eta`). To take smaller steps on a trained brain, retune the whole configuration
with the steps changed; every other setting of the lesson stays:

```python
from dataclasses import replace

from cadence import Brain

trained = Brain.compose(inputs=4, actions=2, seed=0)
steps = trained.learner.config
trained.retune(learning=replace(steps, eta=steps.eta / 3, eta_bias=steps.eta_bias / 3))
assert trained.learner.config.eta == steps.eta / 3
assert trained.learner.config.normalize == steps.normalize
```

`retune` resets nothing. `brain.arousal.reset()` resets the arousal level and reward references
and keeps its age and work counters; an adult brain at the founder `need=0` is then roused only
by surprise at its own forecasts ([reset and save](life.md#reset-and-save)).

## Operating point and motor competition

`lateral` is the signed weight between each pair of motor neurons in a slot; the default `0.0`
removes those synapses and keeps the association and motor feedback. A negative weight makes the
actions of a slot compete, but at -0.5 the undamped free solve oscillates from 4 actions on:
acts settle only under the damping fallback, at many times the sweeps, and lessons run out
their budget. The actor's nudged phases then run undamped from such a state, so its reward step
reads an oscillation rather than a settled contrast and can drive the weights to their rails; a
sampled act that settled only under the rescue warns. Choose a competing readout against
`0.0` on development tasks.

`slots` groups the motor neurons into readouts that settle together, one softmax each: a count
of equal groups or one size per group. An action with parts (kind, pitch, octave) is one slot
per part. `act` and `step` return one index per slot, a nonzero `lateral` is wired within a
slot, and `act(temperature=...)` takes one value or one per slot. `save` and `load` carry the
grouping.

```python
chord = Brain.compose(inputs=4, actions=5, slots=(3, 2), seed=3)
chosen = chord.act(observation, temperature=[0.5, 0.1])
assert chosen.shape == (1, 2)
```

### A planning window

A brain that speaks, plays or moves one action per moment also plans one action per moment:
whatever the next action must agree with has to survive in the trace or be read back from
memory. A planning window ([#257](https://github.com/muellerberndt/cadence/issues/257)) settles
the next `k` actions jointly under the meaning the brain holds, emits them and moves on. It is
`slots` with the same menu in every slot: compose with `actions=k * menu, slots=k`. One settle
answers the `k` slots together, so a constraint between two of them (a verb and its agent, a
bracket and its closing) is met inside that settle; a lesson teaches the `k` slots at once with
labels shaped `(batch, k)`; `act`, `step` and `live` return `k` indices. The window advances
when the emitted actions join the next moment's context: the world echoes them (the caller
hears the window back, each action at 1.0 with a turn flag), or the
[efference copy](memory.md#efference-copy) holds the `k` commands issued. What lies beyond the
window is the memories' to carry.

```python
import numpy as np
from cadence import Brain

k, menu = 4, 18
speaker = Brain.compose(inputs=35, actions=k * menu, slots=k, seed=0, efference_amplitude=1.0)
message = np.eye(35)[[20]]                              # a meaning, as the chamber cues one
speaker.lesson(message, np.array([[3, 12, 7, 17]]))     # the four words taught together
window = speaker.act(message, greedy=True)              # (1, 4): four words in one settle
assert window.shape == (1, k)
copied = speaker.efference.trace[0].reshape(k, menu).argmax(axis=1)
assert copied.tolist() == window[0].tolist()            # the window issued, in the copy
```

Each slot has motor neurons and synapses of its own: a position in the window is a coordinate
the brain learns word by word, not a role the same synapses fill at every place, so a window
taught on sentences of up to `k` words says nothing about the words after the `k`th. Weight
sharing across positions is a second form, read only if this one holds. The founder is one slot
and is unchanged. The [grammar chamber](../benchmarks/grammar/README.md#a-planning-window)
reads the window on its sentences at `k` of 1, 3, 4 and 8.

When to use it: the window pays where two actions inside it constrain each other and the trace
alone does not carry the constraint. It is no lookahead. On
[routes with a goal](../benchmarks/grammar/README.md#routes-with-a-goal-does-planning-pay-257),
where the first step must lead to a goal two steps on, a sliding window of three (plan three, take
the first, plan again) chooses the first step no better than word by word (.31 against .33 on
held-out pairs; each says the wrong neighbour as often as the right one), so a plan that must search ahead needs
more than a joint settle.

Every bias starts at zero and is plastic: `brain.brain.bias` holds the learned values, and
loading restores them. To start the processing neurons at a bias of your own, set
`brain.learner.brain = brain.learner.brain.with_parameters(bias=bias)` before the first lesson.
A signed neuron below rest responds to input and contributes to teaching, so the share of
nonpositive emissions is an activity diagnostic (`tests/test_operating_range_function.py`).

Gain, bias and solver steps are distinct levers: gain scales synaptic drive in the whole graph,
a population bias moves selected neurons' operating points, and steps and damping change only
how the equations are solved. Check candidate biases with the
[calibration guide](settling.md#calibrating-the-operating-point), choose on development inputs
and compare against the founders on your own task ([evaluation](evaluate.md)).

## One experience step by hand

`step` learns from the previous outcome and chooses the next action. Use `act` and `learn` when
the body manages that timing:

```python
body = Brain.compose(4, 2, modules=(16, 8), seed=7)
chosen = body.act(observation)
reward = (chosen == 0).astype(float)  # action 0 earns one unit
following = np.array([[0.0, 1.0, 0.0, 0.0]])
body.learn(reward, np.array([False]), following)
next_action = body.act(following)
```

Reward and termination describe the preceding executed action; a demonstration labels the
current observation. Keep batch-row identities fixed until `reset()`. The
[continuing brain example](../examples/continuing_brain.py) runs the full reward, teacher and
checkpoint loop.

## What a moment costs

One thread of the CPU backend with Numba does a moment's work: the memory's read, the free solve,
the choice and the memory's write. A lesson adds a solve that judges the answer, which the act after
a lesson that taught no row reads instead of settling again, and at the rows it teaches two nudged
phases and the update. The kernels compile at their first use under a source version, about 10
seconds on an Apple M4, and load from Numba's cache after that.

A pass of the [grammar chamber](../benchmarks/grammar/README.md) is 4,000 batches of 16 rows, about
50,000 acts and 23,000 lessons. On one core of a Xeon 8488C kept apart from other work:

| Learner | Parameters | Seconds | Multiply-adds | Against the transformer: seconds, multiply-adds |
| --- | ---: | ---: | ---: | ---: |
| The chamber's recipe with `teaching="deep"` | 24,384 | 131 | 1.6e11 | 8.0, 2.8 |
| The same with `learning_fast_settle=True` | 24,384 | 74 | 1.3e11 | 4.5, 2.3 |
| The recipe with `history_decays=(0.5, 0.9)` and no prefrontal region | 24,774 | 162 | 2.2e11 | 10, 3.8 |
| The same with `learning_fast_settle=True` | 24,774 | 73 | 1.6e11 | 4.5, 2.7 |
| The chamber's transformer | 23,490 | 16 | 5.7e10 | 1, 1 |
| The chamber's LSTM | 24,378 | 8 | 5.7e10 | 0.5, 1 |

Two things stand between the brain and these networks at equal compute. The first is arithmetic: a
moment settles, 65 to 90 sweeps between the association and the motor regions, where a network runs
each word once forward and once back, so a pass costs 2.3 to 3.8 times their multiply-adds. The
second is rate: at equal multiply-adds the brain takes 1.7 to 2.9 times the transformer's seconds
and 3.5 to 6 times the LSTM's. In the recipe's pass the free solves take more than half of the time
and the exponential in the activation about a third of that. Under `learning_fast_settle` the solves
take about three tenths and the memory's read a sixth, and most of the rest is Python and NumPy,
many small steps around the kernels that a network's compiled batch does not make. What a pass reads
at these costs is in the [chamber's tables](../benchmarks/grammar/README.md).

### The compiled moment (opt-in)

`learning_compiled_moment=True` does the work around the solve kernels in compiled calls on the
CPU. A greedy act is one call: the moment's drive (the sensory part, the working trace, the heard
history at its gains per block, the memory's read, with the address and every position term through one product of the maps, kept
packed until a lesson replaces one, and the place store's read), the free solve, the choice, the
trace's step and the memory's write. A lesson by surprise judges in one call, the read and the
solve its answer is read from, and where it teaches a row the lesson is one call more, from its
phases to its written efficacies: the free phase, the two nudged phases and their checks, the
contrast, the optimizer's step with the tied and bounded efficacies, the address lesson and the
carried gains' contrast and step; Python stores what the call returns. An act after a lesson that
taught nothing takes the lesson's read and solve and writes its moment in the choice's pass. The
equations are the same and the sums run in another order, so the bits are other ones; off, every
bit is the ordinary path's. A brain with several read heads, a window, the command or when in its
slots, the gains, a learned code or a separator reads through the ordinary path, and a moment the
one call does not take whole runs as the passes it is made of: a solve that needs its rescue, a
sampled act, a lesson of a learner with frozen or tied synapses or per-synapse rates, an update
that is refused.

[`cost.py`](../benchmarks/grammar/cost.py) times a pass of the default brain, the same brain with
the option and the chamber's transformer in one process, batch by batch in turn, on one thread. On
one core of a Xeon 8488C with nothing else running, one founder at a time, in one session, the
default brain without its heard history (`history_decays=()`):

| Founder | Default brain | With `learning_compiled_moment` | Transformer | Against the transformer: default, compiled |
| --- | ---: | ---: | ---: | ---: |
| 0 | 67.6 s | 36.7 s | 16.0 s | 4.2, 2.3 |
| 1 | 70.5 s | 38.5 s | 15.9 s | 4.4, 2.4 |
| 2 | 70.8 s | 39.5 s | 16.2 s | 4.4, 2.4 |

The default brain, with its heard history, in another session on one core of the same processor,
nothing else running, one founder at a time:

| Founder | Default brain | With `learning_compiled_moment` | Share |
| --- | ---: | ---: | ---: |
| 0 | 59.7 s | 32.1 s | .54 |
| 1 | 57.1 s | 31.7 s | .55 |
| 2 | 60.6 s | 33.1 s | .55 |

The option takes .54 to .56 of the default's seconds. The seconds of one machine differ from run
to run and from machine to machine by a tenth and more, the transformer's more than the brain's:
across sessions the default read 4.2 to 5.3 times the transformer, so compare within one run. At
a default of 4.8, .54 to .56 of its seconds is 2.6 to 2.7 times the transformer.

`cost.py --parts` reads one brain's pass by part, each function's seconds less those of the timed
functions inside it, the kernels at the functions that launch them (founder 0 without the heard
history, alone on the core):

| Part | Default brain | Compiled moment |
| --- | ---: | ---: |
| Kernels: the solves; with the option the act's and the judgment's one call (read, solve, choice, write) | 18.0 s | 20.8 s |
| Kernels: the lessons' free and nudged phases and their checks; with the option a taught lesson's one call (phases, checks, contrast, update, address lesson, gains) | 5.3 s | 6.0 s |
| The read, as a pass of its own | 20.8 s | 0.0 s |
| Around the kernels of an act: the solve's layers, the choice and the write, the rest | 12.5 s | 4.2 s |
| Around the kernels of a lesson: the phases, the update, the address lesson, the gains, the rest | 9.3 s | 3.0 s |
| The chamber's own loop | 2.0 s | 1.7 s |
| The pass | 67.9 s | 35.9 s |

The kernels take 26.9 seconds, 1.7 times the transformer's pass. What stands around them takes
7.2 seconds with the option: about 85 microseconds of Python around an act's call and 130 around
a lesson's, which check the public call's arguments, hand the compiled call its arrays and store
what it returns. The kernels and the chamber's loop are .42 of the default's seconds and the
Python around the calls .11, which fewer calls per moment would lower.

| To spend less | Setting | What changes |
| --- | --- | --- |
| The work around the solve | `learning_compiled_moment=True` | An act in one compiled call, a lesson's judgment in one and a taught lesson in one more: .54 to .56 of a chamber pass of the default brain on one Xeon core ([the compiled moment](#the-compiled-moment-opt-in)). Other bits. |
| Sweeps per solve | `learning_fast_settle=True`, a new brain's | Another solve of the same equations, in which rows stop apart and the activation vectorizes: about half of a chamber pass on the Xeon above, and .74 of one on an Apple M4 (229 to 169 CPU seconds, four pairs at the default brain on one thread of a shared machine), whose exponential costs less. `learning_fast_settle=False` names the ordinary solve, with other bits. |
| Sweeps per solve | a larger `learning_tolerance` | At 0.01 in place of 0.003, about a fifth fewer sweeps per act and an eighth of a chamber pass. |
| Slots | a smaller `recall_capacity` | A read grows with the slots a stream holds; a write does not. |
| Address map | `code` at construction | At the speech size `code=1024` takes about a sixth of an act and a quarter of a taught lesson, with 3.6 million parameters in place of 24 million. The memory then addresses the code, so read your own panels. |
| Blocks | `dense_limit` at construction | A brain over the limit settles on the sparse transport in Python, about 30 times slower at the speech size. A brain with the memory takes a limit as wide as its blocks unless it names one. |
| Device | `backend="auto"`, a new brain's, or `backend="mlx"` by name | At the speech size at one stream MLX on the same M4 takes about a third of an act, a tenth of a lesson and an eighth of a `step`, and at 16 a fourteenth of a lesson and of a `step`, at a load of 12 to 25. At the chamber's size at 16 rows one core stays ahead. [The default backend](backends.md#the-default-backend) gives the sizes where a device pays. |

## Larger brains

Deeper and wider brains need settings the founder does not set; each recipe below names the
benchmark that measured it.

### Deep brains

Several processing regions learn features of features only with the
[apical compartment](anatomy.md#the-apical-compartment) and `teaching="deep"`. The recipe of the
[depth benchmark](../benchmarks/depth/README.md):

```python
deep = Brain.compose(
    inputs=48, actions=7, modules=(128, 64, 64, 64), apical=0.25, teaching="deep", seed=0,
)
```

- **What it buys.** On a task that needs two layers of thresholds, one module reads 0.58 of
  held-out rows after 4,000 lessons, two 0.66, three 0.81 and four 0.86, against 0.89 for a
  network of two hidden layers trained by backpropagation.
- **Why the teaching point.** Credit shrinks about fourfold per region below the motor region;
  the projection-relative floor lets each projection step on its own scale, and the fixed
  nudged phases carry the nudge down to the lower regions.
- **Cost.** An apical brain settles at half the founder's step, in fewer sweeps than a flat
  deep brain.
- **Lessons.** A deeper brain acquires more slowly at first; compare depths at matched lessons.
- **Observers.** With `apical` set, an observer's return lands on the same compartment: System 2
  adds at most `apical` times each region's bottom-up drive, enough to bias the settle and never
  enough to take it over.
- **Returns.** The opt-in `returns=1.0` lands one-way synapses from the motor slots on the same
  compartment of every module below the association, centred per slot and never taught, so a
  correction at the motor reaches the first cortex in one hop
  ([one intervention at a time](deep-brains.md#try-one-intervention-at-a-time)).

A deep brain with every memory and attention feature is one call:

```python
full = Brain.compose(
    inputs=16, actions=4, seed=0, arousal=True,
    modules=(64, 32, 32), apical=0.25, teaching="deep",  # three regions that learn in depth
    learned_code=16, attention=True,                     # a learned code, read by attention
    recall_heads=2,                                      # two facts in one settle
    recall_boundary=True,                                # the start of an episode has a slot
    recall_action=True,                                  # the slots keep what it did
    recall_gain=1.0, recall_tokens=range(4),             # observations 0-3 name the 4 actions
    observers=(16,),                                     # optional System 2, experimental
)
assert full.live(np.eye(16)[[3]]).shape == (1,)
```

- `learned_code=16, attention=True`: the recall memory attends over recent moments by a learned
  code of the observations ([single-head attention](memory.md#single-head-learned-code-attention-opt-in)).
- `recall_heads=2`: two heads read with addresses of their own, so one settle can combine two
  remembered facts ([several heads](memory.md#several-heads-opt-in)).
- `recall_boundary=True`: a question about the start of an episode has a slot to read
  ([the episode's boundary](memory.md#episodes-keys-and-windows)).
- `recall_action=True`: every slot keeps the command executed at its moment
  ([its own actions](memory.md#its-own-actions-in-the-slots-opt-in)).
- `recall_gain=1.0, recall_tokens=range(4)`: a learned gain per read port carries a token the read
  delivers to the action of the same token, including tokens never taught as answers
  ([the learned value path](memory.md#the-learned-value-path-opt-in)). Declare only identities the
  task has; without shared tokens leave it out.
- `observers=(16,)`: a System 2 region (experimental) inside the same settle, bounded by the
  compartment.

The recall memory reads into the top region;
[memory on deep brains](../benchmarks/depth/README.md#memory-on-deep-brains) measures what depth
keeps and costs.

### Wide brains

For modules of several hundred neurons and more
([width sweep](../benchmarks/sequence/README.md#the-width-sweep-widthpy)):

- **Surprise lessons.** With `learning_surprise`, set `learning_surprise_share=True` so a lesson's
  step scales with the share of rows it taught
  ([in proportion to the surprise](teach.md#in-proportion-to-the-surprise)); otherwise one wrong
  row takes a whole lesson's step and a wide brain's answers swing.
- **The trace's amplitude.** Beside a recall memory at `teaching="deep"` the founder's 3.0 falls with
  width, and `carried_gain=0.01` or `working_memory_amplitude=0.3` takes most of that back at whole steps
  ([the amplitude beside a read](memory.md#the-amplitude-beside-a-read)).
- **Projection rates and the read map.** A neuron's drive sums over its fan-in, so a projection that grows with the
  width moves that drive further per lesson, and the read's address map, stepped on the association's settled
  activity, moves further as well. A brain composed with the memory takes the answer from its association's width
  `w`, with no setting: above 64 the projection from prefrontal to association and the association-motor pair step at
  `64 / w` (`Learner.synapse_rate`), and `recall_address` is .01 times `64 / w`. At 64 and under every step is whole.
  Every other projection keeps its step: the sensory one, a chain between modules, an observer's and the memory's reads.
  The rate multiplies every step on those synapses, a lesson's and a reward's. A rate of zero holds a synapse and its
  optimizer history, and a neuron whose every inbound synapse steps at zero holds its bias too: zero on every synapse
  into a region, both directions of each pair, freezes the region. A reciprocal pair shares one efficacy and steps by
  the mean of its two directions' steps, so one direction alone at zero takes half its partner's step.

A rate you name wins over its part:

| You name | The read map | The two projections |
| --- | --- | --- |
| Nothing | .01 times `64 / w` | `64 / w` |
| `recall_address=x`, at `compose` or in `retune` | `x` | `64 / w` |
| `teaching="founder"`, `teaching="normalized"` or `learning=LearnerConfig(...)` at `compose` | .01 times `64 / w` | The named steps, whole |
| `brain.learner.synapse_rate = rates` at any time, `None` for whole steps | As it was | `rates` |
| `recall_founder=True` | The founder's .01 | Whole |
| `recall=False` | None | Whole |

```python
wide = Brain.compose(8, 4, modules=(256,), seed=0)
assert wide.recall.address == 0.0025
assert wide.describe()["layout"]["projection_rates"] == {
    "association->motor": 0.25, "motor->association": 0.25, "prefrontal->association": 0.25,
}

whole = Brain.compose(8, 4, modules=(256,), seed=0, recall_address=0.01)
whole.learner.synapse_rate = None
assert "projection_rates" not in whole.describe()["layout"]
```

`describe()` states the steps under `layout["projection_rates"]` and the map under `genes["recall_address"]`. A checkpoint
keeps both, and a brain saved under other rates keeps those. `retune` keeps the steps through a change of teaching point.
The width is fixed at birth, so `grow` keeps these rates: a new slot's synapses with the association take the pair's step,
every other new synapse steps at 1, and a memory grown on a brain without one takes the read map of this width while the
brain keeps its steps. `graft` leaves every synapse at the host's rates, the grafted ones too. `grow` and `graft` refuse
rates set by hand; set those on the new brain.

The grammar chamber, one online pass, twelve lives per row on six fresh founders, each on its own newborn and on one
further seed, the mean with the least life on paths. Whole steps are the same brain with the earlier rates named. Seconds are
one thread of a shared machine. The transformer is scored independently at the brain's parameter count, on the six founders:

| Width | Steps | Clauses | Two distractors | Held-out | Roles | Brackets | Paths | Least paths | Two hops | Three hops | Sweeps per act | Seconds | Multiply-accumulates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | Whole | .98 | .95 | .95 | .97 | .90 | .94 | .72 | .89 | .34 | 78 | 366 | 2.2e12 |
| 128 | At its width | .99 | .99 | .93 | .93 | .89 | .97 | .84 | .94 | .39 | 58 | 306 | 1.7e12 |
| 128 | Transformer, one pass | 1.00 | 1.00 | 1.00 | 1.00 | .56 | .29 | | .07 | .00 | | 32 | 1.4e11 |
| 128 | Transformer, offline | 1.00 | 1.00 | .98 | 1.00 | 1.00 | .94 | | .91 | .00 | | 776 | 3.0e12 |
| 256 | Whole | .95 | .88 | .94 | .93 | .94 | .94 | .67 | .91 | .41 | 78 | 658 | 6.6e12 |
| 256 | At its width | .99 | .96 | .96 | .96 | .82 | .96 | .81 | .94 | .33 | 44 | 462 | 3.7e12 |
| 256 | Transformer, one pass | 1.00 | 1.00 | .99 | .99 | .39 | .36 | | .19 | .00 | | 50 | 3.4e11 |
| 256 | Transformer, offline | 1.00 | 1.00 | .97 | .97 | 1.00 | .87 | | .86 | .00 | | 876 | 7.6e12 |

At its width no life reads paths under .80, against one of twelve at whole steps at each width. Paired, with two standard
errors, no panel moves past them at 128. At 256 clauses rise .04 (±.04) and two distractors .09 (±.10), and brackets fall .12
(±.09): that is the rates' cost. The acts settle in 25 percent fewer sweeps at 128 and 44 percent fewer at 256, and a life
takes 24 and 43 percent fewer multiply-accumulates. This block holds paths at whole steps as well; over 42 development lives at
256 whole steps read paths .84, nine under .80, and the rates .94, three under .80. On that form at 512, six development lives
read clauses .88 and paths .66 at the rates and clauses .90 and paths .56 at whole steps.

These lives took the ordinary solve. With the fast solve, on a further block of six fresh founders, twelve lives per width, a new
brain reads clauses .99 and .99, brackets .89 and .93, paths .96 (least .91) and .97 (least .88), no life under .80, at 128 and 256,
in 111 and 147 seconds a life ([one composition](memory.md#one-composition-for-sequences)).

## The brain in a browser page

The library ships no browser page, environment or body. For an application display,
`record_settlements(callback, label=)` sends every settlement inside the context to the
callback, including those inside learning and imagination, with the potential, activation and
adaptation at every iteration:

```python
records = []
with cd.record_settlements(records.append, label="display"):
    brain.live(observation)
assert records and records[0].label == "display"
```

Recording copies every iteration and costs time, so use it for a display or an audit
([record every settling step](api.md#record-every-settling-step)). The public
[cadence-demos](https://github.com/muellerberndt/cadence-demos) repository holds application
pages that run or draw a brain.
