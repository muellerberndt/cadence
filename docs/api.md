# API reference

One entry per public name: signature, defaults, behaviour in a few lines, refusals, and
the guide that explains it. `Brain.compose` is the entry point; pass optional arguments by
keyword.

| Section | Names |
| --- | --- |
| [Brain](#brain-cadence) | `Brain`, its methods (`complete` and `say` among them), attributes and checkpoint formats |
| [Lives](#lives-cadence) | `Lives`: many brains of one anatomy stepped together |
| [Arousal](#arousal-cadencearousal) | `ArousalConfig`, `Arousal` |
| [Surprise and the focus](#surprise-and-the-focus-cadencesurprise) | `Surprise`, `Orienting`, `Focus` |
| [The memories](#the-memories-cadencememories) | `Memories`, `Moment`, `EpisodicRecords` |
| [Records of bound moments](#records-of-bound-moments-cadencebound), [senses for things and sound](#senses-for-things-and-sound-cadencesenses) | `BoundRecords`; `Things`, `Ear` |
| [The learned code](#the-learned-code-cadencecode) | `LearnedCode` |
| [Streams](#streams-cadencestream) | `Trace`, `Efference`, `History`, `Message`, `Recall`, `FastSynapses`, `SynapticMemory`, `PatternSeparator`, `LongTermMemory` |
| [Learning](#learning-cadencelearning), [checkpoints](#checkpoints-cadencecheckpoint), [reward](#the-agent-cadenceplasticity) | `LearnerConfig`, `Learner`, `GraphHolder`, `LearningPhaseError`, graph factories and diagnostics, `save`, `load`, `ActorCritic`, `ActorCriticConfig`, `Maturity` |
| [The graph](#neuralgraph-cadence) | `NeuralGraph`, `BrainState`, `Equilibrium`, `Nudge`, `Connectome`, `NeuronModel`, `Adaptation`, blocks, `Certificate`, the neuron-by-neuron reference |
| [Wiring and instruments](#regions-and-genome-cadenceregions-cadencegenome) | `Region`, `regions`, `Projection`, `Genome`, `develop`, `evolve`, `genes`, `Receipt` |
| [Recording](#record-every-settling-step) | `record_settlements` |
| [Population code](#population-code-cadencetuning) | `PopulationCode` |
| [Modules](#modules-cadencemodules), [the map of things](#the-map-of-things-cadencespacemap) | `load_module`, `Module`, `modules.names`, `modules.load`, `modules.save`, `modules.host`, `Map`, `Sense`, `sparse_codes` |
| [Hearing, alignment and decoding](#hearing-alignment-and-decoding-cadencespeechfrontend-cadencespeechalign-cadencespeechdecode), [corrections and streaming](#corrections-and-streaming-cadencespeechcorrect-cadencespeechstream) | `log_mel`, `Hearing`, `LogMel`, `Alignments`, `soft_path`, `soft_step`, `log_beliefs`, `Alphabet`, `collapse`, `greedy`, `WordBeam`, `Rehearsal`, `StreamReader` |

`cadence.__version__` is the installed release string.

`import cadence as cd` gives these names; every other one is imported from the module its section
names, as `from cadence.stream import Recall`.

<!-- top-level:begin -->
`ActorCritic`, `ActorCriticConfig`, `ArousalConfig`, `available_backends`, `Brain`, `BrainState`,
`calibrate_bias`, `canonical_json`, `certificate`, `conformance`, `Connectome`, `develop`,
`ep_structure`, `evolve`, `FastSynapses`, `genes`, `Genome`, `layered`, `LearnedCode`, `Learner`,
`LearnerConfig`, `learning_neuron_model`, `LearningPhaseError`, `lipschitz_constant`, `Lives`,
`load_module`, `LongTermMemory`, `LongTermRead`, `Message`, `naive_efficacy`, `NeuralGraph`,
`NeuronModel`, `PatternSeparator`, `PopulationCode`, `preflight`, `Projection`, `Receipt`,
`record_settlements`, `Region`, `regions`, `row_mass`, `seam_report`, `SynapticMemory`, `Trace`.
<!-- top-level:end -->

## Brain (`cadence`)

### Construction

```text
Brain.compose(inputs=None, actions=None, *, senses=None, connectome=None, modules=(64,),
              observers=(), lateral=None, teaching=None, scales=None, features=8, field=3,
              code=None, cortex_reads="code", learned_code=None, attention=False, seed=0, slots=1,
              learned_fields=None, ports=0, tied=None, fields_motor=0.0, trained=None,
              **options) -> Brain
```

The composed System 1 brain, with optional System 2 `observers` (experimental) in the same graph. It takes
`inputs` or `senses`, and `actions`; a call without them raises `TypeError`.

- `inputs`: a vector length or an image shape `(height, width[, channels])`; `features` and
  `field` size an image's visual cortex.
- `senses={name: width, ...}` (opt-in, in place of `inputs`): the brain's senses by name. A
  sense is a width, or a mapping of field to width (`{"eyes": {"hue": 12, "shape": 30}, "ear":
  64}`); the inputs are their sum in the declared order. Every operation that takes
  observations then also takes a dict of sense to rows, a sense left out silent. The brain is
  the brain of `inputs=<the sum>` and the same seed, with the names beside it (`brain.senses`);
  with `code=units` every field of every sense enters the fixed sparse code at unit length.
  Refused with `ValueError`: `inputs` beside it, a mapping that is empty or no mapping, a name
  that is empty or no string, a width below 1 or no integer, a sense without a field, the name
  `space`, and `learned_fields` or `ports`
  ([senses by name](senses.md#senses-by-name)).
- `modules`: the widths of the reciprocal processing chain, the last the association region.
  Each `observers` width adds a region connected both ways to every module, the motor region
  and earlier observers. A new brain with the memory and an association wider than 64 [steps at
  its width](tune.md#wide-brains).
- `lateral`: the weight between motor neurons of one slot (unset: 0.0). `slots`: a count of
  equal motor groups or one size per group, each read as its own softmax.
- `code=units`: keys the memories on a fixed sparse code of that many units and, for a vector
  brain, makes the sensory region that code
  ([the observation code](senses.md#the-observation-code)).
- `cortex_reads` (with `code=units`, a vector brain): what the cortex reads. `"code"` (the
  founder) reads the code; `"both"` (opt-in) adds a population `observation` of one neuron per
  input that holds the observation itself and projects into the first module beside the code,
  drawn after every other part; `"observation"` (opt-in) holds the observation in the sensory
  region and keys the memories on the code alone. Every memory keys on the code whichever the
  cortex reads. Refused by name: another value, either opt-in without `code`, beside a learned
  code, on an image brain or beside a trained module, and `"observation"` beside a held message
  (`message=`), which would hear the observation itself
  ([what the cortex reads](senses.md#what-the-cortex-reads)).
- `learned_code=units` (a vector brain, without `code`): adds a `code` region of that many
  neurons that settles with the brain to a learned sparse code of the observation, read by the
  cortex and keyed on by the memories. Its one setting is `learned_code_fields`
  ([the learned code](senses.md#the-learned-code)).
- `learned_fields=features` (opt-in, an image brain, without `code` or `learned_code`): reads
  the image through that many receptive fields of 8 by 8 pixels, shaped by a local rule while
  the brain lives and pooled over 3 by 3 overlapping regions, in place of the visual cortex; the
  sensory region holds the pools and every memory keys on them. `brain.fields` holds the
  `LearnedFields` ([learned receptive fields](senses.md#learned-receptive-fields)).
- `ports=k` (opt-in, with `learned_fields`): `k` further values per observation row after the
  flattened image, read by `k` sensory neurons beside the pools and keyed on with them
  ([ports beside the screen](senses.md#ports-beside-the-screen)).
- `fields_motor=scale` (opt-in, with `learned_fields`): a plastic projection from the pools to the
  motor region at that scale, beside the association's, taught by the same lessons
  ([spoken words](senses.md#spoken-words-a-spectrogram-as-an-image)).
- `tied={(pre, post): (blocks of pre, blocks of post)}` (opt-in): ties a projection of the
  layout, named by its two regions, across equal blocks of them: `(k, 1)` reads every block of
  `pre` through one set of synapses, `(1, k)` writes every block of `post` through one, `(k, k)`
  joins block i to block i through one. A tied synapse steps by the mean of its copies' steps
  and its copies hold one efficacy; `parameters()` counts it once. With `connectome` it names
  two of the anatomy's populations (`Genome.tied`)
  ([tied projections](tune.md#tied-projections-opt-in)).
- `trained=[module, ...]` (opt-in): builds the brain around trained modules
  ([`cadence.modules`](#modules-cadencemodules)). Each module's populations stand beside the
  brain's own as `name/region`, its inputs follow the brain's own in the observation, the
  association region reads what it publishes through one-way synapses that start at zero, and
  its synapses are grafted in and held. The brain records no construction
  ([a trained module](modules.md#a-trained-module)). An entry is a trained module, a map of
  things or a name, and one entry may be given without a list. A name loads the module the
  library ships by it (`cadence.modules.load`; `"place"` is a map). A
  [`Map`](#the-map-of-things-cadencespacemap) becomes `brain.space`, and its read
  (`Map.observation()`: `where`, one value a cell, and `what`, one a code unit) joins the
  brain's senses as the sense `space`, after the brain's own inputs and before a trained
  module's: observations carry the brain's own senses, and the brain reads its map itself at
  every operation that takes observations. A brain with a map in `trained` is the brain of
  `inputs=<its own inputs + map.count + map.units>` with the map assigned. Refused with
  `ValueError`: two maps, a name the library ships no module by, image `inputs`,
  `learned_fields` or `ports` beside a map, and a module named as a sense
  ([a brain that knows where things are](modules.md#a-brain-that-knows-where-things-are)).
- `scales`: maps `"sensory"` and `"trace"` to the initial magnitudes of the projections from
  those regions (founders 1.0 and 1.2; a name left out keeps its founder), fixed at
  construction. The history's and the recall memory's projections start at 1.2, a constant.
- `teaching`: the teaching point of the lesson's learner, `"founder"`, `"normalized"` or `"deep"`
  (the normalized point with the projection-relative floor 0.1 and nudged phases of a whole 32
  sweeps). Unset: `"deep"` in a new brain with the memory, `"founder"` otherwise. It sets `eta`, `eta_bias`,
  `normalize`, `normalize_floor`, `normalize_relative` and `nudged_fixed`, whose `learning_`
  names it replaces ([many lessons](teach.md#many-lessons-the-normalized-point-for-imitation),
  [deep brains](tune.md#deep-brains)). `retune(teaching=...)` moves a living brain between the
  points; `learning=LearnerConfig(...)` replaces the whole configuration instead.
- `recall`: unset, a new brain holds the memory up to 4,096 observation-code coordinates, at
  [what `recall=True` gives a new brain](memory.md#what-recalltrue-gives-a-new-brain), and refuses to
  choose above that, naming `code=units`, `recall=False` and `recall=True`. `recall=False` builds it
  without one; `recall_founder=True` composes the memory at its founders; a custom `connectome` holds one
  only by name.
- `recall_founder=True` beside the memory composes it at the founders of the
  [recall settings table](memory.md#recall-settings), whatever a new brain's memory takes; it is
  no setting of the memory, so it is neither described nor saved.
- `backend`: `"auto"` (unset), `"cpu"`, `"torch"` or `"mlx"`. `"auto"` takes the fastest backend
  for the brain's size and rows at its first moment, or at compose when a device passes at one
  row; `brain.placement` says what it took and why
  ([the default backend](backends.md#the-default-backend)). `device` names a torch device
  (unset: CUDA, then MPS, then the CPU) and `precision` `"float32"` or `"float64"` (unset: float32
  on a device, float64 on the CPU). The environment variable `CADENCE_BACKEND` names a backend for
  a whole run where none is named.
- `dense_limit`: the widest block the graph settles densely (unset: 2048, and a new brain with the
  memory takes one as wide as its blocks wherever at least half their entries are synapses); a
  brain over it settles on the slower sparse transport
  ([implementation notes](backends.md#implementation-notes)).
- `surprise=True` (opt-in), or a mapping of the genes of `Surprise` and `Orienting` by name:
  the brain reads each neuron's surprise from the residual its settle starts from, as
  `brain.surprise`, and draws one focus from it (`brain.focus`). It changes no action, weight
  or record; unset, the brain is as without the option, to the bit. It runs on `backend="cpu"`
  ([surprise and the focus](#surprise-and-the-focus-cadencesurprise),
  [the guide](life.md#surprise-and-the-focus-it-draws-opt-in)).
- `bound=records` (opt-in, with `senses=` and a code, `learned_code=` or `code=`): the brain
  keeps records of what its named senses held together and reads them back by a part, completing
  a silent sense before every settle; with a learned code every record is found by the present
  code of what it holds. `voice=sense` adds a sense `voice` of that declared sense's
  layout and lets `say` give what the records bind to a moment. `question=sense` names the
  declared sense that holds what the brain is asked: only the records asked that question answer
  it, and the question weighs each field by how far its words tell that field apart. Refused by
  name: either option without named senses or a code, `voice` without `bound`, naming no
  declared sense or a sense with fields, a declared sense named `voice`, `question` without
  `voice` or naming no declared sense of one field, and `bound` that is not a positive integer
  ([records of bound moments](#records-of-bound-moments-cadencebound),
  [the guide](memory.md#records-of-bound-moments-opt-in)).
- `options`: every constructor keyword below and every `learning_<field>`, `actor_<field>`
  and `arousal_<field>` name; with `memory_choice=True` it fills in the episodic founders.

The region map and the founder table are in
[compose a brain](tune.md#defaults-and-expert-overrides); the memory settings are owned by
[memory](memory.md),
[episodic memory](memory.md#episodic-memory-what-happened-in-this-situation-before) and
[recall memory](memory.md#the-recall-memory-in-full).

`attention=True` is the opt-in contextual-memory recipe: it requires a vector
`learned_code=units`, enables the recall memory and supplies its learned-code settings where
the caller did not, through k heads with `recall_heads=k`
([single-head learned-code attention](memory.md#single-head-learned-code-attention-opt-in),
[several heads](memory.md#several-heads-opt-in)). It changes no default and does not enable
episodic action voting.

For [multi-head consolidation](memory.md#multi-head-consolidation), set `recall_heads` directly
and keep the single-event window. The `attention=True` recipe requires a longer window.

Refusals: unknown names, the bare `eta` or `eta_bias`, and duplicate aliases raise
`TypeError`; a `recall_` name with `recall=False`, a setting outside its range, and
`arousal_*` names without `arousal` raise `ValueError`. A retired setting is refused by name
with a message naming its replacement ([CHANGELOG](../CHANGELOG.md)). `attention` must be boolean;
`attention=True` without `learned_code`, with `recall=False`, with `recall_window < 2` or
with `recall_next=False` raises `ValueError`.

`connectome` wraps a custom anatomy with the same founders, the episodic founders filled in
under `memory_choice=True`: its `sensory` (or `visual/input`) population holds the inputs (the
code's units with `code=units`) and its `motor` population the actions. It brings its own
layout, so `modules`, `observers`, `lateral`, `scales`, `features` and `field` stay at their
founders (`ValueError` otherwise). `Genome.composed` returns the layout
`compose` develops, to edit or evolve ([genome, development,
brain](anatomy.md#genome-development-brain)).

```text
Brain(connectome, *, episodic=True, consolidation=0.05,
      memory_rate=1.0, memory_amplitude=1.0, memory_choice=False,
      memory_context=0.0, memory_extinction=0.0,
      memory_context_hold=None, memory_fade=0.0, memory_keep=0.0, maturity=False,
      maturity_scale=10.0,
      maturity_recovery=200000.0,
      working_memory_decay=0.0, working_memory_amplitude=3.0,
      efference_decay=0.2, efference_amplitude=0.0,
      history_decays=(), history_amplitude=3.0, message=None, longterm=None, carried_gain=0.0,
      recall=False,
      learning=None,
      reward=None, slots=1, arousal=None, seed=0,
      backend="cpu", device=None, precision=None, inputs=None, code=None, cortex_reads=None,
      learned_code=None, apical=0.0, returns=0.0, dense_limit=None, learned_fields=None, image=None, ports=0,
      tied=None, surprise=False, **genes)
```

Wraps any connectome with populations `association`, `motor` and `sensory` (or
`visual/input`). It uses `prefrontal` for a working trace, `efference` (one neuron per motor
neuron) for an efference copy, `history` (one sensory-width block per entry of
`history_decays`; one block of `learned_code` units with a learned code) for a heard
history, with `message=units` a `message` population of `message_phases * units` neurons (and
with `message_read=True` a `message_read` population of `units`) for a
[held message](memory.md#held-message), with `longterm=records` beside that message a `longterm` population of one
neuron per sensory neuron (and `longterm_h` for each further head, `LongTermRecords.ports(heads)`) for its
[long-term records](memory.md#long-term-records), with `recall=True` the `recall` and `next` regions, and with `learned_code=units` a
`code` population of that many neurons with its complete dictionary, lateral and predictor
synapses ([the learned code](senses.md#the-learned-code)).
`inputs` names the observation width when the sensory region is a `code` of that width.
`cortex_reads` names what the cortex reads of a fixed code: `"code"` with `inputs`,
`"observation"` without them, and `"both"` with `inputs` and a population `observation` of
`inputs` neurons beside the code (`Genome.composed(..., cortex_reads="both")` lays it out);
unset, the code with `inputs` and the observation without.
`learned_fields=features` with `image=(height, width[, channels])` reads that image through
learned fields whose `features * 9` pools the `sensory` population holds, followed by `ports`
further neurons for the values a row carries after the image.
`tied` maps two of the connectome's populations `(pre, post)` to `(blocks of pre, blocks of
post)`: the synapses from `pre` to `post` at one place in their blocks are one tie group of the
learner, and the blocks start as copies of one block ([tied projections](anatomy.md#tied-projections)).
`genes` carries the `recall_*`, `message_*` and `longterm_*` settings and `learned_code_fields`. `learning` and `reward` default to the composed
`LearnerConfig` and `ActorCriticConfig`; `arousal` is `True`, a field mapping or an
`ArousalConfig`. With the store, `compose` fills in `memory_rate=0.2` (`memory_rate=1.0` keeps
the last outcome); with `memory_choice=True` it fills in `memory_context=0.5` and
`memory_rate=0.5`; the constructor keeps its own defaults above, so pass these here or use
`compose` ([episodic settings](memory.md#episodic-settings)). The stores' constants (a record's decay 0.9, a replay
of 8 decisions, demonstrations recorded at 1.0, 24 active separation cells) are no arguments, as are
[the other memories' constants](tune.md#defaults-and-expert-overrides).

| Rule | Raised |
| --- | --- |
| `memory_choice` needs `episodic=True` | `ValueError` |
| `memory_fade` in `[0, 1)`, and above 0 needs `episodic=True` ([records that fade](memory.md#records-that-fade-with-disuse-opt-in)) | `ValueError` |
| `memory_keep` 0 or more, and above 0 needs `memory_fade` ([a record's strength](memory.md#a-records-strength-opt-in)) | `ValueError` |
| `recall_strength` boolean, without `recall_window` above 1, `recall_action` or `recall_when`; `recall_again` in `[0, 1]`, away from its founder only with `recall_strength` ([a slot's strength](memory.md#a-slots-strength-opt-in)) | `ValueError` |
| `recall_importance` boolean, only with `recall_strength` ([a slot's importance](memory.md#a-slots-importance-opt-in)) | `ValueError` |
| `recall_consolidation` 0 or more, above 0 only with `recall_importance` ([consolidation](memory.md#consolidation-what-the-memory-is-used-for-often-opt-in)) | `ValueError` |
| `recall_sense` a nonnegative integer, above 0 only with `recall_strength` ([the read's match as a sense](memory.md#the-reads-match-as-a-sense-opt-in)) | `ValueError` |
| `recall_match` in `[0, 1]`, above 0 only with `recall_strength` and below `recall_again` ([a cache's read](memory.md#a-caches-read-opt-in)) | `ValueError` |
| `memory_context`, `memory_extinction` need `memory_choice`; `memory_context_hold` (`"unchanged"` or `"punished"`) needs `memory_choice` and `memory_context` | `ValueError` |
| `learned_code` at least 2; `learned_code_fields` without it, `code` beside it, an image brain, or a connectome without the region's populations and complete synapses | `ValueError` |
| `learned_fields` at least 2, on an image of at least 8 by 8 pixels, without `code` or `learned_code`; `image`, `ports` or `fields_motor` without `learned_fields`; `ports` negative or not an integer; `fields_motor` negative or not finite; `grow` and `graft` of a brain that holds them | `ValueError` |
| `tied` a mapping from `(pre, post)` to two positive integers, one of them 1 or the two equal; a projection the layout lacks or a population the connectome lacks; blocks that do not divide a region; blocks that hold different synapses or start at different signs or contact counts; a synapse two ties name; a learned code's own projections; the sensory region of `learned_fields` with `ports`; `retune(tied=...)`, a construction setting (`retune` changes a tied brain's other settings); `Lives` and `graft` of a tied brain, and `grow` of a region a tie cuts into blocks | `ValueError` |
| `memory_context` in `[0, 1)`; `memory_extinction` in `[0, 1]`; `working_memory_decay`, `efference_decay` in `[0, 1)` | `ValueError` |
| `maturity` boolean; `maturity_scale` and `maturity_recovery` other than their founders (10.0 and 200,000) need `maturity` | `ValueError` |
| `maturity_scale` finite and at least `1e-12`; `maturity_recovery` finite and at least 1 | `ValueError` |
| a missing population that a switched-on component needs | `ValueError` |

The efference projection into `association` has the fixed initial scale 12.0; the working
trace's (`scales["trace"]`) founder is 1.2, and the history's and the recall memory's
projections start at 1.2, a constant (`scales["history"]` and `scales["recall"]` are taken at
1.2 alone).

### Methods

| Method | Behaviour | Guide |
| --- | --- | --- |
| `live(observations, *, reward=None, done=None, salience=None, decision_id=None, lesson=None, rest=None) -> actions` | One moment of one stream; needs `arousal`. Calm: one greedy qualified settle, no learning. Aroused: samples, learns from the outcome, writes memory. Omitted `reward` with a pending action is a zero outcome. Optional `salience` is one finite nonnegative importance for that outcome; it preserves reward and the arousal gate. Optional `lesson=(targets, weights)` teaches the moment as `lesson(observations, targets=, weights=)` does, after the outcome is taken and before the act, which settles under the taught parameters; there nothing is pending, so it is taken where `lesson` before `live` is refused. A wrong `decision_id`, invalid salience or an invalid lesson raises before any change; a mark without an awaited action raises `RuntimeError`. | [routine and repair](life.md#routine-and-repair-live) |
| `wait(observations) -> None` | Senses a moment while a `live` action awaits its outcome: settles, advances the traces, writes the recall slot; issues nothing and learns nothing. Raises `ValueError` without arousal or with several streams, `RuntimeError` without an awaited action or when the settle cannot qualify. | [outcomes that arrive later](life.md#outcomes-that-arrive-later-wait) |
| `step(observations, *, reward=None, done=None, teacher=None, salience=None, bootstrap=None, rest=None) -> actions` | Learns from the preceding outcome, teaches `teacher` labels of the present observation, samples the next action. Omitted `reward` is a real zero. | [explicit learning](teach.md#explicit-learning-with-step) |
| `lesson(observations, labels=None, *, targets=None, weights=None, record_demo=True) -> dict` | The teaching part of `step` without the act; its free phase starts from the stream's activity, as the act's settle does (rest after `reset`, for streams that have not acted and for lessons alone; `step(teacher=...)` and a rehearsal's replays teach from the state their act settles from). Once the brain has acted, its rows must match the live streams (`ValueError` until `reset`). It records the demonstration in an episodic memory and runs the recall address lesson. `targets`, `(rows, actions)` in place of `labels`, teaches a distribution per row (each slot's columns summing to one), every row taught, no demonstration recorded; refused with `recall_tokens` or `learning_rehearsal`. `weights`, one nonnegative number per row, scales each row's pull; all ones is the lesson without weights; refused with `learning_rehearsal`. With several motor slots a label of `-1` (`cadence.learning.OPEN`) leaves that slot open at that row, neither judged nor pulled; a row labels at least one slot; refused with `recall_tokens` and by default with `memory_choice=True`. With episodic choice, `record_demo=False` permits open slots while preserving the episodic vote and reward records. A boolean per stream selects the complete rows eligible for an episodic demonstration ([a slot the lesson leaves open](teach.md#a-slot-the-lesson-leaves-open)). With a recall memory, teach a moment before acting on it, as `step` does: a lesson on the observations the brain just acted on reads the recall memory as that act left it (the moment itself, its successor empty) and warns with `RuntimeWarning`. Refused with `RuntimeError` while a sampled action awaits its outcome; a refused phase raises `LearningPhaseError` and changes nothing. | [supervised lessons](teach.md#supervised-lessons) |
| `act(observations, *, greedy=False, temperature=None) -> actions` | One qualified free settle and a sampled (or greedy) choice, one index per slot; advances the working trace. `temperature` is one value or one per slot. Exhaustion raises `RuntimeError` before any change. | [one experience step by hand](tune.md#one-experience-step-by-hand) |
| `learn(reward, done, next_observations, *, bootstrap=None, salience=None) -> dict` | Feedback for the pending sampled action: hippocampal record, actor and critic update; `done` rows reset their traces, their held message and the turn of their long-term records (the records stay). With bound records it pays and refuses none: a reward reaches the record of the acted moment through `step` and `live`. A refused feedback solve rolls everything back and keeps the action pending. | [reward](reward.md#decision-and-reset-contract) |
| `rest(*, lessons=None) -> dict` | With `recall_consolidation`: the cortex is taught the paid acts the brain does not give without its recall memory's read, from the journal the brain keeps (`paid_moments`, `paid_actions`, `paid_counts`, `paid_drives`, `paid_heats`, `paid_shares`). Every row is judged on its kept drive, the paid moment without the read: its need is how much more often the brain gave the act at its paid moment than it gives it there, for acts drawn as the paid one was. An act the brain gives there (a need below a twentieth) has moved and its row leaves, and an act it does not give that paid more than once takes one consolidation lesson, its step times the need, with its rehearsal replay. `lessons` bounds the lessons; the rows take them by how often their act paid times its need, the most first. No moment is written. Raises `RuntimeError` while a sampled action awaits its outcome and `ValueError` without `recall_consolidation`; `step(..., rest=True)` and `live(..., rest=True)` rest after the preceding outcome is taken and before the act (True, or a count of lessons). Returns `rest_acts`, `rest_needed`, `rest_taught`, `rest_rehearsed`, `rest_moved`. | [consolidation at rest](memory.md#consolidation-at-rest-opt-in) |
| `value(observations) -> (batch,)` | The critic's value of each row: the drive with every memory as it stands, settled from the stream's activity (rest before the brain has acted), read without writing; the value a truncated episode bootstraps from, `step(..., done=cut, bootstrap=brain.value(last))`. Nothing changes. Once the brain has acted the rows are its live streams; another batch and malformed observations raise `ValueError` before anything changes. | [reward](reward.md#decision-and-reset-contract) |
| `imagine(observations, *, budget=1024) -> tuple[Equilibrium, ...]` | A private branch over a sequence of batches: memories read, nothing written, live state unchanged; each phase settles to the learner's tolerance within `budget`. A refused phase ends the branch and is the last entry. | [private imagination](life.md#private-imagination) |
| `fit(observations, labels, *, epochs=30, batch=32) -> list[float]`, `predict(observations)`, `accuracy(observations, labels)` | Independent samples, without traces, recall or records of bound moments (a sense left silent stays silent); `fit` resets the streams first, keeping the arousal, and returns training accuracy per epoch, and with a learned code makes each minibatch's drive as its lesson begins. Noninteger labels and mismatched batches raise before any update. | [independent-sample controls](evaluate.md#independent-sample-controls) |
| `retune(**genes) -> Brain` | Changes mutable settings in the same life, atomically, and resets nothing (`brain.arousal.reset()` resets the arousal). Refuses construction settings, absent components, and the recall address genes under `recall_address_reward` while a sampled action awaits feedback. | [retune the same life](tune.md#retune-the-same-life) |
| `grow(**parts) -> Brain` | A new brain: this trained brain with new parts (`recall=True` with any `recall_*` setting but `recall_tokens`, `recall_heads`, `history_decays`, `efference_amplitude` above zero, `slots` extending the brain's own), learned parameters and durable records carried, the streams, rehearsal reservoir and journal of paid acts afresh; the new synapses start at zero, so it settles and chooses as this brain does until learning gives them weight. Refuses a brain with a held message, bound records or learned fields, a brain that records no construction (a custom anatomy), a part inside the loop (`modules`, `observers`, a code), arousal, maturity and the episodic memory, settings that `retune` changes, recall tokens, slots where a memory is laid out per action or would join an apical pool, new neurons in a region a [tied projection](tune.md#tied-projections-opt-in) cuts into blocks, tie groups and rates set by hand. A composed tie grows with the brain, its copies at one efficacy. The rates a brain's width gave it stay, and a new slot's synapses with the association take the pair's. This brain is unchanged. | [grow a brain](grow.md#grow-a-trained-brain) |
| `graft(donor, regions=None, *, into=None, joints="zero", freeze=None) -> Brain` | A new brain: this brain with trained regions of `donor`; `regions` names or maps donor populations onto this brain's, `into` grafts the whole donor into one population. The grafted synapses keep the donor's weights, the joints start at zero (`joints="kept"` keeps this brain's), and `freeze=True` stops the graft learning. `donor` is a brain or a trained module: a module is grafted into the populations that hold its regions (`name/region`, or the regions' own names), a brain that lacks one is refused by that region's name, and `freeze` is off for a brain and on for a module unless given ([a trained module](modules.md#a-trained-module)). Refuses a held message, bound records or learned fields in either brain, populations of other sizes or either brain lacks, regions that share no synapse, donor wiring this brain lacks among the grafted neurons or a one-way donor synapse on half of a reciprocal pair, another neuron model, apical compartment or apical role, a learned code's region or a joint landing on it, tied synapses and rates set by hand. Every synapse steps at this brain's rates. Both brains are unchanged. | [graft trained regions](grow.md#graft-trained-regions-into-a-larger-brain) |
| `save_module(path, *, name, inputs, published, regions=None, interface=None, card=None) -> Path` | Writes this brain's trained regions as a module file (`cadence-module/1`): `inputs` the populations its own senses drive, `published` those a host reads, `regions` every region of the module (where omitted, the inputs and the published), `interface` the module's own record and `card` what it was trained on. The brain is saved at rest and is unchanged. Refuses a name that is empty or holds `/`, a region that is no population, no inputs or no published regions, an input region that is no input of this brain, and a brain with a learned code. | [a trained module](modules.md#a-trained-module) |
| `reset(*, keep=("arousal",))` | Clears per-stream state and eligibility; keeps records and weights. `keep` names what carries over: `"arousal"` (the default) the whole arousal state, `"slots"` the recall slots, ending each stream's episode; a reset that does not keep `"arousal"` begins it calm with its references cleared and its age kept. Other names raise `ValueError`, checked before anything changes; an unknown keyword raises `TypeError`. | [reset and save](life.md#reset-and-save) |
| `placement` | Where the brain runs and why: `backend`, `device`, `precision`, `chosen_by`, `why`, `refused`, `pending`, and after a load `saved_on` ([the default backend](backends.md#the-default-backend)). | [backends](backends.md#the-default-backend) |
| `describe() -> dict` | JSON-safe `layout` (regions, `code`, `composition`, `projection_rates` where the brain holds per-synapse rates, `tied` where it holds tied projections: each one's `pre`, `post`, `blocks` and shared `synapses`, `senses` where it has senses by name: each sense's columns `[start, stop]`, or its fields'), `genes` (every setting by its `compose` name; at `teaching="custom"`, `learning` gives the six effective expert teaching settings), `memories` (each member's `to_dict()`) and `pending`, and `placement` where the brain is not on the CPU by name. | [defaults](tune.md#defaults-and-expert-overrides) |
| `observation_code(observations) -> (batch, code_width)` | The unit-length key every memory reads and writes; with a learned code, the code the observations settle to without a context. With `code=units` in a brain composed with `senses=`, the code of the row with every field of every sense at unit length ([equal senses](senses.md#equal-senses-in-the-fixed-code)). | [the observation code](senses.md#the-observation-code), [the learned code](senses.md#the-learned-code) |
| `complete(observations) -> dict` | With `bound`: what the records bring back for the senses given by name, sense by sense (a sense with fields as a mapping of field to rows), zeros where nothing comes back. A pure read. Refuses a brain without records and rows that are not named. | [records of bound moments](memory.md#records-of-bound-moments-opt-in) |
| `say(observations) -> (batch, width)` | With `bound` and `voice`: what the brain says, in the voice's format, one row a stream: the records' said sound, else their heard sound where the moment holds none, else a sound drawn from those the records hold, the last two passing over sounds said at moments like this one and not paid; `bound.said_from` names each choice. Refuses a brain without a voice. | [records of bound moments](memory.md#records-of-bound-moments-opt-in) |
| `stimulus(observations, *, memory=True) -> drive` | The drive of a batch; with `memory` the trace, copy, history, recall and hippocampal reads are added, and the recall address is fixed for the moment. | [memory](memory.md) |
| `parameters() -> int` | Actor and critic parameters, the consolidated matrices of the place and context records and of the direct payments, the episodic vote's trust in each read (one per kind of record), the recall memory's address and position maps, its options' maps (anchor, relative, slope, grid) and gains, one per carried route, a learned code's tables, and with `maturity` its use (one) and the place records' noise scales (`gate_noise`, one per consolidated entry). | |
| `copy.deepcopy(brain)` | An independent copy: every array, store, state and random generator copied, the immutable connectomes shared. |
| `save(path, *, compressed=True) -> Path`, `Brain.load(path, *, backend=None, device=None, precision=None)` | The whole continuation, written atomically ([the format](#checkpoint-format)); `compressed=False` writes a plain archive, faster for a large brain. `Brain.load` refuses a learner-only file; `Learner.load` reads either. | [reset and save](life.md#reset-and-save) |

Observations are a nonempty finite batch `(streams, inputs)`, images flattened per row or in
their shape. Keep row identities fixed until `reset()`. A brain composed with `senses=` also
takes a dict of sense to rows, `{"eyes": rows, "ear": rows}`: each sense's rows are a batch of
its width (for a sense with fields, of its whole width or a dict of field to rows), a sense or
a field left out is silent, and a dict that names no sense is one silent row. A brain with a
map in `trained=` takes observations without the map's read, as a dict or as rows of
`inputs - sum(brain.space.reads().values())` values, and reads `brain.space.observation()` into the
columns of `space` itself, the same read in every row; rows of all `inputs` values are taken as
they are. Refused with `ValueError`, before anything changes and by the name that is wrong: a
sense or a field the brain does not have, another width than declared, senses that give
different numbers of rows, `space` in a dict, a dict for a brain composed without `senses=`,
and a `brain.space` that holds no map or a map of another read.

### Attributes

| Attribute | Holds |
| --- | --- |
| `connectome`, `brain`, `learner` | the developed graph, the current `NeuralGraph` (`learner.brain`) and the `Learner` |
| `basal_ganglia` | the `ActorCritic` reading the association region |
| `memories` | the present memories by name, in the order the brain reads them ([`Memories`](#the-memories-cadencememories)) |
| `working_memory`, `efference`, `history`, `recall` | the `Trace`, `Efference`, `History` and `Recall`, each `None` when absent |
| `hearing`, `carried_gains` | the `Hearing` of `carried_gain`, or `None`; every carried route's learned gain by name, empty without it ([carried gain](memory.md#how-strongly-a-carried-region-is-heard)) |
| `hippocampus` | the associative `SynapticMemory` (with `memory_choice` the episodic place records), or `None` with `episodic=False` |
| `context_memory` | the episodic context records with `memory_choice` and a positive `memory_context`, else `None` |
| `sparse_code`, `code_width`, `coded_cortex`, `inputs` | the `PatternSeparator` of `code=units` or `None`; the key width; whether the sensory region is the code; the observation width |
| `observation_index` | neuron indices of the `observation` population, which holds the observation itself beside the code with `cortex_reads="both"`; empty without it |
| `senses` | the senses by name, in the order of the observation's columns: each sense's columns as a `slice`, or for a sense with fields a dict of field to `slice`; the declared senses, then `space` (`where` and `what`) for a map in `trained=`, then a trained module's inputs under the module's name; empty for a brain composed with `inputs=` alone ([senses by name](senses.md#senses-by-name)) |
| `space` | the [`Map`](#the-map-of-things-cadencespacemap) the brain holds, or `None`: the map of `trained=`, which the brain reads as the sense `space`, or a map assigned by hand; saved and loaded with the brain |
| `fields`, `ports` | the `LearnedFields` of `learned_fields=features` or `None`; the width of the ports read beside its pools (0 without them) |
| `tied` | the tied projections, `{(pre, post): (blocks of pre, blocks of post)}` by the connectome's populations; empty without them |
| `learned_code`, `code_index`, `prefrontal_index` | the `LearnedCode` of `learned_code=units` or `None`; neuron indices of the `code` and `prefrontal` populations (empty without them) |
| `attention` | whether `compose` applied the opt-in learned-code contextual-memory recipe; its effective mechanism is recorded by the learned-code and Recall settings |
| `sensory_index`, `association_index`, `motor_index` | neuron indices of those populations |
| `memory_choice` | whether the episodic records vote; `memories["episodic"]` holds their settings (`share`, `extinction`, `hold`) and the `trust` learned in each read |
| `arousal` | the stream's `Arousal`, or `None` |
| `surprise`, `orienting` | with `surprise`: the `Surprise` over the brain's neurons (`last`, `moment`, `usual`) and the `Orienting` that draws the focus; each `None` without it |
| `focus`, `places` | with `surprise`: the `Focus` drawn at the latest moment, or `None` (read-only); the place of each sensory neuron in the focus's frame, `(sensory neurons, d)`, set by the caller, `None` unless set |
| `pending_feedback` | read-only: the issued action awaits its outcome (`wait` keeps it) |
| `decision_id` | read-only: the `arousal.age` at which `live` issued the awaited action, or `None`; saved and restored |
| `last_arousal` | immutable snapshot of the latest `live` moment; `None` after construction, reset or load ([fields](life.md#routine-and-repair-live)) |
| `last_settlement` | immutable report of the latest free-answer solve, refused ones included: `operation`, `qualified`, `row_qualified`, `residual`, `max_residual`, `steps`, `budget`, `tolerance`, `residual_checks`, `damping_halvings`, `stagnation_checks`, `rescue_steps` when a solve that did not qualify within `free_steps` continued once on the damping ladder before it qualified or was refused (`steps` and the checks then sum both solves), `row_sweeps` under `learning_fast_settle`, and with a learned code `code_steps` and `code_residual` and, for a brain with a place store, `context_free_steps` ([inspect the work](start.md#inspect-the-work-of-answering)) |
| `paid_moments`, `paid_actions`, `paid_counts`, `paid_drives`, `paid_heats`, `paid_shares`, `last_rest` | with `recall_consolidation`: the journal of paid acts the memory was needed for, one row per observation (`(rows, inputs)`, the act per row and slot, how often it paid, the drive of the latest paid moment without the recall memory's read, `(rows, neurons)`, how that act was drawn, `(rows, slots)`: the temperature of each motor slot, zero for a calm act, and how often the brain gave the act on that moment, one for a calm act), at most `recall_capacity` rows, saved with the brain. An act that paid before on its observation takes a consolidation lesson at its next payment, and a rest teaches the rows that paid more than once. `last_rest` is the latest rest's report (empty before one) ([consolidation](memory.md#consolidation-what-the-memory-is-used-for-often-opt-in), [at rest](memory.md#consolidation-at-rest-opt-in)) |
| `last_learning` | the latest transition's learning report, teaching under `demonstration_*` keys and, with `learning_rehearsal`, the replayed lesson's report under `rehearsal_*` keys (`rehearsal_rows`; `rehearsal_refused` when its phase refused) |
| `rng` | the brain's `numpy.random.Generator` |

### Checkpoint format

`Brain.save` writes `cadence-brain/1`. A brain with maturity ([reward](reward.md#maturity-opt-in))
writes `cadence-brain/2`, which 0.93.1 and earlier refuse: the same members, with the maturity
(`scale`, `recovery`, `use`) under `maturity` in the metadata and the store's noise scales
(`memories/hippocampus/gate_noise`). `Brain.load` refuses a `cadence-brain/1` file with a
maturity and a `cadence-brain/2` file without one. A brain whose store fades
([`memory_fade`](memory.md#records-that-fade-with-disuse-opt-in)) writes `cadence-brain/3`, which
0.95.2 and earlier refuse, with a maturity or without: the same members, with the fade under
the store's settings and its two sums (`memories/hippocampus/fade_depth`, `fade_recent`).
`Brain.load` refuses a `cadence-brain/3` file whose store does not fade, and a fading store
under either other name. A brain with [long-term records](memory.md#long-term-records) writes
`cadence-brain/4`, which 0.96.0 and earlier refuse, whatever else it holds: the same members, with
the records' settings under `memories/longterm` in the metadata and, under
`memories/longterm/`, the streams' turns (`since`, `read_slots`) and every stream's records
(`store/<s>/keys`, `values`, `deep`, `recent`, `faded`, their first `count` rows, and
`store/<s>/state`). `Brain.load` refuses records under another name and a `cadence-brain/4` file
without them. A brain that 0.99.1 and earlier cannot continue writes one format,
`cadence-brain/5`, whose record names the features the file needs (`features`, sorted names),
whatever else it holds: `strength` for memories that grow strong (`longterm_strength`,
`memory_keep`, #336: the same members, with each record's `kept` and `gone` rows beside its sums
and the place records' `fade_keep` under their settings), `heads` for the learned heads
(`longterm_attention`, `longterm_motor`, #325) and `recall_strength` for the recall memory's
strength (`recall_strength`, #336: `strength` under the memory's settings and each slot's depth
in `memories/recall/depth`), `recall_importance` for the recall memory's learned worth
(`recall_importance`, #391: `importance` under the memory's settings and the worth in
`memories/recall/worth` and `memories/recall/worth_stats`), `recall_sense` for the region that
holds the read's match (`recall_sense`, #419: `sense` under the memory's settings and the
population `recall_sense`), `recall_cache` for a cache's read (`recall_match`, #420: `match`
under the memory's settings), `surprise` for the brain's surprise
(#337) and `map` for a held map
whose sheet carries values or reads surprise, `bound` for records of bound moments (their
settings under `bound` in the metadata and the store's arrays under `bound/`), with
`bound_learned_code` beside it where they key on the learned code (`learned_code` in the
metadata) and `bound_question` where a question selects their answers (`question` under
`bound`), `paid_keys` for a journal of paid acts keyed on the recall memory's key of each moment
(`recall_consolidation`: `rest_keyed` and `rest_acts` in the metadata, the arrays under `rest/`),
`memory_trust` for an episodic vote with a learned trust in each read (`memory_choice`, #432:
`trust` `"learned"` under the memory's settings, the numbers in its array `trust`), and
`cortex_reads` for a cortex that reads the observation beside or in place of its fixed code
(`cortex_reads` in the metadata and the composition, 0.102.0). `Brain.load` refuses a file that names a feature
this version does not hold, by that name, and a file whose features and contents disagree. A
later option adds a feature's name and no format name.

A brain with a [held message](memory.md#held-message) (`message`), [learned
fields](senses.md#learned-receptive-fields) (`learned_fields`, `ports`), an actor's hold
([`actor_hold`](reward.md#a-reward-many-moments-after-the-decision)) or the policy's entropy in the
actor's step ([`actor_entropy`](reward.md#exploration-over-long-reward-lives-opt-in)) or
consolidation ([`actor_consolidation`](reward.md#consolidation-opt-in)) saves under
the name its maturity, fade and records give it, with the part's own members: the message under
`memories/message`, the fields under `learned_fields`, the hold, the entropy and the
consolidation in the actor's config, and with the entropy a pending act's surprise (`pending/surprise`, `pending/entropy`).
0.96.1 and earlier refuse each such file by the part they do not read: `invalid saved memories` for
a message, `invalid saved composition provenance` for learned fields and `invalid saved actor
config` for a hold or an entropy, and 0.105.0 and earlier refuse a consolidation the same way. A
brain that names none of them saves a file 0.96.1 loads.

A brain with senses by name ([`senses=`](senses.md#senses-by-name), a map in `trained=`) saves
them as `senses` in the metadata, under the name its other parts give the file: `named`, each
sense's columns `[start, stop]` or its fields', `declared`, whether it was composed with
`senses=`, and `space`, the columns it reads from its map (0 without one). A brain without them
saves no such entry, and its file is the file of 0.99.1. `Brain.load` puts the senses in the
order of their columns and refuses, with `invalid saved senses`, columns that do not lie side
by side up to the last input, and senses that read a map the file does not hold. 0.99.1 reads
such a file as the brain of its summed width, without the names.

A brain with [tied projections](tune.md#tied-projections-opt-in) saves them as `tied` in the
metadata (`[pre, post, blocks of pre, blocks of post]` each), and a composed one in its
composition too; the learner's checkpoint holds the groups (`tie_groups`). `Brain.load` lays
the groups out again from the connectome and refuses a file whose groups differ from them or
whose copies hold different efficacies. 0.97.0 and earlier refuse a composed tied brain's file
by `invalid saved composition provenance`.

A brain with [surprise](#surprise-and-the-focus-cadencesurprise) saves under the name its
maturity, fade and records give it, with its genes, the moments it observed and the focus under
`surprise` in the metadata and its arrays under `surprise/`. A file without them loads as a
brain without surprise; arrays without the record, a usual residual that does not hold one
value a neuron and a load on another backend than the CPU are refused with `ValueError`.

| Members | What they hold |
| --- | --- |
| `meta` and the unprefixed arrays | the learner's checkpoint ([checkpoints](#checkpoints-cadencecheckpoint)) |
| `surprise/` | with `surprise`: each neuron's usual residual (`usual`); where a stream lives the latest surprise (`last`); the focus's place and the places inhibited (`focus`, `inhibited`); the sensory neurons' `places` where set; and the observations of a moment in progress whose surprise is observed (`seen`), between `learn` and the act that follows it |
| `rehearsal/` | with `learning_rehearsal`: the reservoir's rows with their episodes and the streams' episodes in progress (`heard`, `told`, `lengths`, `moments`, `labels`), the counts `seen` and `draws` under `rehearsal` in the metadata; written whenever the brain holds either |
| `brain` | the metadata: the actor's config, both random states, the free phase and a pending action, the arousal and the action `live` issued with its forecast, the state a waiting stream sensed, a `code=units` code or a learned code, the composition, and under `memories` the settings of each memory the brain holds |
| `actor/`, `free/`, `pending/`, `moment/`, `prepared`, `lived/`, `awaiting/` | the critic and eligibility, the free phase, a pending action's phases and decision, the action `live` issued, the sensed state |
| `rest/`, `quiet/drive`, `quiet/heat`, `quiet/gave`, `quiet/vote` | with `recall_consolidation`: the journal of paid acts (`moments`, `actions`, `counts`, `drives`, `heats`, `shares`, and `votes` with the episodic memory), their number under `rest_acts` in the metadata, written where the brain holds any; and, of the latest act, its drive without the recall memory's read, the temperature it was drawn at (zero for a best guess), how often the brain gave it, and any episodic vote at issue time. Refused on load where they do not fit the brain ([consolidation at rest](memory.md#consolidation-at-rest-opt-in)) |
| `code/`, `learned_code/`, `learned_fields/` | a `code=units` code's tables; a learned code's `dictionary`, `weights` and `thresholds`; learned fields' `dictionary` and `thresholds` |
| `memories/working_memory/`, `memories/efference/` | each trace's `trace`, `last` and `cold` |
| `hearing/` | with `carried_gain`: the actor's eligibility of the gains (`trace`) and a pending act's contrast (`pending`); the gains, their second moments and their count are in the metadata, [the read's route](memory.md#the-reads-drive-as-a-route) among them |
| `memories/history/` | the heard history's `trace` |
| `memories/message/` | with `message`: the held message's `trace`, the moments it has heard (`told`), the boundary flags (`held`) and the `previous` association state; with `message_read` the read's maps (`content_x`, `content_c`, `content_b`, `turn_x`, `turn_c`, `turn_b`) |
| `memories/longterm/` | with `longterm` (`cadence-brain/4`): the streams' turns (`since`, `read_slots`) and every stream's records (`store/<s>/...`) |
| `memories/recall/` | the slots, `held`, `previous`, the address map, and where set the actor's `trace` and `pending` contrast of the map, `ended` and the window's `past`; the per-stream `told` and `focus` and the anchored, relative and slope maps of the options that have them |
| `memories/hippocampus/` | the associative store's ports, strengths, masses, consolidated records and separator; with maturity its noise scales (`gate_noise`); with `memory_fade` its depths and recent traces (`fade_depth`, `fade_recent`) |
| `memories/episodic/` | the episodic choice (`memory_choice`): the context store (`context_memory/`), the `trust` in each read, the stream's `context` and `decision`, the reads' eligibility (`trace`) and a pending act's scores (`pending`), the replay `path/`, with the hold the context and code of the last decision (`before`, `seen`), and with extinction the direct payments (`paid_memory/`, sharing the place records' separator) |

`Brain.load` reads `cadence-brain/1` to `/5`, the formats of 0.85.0 on (`/5`, from 0.100.0,
names the features its file needs, and a feature this version does not hold is refused by its
name). It refuses the earlier
`cadence-generic/1` to `/10` by name: cadence 0.94.0 loads those and saves `cadence-brain/1`. A
retired setting loads at the one value this version keeps for it and is refused by name at any
other ([CHANGELOG](../CHANGELOG.md)).

Loading refuses a file that does not match the brain it describes: record and recall key
widths that differ from the code, code tables that do not read every ON and OFF channel twice
with positive weights, a code whose metadata lacks the `cover` field, a recall window of
another length, and learned-code tables that disagree with the saved synapses and biases of
the code region. A pending sampled action needs its saved observation, action and, with a
learned code, its decision-time code. The learner's output order must match the motor
population, so action indices keep their meaning after loading. A saved maturity holds exactly
`scale`, `recovery` and `use`, each a finite real in its range (`use` at most `Maturity.LIMIT`,
1e64), with the store's noise scales as nonnegative finite numbers under a boolean
`surprise_gate`; anything else is refused with `ValueError` naming the field.

## Lives (`cadence`)

```text
Lives(inputs, actions, lives, *, seeds=None, backend="cpu", device=None, precision=None, **options)
```

Many continuing brains of one anatomy (no trained module, map or senses by name: `trained=` and `senses=` are refused by name), each composed by `Brain.compose(inputs, actions, seed=seeds[i],
**options)`, the default composition with its store of place records (`episodic=False` composes without it;
seeds `range(lives)` by default), stepped together, one stream each. Every life has its own parameters, optimizer, critic, eligibility, recall
memory (its slots, its address and position maps), carried gains, working trace and random state.
`backend="cpu"` holds lone brains and steps them in turn; `backend="torch"` holds one brain whose parameters
carry a lives axis, on CUDA where there is a card and else on the torch CPU device (or the `device` named),
one call per moment for all of them ([many lives at once](backends.md#many-lives-at-once)).

| Method | Meaning |
| --- | --- |
| `act(observations, *, greedy=False)` | each life's `Brain.act` on its own row: `(lives, inputs)` in, `(lives,)` out |
| `step(observations, *, reward=None, done=None, teacher=None)` | each life's `Brain.step`, its own reward, ending and teacher label; a life with no sampled action pending takes a zero reward and no end |
| `live(observations, *, reward=None, done=None)` | each life's `Brain.live` with its own arousal: a sampled life learns from its outcome, a calm life answers greedily from its forecast, each ends its own episodes; a life with no preceding action takes a zero reward and no end. `salience`, `decision_id` and `lesson` are a lone brain's: `Lives.live` takes none of them |
| `learn(reward, done, next_observations)` | each life's `Brain.learn`; after `live` the calm lives hold; `reward` and `done` are given for every life |
| `lesson(observations, labels)` | each life's `Brain.lesson`; under `learning_surprise` each life is judged by its own answer; refused for every life while a life's sampled action awaits its outcome |
| `values(observations)` | each life's `Brain.value` of its own row, `(lives,)`: the bootstrap of a truncated episode, read without changing anything |
| `reset()` | every life's stream starts afresh; what the lives learned stays |
| `parameters(i)` | life `i`'s learned state on the host: `efficacy`, `bias`, `w_critic`, `b_critic`, the optimizer's four moments and its counts `updates` and `contrast_updates`, with a recall memory `recall` (its maps by kind), with carried gains `carried_gains`, `carried_second` and `carried_count`, with the store `store` (`consolidated`, `writes`, and `gate_noise`, `fade_depth`, `fade_recent` where named), with maturity `maturity_use` |
| `life(i, *, stream=False, backend="cpu", device=None, precision=None)` | life `i` as a lone `Brain` with all of that, its arousal and its random state, on the CPU or the place named; its stream starts afresh, and with `stream=True` it carries the life's stream as it stands (its activity, its pending sampled action with its eligibility phases, its eligibility traces, working trace, recall slots, store residual and the record of its last `live`), so the lone brain continues the life where it left. The brain is its own: what it lives through reaches no life. On the CPU it is a deep copy of the life's lone brain (arrays, stores, stream and random generators its own, the immutable connectome shared), for another place that copy's checkpoint loaded there; without `stream=True` its store holds no residual |
| `join(i, brain)` | life `i` becomes the lone `brain` of the lives' anatomy and composition: its learned state, arousal and random state take the place, and its stream begins afresh there, as after `brain.reset()`. `brain` stays its caller's, stream and all: the lives hold their own copy |
| `arousals`, `last_arousal` | each life's `Arousal`, and each life's readings of its latest `live` as `Brain.last_arousal` gives them (on a device the sweeps are the batch's) |
| `lives`, `seeds`, `brain`, `brains` | the count, the seeds, the batched brain (torch) or the lone brains (CPU) |

`Lives` holds the default composition without the store, and with it (`episodic=True`: each life's place
records, with `memory_fade` and `maturity` where named), with or without the recall memory (`recall=False`), the
heard history and its gains per block, the carried gains and arousal (`arousal=True`, for `live`), at any
teaching point, with one or several regions, observers and motor slots. It refuses, naming the part:
`memory_choice`, a store with a separator, a learned or fixed code, an apical compartment, rehearsal, qualified
teaching, the efference copy, a held message (`message`), long-term records (`longterm`), tied projections
(`tied`), `actor_entropy`, `actor_consolidation`, `surprise`, a recall memory with several heads, a window, the command, the read of
when, tokens, the cortex at unit norm or a slot's strength, image inputs, and MPS, which has no float64 for the settles' checks.

On a torch device a refused batch answer returns no actions. If a calm forecast or its arousal
update refuses before `live` takes the feedback, retry with the same arguments. If feedback was
already applied before an answer refused, retry without it. On the CPU the lives take a
call in row order: each life's row, label, reward, ending and the action an outcome belongs to are
checked for every life before any life moves, and a call refused there leaves every life as it was
(`ValueError` for a row, a label, a reward or an ending, `RuntimeError` for an outcome or a lesson
no life's action allows). A life that refuses a call it was validly given, as its lone brain does
(a settle that does not qualify, a step that is not finite), stops the lives there: the lives
before it have completed their part, it is as its lone brain's refusal leaves it, and the lives
after it have not begun. Its exception is the lone brain's own with a note that says so, `life`
(the life that refused) and `completed` (what the lives before it returned, in row order); finish
such a call life by life through `lives.brains`.

## Arousal (`cadence.arousal`)

```text
ArousalConfig(threshold=0.2, decay=0.9, tolerance=2.0, floor=0.1, fast=0.05,
              slow=0.005, heat=2.0, youth=100, value_surprise=1.0, need=0.0,
              need_scale=0.1)
Arousal(config=None)
```

`ArousalConfig` holds the genes of the law; `to_dict()` returns them and
`ArousalConfig.space()` declares their mutation space for [`genes`](anatomy.md#any-genome),
without `need_scale`, which a space of your own can add
(`{**ArousalConfig.space(), "need_scale": ("linear", 0.02, 0.0, 1.0)}`). A composed brain names
`threshold`, `heat`, `youth` and `need`; the other fields are its constants, at the values above
(their `arousal_` names are refused, in a mapping too), and an
`ArousalConfig` given as `arousal=` keeps them as given. Construction
refuses negative values, `decay` outside `[0, 1)`, `fast` or `slow` outside `(0, 1]`,
`fast < slow` and a `youth` that is not a nonnegative integer. The law and the
meaning of each gene are in [routine and repair](life.md#routine-and-repair-live).

`Arousal` is one stream's state; `Brain.live` runs it, and it can be used alone.

| Member | Behaviour |
| --- | --- |
| `outcome(error, reward, *, own=True, learned=True) -> (surprise, want)` | Applies one outcome. Only `own` outcomes can surprise and enter `usual`; every outcome moves `recent` and `longrun`; `learned` outcomes, and any in youth or that leave the stream aroused, enter `scale`. An outcome whose statistics cannot stay finite raises `ValueError` and changes nothing. |
| `lived(sweeps, learning_sweeps=0)` | Counts one moment in `moments`, `sweeps` (per mode), `learning_sweeps` and `age`. |
| `reset()` | Begins another stream calm; clears the averages and their counts, the reward scale among them (so a scaled need is zero until outcomes enter it again), keeps `age` and the work counts. `Brain.reset()` leaves the state as it is; `Brain.reset(keep=())` calls this. |
| `to_dict()`, `Arousal.from_dict(values)` | The complete state with every gene, marked `cadence-arousal/4`. |
| `level`, `age`, `moments`, `sweeps`, `learning_sweeps`, `outcomes`, `rewards`, `spreads`, `config` | State and counters: `outcomes` counts own outcomes, `rewards` all outcomes. |
| `aroused`, `mode`, `want`, `drop`, `heat`, `usual`, `recent`, `longrun`, `scale` | Read-only: `aroused` while `level >= threshold` or within `youth`; `drop` is the want's first term, the recent reward's shortfall below the long-run reward in scales; `heat` is `1 + config.heat * drop`. |

`from_dict` reads `cadence-arousal/4` and refuses the earlier formats by name: cadence 0.94.0
loads those. A retired gene loads at the one value this version keeps for it and is refused by
name at any other ([CHANGELOG](../CHANGELOG.md)).

## Surprise and the focus (`cadence.surprise`)

Opt-in; `import cadence` loads the module and names none of it at the top level. Guide:
[surprise, and the focus it draws](life.md#surprise-and-the-focus-it-draws-opt-in).

```text
Surprise(units, *, tolerance=2.0, floor=0.05, adapt=0.5, recover=0.01, usual=None)
```

One surprise per unit from one size per unit: `surprise = log(size / (tolerance * usual +
floor))` where that is positive, else 0, and then `usual += adapt * (size - usual)` where the
size exceeds it, else `recover * (size - usual)`. `Brain.compose(surprise=True)` holds one over
the brain's neurons, whose size is each neuron's residual at the start of the moment's settle:
the potential equation's error at the state the stream carried into the moment, under the
moment's drive (`NeuralGraph.residual(drive, state, per_unit=True)`). For a carried state that
settled within the tolerance, under synapses unchanged since, that is the change of the
neuron's drive since that settle. `act`, `step`, `live` and `wait` are the moments that read it,
once each, at the first settle from the carried state, and observe it as soon as the moment is
certain (its outcome learned or taken, or its answer about to be issued), so a lesson and a
memory's write of that moment read the moment's own surprise. `lesson`, `predict`, `value`,
`imagine` and a rehearsal's replays leave it as it was, and so does a refused settle.
`Map(surprise=True)` holds one over its cells, whose size is each thing's move.

| Member | Behaviour |
| --- | --- |
| `observe(sizes, *, learn=True, carried=None) -> ndarray` | One moment's sizes `(units,)` or `(streams, units)`, signs ignored; gives the surprise per unit against the usual as it stood, then the usual learns from the mean over the streams (`learn=False`: it stays). `carried` flags the streams that carried a state into the moment: a stream that did not reads no surprise and teaches nothing |
| `last` | The latest moment's surprise, `(streams, units)`, zero or more |
| `moment` | One finite number of zero or more per stream, `(streams,)`: the largest of the stream's units. Zero: no unit's size exceeded its tolerated size (`tolerance * usual + floor`), which a stream that begins from rest reads as well. `k`: the most surprised unit's size was `exp(k)` times its tolerated size (`log(1 / floor)`, about 3.0, for a first size of 1) |
| `usual`, `moments`, `size` | Each unit's learned size; the moments observed; the units |
| `settings()`, `reset(streams=1)` | The genes by name; `last` emptied for streams that begin afresh, the usual kept |
| `to_dict()`, `arrays()`, `Surprise.from_dict(values, arrays)` | The genes and the moments; `usual` and `last`; a surprise read back from them |

In a brain: a stream that begins from rest (its first moment, the moment after `reset`, a row
whose episode ended) reads no surprise and teaches the usual nothing. `reset()` empties `last`
and the focus and keeps the usual; `save` and `load`, `copy.deepcopy`, `grow` (each neuron's
usual on the neuron it was) and `graft` keep it. `describe()["genes"]["surprise"]` names the
genes of the surprise and of the focus, and `retune` refuses `surprise` as a construction
setting.

```text
Orienting(*, hold=0.8, least=0.5, reach=0.1, inhibit=1.0, release=0.95, gain=1.0)
Focus(place, sense, index, salience, held, turned)
```

One focus among the places of every sense, drawn by surprise. A brain with `surprise` holds one
(`brain.orienting`) and attends at each moment to the first stream's surprise at the sensory
neurons that have `brain.places` (sense `"senses"`) and at the cells of a held map with
surprise (`brain.space`, sense `"map"`, as the map's latest moment read them); with neither
there is no competition.

| Member | Behaviour |
| --- | --- |
| `attend(surprise, places=None, *, sense="place") -> Focus or None` | One moment of the competition: one sense's surprise `(units,)` with its `places` `(units, d)`, or a mapping of sense to `(surprise, places)` in one frame. The focus keeps `hold` of its salience a moment, is renewed by the surprise within `reach` of its place and follows it there; another place wins where its surprise exceeds that; nothing below `least` orients. A place the focus leaves loses `inhibit` of its salience, which fades by `release` a moment |
| `focus` | The `Focus`, or `None`: its `place`, the `sense` and `index` of the place that won, its `salience`, the moments `held` (1 when taken) and whether it was taken at this moment (`turned`) |
| `gains(places) -> (n,)` | The top-down gain at each place: `1 + gain` at the focus, falling off as a Gaussian of width `reach`; ones with no focus. The library applies it nowhere |
| `bearing(origin) -> float or None` | The direction from `origin` to the focus, radians |
| `settings()`, `reset()`, `parts()`, `Orienting.from_parts(record, arrays)` | The genes by name; no focus and nothing inhibited; the competition as a record and arrays, and read back |

Refusals (`ValueError`): a gene outside its range (`adapt`, `recover`, `hold`, `inhibit` and
`release` in `[0, 1]`, the others zero or more, `floor` above zero), no unit, sizes that are not
finite or do not hold one value a unit, `carried` that is not one flag a stream, surprise or
places that are not finite, places that do not hold one place a unit or share one frame;
in `compose`, a gene `Surprise` and `Orienting` do not name, a value that is neither `True` nor
a mapping, and a backend other than the CPU (`Lives` refuses the option by name);
`brain.places` that does not hold one finite place a sensory neuron, or set on a brain without
surprise.

## The memories (`cadence.memories`)

```text
Memories(members)
Moment(observations, code, place, stores=True)
EpisodicRecords(place, temporal, *, width, offsets, share, paid=None, extinction=0.0, hold=None,
                trust=None)
```

`brain.memories` is a `Memories`: a read-only mapping from a memory's name to the memory, the
present ones only, in the order `working_memory`, `efference`, `history`, `recall`,
`hippocampus`, `episodic`. Every member keeps the contract `Memory`:

| Member | Behaviour |
| --- | --- |
| `stimulus(drive, moment) -> drive` | the drive of a moment before the settle with what the memory adds: the trace or history read, the recall memory's address of `moment.code`, the store's read under `moment.place` (of the drive without one; nothing when `moment.stores` is false, as under an episodic vote) |
| `branch()` | a private copy for an imagined branch, which reads the live state and writes none |
| `reset(batch, rows=None)`, `keep(rows)` | fresh streams, all or `rows`; the state of `rows` kept. `Brain.reset` begins every stream afresh so, the stores keeping their records and the recall memory its slots with `keep=("slots",)` (`Recall.end`) |
| `to_dict()`, `arrays()` | the settings and counts, and the arrays a checkpoint keeps under `memories/<name>/` |

`Memories.stimulus(drive, moment)` applies every member in order.

With `memory_choice=True` the member `episodic` is an `EpisodicRecords`. `place` is the
associative store (`brain.hippocampus`) and `temporal` the context records
(`brain.context_memory`, None at `memory_context=0`); `share` and `extinction` are
`memory_context` and `memory_extinction`, and `steps` and `demonstrations` the constants
`REPLAY` (8) and `DEMONSTRATIONS` (1.0); `paid`, the store of direct payments that
`memory_extinction` reads, is
None without it; `hold` is `memory_context_hold`, and with it the streams also keep
`before` (the context before the last decision) and `seen` (that decision's observation
code). Per stream it holds
`context` (the temporal context after the last decision), `decision` (that decision's key)
and `paths` (the recent decisions, one per situation left). `vote(code, key)` is what joins the
motor readout: the place read and the context read (`reads`), each times its `trust`
(`weigh`); `expected(reads)` is their mean under the trust, what the extinction rule and the
surprise of a reward compare. A composed brain is born with the trust (.5, .5), or (1.0,) with
place records alone; `chose(reads, action, p, weight=None)` keeps a sampled act's scores (each
motor slot at its `weight`), `learn_trust(delta, done, rate=, decay=)` steps the trust on their
eligibility, none below 0 and at most 1 in all ([how it works](memory.md#how-it-works)), and
`fade(decay, done)` passes a moment without an outcome. `trust` can be assigned: numbers that
break that rule raise `ValueError`. With `trust=None`, as in a brain saved before
0.110.1, the vote is the mean of the reads. `key(code)` is the key of a
decision taken now, in the context `held_context(code)` gives (the hold applied), and
`issue(key, action, code)` the bookkeeping of a decision the stream or an imagined branch takes; `outcome(...)` records a known outcome and replays a reward along the
path; `remember(...)` writes both kinds of record; `reset(batch, rows)` begins the next
attempt of `rows` with no context and no path. Its `stimulus` returns the drive unchanged:
the vote joins after the settle.

## Streams (`cadence.stream`)

The per-stream memories of the composed brain, usable alone on any graph. The composed
brain's memories are explained in [memory](memory.md); the standalone stores in
[standalone memory stores](memory.md#standalone-memory-stores).

```text
Trace(connectome, decay=0.5, amplitude=1.0, source="hidden", target="context", hearing=1.0)
Efference(connectome, decay=0.5, amplitude=1.0, source="motor", target="efference", hearing=1.0)
```

Methods: `reset(batch, rows=None)`, `keep(rows)`, `stimulate(drive)`, `update(state)`,
`ringing(floor=0.1)`, `to_dict()`; `Efference.issue(command)` (its `update` raises).
Behaviour: [traces](memory.md#traces); in the brain: [working trace](memory.md#working-trace),
[efference copy](memory.md#efference-copy).

```text
History(connectome, decays, amplitude=3.0, source="sensory", target="history", hearing=None)
```

One block of `source` width per decay in `target`; `hear(observations)` moves block `d` by
`h <- d h + (1 - d) x`, and `stimulate(drive)` writes `amplitude * h` into the `target`
columns of a copy (another batch size reads silence). `reset(batch, rows=None)`, `keep(rows)`, `trace` `(batch, blocks * source)`,
`to_dict()`. In the brain: [heard history](memory.md#heard-history).

```text
Message(inputs, phases=4, units=70, winners=5, fan_in=16, seed=0,
        boundary=None, boundary_holds=False, roles=())
```

A stream's episode held as one state, with no neurons of its own: `hear(observations)` gives each
row's moment a fixed sparse code (`code(observations)`, one at the `winners` of `units`) and joins
it to the union of block `told mod phases`; `state` (`trace`) is `(batch, phases * units)`, `key()`
the union over the blocks, `(batch, units)`, `told` the moments heard per stream.
`reset(batch, rows=None)`, `keep(rows)`, `branch()`, `arrays()` (`trace`, `told`), `width`,
`to_dict()`. It raises `ValueError` for nonpositive sizes, `winners > units`, a negative `seed`
and observations of another width or with a non-finite value. Behaviour:
[a held message](memory.md#a-held-message).

<a id="recall-memory-genes"></a>

```text
Recall(connectome, amplitude=3.0, temperature=0.25, recency=0.25,
       capacity=64, next=True, address=0.01,
       address_reward=0.0, position_reward=0.0,
       window=1, heads=1,
       source="sensory", target="recall", inputs=0, writes=0, position=32, position_rate=0.1,
       boundary=False, tokens=None, action=False, anchor=False,
       relative=False, slope=0.0, when=False, gain=0.0, grid=(), actions=0, motor_slots=1,
       drive_gain=False, hearing=1.0, key_norm=False, cortex_norm=False,
       gain_after=0, gain_next=0.0, gain_lessons=0,
       strength=False, again=0.95, kept=8.0, importance=False, importance_most=6.0,
       consolidation=0.0, sense=0, match=0.0)
```

The recall bank stores each stream's recent moments. Pass its public settings to
`Brain.compose` as `recall_<name>`. The brain supplies the layout, widths, motor slots
and counters. For defaults and retuning, see the
[recall settings table](memory.md#recall-settings), the mechanism is
[how a moment is addressed](memory.md#how-a-moment-is-addressed). `inputs` is the key width
when it differs from the `source` population (a coded brain passes the code width), `actions`
the motor width a slot's command covers with `action` (a brain passes its motor neurons). A
retired setting is refused by name with a sentence saying what the memory does instead
([CHANGELOG](../CHANGELOG.md)).

| Member | Behaviour |
| --- | --- |
| `stimulate(drive, observations)` | Addresses the moment, fixes the softmax over the slots (`attended_heads`) and writes the read into `recall` and, with `next`, `next`; with `heads` above one each head reads with its own address into its own port. |
| `witness(observations, state, command=None, surprise=None)` | Writes the moment as a slot after its settle; with `action` the `(batch, actions)` command executed at it joins the slot's key and value (zero when None). With `strength` the moment acts on the slots' depths first, and `surprise`, one number of 0 or more per stream in tellings, writes its slot that much deeper than one telling; it is refused without `strength`. |
| `learn(graph, learned, content=None) -> dict` | With tokens, `content` marks rows whose label is a token the slots can hold. The address lesson returns `address_rows`, `address_error`, `address_refused`, and with a position term `position_rows` and `position_refused` (zero when nothing moved). A nonfinite step is refused per row (per head for the position maps). With several heads each head steps its own maps: rows and refusals are summed over the heads, the error averaged over the heads that moved. The position term learns whatever `address` is. |
| `contrast_rows(graph, plus, minus)`, `propose(step)`, `accept(proposal)` | Reward training of the address map at `address_reward > 0` and of the position maps (and the anchored ones) at `position_reward > 0`, on the rows of the event heard; `ActorCritic` calls them. `contrast_rows` is `None` when neither trains the read. It holds the event's rows of the columns that can step (`reward_blocks`); `full_eligibility(kept)` lays it out over every row of the maps and all `reward_columns`, as a checkpoint keeps it, and `propose` takes either. |
| `end(batch, rows=None)` | Ends episodes and keeps the slots, as `Brain.reset(keep=("slots",))` does; the latest slot learns no successor. With `boundary` an end of every stream opens one boundary slot. |
| `weights(address, position=None, held=None)`, `position_term(head, event, cortex, rows=None)`, `ages()`, `buckets()`, `readback(graph, region, movement, head=0)`, `activity(state)` | Slot shares before head competition, with optional position scores and a mask of readable slots. The other calls give the position scores, ages, age buckets, association movement through a head's synapses and activity. |
| `attention_of(observations)` | A private read of slot shares. With strength it combines all heads. Otherwise it returns head zero's shares. Returns `None` for an empty bank or a different batch size. |
| `reset(batch, rows=None)`, `keep(rows)`, `snapshot()`, `restore(snapshot)`, `reading()`, `hold(reading)`, `branch()` | Stream bookkeeping; `branch()` is a copy that reads the live slots and writes none. The slot arrays are views a write changes in place; `snapshot()` returns arrays the next write leaves alone. |
| `Recall.COMPOSED`, `Recall.composed(named)`, `Recall.WIDE` | The settings a new brain's memory takes ([what `recall=True` gives a new brain](memory.md#what-recalltrue-gives-a-new-brain)), those settings beside the ones a caller named, and the observation-code width (4,096) above which `compose` asks for `code=units`, `recall=False` or `recall=True`. |
| `Recall.founders()`, `Recall.options()`, `Recall.setting(name, value)`, `Recall.removed(name)`, `Recall.ports(heads, next=True)`, `Recall.action_ports(heads, next=True)`, `Recall.position_count(position, capacity)`, `Recall.map_names(kind, head)` | The always-described genes, the options saved only where they differ, validation of one gene, the sentence that refuses a retired setting, the regions of each head's port and of its command, the number of age buckets, and the checkpoint names of one head's three maps of a kind (`"address"`, `"position"`, `"anchor"`, `"relative"`, `"slope"`, `"grid"`; head 0's bare, head h's with `_h`). |
| `grid_maps`, `grid_buckets()` | With `grid` every head's `(G_x, G_c, g)` maps, one column per residue of each modulus, and each slot's residues as columns of them, `(moduli, slots)`; empty without it |
| `strength`, `again`, `kept`, `depth`, `protected`, `HOLD`, `PROTECT` | [A slot's strength](memory.md#a-slots-strength-opt-in): the option and its two numbers, each slot's depth `(streams, slots)` (None without the option), the newest slots of a full bank no drop reaches (`PROTECT`, .5, of the capacity) and the capacities of moments a depth below `kept` is kept over (`HOLD`, 8). With `strength`, `snapshot()`, `restore()`, `keep()` and `arrays()` hold the depths, `ages()` gives a slot's rank past the protected share, and `attention_of` sums the heads' shares per slot for renewal, importance and release. `window` above 1, `action` and `when` are refused |
| `importance`, `importance_most`, `worth`, `worth_stats` | [Importance](memory.md#a-slots-importance-opt-in) requires strength. It adds up to `importance_most` tellings. `worth` holds one value per key coordinate. `worth_stats` holds the count, mean and mean square of the scores. Both are `None` when disabled. |
| `mark(awaits)`, `paid(salience, released=None)` | The brain marks the read behind a sampled act. A greedy act clears it. Payment credits the marked read with one finite, nonnegative salience per stream. The optional boolean vector `released` selects the streams that give up depth. A pending action saves both the mark and the attention over slots. |
| `consolidation`, `USED`, `silenced(drive)`, `release(attention, rows=None)` | [Consolidation](memory.md#consolidation-what-the-memory-is-used-for-often-opt-in) requires importance. `silenced` copies a drive with all recall heads silent. Below a need of `USED` (0.05), a paid act releases its read. `release` multiplies each slot's depth by `1 - attention`. Supply a finite fraction in [0, 1] per stream and slot, optionally selecting streams with a boolean vector. |
| `match` | [A cache's read](memory.md#a-caches-read-opt-in): above 0 (it needs `strength` and lies below `again`) a read, its lessons and the reward's step take only the slots whose key is alike the moment's at `match` or more and below `again`; a moment with none reads silence |
| `told`, `focus`, `anchor_maps`, `relative_maps`, `slope_maps`, `anchored_buckets(rows=None)`, `relative_buckets(rows=None)`, `when_regions(heads)`, `when_features`, `when_width`, `RELATIVE`, `SLOPE` | The options' state: each stream's moments told in its episode and the age of the slot its previous read attended most (`-1` before a read); one `(E_x, E_c, e)`, `(Q_x, Q_c, q)`, `(S_x, S_c, s)` map per head for the anchor, the relative read and the slope (empty lists without the option); each slot's anchored and relative bucket per stream; the when regions' names, the features a read delivers per slot (two of its age, with the anchor two more of its place) and their count; the relative offsets kept apart (8) and the slope's age scale (8). |
| `attended_heads`, `head_map(head)`, `head_maps`, `position_map(head)`, `position_maps`, `position_buckets` | Every head's attention of the latest read, head 0's first (None before a read, when the read found no slots, and once the streams changed); one head's address map `(w_x, w_c, b)` and every head's; one head's position maps `(P_x, P_c, p)` (refused at `position=0`), every head's (empty at `position=0`), and their number of age buckets. |
| `RUNTIME`, `CONSTRUCTION`, `OPTIONS`, `CONSTRUCTION_OPTIONS`, `SAVED`, `RETIRED` | Class tables: retunable genes, construction genes, the options and those fixed at construction, the keys a memory always describes and saves (the founders and the constants `heard` 1.0 and `address_temperature` 0.1; the third constant, `window_decay` 1.0, is not saved) and the retired settings (each with the release that retired it, the one saved value a file loads at and what the memory does instead). |
| `keys`, `values`, `nexts`, `held`, `previous`, `ended`, `past`, `heads`, `address_width`, `neurons`, `streams`, `slots`, `to_dict()` | State arrays and sizes. |

```text
FastSynapses(pre, post, decay=1.0, rate=1.0, amplitude=1.0, normalize=False,
             replace=False, rule="hebb", separator=None, writes=0)
SynapticMemory(pre, post, decay=0.9, rate=1.0, amplitude=1.0, normalize=False,
               replace=False, rule="delta", separator=None, writes=0,
               consolidation=0.05, gate_noise=None, maturity=None, fade=0.0, fade_keep=0.0,
               fade_depth=None, fade_recent=None)
PatternSeparator(inputs, expansion, winners, seed=0, center=0.0, fan_in=0, cover=0)
```

`FastSynapses` is one mutable `(pre, post)` matrix per stream: `observe(key, value,
write=None)`, `recall(key)`, `update(state, write=None, post=None)`, `read(drive)`,
`stimulate(drive, inplace=False, key=None)`, `reset(batch, rows=None)`, `keep(rows)`,
`key_width`, `to_dict()`. `rule="delta"` refuses `normalize`, `replace` and rates outside
`[0, 1]`. `SynapticMemory` (in `cadence.memory`) adds a persistent `consolidated` matrix
shared across streams: `observe(..., *, salience=None, value_mask=None)`, `reset` keeps the
consolidated synapses, `clear()` erases both, `salience_vector(salience, batch)` validates a
salience; it refuses any `rule` but `"delta"`, a `consolidation` outside `[0, 1]` and a
`separator` with nonzero `center`. With both `gate_noise` (a nonnegative `(key_width, post)`
array, each record's noise scale) and `maturity` (a `Maturity`) set, its writes are
surprise-gated ([maturity](memory.md#maturity-and-surprise-gated-writes)); a composed brain
with `maturity=True` sets them on its place records, shares its actor's `Maturity` with them and
saves `gate_noise` with `arrays()`. `GATE_WIDTH` (2.0) and `GATE_RATE` (0.05) are the gate's
constants. `fade` (`memory_fade`) fades idle records by `fade_moment(key)`, and `fade_keep`
(0, off) is the depth past which a coordinate's records stop fading; it refuses a `fade_keep`
without a `fade`.
`PatternSeparator` codes keys by a fixed random projection keeping `winners` of `expansion`:
`code(key, learn=False)`, `habituate(keys)`, `arrays()`, `channels`, `to_dict()`; it raises
`ValueError` for nonpositive sizes, `winners > expansion`, a `fan_in` or `cover` without room,
and `center` outside `[0, 1)`. All three: [standalone memory stores](memory.md#standalone-memory-stores); the
associative store: [memory](memory.md#associative-store-the-hippocampus).

```text
LongTermMemory(width, value_width, capacity, temperature=0.0, candidates=256, expansion=8192,
               winners=64, depth=2.0, idle=None, hold=None, revise=0.9, fade=True, seed=0,
               direct=None, dtype=float64, cosine=False, pairs=0, apart=0, blend=False,
               familiar=0.0, keep=0.0, forget=0.0, novelty=0.0)
LongTermRead(slots, weights)
```

`LongTermMemory` (in `cadence.longterm`) holds records, a key with a value, for one stream under a
budget of `capacity` slots; no `Brain.compose` setting builds it. `write(key, value,
recognised=None, source=None, surprise=None, spare=None, *, revisable=None) -> (slot, revised)`
rewrites the record whose key it recognises (cosine `revise`), else takes an empty slot, else the
most faded one (`fade=False`: the slot written longest ago), never one of the slots `spare` names
(records a caller still awaits something for; where every slot is spared it writes nothing and
returns `(-1, False)`); `revisable`, a function of candidate slots that marks the ones holding the
same event, leaves every other record unrecognised (a write that revises none takes a slot of its
own); `recognised` is a caller's recognition from its
own read (the slot, or -1 for none), and the write then reads nothing itself. `moment(awaited=None)`
fades the records by one moment; the slots `awaited` names are not forgotten. `surprise` (0 or
more) adds that many tellings to the record's depth; without it a store with `novelty` reads
it from its nearest record. A record's strength ([memory](memory.md#a-records-strength-opt-in),
#336, each off by default): `blend` (needs `cosine`) moves a record told again toward the new
take by `1 / (1 + deep)`; `familiar` adds `familiar * log(1 + deep)` to a read's scores;
`keep` is the depth at which a record is kept for good (it stops fading; a full memory replaces
the most faded record not kept, else the shallowest kept one); `forget` the fade at which a
record below it is forgotten (no read finds it); both need `fade=True`, and `kept` and `gone`
are their state, saved with `arrays()`. `read(cue, heads=1,
credit=True) -> LongTermRead` picks `candidates` slots by a sparse address of `winners` of
`expansion` units and reads them as the recall memory reads its slots, at `temperature` (0: each
head reads its first choice among the slots left, whole), scoring each by its key's dot product
with the cue or, with `cosine=True`, their cosine; a memory of at most `direct` slots
(twice the expansion unless given) scores every slot, and `credit=False` is a probe that deepens
nothing. `value(read, head=0)` is what a head holds, and `moment()` one moment of the stream:
with fading on, each unprotected slot's fade increases by
`1 / ((1 + (recent / 0.01) ** 2) * (1 + (deep / depth) ** 4))`. Recent use and depth decay
over `idle` (default `max(capacity / 16, 2)`) and `hold` (default `8 * capacity`) moments.
`to_dict()` gives the settings, `arrays()` the state and `restore(arrays)` takes it back.
Invalid shapes, counts or nonfinite records are refused before replacing the current records.
`address(key)` gives the units of a key. `keys`, `values`, `deep`, `recent`, `faded`, `norms`
(each key's length, held where
`cosine`), `count`, `writes`, `coarse` and `nbytes` are its state. `LongTermRead` holds the candidate `slots` and each head's `weights`, with
`first(head=0)` (-1 for a read of nothing) and `mass(slot, head=0)`. It raises `ValueError` for a
nonpositive size, a negative `temperature`, `candidates` or `direct`, `revise` outside `[0, 1]`, a
nonpositive `depth`, `idle` or `hold` of one moment or less, `winners` above `expansion`, a
`dtype` that is no floating type, and a key, value or cue of another shape or with a nonfinite
entry at the store's precision. `attend(slot, share=1.0)` credits a fraction in `[0, 1]`;
`retell(slot, surprise=None)` counts a telling plus any finite nonnegative surprise.
Both take a held slot, never the `-1` returned by an empty read.
[A long-term memory of records](memory.md#a-long-term-memory-of-records).

`pairs=units` (0: off) files a record under every pair of its `pairs` most driven units in a
table of cells (`cells`, `fills`; `dropped` counts the entries a full cell did not take), and a
cue's `winners` name the pairs a read looks under; the `candidates` slots found under the most
pairs are scored. `fill(keys, values, sources=None, chunk=1024)` writes rows of records told once
into empty slots and returns their slots. It checks the entire batch for finite rows before
writing; `chunk` is a positive integer. `rekey(slots, keys)` keys held records again, one row each, their
values, depths and uses as they were, files them under the new keys and counts them as writes
(for a caller whose code of meaning has moved). `read_each(cues, credit=True)` reads `cues[h]` with head `h`, and
`chain(cue, links, at=0, credit=True)` returns the reads of a chain, each value added to the next
link on coordinates `at : at + value_width`. `apart=width` (0: off) keeps a signature of each
write's `source` (`write(key, value, source=row)`, `signs`): a held key is revised only where the
signatures agree, and `read(cue, source=row)` takes its own among records that tie.
`LongTermMemory.COMPILED = False` reads the pairs through NumPy where Numba is installed. It
raises `ValueError` for `pairs` of 1 or above `winners`, a negative `apart`, a `source` without
`apart` or of another shape, a `fill` past the empty slots, and `cues` or `links` of another
shape. [A million records](memory.md#a-million-records-opt-in).

`Brain.compose(..., longterm=records)` builds a `LongTermRecords` (in `cadence.longterm`) as
`brain.longterm`: one `LongTermMemory` of `records` slots per stream (`stores`), keyed by the
brain's held message from a turn; it needs `message=units`, `message_boundary` and
`message_boundary_holds=True`. `longterm_heads` (1), `longterm_match` (0.75) and `longterm_turn`
(None) are construction settings, as are `longterm_pairs` (0; the address's `expansion` 16,384,
`winners` 256 and `candidates` 4,096 come with it) and `longterm_fade` (True), which build each
stream's store (`address()` names those that differ from the store's founders), and
`longterm_strength` (False; needs `longterm_fade`): each
stream's store keeps a record for good past `LongTermRecords.KEEP` (8) tellings and forgets one
below it that fades as far as its `hold` (8 capacities); a telling of a record as it holds itself deepens it,
a read deepens the record it delivers once its moment is accepted (a refused moment deepens
none, and a moment's later read takes the place of its earlier one), the records read store by
store, and `hear(x,
surprise=)` counts the brain's surprise as tellings ([a record's
strength](memory.md#a-records-strength-opt-in)); with `longterm_turn=channel` every moment with that input channel on is a
turn, a turn's key is the rare units of the message's codes heard since the last value
(`content(window)`), and `window`, `key`, `heard` and `moments` hold the streams' windows, their
keys and the units' counts. `longterm_distinct=share` (with `longterm_turn`) reads by codebook
entries weighted by their rarity among the stream's records (`codebook`, `sets`, `stamps`,
`weights(row)`, `entry(code)`, `entries`), the latest record holding `longterm_match` of the
cue's weight, and a second head chains from what the first record is about; each stream's records
are kept as lists, and `sets`, `wset` and `cue` build the tables of entries from them.
`longterm_best=True` reads the record holding the most of the cue's weight, the latest among
equals, and `longterm_rest=True` cues a second read with the first record's entries outside the
cue and the cue's entries the first record does not hold, the regions holding the chain from its
end (the answering record on `longterm`). `longterm_attention=rate` (None: off; with
`longterm_distinct`) builds a `RecordHeads` (in `cadence.record_heads`) as `attended`: each head
takes the question's next telling entry as its focus and reads a record of its own, the gates of
its learned map (`maps`) weigh the question's context entries, a head whose best record's level
falls short of `longterm_match` holds nothing, a head with no telling entry left follows the
head before it (a chain, laid on the regions from its end), and `Brain.lesson` steps the maps
(`heads_moved`, `heads_refused` in its report); `attended.fetch(focus, context=(), row=0)` reads
with a cue from the brain's own state (moments as inputs or codebook entries) and returns one
`Fetched` (`slot`, `level`, `content`, `context`) per head, changing nothing; `work` counts the latest read's accumulates and
`questions` and `asked_in` the questions heard. `longterm_motor=scale` (0.0: off) adds a plastic
projection from each head's region to the motor region. `read_slots` holds each head's
record at the latest read (-1 for none), `counts` the writes, revisions, statements agreed and
reads, and `clear()` empties every stream's records. `LongTermRecords.ports(heads)` names the
regions (`longterm`, `longterm_1`, ...). The streams' records are read, written and faded as one
bank (`batched`) where every key is of zeros and ones and every store scores every slot;
`BATCHED = False` reads them store by store, the reference the bank equals to the bit. The
records read and recognise by cosine (`LongTermRecords.STORE`). A brain with records saves `cadence-brain/4`
([checkpoint format](#checkpoint-format)); `grow` and `graft` refuse it in this version. [Long-term records](memory.md#long-term-records).

```text
cadence.stream.columns(index) -> slice | ndarray
```

`columns` returns a slice for a contiguous index.

## The learned code (`cadence.code`)

```text
LearnedCode(inputs, units, context, model, seed=0, fields=None)
```

The learned code region's tables and rules, built by `Brain.compose(..., learned_code=units)`
and held as `brain.learned_code`: `dictionary` `(inputs, units)` with unit-length columns,
`weights` `(units, context)` the predictor, `thresholds` `(units,)`, `read` (the gain the
sensory activation is read at, one over the activation one input at amplitude 1 gives, from
the model), the lateral `connectome`
and `graph` of the units (the sub-network a moment's code phase settles), `device` (the torch
device the phase runs on, `None` on the host) with `place(device)` (a torch device that has
float64, or `None` for the host; MPS is refused; a placement that fails leaves the region where
it was, on the device and the graphs it had). `lateral()`,
`lateral_efficacy()`, `gram()`; `stimulus(sensory, context)`, `prediction(context)`,
`settle(stimulus, warm, *, budget, tolerance, damping=3) -> Equilibrium`,
`code_of(activation)` (the rectified code at unit length, what the memories key on and the
first module reads), `residuals(sensory, activation, context)`; `standing() -> Nudge | None` (the region's quadratic boundary toward zero at gain
`top_down` over its units); `stability(v) -> int` (the halvings of the step the settled
code's competition is stable under), `rest_stability() -> int` (the same over every state
the region can reach, from the dictionary alone) and `restep(halvings)`, `halvings`; `learn(sensory,
activation, context, free=None) -> bool` (one step of every table from a settled moment,
each row an event; `free` the context-free code, whose activity the thresholds' share reads
and whose residual the repair reads), `install()`,
`take(dictionary, weights, thresholds)`;
`arrays()`, `genes()`, `to_dict()`, `parameters()`, `nbytes()`, `work` (settles, rows, sweeps,
capped settles, updates, and `repairs`, the unit-rows the repair lowered), `last` (the latest phase's sensory activation, context, activation,
prediction and, at a learned moment, the context-free code `free`); the constants
`TOP_DOWN`, `RATE`, `PREDICTOR`, `THRESHOLD`, `THRESHOLD_RATE`, `TARGET`, `REPAIR`,
`SILENCE`, `ACTIVE` and `IDENTITY`, held as the instance's attributes of the same names in
lower case, `learning` (False holds every table still) and `top_down` (0 is the control
without the top-down boundary) the two a reading or a control changes on a copy;
`DEVICE_BYTES` (the bytes the step's tests work within on a device, a row at the least).
Both step bounds include the supplied neuron model's synaptic `gain`; the standing
`top_down` anchor has its own gain. They bound negative modes only. A custom model
needs its largest slope-weighted coupling eigenvalue below one. A refused enclosing
action or outcome restores the previous code step; attempted-work diagnostics may advance.
`LearnedCode.founders()` and `LearnedCode.setting(name, value)` give and validate the one
setting, `fields`, which `GENES` names. Guide:
[the learned code](senses.md#the-learned-code).

## Population code (`cadence.tuning`)

```text
PopulationCode(ranges, per=16, floor=0.05, clamp=True)
```

A fixed code of continuous readings for a brain's senses: each reading's `(low, high)` range is
tiled by `per` inputs with Gaussian tuning curves one spacing wide, and a response under `floor`
reads zero. A value outside its range is read at the nearer end (`clamp=True`), or fades to
nothing past it (`clamp=False`). `code(readings)` takes `(readings,)` or `(rows, readings)` finite values and returns
`(rows, inputs)` rows; `inputs` is `per` times the number of readings, and `preferred` and
`spacing` hold the tuning. It refuses an empty or non-finite range, a range whose low is not
below its high, `per` under 2, a `floor` outside `[0, 1)`, a `clamp` that is no bool, and readings of another width or not
finite. It learns nothing and is not part of a checkpoint. Guide:
[continuous readings](senses.md#continuous-readings-a-population-code).

## Records of bound moments (`cadence.bound`)

```text
BoundRecords(named, key_width, inputs, capacity, *, voice=None, heard=None, seed=0,
             question=None)
```

A brain's records of its bound moments (`Brain.compose(bound=records)`, `brain.bound`): one
`LongTermMemory(cosine=True, revise=0.95, blend=True, keep=8, forget=8 * capacity)` in
`store`, keyed by the brain's code of each moment's senses: its learned code (keyed again from
each record's value whenever the code moves, `LongTermMemory.rekey`, and a moment told again
only where the record holds its fields alike and none the moment leaves silent, `by_content`),
or its fixed code with each sense at unit length. `complete(rows, codes)` fills the fields the rows leave silent,
`recall(row, code)` gives each field that comes back, `say(rows, codes)` the voice's choice
(`said_from`), `hear(rows, codes, surprise=None, acted=True, code_of=None)` writes the moment,
fades the records a moment and returns the slots written (a moment `acted` at becomes the one a
reward pays; with `code_of`, a record the moment told again is keyed by the blend it now holds),
and `pay(reward)` deepens that moment's records by `PAY` tellings a unit of reward, counted in
`paid`, or refuses a said record (`refused`) at a reward of zero or less. With `question` (a
field of `named` other than the voice's) `say` answers a moment that holds the question from
the records asked it (cosine `AGREE`), weighing each field by what the question asks about
(the field's mean cosine over the pairs of paid records of one sound less its mean over the
pairs of two sounds and of a paid record and a refusal of its sound, each pair once, from 0 to
1; a field no such pair holds 0 where another field of the records is held by one, every field
1 where none is); a group's match is the weighed cosine of the fields it shares over their
weight, or over the weight of the field of the moment asked about most where that is more, and the voice
passes over only the sounds refused under the question asked. `named(row, code_of)` and `salience(template, things)` give a heard name's pull
on the focus. The constants: `HEADS` 8, `NEAR` .7, `MATCH` .15, `AGREE` .8, `MOST`
.3, `ANSWER` .5, `KNOWN` .5, `PAY` 4, `NAMED` 8, `REVISE` .95, `KEEP` 8. Guide:
[records of bound moments](memory.md#records-of-bound-moments-opt-in).

## Senses for things and sound (`cadence.senses`)

```text
Things(fields, per=8, floor=0.05)
Ear(frames=16, bands=40, range=8.0)
```

`Things`: a `PopulationCode` a field; `widths` (the layout for `senses=`), `width`,
`rows(readings) -> {field: rows}`; an unknown field is refused by name. `Ear`: `width` (frames
times bands), `code(frames) -> (1, width)` for one utterance's log-mel frames `(time, bands)`,
`hear(audio, rate=16000)`, `codes(utterances)`; frames of another band count, or not finite, are
refused. Both learn nothing and a brain does not save them. Guide:
[a sense for things and an ear](senses.md#a-sense-for-things-and-an-ear).

## Modules (`cadence.modules`)

```text
cadence.modules.names() -> list[str]
cadence.modules.load(name) -> Map
cadence.load_module(path) -> Map or Module           # cadence.modules.load_file
cadence.modules.save(brain, path, *, name, inputs, published, regions=None, interface=None,
                     card=None) -> Path              # Brain.save_module
cadence.modules.host(module, brain) -> {region: population}
Module(record, arrays)
```

A module is a part that arrives as a file, one NumPy archive of arrays and one JSON record with
a checksum of every array and no pickled object. `load_module` reads either kind and runs
nothing from it: a map file (`cadence-space-map/1`, written by `Map.save`) as a
[`Map`](#the-map-of-things-cadencespacemap), a trained module (`cadence.modules.FORMAT`,
`cadence-module/1`, written by `save`) as a `Module`. It checks the record field by field and
every array against its checksum, and refuses a file by what is wrong with it (`ValueError`).
`Map.save`, `save_module` and `Space.save` write the whole file beside `path` and move it into
place, as `Brain.save` does: a save that fails leaves the file that was there. The path is used as
given.
`names` lists the modules the library ships and `load` returns one, a new object at every call,
refusing a name the library ships none by; the built-in `place` is a map. `host` names the
population of `brain` that holds each region of `module` and refuses a brain that lacks one or
holds it at another size.

A `Module` has `name`, `regions` (each region's size), `inputs` and `published` (region names),
`width` (the inputs it adds to an observation), `interface`, `card`, `record` and `arrays`.
`brain(*, backend=None, device=None, precision=None)` is the brain it was trained in, a brain of
its own at every call, and `columns(brain, prefix=None)` where its inputs lie in a brain's
observation. `Brain.compose(..., trained=[module])` builds a brain around it and
`Brain.graft(module)` grafts it; in a brain composed with `senses=` its inputs are the sense
`name`. A map joins a brain as `brain.space`: in `trained=`, by name or as an object, where the
brain reads it as the sense `space`, or assigned by hand. Guide:
[modules](modules.md#modules-parts-that-arrive-as-files).

## The map of things (`cadence.space.map`)

```text
Map(plane, cells=(32, 26), *, units=16, kinds=None, weight=3, codes=None, level=0.02,
    empty="near", reach=0.15, step=0.15, stride=0.5, margin=0.02, seed=0, values=None,
    trace=False, physics=None, backend="cpu", surprise=None, read="settled", overlap=0.0)
```

What is where, held in a sheet's own settled activity: `cells` of the `plane` (`(x low, x high,
y low, y high)`, metres) by `units` of a kind's code. Imported by name; `import cadence` loads
none of it. The map's graph has no taught synapse.

| Call | What it does |
| --- | --- |
| `moment(seen=(), heard=(), felt=(), lit=None)` | One moment: each sense's reports as `(kind, (x, y))`; `lit` the cells in sight, flags `(cells,)` or a function of `(points, 2)` places. A report writes its place on its kind's units; a thing whose held place the camera sees with no report is driven once onto the cells out of sight within `reach` (`empty="near"`; `"clear"` and `"keep"` are the other rules); sight only takes cells away from a thing in doubt |
| `where_is(kind) -> (things, 2)` | The places of a kind, by a settle with the kind's code as the cue |
| `what_is_at(place, within=None, *, cells=None) -> int or None` | The kind at a place, by a settle that keeps the cells around it, or the cells that `cells` flags (with `place` None) |
| `values_at(place, within=None, *, cells=None) -> dict`, `where_is_value(group, value) -> (things, 2)` | With `values={group: count}`: what the thing at a place is like, a value a group (None for a group held nowhere there), and the places of the things with a value. A report names its values as `(kind, (x, y), {group: value})`; they are carried and moved with the thing ([values carried with a thing](space.md#values-carried-with-a-thing)) |
| `thing_at(place, within=None, *, cells=None, body=(0.0, 0.0), heading=0.0) -> dict or None` | The one thing at a place, read whole for a brain that attends it: `kind`; `values`, each group's amounts as shares of the kind's own activity (a value written as a number reads one on its unit, a code as it was reported); `place`; and that place from the body, `bearing` (radians from `heading`, positive to the left) and `distance` (metres). None where the cells hold no thing. A report's value is a number or a code, one amount in 0 to 1 a unit of its group ([one thing, read whole](space.md#values-carried-with-a-thing)) |
| `things() -> list[dict]` | The inventory read off the map: `kind`, `place`, `cells`, `pieces`, `since`, `state` (`seen`, `heard`, `felt`, `held`, `near`, `not known where`; with physics also `moving`, with the entry's `velocity` in metres a moment) |
| `forecast(moments=1) -> Map` | With physics: a copy of the map that many moments on, as its physics predicts with nothing sensed. The map is left as it is and nothing is learned from a forecast; read the copy with `where_is`, `area` and `things`. Refuses a map without physics |
| `area(kind, rate=0.9)`, `sheet(kind=None)` | The smallest set of cells holding `rate` of a kind's activity; its activity as a picture |
| `observation()`, `reads()` | The map's input to the brain and the width of each part. By default these are `where` and `what`. With [`read="sheet"`](space.md#a-brain-that-holds-a-map) they are `sheet` and, for positive `overlap`, `fields`. |
| `reset()`, `arrays()`, `save(path, *, card=None)`, `Map.load(path, **settings)`, `Map.card_of(path)` | Clear or inspect the map, save it with checksums, reload with optional setting overrides or read its card. Loading refuses pickled objects, changed arrays and incompatible shapes. |
| `trajectory` | With `trace=True`, every region's activity by sweep of the latest settle |
| `surprise`, `moves(expected) -> (cells,)` | With `surprise=True` (or the genes of `Surprise` by name): a [`Surprise`](#surprise-and-the-focus-cadencesurprise) over the cells. Every moment reads how far it moved each thing from the sheet the map carried into it (with a taught physics, the sheet of `forecast(1)`), in units of `step`, a thing that appears or is gone moving 1, on the thing's cells; `surprise.last` holds each cell's surprise against its usual move. A forecast reads and teaches none. The map's activity is the same with and without it, and a map file keeps what each cell is used to. Refuses a value that is neither `True` nor a mapping of genes |

`sparse_codes(kinds,
units, weight=3, seed=0)` gives codes of `weight` units, any two sharing one at most. `Sense(map,
ranges, per, rate=0.3)` is a taught projection of a reading onto the map's cells (`teach`,
`named`). `cadence.modules.load("place")` and `cadence.load_module(path)` read a map file as a
`Map`; `Brain.save` and `Brain.load` keep a brain's `space`. Refuses a plane whose low is not
below its high, under 3 cells an axis, an `empty` other than the three, codes that are not zeros
and ones with a one in every row. Guide: [space](space.md).

### Learned physics on the map (`cadence.space.physics`)

```text
Physics(*, noise=0.01, line=30, surprise=3.0, settled=1.5, every=8, horizon=30, reports=10,
        prior=500.0, learning=True, arrays=None)
```

`Map(plane, physics=True)` gives a map a `Physics` at these settings, `physics={...}` settings
by name, and `physics=a_physics` one that several maps share. With it the map predicts where a
moving thing it cannot see has gone, by four numbers it learns while things move in view; an
untaught physics leaves the map as it is. The map then carries one more array, `motion` (what
the brain knows of each thing's motion, at the thing's cells), and its file keeps what the
physics learned.

| Read | What it holds |
| --- | --- |
| `map.physics.rest`, `leave`, `ahead`, `aside` | The four numbers acted on: the shares of moving things that come to rest and that leave their line in a moment, and how far ahead and aside a thing that left goes, as shares of its speed |
| `map.physics.describe()` | The four numbers, the speed of the things watched and the lessons taken |
| `map.physics.learning` | Whether lessons are taken; set it to `False` to read a taught physics without teaching it. A map file keeps it |
| `map.physics.taught`, `lessons` | Whether any lesson was taken, and how many |

Refuses a line under 3 reports, lessons under 1 moment apart or long, and under 3 reports
before a lesson. Guide: [learned physics on the map](space.md#learned-physics-on-the-map).

## Hearing, alignment and decoding (`cadence.speech.frontend`, `cadence.speech.align`, `cadence.speech.decode`)

Opt-in: `import cadence` loads none of them. Guide: [speech](speech.md).

```text
log_mel(audio, *, rate=16000, mels=40, frame=400, hop=160, fft=512, bank=None) -> (frames, mels)
mel_bank(mels=40, *, rate=16000, fft=512) -> (mels, fft // 2 + 1)
windows(frames, *, window=24, stack=4) -> (steps, window, mels)
Hearing(mean, std, window=24, stack=4, clip=3.0, scale=0.3)
Hearing.fit(utterances, *, window=24, stack=4, clip=3.0, scale=0.3, floor=1e-3) -> Hearing
LogMel(hearing, *, rate=16000, frame=400, hop=160, fft=512)
even_path(steps, transcript) -> (steps,)
forced_path(log_beliefs, transcript, *, blank=0, states=False) -> (steps,)
soft_path(log_beliefs, transcript, *, blank=0, sharpness=1.0) -> (steps, symbols)
soft_step(brain, rows, targets) -> report
log_beliefs(brain, utterances, *, hold=False) -> list of (steps, symbols)
Alignments(*, blank=0)
Alphabet(letters="abcdefghijklmnopqrstuvwxyz'")
collapse(symbols, *, blank=0) -> list[int]
greedy(log_beliefs, alphabet=None) -> str
WordBeam(words, *, counts=None, alphabet=None, beam=16, top=8, prior_weight=0.0, word_bonus=0.0)
```

The guide explains `log_mel` and `Hearing` under [hearing](speech.md#hearing-audio-as-an-image),
`Alignments`, `forced_path` and `log_beliefs` under
[training from transcripts](speech.md#training-from-transcripts), `soft_path` and `soft_step`
under [the soft lesson](speech.md#the-soft-lesson-every-path-of-the-transcript), and `Alphabet`, `collapse` and
`WordBeam` under [reading text](speech.md#reading-text-with-and-without-a-word-list), with their
settings and refusals in [one table](speech.md#settings-refusals-and-cost). The other five names:

| Name | Behaviour |
| --- | --- |
| `frontend.mel_bank` | The triangular filters, evenly spaced on the mel scale from 0 Hz to half the rate, that `log_mel` sums a frame's power spectrum through. `log_mel(audio, bank=bank)` takes a bank built once. Refuses fewer than one band, a rate that is not positive and a spectrum of fewer than two points. |
| `frontend.windows` | The `window` latest frames at the end of each step of `stack` frames, the first frame repeated before the audio began, each window less its own mean; a trailing part of a step is dropped. `Hearing.rows(windows)` standardizes them, and `Hearing.steps(frames)` does both. Refuses frames that are not `(frames, mels)` with at least one frame, and a window or stack that is not a positive integer. Fewer than `stack` frames give zero steps. |
| `frontend.LogMel` | `log_mel` at named settings joined to a `Hearing`: samples in, a brain's rows out. `steps(samples)` gives the rows of `hearing.steps(log_mel(samples))`, with `log_mel(samples)`, `rows(held)` and `shape` beside it; `window` and `hop` hold a frame's length and stride in samples, `stack` and `frames` the frames of a step and of its window. |
| `align.even_path` | Each step's symbol on an even split of the steps among the transcript's symbols, with no blank: the path `Alignments.even` keeps before the brain believes anything. Refuses fewer than one step, an empty transcript and symbols that are not whole numbers from zero. |
| `decode.greedy` | The text of the most believed symbol at each step, repeats and blanks collapsed: `alphabet.decode(collapse(...))` of the beliefs' argmax, with `Alphabet()` where none is given. |

## Corrections and streaming (`cadence.speech.correct`, `cadence.speech.stream`)

Opt-in: `import cadence` loads neither. Guide: [speech](speech.md).

```text
Rehearsal(rows=3, weight=0.25, budget=64 * 2**20, seed=0)
StreamReader(brain, hearing, *, alphabet=None, words=None, temperature=None)
```

`Rehearsal` keeps earlier utterances in a bank: `remember(rows, labels)` adds one (`rows` a finite
`(steps, inputs)` array, one nonnegative integer label a step); when the bank would pass `budget`
bytes, utterances chosen at random (seeded) leave it; `len()` and `nbytes` report it.
`correct(brain, rows, labels)` resets the brain and hears the utterance as one stream beside
`rows` banked utterances (those of its length first, then the nearest), each step a
`lesson(..., weights=)` before a greedy `act`: the correction at weight one, the banked utterances
at `weight`, every stream past its own last row at zero. It leaves the brain at rest and returns
the streams, the steps, the lessons a learning phase refused and the actions taken on the
correction. Refused with `ValueError`: negative `rows` or `weight`, a budget of no bytes, an
utterance larger than the budget, labels not one a step, banked rows of another width.
The bank keeps its own copy of each utterance and `chosen` returns copies: an array filled again
after `remember`, or a selection changed, leaves the bank and its `nbytes` as they were.
`correct` checks every step as the brain's `lesson` and `act` take it before it resets the brain:
what the brain would refuse at any step is refused whole, and the brain, its streams and the
bank's draws are as they were. A settle the brain refuses while the correction is heard ends it
there: the lessons before it stay learned, the brain is left at rest, and the error's note names
the step and the steps taught.

`StreamReader` runs one stream of `brain` on audio heard through a `frontend.Hearing`.
`push(samples)` takes the next 16 kHz samples in blocks of any size and returns the text its
answers add (repeats and blanks collapsed); `text()` is the transcript so far, `finish()` the
transcript read by `words` (a `decode.WordBeam`) where one is given; `actions` and `beliefs` hold
each step's answer and log beliefs; `latency()` the median and 95th-percentile seconds per step
and the seconds per second of audio for the current utterance. `reset()` begins a new utterance
and clears the readings. Its rows are those of `hearing.steps(log_mel(audio))` for the whole
recording. The reader uses `words.alphabet` when `words` is a `WordBeam` and `alphabet` is omitted.
It raises `ValueError` for multiple motor slots, a motor count that differs from the alphabet
size, conflicting alphabets, nonfinite samples or a temperature outside the finite positive
range. If processing stops at a refused settle, call `push([])` after fixing its cause to resume
at that step. Completed steps are kept.

## Learning (`cadence.learning`)

```text
LearnerConfig(beta=0.1, eta=0.2, eta_bias=None, free_steps=100, nudged_steps=50,
              tolerance=1e-4, nudge="cross_entropy", temperature=0.2, normalize=0.0,
              normalize_floor=1e-3, momentum=0.0, scale_cap=8.0, qualified=False,
              damping=3, surprise=False, surprise_share=False, normalize_relative=0.0,
              nudged_fixed=False, drive_budget=0.0, credit_window=0, credit_calibration=0,
              credit_transport=0.0, rehearsal=0.0, rehearsal_capacity=512,
              fast_settle=False, compiled_moment=False, surprise_slots=False)
Learner(brain, outputs, config=LearnerConfig(), plastic_synapses=None,
        plastic_neurons=None, reciprocal=True, tie_groups=None,
        synapse_rate=None, slots=1, updates=0, contrast_updates=0)
```

Every field is explained in [every knob](settling.md#7-every-knob). `eta_bias=None` derives
`eta / 10`. Construction warns (`RuntimeWarning`) when `eta_bias` exceeds a positive `eta`,
when `normalize > 0` with a rate above 0.05
([rates under normalization](teach.md#rates-under-normalization)), and when
`qualified=True` with `nudged_steps < free_steps`
([qualified budgets](settling.md#qualified-teaching-budgets)). `beta`, `momentum` and `scale_cap`
are constants of a composed brain (0.1, 0.9 and 8.0; `learning_beta`, `learning_momentum` and
`learning_scale_cap` are refused by name); a `LearnerConfig` given to `Brain.compose` or
`retune` is the expert route and keeps them as given.
`rehearsal` above zero: a composed brain replays, after each lesson, that many times the lesson's
rows again (at least one row), each with its episode, drawn from a reservoir of
`rehearsal_capacity` rows, a uniform sample of every lesson row (`Brain.rehearsal_moments`,
`rehearsal_labels`, `rehearsal_seen`, `rehearsal_draws`); a learner alone replays nothing
([teach several types in sequence](teach.md#teach-several-types-in-sequence-rehearsal)).

| `Learner` member | Behaviour |
| --- | --- |
| `step(drive, labels, warm=None, weight=None, *, answer=None, targets=None) -> (LearnedState, report)` | Free phase, nudged phase(s), one update. `targets` with `labels=None` pulls toward a distribution per row (`soft_targets`), every row taught under `surprise`. A refused qualified phase raises `LearningPhaseError` and changes nothing. |
| `free(drive, warm=None)`, `nudged(drive, free, target, sign=1.0, weight=None)`, `targets(labels)`, `soft_targets(probabilities)`, `nudge_for(target, beta, weight=None, apical_gain=None)` | Run one phase, construct per-neuron targets from labels or a distribution, or build a `Nudge`. |
| `contrast(free, nudged, opposite=None)`, `contrast_rows(free, nudged, opposite=None)`, `update(free, nudged, opposite=None, *, share=1.0)`, `apply(delta_scale, delta_bias, usual=None)` | Read the contrast in aggregate or per row, or apply an update. With `usual`, one activity a neuron, each bias also takes back the drive its neuron's synapses gain at that activity, as the composed actor's step does. `share` scales the optimizer step while preserving the full contrast and running moments. `update` does not check qualification. |
| `calibrate(drive, *, level=None, grid=None) -> float` | Picks the global gain by the free output operating point; reports in `last_calibration`; raises `RuntimeError` without a usable candidate and changes nothing ([calibration](settling.md#calibrating-the-operating-point)). |
| `predict(drive)`, `accuracy(drive, labels, batch=256)`, `parameters()`, `to_dict()` | Readout, score, plastic parameter count. |
| `save(path, *, compressed=True)`, `Learner.load(path, *, backend=None, device=None, config=None, precision=None)` | [Checkpoints](#checkpoints-cadencecheckpoint). |
| `Learner.sharing(other, outputs, **options)`, `holder`, `brain` | A second learner on the same `GraphHolder` ([two learners](settling.md#two-learners-on-one-graph)). |
| `reverse`, `velocity`, `velocity_bias`, `second_moment`, `second_moment_bias`, `output_index`, `updates`, `contrast_updates` | Reverse-synapse index (-1 for none), optimizer state, counters. |

Construction refuses duplicate reciprocal pairs (`ValueError`; merge with
`Connectome.from_synapses` or pass `reciprocal=False`).

`GraphHolder(brain)` holds the graph that learners on it share. `LearningPhaseError(phase,
phases, hint=None)` is a `RuntimeError` carrying `phase`, `phases`, `report` and `hint`.
`cadence.learning.LearnedState(free, nudged, opposite=None, taught=None)` is what `step`
returns; under `surprise`, `taught` marks the taught rows.

| Function | Behaviour |
| --- | --- |
| `layered(inputs, hidden, outputs, *, density=0.3, feedback=1.0, lateral=0.0, seed=0, count=1.0, init=1.0, skip=False, skip_init=None, excitatory_forward=False) -> Connectome` | Populations `input`, `hidden`, `output` ([every knob](settling.md#7-every-knob)). |
| `embedded(vocabulary, positions, dim, hidden, outputs, *, seed=0, init=1.0) -> (Connectome, tie_groups)` | A one-hot token window through one shared embedding. |
| `learning_neuron_model(gain=1.0, *, slope=1.0, leak=0.1, dt=0.5, stimulus_amplitude=1.0) -> NeuronModel` | Responsive starting settings for local learning. |
| `calibrate_bias(brain, drives, targets, *, per_neuron=False, rounds=3, span=(-6.0, 6.0), iterations=16, steps=100, tolerance=1e-4, qualified=False, damping=3, report=None) -> ndarray` | Candidate biases by coordinate bisection toward target mean activations; the graph is unchanged. `qualified=True` raises `RuntimeError` on a refused solve; nonfinite states always raise. |
| `naive_efficacy(connectome, plastic) -> ndarray` | Efficacies giving every plastic synapse class the same weight. |
| `preflight(brain, outputs, plastic, drives, *, level=0.5, saturation=0.02, shared_max=0.25, eligibility_min=10, steps=100, tolerance=1e-4) -> dict` | Pre-lesson checks: saturated readouts, shared sender codes, too few eligible synapses, indistinct drives; `warnings` names the repair ([check before the first lesson](reward.md#check-before-the-first-lesson)). |
| `seam_report(connectome, pre, post) -> dict` | `classes`, `synapses`, `coverage_pre`, `classes_per_post`, `median_count` of a plastic seam ([connectomes](anatomy.md#brains-from-a-connectome)). |

## Checkpoints (`cadence.checkpoint`)

```text
save(learner, path, *, compressed=True) -> Path
load(path, *, backend=None, device=None, config=None, precision=None) -> Learner
```

Also `Learner.save` and `Learner.load`. One `.npz` with the connectome, efficacies, gains,
biases, neuron model, configuration, outputs and slots, plasticity masks, ties, synapse rates,
optimizer state and update counts, replaced atomically. `config` replaces the saved
configuration; `backend`, `device` and `precision` may differ from the saved ones. Separate
`FastSynapses`, `Trace` and `ActorCritic` objects are not saved; use `Brain.save` for a
composed brain. The format is `cadence-checkpoint/2`, and `cadence-checkpoint/5` for a graph
with an apical compartment (which adds the compartment's synapses, pools, fraction and floor)
or a learner at the projection-relative floor or fixed nudged phases. Every other format is
refused: the message for `/1` and `/3` names cadence 0.94.0, which loads `/1`, and the one for `/4`
names the release that retired its setting ([CHANGELOG](../CHANGELOG.md)).

## The agent (`cadence.plasticity`)

```text
ActorCritic(learner, critic, config=None, seed=0)
ActorCriticConfig(gamma=0.99, lam=0.9, eta=0.5, eta_bias=None, eta_critic=0.05,
                  dopamine_cap=1.0, eligibility_steps=None, hold=None, entropy=0.0,
                  consolidation=0.0, centred=True, keep=0.0)
Maturity(scale, recovery, use=0.0)
```

The reward learner of a stream: a `Learner` whose outputs are the actions, a learned linear
critic on the `critic` neurons, eligibility traces and a dopamine signal. Fields, the report
and the decision contract are in [learning from reward](reward.md#settings). `dopamine_cap`,
`eligibility_steps` and `centred` are constants of a composed brain (10.0, 12 and `True`), refused
by their `actor_` names; an `ActorCriticConfig` given as `reward=` is the expert route and keeps them
as given. `hold`, `entropy`, `keep` and
`consolidation` are a composed brain's opt-ins `actor_hold` ([a reward many moments after the
decision](reward.md#a-reward-many-moments-after-the-decision)), `actor_entropy`
([exploration](reward.md#exploration-over-long-reward-lives-opt-in)), `actor_keep` ([a choice that
lasts](reward.md#a-choice-that-lasts-opt-in)) and `actor_consolidation`
([consolidation](reward.md#consolidation-opt-in)).

| Member | Behaviour |
| --- | --- |
| `act(drive, greedy=False, temperature=None, *, bias=None) -> action` | One free phase and a draw per slot. `bias` adds a finite `(batch, motor)` vote before each softmax; eligibility scores the readout's own policy. A greedy act drops the pending action, so `learn` refuses until a sampled act; the decaying traces are kept. |
| `learn(reward, done, next_drive, bootstrap=None, *, observed=None, warm=None) -> dict` | The TD error made into dopamine and written through the eligibility. At least one row must be `observed`. `bootstrap` applies only to `done` rows: a truncated row passes `done=True` with the value of its last observation (`value_of`) as `bootstrap`; other `done` rows bootstrap from zero. |
| `fade(done=None)` | One moment without a new eligibility: every trace decays by `gamma * lam`. |
| `probabilities(state, temperature=None, *, bias=None)`, `value(state)`, `value_of(drive)`, `settle(drive)` | Policy, critic value, a cold settle. |
| `reset()`, `parameters()`, `to_dict()` | Clears cache, eligibility and salience; keeps learned parameters. |
| `state`, `salience`, `memory`, `trace`, `trace_memory` | The latest free phase; per-sender salience weights; a memory with learned parameters (`Recall`) and its eligibility. |
| `dopamine` | The latest outcome's dopamine, one per stream; `None` before the first since the brain was composed or loaded. |
| `maturity` | The brain's `Maturity` with `maturity=True` ([reward](reward.md#maturity-opt-in)), else `None`: `learn` multiplies the synapse and bias steps by its `factor()` and adds the step applied to its `use`. |

`Maturity` is the slow variable of a mature brain: `scale` and `recovery` (the `retune` settings
`maturity_scale` and `maturity_recovery`) and `use`, at most `LIMIT` (1e64, where the factor's
power stays finite at every scale); `factor()` is `1 / (1 + (use / scale) ** ORDER)` (`ORDER`
4.0); `relax()` keeps `1 - 1 / recovery` of `use`; `to_dict()` is what a checkpoint saves. The
class validates nothing itself: `compose`, `retune` and `Brain.load` validate its fields.

Construction warns when `eta_bias` exceeds a positive `eta`.

## NeuralGraph (`cadence`)

```text
NeuralGraph(connectome, neuron_model, *, backend="cpu", efficacy=None,
            log_gain=None, bias=None, device=None, dense_limit=2048,
            layout=None, precision=None, apical=None)
```

The runnable graph of graded neurons ([how the graph settles](settling.md)). `efficacy`
defaults to the connectome's signs, `log_gain` and `bias` to zero. Graphs whose dense blocks
fit in `dense_limit` squared entries use the [block transport](#blocks-cadenceblocks);
`layout` passes a precomputed cut. `precision` (torch only) is `"float32"` or `"float64"`
([backends](backends.md)). `apical` (an `Apical`) lands some synapses on an apical
compartment ([the apical compartment](anatomy.md#the-apical-compartment)). Parameter arrays are
read-only; assign whole validated arrays to
`efficacy`, `bias` or `log_gain`, or use `with_parameters`. Nonfinite values are refused
before any change.

| Member | Behaviour |
| --- | --- |
| `settle(stimulus=None, *, steps=60, state=None, mask=None, trajectory=False, nudge=None, tolerance=None) -> BrainState` | A list of neurons at full amplitude, a `{neuron: level}` map or a dense drive vector. A positive `tolerance` stops once no activation moves more. |
| `settle_batch(drive, ...) -> BrainState` | The same for `(batch, n)` drives. `mask` is `(n,)`, `(1, n)` or `(batch, n)` in `[0, 1]`. A drive that is not finite is refused as a host array, a torch tensor or an MLX array. |
| `equilibrate(drive, *, budget=512, chunk=32, tolerance=1e-5, state=None, mask=None, nudge=None, damping=0, fast=False) -> Equilibrium` | Settles until the equation residual is below `tolerance`, checked per chunk; up to `damping` halvings of the step share the budget. |
| `residual(drive, state, *, nudge=None, mask=None, on_device=True, own_precision=False, per_unit=False) -> ndarray` | Per-row fixed-point discrepancy; no state change. `own_precision` checks an unread float32 torch state in float32. `per_unit=True` gives each neuron's signed error of the potential equation instead, `(rows, neurons)`, on the float64 CPU reference: what a settle from `state` under `drive` repairs, neuron by neuron. |
| `apical_gain(drive, state, *, own_precision=False) -> ndarray or None` | The apical compartment's gain per row and pool at `state`, what a nudged settle from it holds; `None` without the compartment. |
| `stimulus_vector(stimulus)`, `stimulus_levels(levels)`, `readings(state, names, i=0, level=0.5)` | Drive construction ([pattern targets](settling.md#pattern-targets)); population readings. |
| `with_parameters(*, efficacy=None, log_gain=None, bias=None)`, `weights`, `dense()`, `to_dict()` | A new graph; effective drive per synapse; the `W[pre, post]` matrix. |
| `contrast_on_device(plus, minus)` | The learning contrast on the accelerator, or `None`. |
| `calibrate_transport(batches=(1, 16, 64, 256), *, name=None) -> dict` | Torch only. Chooses the transport's kernels from measurements on this device, once per graph shape, device and precision, and keeps the plan; `name` repeats a stored plan and `"rules"` returns to the rules ([choosing kernels by measurement](backends.md#choosing-kernels-by-measurement)). |
| `connectome`, `neuron_model`, `layout` | The topology, the model and the block cut in use. |

Nonfinite drives and warm states are refused. Convergence of a solve says nothing about
stability, uniqueness or task quality ([the certificate](settling.md#the-settling-certificate)).
`Equilibrium`, `Apical` and `Nudge` are imported from `cadence.brain`.

| Type | Fields |
| --- | --- |
| `BrainState(v, activation, adaptation, steps, trajectory=None, activity_change=None, device=None, discarded_steps=0)` | `(n,)` or `(batch, n)` arrays; `row(i)`, `mean(members, i)`, `fraction_active(members, level, i)`, `active(level, i)`, `batched`. `attempted_steps = steps + discarded_steps` includes CUDA tolerance lookahead beyond the returned state. `part(index)` reads the index at every call, so an index written in place names the neurons it holds now; a mask or a slice reads the whole activation on the host; the returned array is the caller's. The arrays of a state that rests on a device are copies: a write to one makes the host arrays the state (`device` is then `None`) ([state and production integration](contracts.md#state-and-production-integration)). |
| `Equilibrium(state, residual, steps, tolerance, residual_checks=0, damping_halvings=0, stagnation_checks=0, row_sweeps=None)` | Per-row `converged` and `qualified` (the residual within `tolerance`); `steps` counts local sweeps; `damping_halvings` is the final halving index. |
| `Apical(synapses, groups, fraction, floor=1.0)` | `synapses` a bool per synapse, `groups` an int64-representable pool per neuron (`-1` none); `drive(basal, raw)` the normalized apical drive, `members`, `check(synapses, neurons, post)`, `to_dict()`. Checkpoint loading applies the same strict types and rejects coerced or incomplete topology. |
| `Nudge(target, mask, beta, softmax_temperature=None, weight=None, groups=None, anchor=None, anchor_gain=None, apical_gain=None)` | Extra drive `beta * mask * (target - s)`, or against `softmax(s / T)` per group; `weight` scales rows. `anchor` and `anchor_gain` (supplied together, finite, gain nonnegative per neuron) add `anchor_gain * (anchor - s)`, unscaled by `beta`, mask or weight. `apical_gain` (`(batch, pools)`, nonnegative) is the apical compartment's gain the settle holds. `drive(s)`. |

`available_backends() -> dict` names the backends that import here, with the device and
default precision each would use, such as `{"cpu": "numpy float64", "torch": "mps float32"}`;
MLX answers from a child interpreter ([backends](backends.md#choose-a-backend)). `ep_structure` and the settling
certificate are in [Certificate](#certificate-cadencecertificate).

## Connectome (`cadence.connectome`)

```text
Connectome.from_synapses(n, *, pre, post, count=None, sign=None, populations=None,
                         label="connectome", min_count=0.0) -> Connectome
```

Parallel synapses merge (counts add), autapses and synapses below `min_count` drop, and the
arrays are sorted by `(post, pre)`. A population is held ascending, each neuron once; a sequence
given in another order warns (`RuntimeWarning`), since a brain's inputs and actions take its
neurons in that order, and a set states no order. Fields `n`, `pre`, `post`, `count`, `sign`,
`populations` and `label` are read-only. `members(*names)`, `with_populations(**populations)`,
`in_degree()`, `out_degree()`, `synapses`, `summary()`, `digest()` (SHA-256 of the arrays).
Guide: [brains from a connectome](anatomy.md#brains-from-a-connectome).

## Neuron model (`cadence.neuron`)

```text
NeuronModel(dt=0.2, slope=4.0, threshold=1.5, gain=0.02, stimulus_amplitude=3.0,
            adaptation=None, leak=0.0)
Adaptation(tau_steps=50.0, strength=1.0)
```

The graded neuron: `activation(v)` is a rectified re-based sigmoid that publishes zero at
rest, `slope_at(v)` its derivative, `rest_emission` the raw value subtracted at rest;
`replace(**changes)`, `to_dict()`. `Adaptation` is a slow per-neuron variable
([activation and adaptation](settling.md#activation-and-adaptation)).

## Blocks (`cadence.blocks`)

```text
layout(connectome, *, max_pairs=256) -> Layout
BlockTransport(layout, flat, pairs=None)
block_contrast(layout, s_plus, s_minus, divisor=1.0) -> ndarray
```

`layout` cuts the neurons at the boundaries of contiguous populations and pairs the ranges
that carry synapses; with no contiguous populations or more than `max_pairs` blocks it is one
full block. Past `max_pairs` it warns (`RuntimeWarning`) with the block count and keeps the
count as `Layout.fragments` (0 for a layout as cut): the one block has `n * n` entries, a
graph past `dense_limit` then settles on the sparse path, and what reads the layout's
projections finds one over the whole graph. Many small populations that only wired a
connectome reach it: drop them from the developed connectome
(`Connectome(c.n, c.pre, c.post, c.count, c.sign, kept)`) for the same synapses on a block
layout. `Layout` has `starts`, `pair_pre`, `pair_post`, `offset`, `edge_index`, `ranges`,
`pairs`, `size`, `bounds(k)`, `sources()` (ranges receiving no synapses),
`parallel_synapses` (distinct synapses sharing a matrix entry), `flat(weights)`,
`blocks(flat)`, `block_of_edge` (the block of each synapse) and `to_dict()`.
`BlockTransport.synaptic_input(s)` sums the blocks `pairs` names (every block by default) and
reuses the product of every source range that did not move since the previous call. `block_contrast` is the
learning contrast as one Gram product per block.

## Certificate (`cadence.certificate`)

```text
certificate(brain) -> Certificate
Certificate(row_mass, lipschitz, dt, adaptation)
row_mass(brain) -> float
lipschitz_constant(model) -> float
ep_structure(brain, *, fixed_inputs=(), tolerance=1e-12) -> EPStructure
```

`Certificate` (frozen) has `rate` (`1 - dt * (1 - lipschitz * row_mass)`), `certified`
(`rate < 1` and no adaptation), `mass_limit`, `error_bound(movement)`,
`apriori_bound(first_movement, steps)`, `steps_for(change, tolerance)` (raises `ValueError`
when uncertified) and `to_dict()`; construction requires finite values, `row_mass >= 0`,
`lipschitz > 0` and `dt` in `(0, 1]`. `EPStructure` (frozen) reports `fixed_inputs`,
`free_neurons`, `free_asymmetry`, `fixed_incoming_mass`, `adaptation`, `tolerance` and
`compatible`, which covers structure only. `certificate` and `ep_structure` raise `ValueError`
for apical graphs; their plain-sum arguments do not cover state-dependent compartment gains.
Guide: [the settling certificate](settling.md#the-settling-certificate),
[equilibrium-propagation scope](settling.md#equilibrium-propagation-scope).

## Neuron-by-neuron reference (`cadence.reference`)

```text
cadence.reference.settle_neuron_by_neuron(connectome, neuron_model, stimulus, *, steps,
    log_gain=None, bias=None, efficacy=None) -> (trajectory, Ledger)
conformance(brain, stimulus, *, steps=60) -> dict
```

The reference settles one neuron at a time, each reading only its own state and synaptic
input, and counts one transmission per declared synapse per step. `conformance` runs a brain
against it on the same stimulus and returns `backend`, `steps`, `max_abs_deviation`, `ledger`
and `final_active` (neurons at or above 0.5).
`Ledger(declared_synapses, steps=0, transmissions=0, undeclared=0)` has `clean` and
`to_dict()` ([conformance](backends.md#residual-checks-masks-and-conformance)).

## Regions and genome (`cadence.regions`, `cadence.genome`)

```text
Region(name, size=0, circuit=None, inputs=None, outputs=None)
cadence.regions.visual_cortex(height, width, *, channels=1, features=8, field=3,
    stride=1, init=1.0, seed=0, name="visual")
cadence.regions.cortex(size, *, lateral=0.0, name="association")
cadence.regions.motor_cortex(actions, *, lateral=0.0, name="motor", slots=1)
cadence.regions.prefrontal_cortex(holds, *, name="prefrontal")
cadence.regions.slot_sizes(actions, slots) -> list[int]
```

A blank region has a `size`; a designed one a `circuit` whose `inputs` and `outputs`
populations receive and send projections. `designed`, `neurons(population=None)`,
`to_dict()`. `visual_cortex` has populations `input` (pixels, row by row) and `output`
(`features` maps of `field`-square windows). A nonzero `lateral` connects every pair of
neurons with that weight (negative inhibits): all of a `cortex`, fixing its size, or each
slot of a `motor_cortex`, whose population is `actions`. `slot_sizes` refuses slots that do
not divide or add up to `actions`. `prefrontal_cortex` has one neuron per neuron it holds. Guide:
[write a cortex](anatomy.md#write-a-cortex).

```text
Projection(pre, post, density=1.0, sign=0.0, scale=1.0, count=1.0, reciprocal=True,
           tied=(1, 1))
Genome(regions, projections, label="genome")
Genome.tied -> {(pre, post): (blocks of pre, blocks of post)}
cadence.genome.tie_groups(connectome, tied) -> int per synapse, or None
Genome.composed(inputs, actions, **settings) -> Genome
Genome.observation_width(inputs, code=None, learned_code=None) -> int
develop(genome, seed=0) -> Connectome
cadence.genome.mutate(genome, rng, *, size_step=0.25, fixed=(), tied=()) -> Genome
genes(space, *, rate=1.0) -> mutation
evolve(fitness, genome, *, generations=10, population=8, keep=2, seed=0, mapper=map,
       report=None, mutate=None, grow=None, **mutation) -> Lineage
```

A projection end is a region name or `region/population`; `sign` is the mean sign and
`reciprocal` adds the reverse synapses with the same weights. `Genome` checks unique names and
valid ends; `region(name)`, `to_dict()`, `Genome.from_dict(d, designed=None)`.
`Genome.composed` is the layout `Brain.compose(inputs, actions, **settings)` develops; the
settings that do not shape it change nothing. `Genome.observation_width` is the key width
the memories of such a brain will use, the size of a custom anatomy's `recall` and `next`
regions. `develop` is
deterministic in the seed. `evolve` scores `fitness(grown, seed)` per life, requires finite
scores and returns `cadence.genome.Lineage` (`generations`, `best`, `best_fitness`). Guide:
[evolve a brain](anatomy.md#evolve-a-brain).

## Receipts (`cadence.receipts`)

```text
Receipt.build(kind, body, sources=()) -> Receipt
Receipt.read(path) -> Receipt
Receipt.verify(path, *, sources=None, check=None) -> (ok, message)
canonical_json(value) -> str
cadence.receipts.canonical_sha256(value) -> str
cadence.receipts.source_manifest(files) -> dict
```

`Receipt(kind, body, source, digest)` with `write(path)` and `to_dict()`. Guide:
[receipts](evaluate.md#receipts).

## Record every settling step

```text
record_settlements(callback, *, label="")
```

A context manager: every settle inside it, including those inside `Learner`, `ActorCritic`
and imagination, calls `callback` with a `SettlementRecord(label, connectome, neuron_model,
drive, mask, weights, bias, nudge, potential, activation, adaptation, steps)`. Histories have
shape `(steps + 1, batch, neurons)`: the initial state, then one row per actual iteration, so
successive differences of `potential` are the signed local repairs.

```python
import numpy as np
import cadence as cd

brain = cd.NeuralGraph(cd.layered(4, 16, 2, seed=0), cd.learning_neuron_model())
records = []
with cd.record_settlements(records.append, label="observe and act"):
    result = brain.settle(stimulus={0: 1.0}, steps=32)
repairs = np.diff(records[0].potential, axis=0)
assert records[0].potential.shape == (33, 1, brain.connectome.n)
```

Recording copies every neuron's state after every step; write bounded chunks from the
callback for long runs. CPU recording uses the NumPy kernel instead of the fused path, so
round-off and wall time can differ. A callback that is not callable raises `TypeError`; it
runs synchronously with recording suspended. Nested contexts restore the previous callback on
exit, callback failures propagate, and the recorded arrays own their storage. Treat the shared
connectome as read-only. For a display see
[the brain in a browser page](tune.md#the-brain-in-a-browser-page).
