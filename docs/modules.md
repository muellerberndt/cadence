# Parts of a brain: the catalogue

A Cadence brain is assembled from parts: senses, regions, a motor, short-term state, memories,
attention and ways to learn. This page lists every part the library ships, in tables grouped by
role, with a small example per group and whole brains built for a purpose. Scan for the parts
your purpose needs, then follow a part's name to the guide that owns it.
[Assemble a brain](assembly.md) puts the parts together step by step.

A part joins a brain in one of these ways:

| Way | When | Looks like |
| --- | --- | --- |
| An option of `Brain.compose` | at birth | `Brain.compose(inputs=4, actions=2, memory_choice=True)` |
| `brain.grow(...)` | later, on a trained brain, which keeps what it learned | `brain.grow(recall=True)` |
| `brain.graft(donor, ...)` | later, as trained regions of another brain | `host.graft(donor, ["sensory", "association", "motor"])` |
| A module the brain holds | at any moment; saved and loaded with the brain | `brain.space = cd.modules.load("place")` |
| A package beside the brain | around the brain's moments, in your own program | `cd.PopulationCode`, `cd.LongTermMemory`, `cadence.speech` |

A module is a part that arrives as a file: the library ships the place module, a map of where
things are, and a trained brain's regions saved as a module bring their skill into a new brain
([modules](#modules-parts-that-arrive-as-files)). A word on names: `modules=` sets the widths of
the association regions, one row of the tables below, and has nothing to do with these files.

| You want | Section |
| --- | --- |
| To see what a brain holds with nothing named | [the default brain](#the-default-brain) |
| A part by its role | [senses](#senses), [association regions](#association-regions), [the motor](#the-motor), [short-term state](#short-term-state), [memories](#memories), [attention](#attention), [learning](#learning), [many lives](#many-lives-and-where-they-run), [speech](#speech-pieces), [space](#space-pieces), [growing and grafting](#growing-and-grafting), [an anatomy of your own](#parts-for-an-anatomy-of-your-own) |
| A whole brain for a task | [brains for a purpose](#brains-for-a-purpose) |
| A module from a file: the built-in map, or a file of your own | [modules](#modules-parts-that-arrive-as-files) |
| To know which parts refuse each other | [what does not go together](#what-does-not-go-together) |

Every example on this page runs as written, after these imports:

```python
import copy

import numpy as np
import cadence as cd
from cadence import Brain
```

## The default brain

`Brain.compose(inputs, actions)` with nothing else named builds a whole brain. Every other part
on this page is added to it or takes the place of one of its parts.

```python
brain = Brain.compose(inputs=4, actions=2, seed=0)
assert list(brain.memories) == ["working_memory", "history", "recall", "hippocampus"]
regions = sorted(name for name in brain.connectome.populations if "/" not in name)
assert regions == ["association", "history", "motor", "next", "prefrontal", "recall", "sensory"]
genes = brain.describe()["genes"]
assert genes["teaching"] == "deep" and genes["learning_surprise"] is True
```

| The default brain holds | As | Row below |
| --- | --- | --- |
| Senses | one `sensory` neuron per input | [senses](#senses) |
| One association region | 64 neurons, `modules=(64,)` | [association regions](#association-regions) |
| A motor | one `motor` neuron per action, one choice per moment | [the motor](#the-motor) |
| A working trace | the `prefrontal` region | [short-term state](#short-term-state) |
| A heard history of the moment before | the `history` region | [short-term state](#short-term-state) |
| A recall memory | 128 slots a stream, the `recall` and `next` regions | [memories](#memories) |
| An associative store | `brain.hippocampus` | [memories](#memories) |
| An actor and a critic | learning from rewards through `step`, `learn` and `live` | [learning](#learning) |
| Lessons | at the `"deep"` teaching point, taught where the answer is wrong | [learning](#learning) |
| A place to run | the fastest backend the machine has for its size | [many lives](#many-lives-and-where-they-run) |

This is the one list of what a new brain holds; the other guides link here. It learns from every
outcome under `step` and from every lesson. Everything else is named at `compose`: the arousal
that decides when `live` learns (`arousal=True`, which `live` needs), surprise and the focus,
records, a voice, a map, observers, a code, images.

## How to read the tables

The tables of parts share these columns.

| Column | What it says |
| --- | --- |
| Part | The part, linked to the section of the guide that owns it |
| For | Its purpose, in one sentence |
| Joins by | The exact option or call |
| Holds between moments | What a stream carries from one call to the next. `reset()` clears a stream's state and keeps what was learned and recorded |
| Learns | Whether lessons, rewards or a rule of its own change it |
| Arrives | `blank`: drawn from the seed or at zero, and learning shapes it. `fixed`: nothing in it learns. `empty`: a store without records, or a map that holds no thing |
| Grow and graft | First whether `grow` adds the part to a trained brain (`grow` adds it), only `compose` builds it (at birth), or it is a setting that `retune` changes in a living brain. Then what a graft does with it, below |
| Reading | One measured figure with the benchmark or issue that holds it. A founder is a brain born from one seed, and fresh founders are seeds no setting was chosen on |

A blank cell means that the column does not apply to the part or, under Reading, that no reading
exists.

No part of the tables arrives with trained synapses: the place module is wiring with no taught
synapse, and it arrives as a map that holds no thing. A trained module of your own arrives with
its donor's synapses ([modules](#modules-parts-that-arrive-as-files)).

What a graft does with a part is one of four things:

- **by region**: the part is a region of neurons, and `graft` carries its trained synapses when
  you name it together with a region it shares synapses with;
- **host's own**: a graft carries weights only, so records, settings, the actor, the critic and
  the arousal of the new brain are those of the brain whose method made it;
- **refused**: `grow` and `graft` refuse a brain that holds the part
  ([what does not go together](#what-does-not-go-together));
- **beside the brain**: the part is an object of your program, and neither call touches it.

Settings that tune a part (rates, amplitudes, temperatures) are in the part's guide, and
[tune and read a living brain](tune.md#defaults-and-expert-overrides) lists every one.

## Senses

How an observation reaches the brain. Choose by what the world gives you: a few numbers, a few
continuous readings, an image, a wide vector.

| Part | For | Joins by | Holds between moments | Learns | Arrives | Grow and graft | Reading |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [A vector of numbers](start.md#2-observations-actions-and-streams) | Senses that are a row of numbers at each moment | `inputs=n` | nothing | its synapses into the first region, by lessons and rewards | blank | at birth; by region (`sensory`) | |
| [Senses by name](senses.md#senses-by-name) | Several senses, each declared once and given by name at every moment; a sense left out is silent | `senses={name: width}` in place of `inputs`, a sense with channels as `{field: width}` | nothing | as a vector of numbers: the brain is the brain of `inputs=` at the summed width | blank | at birth; `grow`, `save` and `load` keep the names | With `code=64`, a word of length 1 beside a glimpse of length 5.1 changes 16.5 of the 24 active units where the senses are equal and 5.1 where the row is read as it is, twelve seeds; a reading of the code alone ([equal senses](senses.md#equal-senses-in-the-fixed-code)) |
| [Population code](senses.md#continuous-readings-a-population-code) | A few continuous readings (an angle, a velocity, a distance), each spread over tuned inputs | `code = cd.PopulationCode(ranges)` before the brain, then `inputs=code.inputs` | nothing | no | fixed | beside the brain; a checkpoint does not hold it | Cart-pole from four readings: 0 starts of 32 balanced on the raw readings, 1 to 22 through the code, three founders ([coaching chamber](../benchmarks/coaching/README.md), [#309](https://github.com/muellerberndt/cadence/issues/309)) |
| [An image through a visual cortex](senses.md#image-inputs) | An image, read through receptive fields that keep their draw | `inputs=(height, width)` or `(height, width, channels)`, with `features` and `field` | nothing | its receptive fields keep their draw; the regions that read them learn | blank | at birth; by region (`visual`, with the regions above it) | An `act` at 84 by 84 takes 163 ms on one core, against 2.6 ms through learned fields ([pixel chamber](../benchmarks/pixels/README.md)) |
| [Learned receptive fields](senses.md#learned-receptive-fields) | A rendered screen or a spectrogram, where an object reads the same wherever it appears | `learned_fields=features` with an image `inputs` | nothing | yes, by a local rule of their own at every moment the brain accepts | blank | at birth; refused | Fresh frames .974 and a band of places no lesson showed .948, where a convolutional network trained by gradient reads 1.000 and .145, six fresh founders ([pixel chamber](../benchmarks/pixels/README.md), [#284](https://github.com/muellerberndt/cadence/issues/284)) |
| [Ports beside the screen](senses.md#ports-beside-the-screen) | A body's own readings beside an image: health, a joint, the last action | `ports=k` with `learned_fields` | nothing | no: the values are read as given | fixed | at birth; refused, with the fields | |
| [A fixed sparse code](senses.md#the-observation-code) | Wide observations: the code bounds the size of every memory's key | `code=units` | nothing | no | fixed | at birth; by region (`sensory`, which is the code) | At 12,824 inputs the recall memory's address map takes 1,322 MB uncoded and 8.9 MB at `code=1024` ([recall cost](memory.md#recall-cost)) |
| [The senses beside the code](senses.md#what-the-cortex-reads) | A body that acts on the geometry of its senses (a bearing, a distance) and keys its memories on the code | `cortex_reads="both"` with `code=units`; `"observation"` reads the senses alone | nothing | its synapses into the first module, by lessons and rewards | blank | at birth; by region (`observation`, beside `sensory`) | A linear readout of a forager teacher's turn from the settled state .837 against .756 with the code alone, and 8.0 plants eaten against 6.2, twelve fresh founders ([forager chamber](../benchmarks/forager/README.md)) |
| [A learned code](senses.md#the-learned-code) | Observations met in the same contexts are read alike, so a lesson on some reaches the rest | `learned_code=units`, with `learned_code_fields` for independent channels | the stream's code, which the next settle starts from | yes, by local rules at accepted acts and aroused `live` moments | blank | at birth; `graft` takes other regions of the brain and never the `code` region | Held-out members of a group answered at 1.000 on 12 of 12 fresh founders, where the raw observation answers at chance ([the learned code](senses.md#what-the-code-is-for)) |
| [A sense for things](senses.md#a-sense-for-things-and-an-ear) | A seen thing's colour, form or place as inputs, each reading spread over tuned cells | `things = cadence.senses.Things({"hue": (0.0, 1.0)})`, then `senses={"eyes": things.widths}` and `things.rows(readings)` | nothing | no | fixed | beside the brain; a checkpoint does not hold it | The symbols chamber's eyes ([symbols chamber](../benchmarks/symbols/README.md)) |
| [An ear](senses.md#a-sense-for-things-and-an-ear) | A heard utterance, onset to the quiet after it, as one code from its log-mel frames | `ear = cadence.senses.Ear(frames=16, bands=40)`, then `senses={"ear": ear.width}` and `ear.code(frames)` or `ear.hear(audio)` | nothing | no | fixed | beside the brain; a checkpoint does not hold it | The symbols chamber's ear: a name heard alone brings its thing back at 1.00 on 12 of 12 fresh founders ([symbols chamber](../benchmarks/symbols/README.md)) |

Audio reaches a brain as an image through the speech front end
([speech pieces](#speech-pieces)).

```python
angles = cd.PopulationCode([(-1.0, 1.0), (0.0, 5.0)], per=16)    # two continuous readings
reader = Brain.compose(inputs=angles.inputs, actions=3, seed=0)
assert reader.act(angles([0.2, 3.5]), greedy=True).shape == (1,)

eyes = Brain.compose(inputs=(84, 84), actions=3, seed=0, learned_fields=16, ports=2,
                     recall=False)
frame = np.zeros((1, 84, 84))
frame[0, 30:42, 20:32] = 1.0                                     # a square on a dark screen
row = np.concatenate([frame.reshape(1, -1), [[0.5, 1.0]]], axis=1)   # the image, then two ports
assert eyes.act(row, greedy=True).shape == (1,)
assert eyes.observation_code(row).shape == (1, 16 * 9 + 2)       # the pools, then the ports

wide = Brain.compose(inputs=2048, actions=3, seed=0, code=1024)
assert wide.observation_code(np.ones((1, 2048))).shape == (1, 1024)  # every memory keys on this
```

## Association regions

Where the brain forms its interpretation of what it senses. Every region settles together with
the others, and the motor reads the last one.

| Part | For | Joins by | Holds between moments | Learns | Arrives | Grow and graft | Reading |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [The association region](tune.md#brain) | The brain's interpretation of the moment, which the motor and the memories read | `modules=(64,)`: the last width is the association | its settled activity, which the next settle starts from | yes, by lessons and rewards | blank | at birth: its width is fixed; by region (`association`) | Spoken words: an association of 64 holds the word at .431 where its fields hold .626, and one of 256 holds .575 ([spoken phrases](../benchmarks/spoken/README.md), [#303](https://github.com/muellerberndt/cadence/issues/303)) |
| [A chain of regions](tune.md#deep-brains) | Features of features | `modules=(128, 64, 64, 64)` with `apical=0.25` and `teaching="deep"` | each region's settled activity | yes | blank | at birth: `grow` refuses a new region; by region (`module_0`, `module_1`, ...) | Held-out rows after 4,000 lessons: one region .58, two .66, three .81, four .86, against .89 for a network of two hidden layers trained by backpropagation ([depth](../benchmarks/depth/README.md)) |
| [The apical compartment](anatomy.md#the-apical-compartment) | Keeps the input from above below a share of each region's own input: stacked regions learn, and a brain that lives on reward keeps one answer to a situation | `apical=fraction`: `0.1` for [a life on reward](life.md#the-settings-of-a-life), `0.25` for a chain of regions | nothing | no: it is a rule of the settle | fixed | at birth; a graft needs the same compartment in both brains | A delayed response learned from reward lapses in 8 of 24 lives without it and in none with it; the chain's reading above is taken with it |
| [A wide association](tune.md#wide-brains) | More items, distractors or classes held at once | `modules=(256,)`; a new brain steps at its width by itself | its settled activity | yes | blank | at birth; by region | Grammar chamber at 256 neurons: paths .96 with the steps at its width against .94 at whole steps, the least life .81 against .67 ([wide brains](tune.md#wide-brains), [grammar chamber](../benchmarks/grammar/README.md)) |
| [Observers](life.md#add-optional-observers) | Regions that read the processing regions, motor and earlier observers and return influence within the same settle (System 2, experimental) | `observers=(8,)` | their settled activity | yes | blank | at birth: `grow` refuses a new observer; by region (`observer_0`, ...) | A learned observer that reads the recall match and controls a second motor slot earns .686 per question against .684 for a fixed threshold with the same match, twelve founders ([System 2](../benchmarks/system2/README.md)) |
| [Tied projections](tune.md#tied-projections-opt-in) | The same kind of thing in several places, read through one set of synapses | `tied={("sensory", "association"): (3, 1)}` | nothing | yes: the copies hold one efficacy and step by the mean of their steps | blank | at birth; a tied brain grows where no tied region gains neurons; `graft` refuses a tied brain | A band of places no lesson showed .977 against .947 untied, at 23,236 parameters against 47,812, twelve fresh founders ([pixel chamber](../benchmarks/pixels/README.md#the-third-run-the-pool-rows-tied)) |

```python
deep = Brain.compose(inputs=12, actions=3, seed=0,
                     modules=(32, 16, 16), apical=0.25, teaching="deep")   # three regions
watched = Brain.compose(inputs=12, actions=3, seed=0, modules=(16, 8), observers=(8,))
shared = Brain.compose(inputs=12, actions=3, seed=0, recall=False,
                       tied={("sensory", "association"): (3, 1)})          # three places, one read
plain = Brain.compose(inputs=12, actions=3, seed=0, recall=False)
assert plain.parameters() - shared.parameters() == 512       # two of three copies of 4 by 64
assert "observer_0" in watched.connectome.populations
assert deep.act(np.eye(12)[[0]], greedy=True).shape == (1,)
```

## The motor

What the brain can do. The action is read from the motor neurons of the settled state.

| Part | For | Joins by | Holds between moments | Learns | Arrives | Grow and graft | Reading |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [Actions](start.md#1-a-brain-has-senses-and-actions) | One choice at each moment from a fixed set | `actions=n`: one motor neuron per action, one softmax | a sampled action that awaits its outcome | yes: the synapses between the association and the motor | blank | at birth; by region (`motor`) | |
| [Slots](tune.md#operating-point-and-motor-competition) | An action with parts (kind, pitch, octave), or one choice per motor of a body | `slots=(3, 2)`, or `slots=k` for equal groups | as above, one choice per slot | yes | blank | `grow(slots=(4, 2))` adds slots after the brain's own; by region | |
| [A planning window](tune.md#a-planning-window) | The next k actions settled together, where two of them constrain each other | `actions=k * menu, slots=k` | as above | yes | blank | at birth | It is no lookahead: a sliding window of three chooses a route's first step at .31, against .33 word by word ([routes with a goal](../benchmarks/grammar/README.md#routes-with-a-goal-does-planning-pay-257), [#257](https://github.com/muellerberndt/cadence/issues/257)) |
| [Lateral competition](tune.md#operating-point-and-motor-competition) | A signed weight between the motor neurons of a slot | `lateral=w` (0.0 builds none) | nothing | yes: the lateral synapses are plastic | blank | at birth; by region (`motor`) | At -0.5 the undamped solve oscillates from 4 actions on ([motor competition](tune.md#operating-point-and-motor-competition)) |
| [A pathway from the fields to the motor](senses.md#spoken-words-a-spectrogram-as-an-image) | The motor reads the pooled fields directly, beside the association | `fields_motor=scale` with `learned_fields` | nothing | yes, by the same lessons | blank | at birth; refused, with the fields | Read speech: the letter said, given the letter held, rises from .42 to .78 with every row taught ([letters chamber](../benchmarks/letters/README.md), [#304](https://github.com/muellerberndt/cadence/issues/304)) |
| [A voice](memory.md#records-of-bound-moments-opt-in) | Say, in a sense's format, the sound that stands for the moment, and hear what it says | `voice="ear"` with `bound=records`; `brain.say(observations)`, passed back under `"voice"` at the moment it is said | nothing beyond the records | the records it reads: a reward pays what was said, and a paid sound becomes the answer | empty: it says only sounds its records hold | at birth; refused, with the records | A name paid at a few places is said for the thing at places no exchange used at 1.00, twelve fresh founders ([symbols chamber](../benchmarks/symbols/README.md)) |

```python
arm = Brain.compose(inputs=4, actions=5, slots=(3, 2), seed=0)   # a motor of three, a grip of two
seen = np.eye(4)[[0]]
arm.lesson(seen, np.array([[2, 1]]))                             # one label per slot
command = arm.act(seen, greedy=True)
assert command.shape == (1, 2)                                   # one choice per slot
```

## Short-term state

What a stream carries from one moment to the next. `reset()` clears what a stream carries, and so
does the end of an episode (`done`). The gains and maps a part learns are kept.

| Part | For | Joins by | Holds between moments | Learns | Arrives | Grow and graft | Reading |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [Neural activity](start.md#6-the-stream-state-what-carries-from-moment-to-moment) | The settled state the next settle starts from | every brain | the state itself, one row per stream | no | | every brain; the streams start afresh after `grow` and `graft` | |
| [Working trace](memory.md#working-trace) | What the brain was just thinking: a cue across a short delay | every composed brain; `working_memory_amplitude=0.0` silences it | the association's settled activity of the moment before | the copy is fixed; the synapses that read it learn | blank | every composed brain; by region (`prefrontal`) | A cue carried across a short delay to its reward: 0.96 to 1.00 ([context tests](../tests/test_context_defaults.py)) |
| [Heard history](memory.md#heard-history) | What the brain just heard: the same observation needs different answers after different earlier ones | a new brain holds one block, the moment before; `history_decays=(0.2, 0.8)` for slower blocks; `history_decays=()` removes it | the observations as heard, one fading block per decay | the blocks are fixed; the synapses that read them learn | blank | `grow(history_decays=...)` adds blocks; by region (`history`) | Grammar chamber, held-out sentences: .995 with the one block against .868 without, twelve lives ([the heard history in a new brain](memory.md#the-heard-history-in-a-new-brain)) |
| [Efference copy](memory.md#efference-copy) | What the brain just did: sequencing its own actions under identical input | `efference_amplitude=1.0` | a fading one-hot of the commands it issued | the copy is fixed; the synapses that read it learn | blank | `grow(efference_amplitude=1.0)` adds it; by region (`efference`) | Alternation .97 and .93 against .50 and .40 with the trace alone ([rhythm chamber](../benchmarks/rhythm/README.md)) |
| [Held message](memory.md#held-message) | The whole episode held as one state, to answer from | `message=units`, with `message_phases`, `message_winners` and `message_boundary` | a sparse code of every moment of the episode, until the episode ends | the write is fixed; the synapses that read it learn | blank | at birth; refused | Trained clauses said from the message at .99 and held-out combinations at .95, where the heard history in its place says .07 and .00, six fresh founders ([grammar chamber](../benchmarks/grammar/README.md#the-brains-own-message)) |
| [Message blocks by role](memory.md#a-held-message) | An agent lies in the agent's blocks wherever in the episode it was heard | `message_roles=groups` with `message` | as the message, in blocks per role | as the message | blank | at birth; refused | Held-out combinations at .90 on 22 of 24 founders, .04 above blocks by position, and brackets .05 below ([protocol 6](../benchmarks/grammar/MEANING_PROTOCOL_6.md), [#301](https://github.com/muellerberndt/cadence/issues/301)) |
| [A read of one block](memory.md#held-message) | One block of the message at a time, chosen by the present moment | `message_read=True` with `message` | the read's maps, which `reset()` keeps | yes: the maps, by the recall memory's address lesson | blank | at birth; refused | Clauses, held-out combinations and role twins at .90 on 23, 18 and 20 of 24 fresh founders; longer sentences .00 ([grammar chamber](../benchmarks/grammar/README.md#held-out-combinations-said-from-the-state)) |
| [Carried gains](memory.md#how-strongly-a-carried-region-is-heard) | How loudly each carried region is heard, learned per task | a new brain holds `carried_gain=0.01`; `carried_gain=0.0` builds none | one gain per carried route, which `reset()` keeps | yes | blank: every gain starts at 1 | at birth; `grow` carries them by route; host's own | Grammar chamber: clauses 1.00 and three hops .42 against .95 and .18 at the trace's fixed amplitude, twelve lives ([carried gains](memory.md#how-strongly-a-carried-region-is-heard)) |
| [The read's route](memory.md#the-reads-drive-as-a-route) | The recall memory's read quiets where it does not pay | a new brain with the memory holds it | one gain over every read port | yes | blank: the gain starts at 1 | `grow` adds it with a new memory only; host's own | The gain ends near 1.00 on the sequence tasks and at .33 on "was A told before B?" ([the read's route](memory.md#the-reads-drive-as-a-route)) |

```python
carrier = Brain.compose(inputs=6, actions=3, modules=(16,), seed=0,
                        efference_amplitude=1.0,          # what it just did
                        history_decays=(0.0, 0.8),        # what it just heard, at two speeds
                        message=12, message_winners=2)    # the whole episode
for moment in np.eye(6)[[0, 3, 5]]:
    carrier.act(moment[None], greedy=True)
assert carrier.working_memory.trace.any()                 # what it was just thinking
assert carrier.history.trace.shape == (1, 2 * 6)          # two blocks of six heard values
assert carrier.efference.trace.shape == (1, 3)            # one value per action
assert carrier.message.state.sum() == 3 * 2               # three moments, two units each
carrier.reset()                                           # a new stream carries none of it
assert not carrier.message.state.any() and not carrier.working_memory.trace.any()
```

## Memories

What the brain keeps and can use in a later answer. A new brain holds the recall memory and the
associative store. The weights themselves are the long-term skill, and
[learning](#learning) lists what changes them.

| Part | For | Joins by | Holds between moments | Learns | Arrives | Grow and graft | Reading |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [Recall memory](memory.md#the-recall-memory-in-full) | A notebook of recent moments: a moment heard once returns by its content or by its place | a new brain holds it up to 4,096 observation-code coordinates; `recall=False` removes it | 128 slots a stream, which `reset()` empties; learned address and position maps, which it keeps | yes: the maps, by lessons and by reward | blank: maps at zero, no slots | `grow(recall=True)` adds it; by region for its ports (`recall`, `next`), host's own for its slots and maps | Six fresh founders: copying unique tokens 1.00, n-back .99 to 1.00, a period of 40 at 1.00 ([one composition for sequences](memory.md#one-composition-for-sequences)) |
| [More read heads](memory.md#several-heads-opt-in) | Two or more remembered facts in one answer | `recall_heads=2` | a read port and an address map per head | yes | blank | `grow(recall_heads=k)` adds heads; by region for their ports (`recall_1`, `next_1`, ...) | Two facts asked in one settle: every taught pair with two heads, 21 to 24% with one, four founders ([held heads](../benchmarks/attention/held_heads.py)) |
| [When a read item happened](memory.md#when-a-read-item-happened-opt-in) | "How long ago?", "was A told before B?" | `recall_when=True` | nothing more | the synapses that read it learn | blank | at birth, or with a grown memory | "How long ago?" .87 to .95 against .51 to .80 without it ([sequence battery](../benchmarks/sequence/README.md)) |
| [The learned value path](memory.md#the-learned-value-path-opt-in) | The answer is the token the read found, tokens no lesson used included | `recall_tokens=..., recall_gain=1.0` | one gain per read port | yes | blank: gains at zero | at birth; a brain with tokens grows no memory, heads or slots | Induction on tokens no lesson used: 0.00 without the path, 0.92 to 1.00 with it, six fresh founders ([sequence battery](../benchmarks/sequence/README.md)) |
| [Its own actions in the slots](memory.md#its-own-actions-in-the-slots-opt-in) | What the brain did, found together with the moment it did it in | `recall_action=True` | the executed command in every slot | the synapses that read it learn | blank | at birth, or with a grown memory; no new slots afterwards | Pressing every third moment: .97 against .65 for the memory without it ([own action](../benchmarks/attention/own_action.py)) |
| [Learned-code attention](memory.md#single-head-learned-code-attention-opt-in) | A notebook indexed by meaning: keys match where meanings do | `learned_code=units, attention=True` | slots keyed on two moments of learned codes | the code learns; the address map is frozen | blank | at birth | 32 of 32 contextual queries on four founders, 16 of 32 for the controls ([contextual choice](../benchmarks/attention/contextual_choice.py)) |
| [Associative store](memory.md#associative-store-the-hippocampus) | What paid where: one value per action per situation, learned in one experience | every composed brain; `episodic=False` removes it | records all streams share, which `reset()` keeps, and a fast residual per stream | yes: every outcome of a sampled act writes it | empty | at birth; host's own | A reversal learned in one stream: 1.00 after 300 exposures for the store alone, .60 to .80 for the weights alone ([odour nursery](../benchmarks/reversal/README.md)) |
| [Episodic choice](memory.md#episodic-memory-what-happened-in-this-situation-before) | One-shot records that vote in every choice: a demonstration shown once, a chain paid at its end, a cue that is gone | `memory_choice=True`, with `memory_context`, `memory_context_hold` and `memory_extinction` | place and context records, which `reset()` keeps; a temporal context and a replay path per stream | yes: outcomes, demonstrations and replay write it | empty | at birth; no new slots afterwards; host's own | A chain paid at its end: 8 lives of 8 at delays 2 and 5 with the vote, 5 and 3 with the store alone ([key-door chamber](../benchmarks/keydoor/README.md), [when to turn it on](memory.md#when-to-turn-it-on)) |
| [Long-term records](memory.md#long-term-records) | Facts told once and asked long after; a fact told again revises its record | `longterm=records` with `message=units` and a turn (`message_boundary=channel, message_boundary_holds=True`) | each stream's records, which survive `reset()` and every episode | the records are written; the synapses that read them learn | empty | at birth; refused | 10,000 records a stream: found and answered at .980 to 1.000, against .1025 to .1425 without the records at a chance of .125, six fresh founders ([memory scale](../benchmarks/memory_scale/README.md#the-third-declaration-a-brain-that-writes-and-reads-its-own-records), [#288](https://github.com/muellerberndt/cadence/issues/288)) |
| [Turns in a conversation](memory.md#turns-in-a-conversation-opt-in) | Many facts in one episode, questions that share few words with their statements, questions of two facts | `longterm_turn=channel`, with `longterm_distinct`, `longterm_best`, `longterm_rest` and `longterm_heads=2` | as above, with a count per code unit and a codebook | no | empty | at birth; refused | Wikidata facts read once, 10,000 of them: trained wordings .977 to .998, held-out wordings .957 to .996, twelve fresh founders ([encyclopedia](../benchmarks/encyclopedia/README.md), [#311](https://github.com/muellerberndt/cadence/issues/311)) |
| [`cd.LongTermMemory`](memory.md#a-long-term-memory-of-records) | A library of records beside the brain, kept by use under a fixed budget of slots | `cd.LongTermMemory(width, value_width, capacity)`; your program writes, reads and holds the read on input coordinates | its records with their depth and recent use; your program saves it (`arrays()`) | no: records are written and revised | empty | beside the brain | Among 1,000,000 records an exact key finds its record at 1.000 and a noisy one at .997 to 1.000, twelve fresh founders ([memory scale](../benchmarks/memory_scale/README.md#the-fourth-declaration-a-million-records), [#310](https://github.com/muellerberndt/cadence/issues/310)) |
| [The address of pairs](memory.md#a-million-records-opt-in) | A read whose cost grows far slower than the records | `pairs=16, expansion=16384, winners=256, candidates=4096` on the store; `longterm_pairs=16` and its settings in a brain | a table of the pairs each record is filed under | no | empty | beside the brain; at birth in a brain | A read among 1,000,000 records takes 3.4 ms on one core, 1.3 to 1.5 times its time at 100,000 ([#310](https://github.com/muellerberndt/cadence/issues/310)). A brain with it answers .960 to 1.000 of 100,000 facts heard once, twelve fresh founders ([the fifth declaration](../benchmarks/memory_scale/README.md#the-fifth-declaration-a-brain-with-its-own-records-at-100000)) |
| [Heads, parts and chains](memory.md#a-million-records-opt-in) | Several records in one read, a question of several parts, a chain of facts | `read(cue, heads=k)`, `read_each(cues)`, `chain(cue, links)` | nothing more | no | | beside the brain | Among 1,000,000 facts: four parts with a head each 1.000, eight facts about one subject .994 to 1.000 ([#310](https://github.com/muellerberndt/cadence/issues/310)) |
| [Keys held apart](memory.md#keys-held-apart-opt-in) | Two facts whose keys are one key keep two records | `apart=width`, then `write(key, value, source=row)` | a signature per record | no | | beside the brain | 1,000,000 facts, 4 in 100 sharing their key: found at 1.000 with it and .978 to .980 without ([memory scale](../benchmarks/memory_scale/README.md#facts-whose-keys-are-one-key), [#310](https://github.com/muellerberndt/cadence/issues/310)) |
| [Records of bound moments](memory.md#records-of-bound-moments-opt-in) | What the senses held together, read back by any part: a sound heard alone brings back the thing it was heard with | `bound=records` with `senses=` and `learned_code=units` or `code=units`; `brain.complete(observations)` shows what comes back | one store all streams share, which `reset()` keeps | the records are written at every moment a sense holds something; a reward pays the moment it follows | empty | at birth; refused | A name heard alone brings its thing back from the records at 1.00 and into the settled state at .975 to 1.00, twelve fresh founders ([symbols chamber](../benchmarks/symbols/README.md)) |
| [A memory's strength](memory.md#a-records-strength-opt-in) | Repetition and surprise deepen a memory; one deep enough is kept for good, and one never used fades | `recall_strength=True` for the recall memory, `longterm_strength=True` for long-term records, `memory_keep=depth` beside `memory_fade`; always on for records of bound moments | a depth per slot or record | no: a law of the store | | at birth | A fact told once and asked two capacities later in a paid life: .95, .79 and .51 with it against .48, .45 and .49 without, three seeds ([recall strength](../benchmarks/recall_strength/README.md)) |
| [A slot's importance](memory.md#a-slots-importance-opt-in) | A full bank keeps what paid: the memory learns which moments matter from what its reads were paid | `recall_strength=True, recall_importance=True` | a worth over the keys, beside each slot's depth | yes: every paid read moves the worth | blank | at birth | A paid fact asked two capacities later: .76 with it, .12 on the plain bank and .10 under the strength law alone, six founders ([recall strength](../benchmarks/recall_strength/README.md#a-slots-importance-what-a-full-bank-keeps)) |
| [Consolidation](memory.md#consolidation-what-the-memory-is-used-for-often-opt-in) | What the memory is used for often becomes the cortex's own, and the memory stays free for what is new | `recall_consolidation=2.0, recall_match=0.75` beside the two above, with `learning_rehearsal=1.0`; `brain.rest()` for a calm brain under `live` | a journal of paid acts, one row per observation | yes: one small lesson at each payment after the first | empty | at birth; `grow` begins with an empty journal | Known facts asked 31 capacities after their last telling: .75 with it against .31 without, and .75 against .13 with the read cut, twelve founders ([the protocol](../benchmarks/recall_strength/PROTOCOL.md#outcome)) |
| [The read's match as a sense](memory.md#the-reads-match-as-a-sense-opt-in) | The brain can read whether its memory holds the moment (System 2, experimental) | `recall_sense=8` beside `recall_strength=True` | nothing more: the match of the moment's read | the synapses that read it learn | at zero | at birth | .76 of an oracle's gain from passing what it does not know, against .34 for the same observer without the sense, twelve founders ([System 2](../benchmarks/system2/PROTOCOL.md#outcome)) |

The recall memory's position code (`recall_position`, `recall_anchor`, `recall_relative`,
`recall_slope`, `recall_grid`), its episode boundary (`recall_boundary`), a key over the last k
events (`recall_window`), `recall_cortex_norm` and the late release of the value path
(`recall_gain_after`) are settings of the one memory
([recall settings](memory.md#recall-settings)). A brain's long-term records are a
`LongTermRecords` with one `cd.LongTermMemory` per stream, and a read of either returns a
`cd.LongTermRead`.

```python
notebook = Brain.compose(inputs=4, actions=2, modules=(16,), seed=1)   # the two default memories
notebook.act(np.array([[1.0, 0.0, 0.0, 1.0]]), greedy=True)            # a name (0) with a value (3)
notebook.act(np.array([[0.0, 1.0, 0.0, 0.0]]), greedy=True)            # something else
drive = notebook.stimulus(np.array([[1.0, 0.0, 0.0, 0.0]]))            # the name alone, later
recalled = drive[0, notebook.connectome.populations["recall"]]
assert recalled[3] > recalled[1]                                       # the value comes back

voter = Brain.compose(inputs=4, actions=2, modules=(16,), seed=0, memory_choice=True)
assert "episodic" in voter.memories                                    # one-shot records that vote

library = cd.LongTermMemory(width=16, value_width=4, capacity=100)     # beside the brain
library.write(np.eye(16)[3], np.eye(4)[2])                             # a key with a value
slot, revised = library.write(np.eye(16)[3], np.eye(4)[1])             # the fact changed
assert revised and library.count == 1
assert library.value(library.read(np.eye(16)[3]))[1] == 1.0            # the record is current
```

## Attention

What the brain notices. One surprise signal is read from the settle at every moment, and one
focus is drawn by it. The library reports the focus; turning the body toward it is the program's.

| Part | For | Joins by | Holds between moments | Learns | Arrives | Grow and graft | Reading |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [Surprise](life.md#surprise-and-the-focus-it-draws-opt-in) | What a moment brought that the carried state did not hold, per neuron and per stream; it deepens the records written at that moment | `surprise=True`; `brain.surprise.last`, `brain.surprise.moment` | each neuron's usual residual, which `reset()` keeps | its usual residual adapts; the brain's weights do not read it | blank | at birth; `grow` and `graft` keep it; `backend="cpu"` only | A deviant pattern one moment in 60: told apart from the standard moments at an area of .70 ([surprise chamber](../benchmarks/surprise/README.md)) |
| [The focus](life.md#surprise-and-the-focus-it-draws-opt-in) | One attended place, drawn by the largest surprise among the senses' places and a map's cells | `brain.places = array`; `brain.focus`, `brain.orienting.bearing(origin)` | the attended place, its hold and the places it left | no | | with surprise | |
| [Surprise on the map](space.md#surprise-on-the-map-opt-in) | A thing's move from where the map carried it, as surprise at its cells | `Map(plane, surprise=True)` in `trained=` | each cell's usual move | no | | held with the map | |
| [A name that draws the focus](memory.md#records-of-bound-moments-opt-in) | A heard name turns the focus to its thing on the map, in view or behind a screen | `surprise=True`, `voice=`, records and a map whose values are named as a sense's fields | nothing more | no | | with the records | The focus within 0.25 of the named thing at .83 to 1.00 in view and .92 to 1.00 behind a screen, 10 of 12 fresh founders ([symbols chamber](../benchmarks/symbols/README.md)) |

```python
watcher = Brain.compose(inputs=4, actions=2, seed=0, surprise=True)
watcher.places = np.array([[-1.0, 0.0], [-0.3, 0.0], [0.3, 0.0], [1.0, 0.0]])   # where each sense is
for _ in range(8):
    watcher.act(np.eye(4)[[0]], greedy=True)              # a light held: nothing new
assert watcher.surprise.moment[0] == 0.0
watcher.act(np.eye(4)[[3]], greedy=True)                  # another light: a surprise
assert watcher.surprise.moment[0] > 0.0 and watcher.focus.sense == "senses"
```

## Learning

What changes a brain while it lives. Every brain learns from lessons and from rewards; the rest
are opt-ins that decide when it learns and what it keeps.

| Part | For | Joins by | Holds between moments | Learns | Arrives | Grow and graft | Reading |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [Lessons](teach.md#supervised-lessons) | Show the right answer: every synapse compares its two neurons across three settles and takes a small step | `lesson(observations, labels)`, `step(observations, teacher=labels)` | the optimizer's running history | this is how the weights learn | | every brain; a grafted synapse starts its history afresh | |
| [Soft targets and row weights](teach.md#teach-a-distribution-weigh-the-rows) | A probability per action (a search, another brain), and rows that matter more than others | `lesson(observations, targets=p)`, `lesson(observations, labels, weights=w)` | nothing | as lessons | | every brain without `recall_tokens` or rehearsal | Inverse class weights raise the rarest answer on the two weakest founders from .74 and .83 to .92 and .93 ([scan-and-fire chamber](../benchmarks/coaching/README.md#the-scan-and-fire-chamber)) |
| [The teaching point](teach.md#which-teaching-point) | The size and form of a lesson's step | `teaching="deep"` (a new brain's), `"normalized"` or `"founder"`; `retune(teaching=...)` moves a living brain | a running scale per synapse | as lessons | | `retune` changes it | |
| [Surprise lessons](teach.md#lessons-only-where-the-answer-differs) | Teach only the rows the brain answers wrong | a new brain holds `learning_surprise=True`; `learning_surprise_share=True` for wide brains | nothing | as lessons | | `retune` changes it | Width 1,024: with the share every life ends at .95 to .99, and without it every fresh life collapses at least once ([width sweep](../benchmarks/sequence/README.md)) |
| [Rehearsal](teach.md#teach-several-types-in-sequence-rehearsal) | Types taught one after another are kept | `learning_rehearsal=1.0` | a reservoir of 512 lesson rows with their episodes | it replays lessons | empty | `retune` turns it on; a grown brain starts the reservoir afresh | Three cues taught in sequence: the first cue reads .994 to 1.000 with rehearsal and .32 to .74 without ([sequence battery](../benchmarks/sequence/README.md)) |
| [The actor and the critic](reward.md#eligibility-traces-and-dopamine) | Learn from what the world pays: each synapse keeps a trace of what it did, and one prediction error turns the traces into changes | every brain: `step(observations, reward=r)`, `live`, or `act` then `learn` | an eligibility trace per stream, and the action that awaits its outcome | yes | blank | every brain; host's own | A reward a few choices later: fed at .92 at delays 2 and 5, and at .53 at delay 5 with `actor_lam=0` ([key-door chamber](../benchmarks/keydoor/README.md), [eligibility](memory.md#learned-weights-and-eligibility)) |
| [Held credit](reward.md#a-reward-many-moments-after-the-decision) | A reward many moments after its decision, where the moments between look alike | `actor_hold=1.0`, at the composed actor step of 0.1 | each act's contrast until the episode ends | as the actor | | `retune` changes it | A T-maze of 50 moments: 6 of 6 founders with the hold ([delayed credit](../benchmarks/continuing_life/README.md#every-reward-chamber-on-01100)) |
| [Entropy in the actor's step](reward.md#exploration-over-long-reward-lives-opt-in) | A young life that has to find a chain of cheap acts: each act keeps the chance its cost leaves it | `actor_entropy=0.02` | a pending act's surprise | as the actor | | `retune` changes it; `cpu` and `mlx` only | A survival game whose fire takes six gathered pieces: sixteen brains of sixteen find it, and fifteen without the term ([three lives](life.md#three-lives-from-end-to-end)) |
| [A choice that lasts](reward.md#a-choice-that-lasts-opt-in) | Skills made of many like acts in a row | `actor_keep=0.8` | each motor neuron's sampling noise | nothing: the policy that acts is the one that learns | | `retune` changes it | The Stone Age game: without it none of eight founders lives to the cap in 100 lives, with it all eight do |
| [The value read](reward.md#decision-and-reset-contract) | The critic's value of a situation: what an episode cut by a time limit bootstraps from | `brain.value(observations)` | nothing: it reads and changes nothing | no | | every brain | |
| [Arousal](life.md#routine-and-repair-live) | One creature that answers calmly and learns while young, surprised or wanting | `arousal=True`, then `live` and `wait` | its level, its reward references and its age, which `reset()` keeps | the law is fixed; it decides when the brain learns | fixed | at birth; host's own | 40 lives through a rule that turns over twice: 40 acquire it, 39 reverse, 39 return, 40 keep an unrelated skill ([odour nursery](../benchmarks/reversal/README.md)) |
| [Maturity](reward.md#maturity-opt-in) | A brain that goes on learning keeps the skill it has | `maturity=True` | one slow variable, the use of its plasticity, and a noise scale per record | no: it scales the actor's steps and gates the store's writes | fixed | at birth; `grow` and `graft` keep the brain's own | A second skill met after the first: 51.9 points of the first lost at `memory_rate=1.0`, 41.6 at a new brain's 0.2, and 37.8 with maturity beside it, twelve fresh founders ([#169](https://github.com/muellerberndt/cadence/issues/169)) |
| [Records that fade](memory.md#records-that-fade-with-disuse-opt-in) | Unused records fade, and a skill practised for long fades far more slowly | `memory_fade=1.2e-4` | two sums of activity per key coordinate | no | fixed | at birth; `grow` and `graft` keep the brain's own | After 40,000 idle moments a skill practised for 2,000 keeps .36 and one practised for 40,000 keeps 1.00, 24 fresh founders ([#253](https://github.com/muellerberndt/cadence/issues/253)) |
| [Imagination](life.md#private-imagination) | Settle a supplied sequence of observations on a private branch | `brain.imagine([observations, ...])` | nothing: the live state is untouched | no | | every brain | |

The teaching recipes that use these parts are in [train a brain](teach.md) and
[learning from reward](reward.md): distilling another brain or a search, teaching on the brain's
own path, self-play, a critic school and a value lesson. `predict`, `accuracy` and `fit` answer
independent samples from rest and read the weights alone, so they test what the lessons left
([evaluate without fooling yourself](teach.md#evaluate-without-fooling-yourself)).

```python
cues, answers = np.eye(4), np.array([1, 0, 0, 1])
pupil = Brain.compose(inputs=4, actions=2, seed=0)
pupil.lesson(cues, answers)                                   # a lesson: the right answers
pupil.lesson(cues, targets=np.full((4, 2), 0.5))              # a distribution per row
pupil.lesson(cues, answers, weights=np.array([1.0, 1.0, 1.0, 3.0]))   # the last row counts thrice

player = Brain.compose(inputs=4, actions=2, seed=0)
action = player.step(cues[[0]])                               # a sampled act awaits its outcome
action = player.step(cues[[1]], reward=[1.0])                 # the world paid the act before
assert player.value(cues[[2]]).shape == (1,)                  # the critic's value, read only

creature = Brain.compose(inputs=4, actions=2, seed=0, arousal=True,
                         maturity=True, memory_fade=1.2e-4)   # for a long life
creature.live(cues[[0]])
creature.live(cues[[1]], reward=[1.0])
assert creature.last_arousal["mode"] == "aroused"             # young brains learn from everything
```

## Many lives, and where they run

One brain can live many streams at once, and many brains can be stepped together. The same
table lists where a brain's arithmetic runs and how a moment is solved.

| Part | For | Joins by | Holds between moments | Learns | Arrives | Grow and graft | Reading |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [Streams](start.md#2-observations-actions-and-streams) | One brain in many games or conversations at once: every row of a batch is one continuing life | the rows of `act`, `step` and `lesson` | each stream's own state; the weights are shared | the streams share what they learn | | every brain; `live` and `wait` take one stream | One brain's 128 streams on an NVIDIA L4: 0.119 ms a stream and moment ([many lives at once](backends.md#many-lives-at-once)) |
| [`Lives`](backends.md#many-lives-at-once) | Many brains of their own, stepped together: a population, a league, independent seeds | `cd.Lives(inputs, actions, lives, backend="torch")`, or `backend="cpu"` | each life's own weights, memories, critic and random state | each life learns alone | blank | a package around `Brain.compose`; it holds the parts its lives axis covers | On an L4, 7.4 times as fast as four CPU processes at 128 brains and 17.8 times at 1,024 ([many lives at once](backends.md#many-lives-at-once)) |
| [A life leaves and joins](api.md#lives-cadence) | Save one life, or put a lone brain in a life's place | `lives.life(i, stream=True)`, `lives.join(i, brain)` | the life's stream, with `stream=True` | | | the lone brain is an ordinary `Brain` | Lives that left continue as their lone brains: every action the same over 12 moments ([lives tests](../tests/test_lives.py)) |
| [A backend](backends.md#which-backend-should-i-use) | Where the arithmetic runs: the CPU, an NVIDIA GPU, an Apple GPU | `backend="auto"` (a new brain's), `"cpu"`, `"torch"` or `"mlx"`, with `device` and `precision` | nothing | no | | at birth; `Brain.load(path, backend=...)` moves a saved brain | The read-speech recipe trains an hour of audio in 126 seconds on an A10G with 128 streams, and in 691 on one core ([on a device](backends.md#the-read-speech-recipe-on-a-device)) |
| [The fast solve](tune.md#which-settle-and-learning-options) | The same equations in fewer neuron updates | a new brain holds `learning_fast_settle=True` | nothing | no | | `retune` changes it | About half of a grammar-chamber pass on one Xeon core ([what a moment costs](tune.md#what-a-moment-costs)) |
| [The compiled moment](tune.md#the-compiled-moment-opt-in) | The work around each solve in compiled calls on the CPU | `learning_compiled_moment=True` | nothing | no | | `retune` changes it | .54 to .56 of the default brain's seconds on one Xeon core ([the compiled moment](tune.md#the-compiled-moment-opt-in)) |
| [Qualified teaching](tune.md#which-settle-and-learning-options) | Lessons refused unless every phase satisfies the equations | `learning_qualified=True, learning_nudged_steps=1024` | nothing | no | | `retune` changes it | |

`dense_limit` and the environment variable `CADENCE_BACKEND` are settings of placement
([backends](backends.md#the-default-backend)).

```python
school = Brain.compose(inputs=4, actions=2, seed=0)
assert school.act(np.eye(4)).shape == (4,)                 # four streams of one brain

lives = cd.Lives(4, 2, 3, backend="cpu")                   # three brains of their own, seeds 0 to 2
actions = lives.step(np.eye(4)[:3])                        # one row per life
actions = lives.step(np.eye(4)[:3], reward=np.ones(3))     # each life learns from its own outcome
lone = lives.life(1)                                       # life 1 as a lone Brain, to save
assert isinstance(lone, Brain) and actions.shape == (3,)
```

## Speech pieces

`cadence.speech` is an opt-in package beside the brain: a program that does not import it gets a
library without it. Each piece is fixed arithmetic or a teacher's bookkeeping. The brain they
serve is an ordinary composed brain, and it holds all that is learned.

| Part | For | Joins by | Holds between moments | Learns | Arrives | Grow and graft | Reading |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [`frontend.log_mel`](speech.md#hearing-audio-as-an-image) | Audio at 16,000 samples a second as 40 bands of log-mel energy every 10 ms | `log_mel(audio)` | nothing | no | fixed | beside the brain | |
| [`frontend.Hearing`](speech.md#hearing-audio-as-an-image) | The image a brain hears every 40 ms: the latest 24 frames, standardized per band | `Hearing.fit(frames)`, `hearing.steps(frames)`, then `inputs=hearing.shape` | per-band statistics, saved with `to_dict()` | fitted once on the training audio | fixed after the fit | beside the brain | |
| [`frontend.LogMel`, `frontend.mel_bank`, `frontend.windows`](speech.md#hearing-audio-as-an-image) | The front end in parts: `log_mel` at named settings joined to a `Hearing`, the bank of mel filters, and each step's window before it is standardized | `LogMel(hearing).steps(samples)`, `mel_bank()`, `windows(frames)` | nothing | no | fixed | beside the brain | |
| [`decode.Alphabet`](speech.md#the-composition) | The symbols a recogniser says: blank, a to z, the apostrophe and space | `Alphabet()`, then `actions=alphabet.size` | nothing | no | fixed | beside the brain | |
| [`align.Alignments`, `align.forced_path`, `align.even_path`, `align.log_beliefs`](speech.md#training-from-transcripts) | A teacher that knows each recording's text and places its letters on the steps by the brain's own beliefs | `paths.even(key, steps, text)`, `paths.realign(key, beliefs, text)`, `paths.lesson(keys, steps)` | one path per hearing of an utterance | no: it labels the brain's lessons | empty | beside the brain | From an even split the path converges on the true timing: .92 to .96 of steps right at the first pass, .999 at the last ([letters chamber](../benchmarks/letters/README.md)) |
| [`decode.collapse`, `decode.greedy`, `decode.WordBeam`](speech.md#reading-text-with-and-without-a-word-list) | Text from the brain's beliefs, plain or through a beam over a word list | `collapse(symbols)`, `WordBeam(words).decode(beliefs)` | nothing | no | fixed | beside the brain | Read speech of 2.5 hours: .33 characters after two passes, level with a CTC transformer of its size at two passes ([#304](https://github.com/muellerberndt/cadence/issues/304)) |
| [`correct.Rehearsal`](speech.md#adapting-to-a-speaker) | A correction taught beside earlier utterances, so a new speaker does not erase the others | `bank.remember(rows, labels)`, `bank.correct(brain, rows, labels)` | a bank of earlier utterances under a budget of bytes | no: it teaches the brain | empty | beside the brain | Twelve lives corrected on 13 held-out speakers: the other speakers go from .349 to .358 with it and to .352 with the correction alone ([#314](https://github.com/muellerberndt/cadence/issues/314)) |
| [`stream.StreamReader`](speech.md#streaming) | One stream of a trained brain on live audio, text out as each step is answered | `StreamReader(brain, hearing, words=...)`, `push(samples)`, `finish()` | the samples a step waits for, and the answers so far | no | | beside the brain | A 40 ms step answered in 1.05 ms at the median on one idle core ([#314](https://github.com/muellerberndt/cadence/issues/314)) |

```python
from cadence.speech.decode import Alphabet, collapse
from cadence.speech.frontend import Hearing, log_mel

rng = np.random.default_rng(0)
second = rng.standard_normal(16000) * np.abs(np.sin(np.linspace(0, 20, 16000)))  # 1 s of "audio"
frames = log_mel(second)                              # (98, 40): 10 ms frames, 40 bands
hearing = Hearing.fit([frames])                       # fit on your training audio
steps = hearing.steps(frames)                         # (24, 960): one row per 40 ms step
assert steps.shape == (24, 40 * 24) and hearing.shape == (40, 24)
alphabet = Alphabet()
assert alphabet.decode(collapse([0, 7, 7, 0, 15, 0])) == "go"   # repeats and blanks collapse
```

## Space pieces

`cadence.space.map` is an opt-in package, imported by name as `cadence.speech` is. A brain with
a spatial model has a map of things: the map holds where things are, each place bound to what
the thing is, in the settled activity of a sheet of neurons. Its graph has no taught synapse.

| Part | For | Joins by | Holds between moments | Learns | Arrives | Grow and graft | Reading |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [The place module, a `Map`](space.md#a-first-map) | Where things are, held while they are out of view: "where is the apple?" and "what is at this place?" | `trained=["place"]` or `trained=[Map(plane)]` for a brain that holds it and reads it as the sense `space`; `cd.modules.load("place")` or `Map(plane)` alone; `moment(seen=, heard=, felt=, lit=)` at each moment | every thing the senses reported: its kind, its last known place, the moments since a sense wrote it, and the doubt of a thing seen missing | no | empty | held by the brain object: `grow`, `graft`, `retune`, `save` and `load` keep it | A hand that rests behind a pillar, on the two recorded scenes: 10.7 cm out of view, where its last seen place reads 15.5 cm; 1.2 cm in view, the camera's own error ([`mapped.py`](../benchmarks/tracking/mapped.py)) |
| [Learned physics on the map](space.md#learned-physics-on-the-map) | A hidden thing that moves is followed, not left where it vanished: "where is the hand now?" and "where will it be?" | `Map(plane, physics=True)`; the same `moment(...)` calls; `forecast(moments)` for the map a few moments on | what the brain knows of each thing's motion, at the thing's cells; out of view, the share that kept its line, the share at rest and the share that left its line | yes, while things move in view: four numbers (how often a moving thing comes to rest or leaves its line, how far ahead and aside it then goes), by imagined lessons | untaught: it answers as the map until it has watched things move | held with the map: `save`, `load` and a brain's `space` keep what it learned | A person's hand out of view, twelve founders: 9.4 cm, where the map without physics reads 22.9; 10.3 after 25 scenes watched ([`mapped.py --physics`](../benchmarks/tracking/mapped.py)) |
| [Values carried with a thing](space.md#values-carried-with-a-thing) | Each thing's colour, form or other values held with it while it is out of view, and the one thing at a place read whole | `Map(plane, values={"hue": 8})`; a report `(kind, place, {"hue": code})`; `values_at`, `where_is_value`, `thing_at(place)` | each thing's values on its cells | no | empty | held with the map | |

How the senses change the map ([space](space.md#how-a-position-travels)):

- **A thing enters when it is sensed.** A report is a kind, given as a number, and a place:
  `seen=` for the camera, `heard=` for the place a sound names, `felt=` for the place the body's
  own readings name. No list of things is given beforehand.
- **With no sensory input nothing changes.** The last known place stays in the state, to the
  bit, for any number of moments.
- **A report updates a place.** A report near a thing of its kind is that thing, seen again or
  moved unseen: its old place is cleared and the new one written.
- **A place seen empty.** `lit` says which places the camera sees. A thing whose last known
  place the camera sees, with no report of its kind, is not there. The map places it once on the
  places out of sight within `reach` of where it was last seen; with none, it is kept by its
  kind as "not known where". After that, sight only takes places away from it. `empty="keep"`
  and `empty="clear"` are the other rules.
- **Questions are answered by settling.** `where_is(kind)` gives the places of a kind and
  `what_is_at(place)` the kind there. `things()` lists every thing with its kind, place, state
  and the moments since it was sensed.

- **A hidden thing that moves** stays where it vanished, unless the map has learned physics:
  `Map(plane, physics=True)` learns how things move while they are in view and carries a hidden
  thing on along its line, leaving a share where it may have come to rest and a share where it
  may have turned ([learned physics](space.md#learned-physics-on-the-map)).

`cadence.space.Space`, the earlier form that holds a row a thing in a program, is kept as the
baseline the map is read against
([the baseline](space.md#the-baseline-places-held-by-a-program)).

```python
from cadence.space.map import Map

APPLE, CUP = 0, 1

def camera(points):                                     # the camera sees right of x = -0.1
    return points[:, 0] > -0.1

room = Map((-1.0, 1.0, -0.2, 1.4))                      # a plane of 2 m by 1.6 m, no thing in it
room.moment(seen=[(APPLE, [0.0, 0.6])], lit=camera)     # the apple enters when it is seen
room.moment(heard=[(CUP, [-0.5, 1.0])])                 # the cup enters when it is heard
for _ in range(100):
    room.moment()                                       # no sensory input: nothing changes
assert np.allclose(room.where_is(APPLE), [[0.0, 0.6]], atol=0.001)    # "where is the apple?"
room.moment(heard=[(CUP, [-0.3, 1.0])])                 # heard elsewhere: the cup's place moves
assert room.what_is_at([-0.3, 1.0]) == CUP and room.what_is_at([-0.5, 1.0]) is None
room.moment(lit=camera)                                 # the camera sees the apple's place empty
apple, cup = room.things()
assert apple["state"] == "near" and not camera(room.centers[apple["cells"]]).any()
assert cup["state"] == "held"                           # out of sight, the cup stays
```

The apple is held on the places out of sight near where it was last seen: it is not where the
camera saw it, so it is where the camera cannot see, near there.

## Growing and grafting

Two calls put parts into a brain after its birth. Both return a new brain and leave the brains
they read unchanged. The rows under them are the other ways to combine, keep and change a brain.

| Call | For | What the new brain keeps | What starts at zero or afresh |
| --- | --- | --- | --- |
| [`brain.grow(...)`](grow.md#grow-a-trained-brain) | New, empty parts on a trained brain: `recall=True`, `recall_heads=k`, `history_decays=(...)`, `efference_amplitude=a`, `slots=(...)` | every learned weight, the optimizer's history, the memories' records and settings, the actor, the critic, the arousal and a map the brain holds | every synapse that joins a new part to the brain, and the streams |
| [`brain.graft(donor, regions)`](grow.md#graft-trained-regions-into-a-larger-brain) | Trained regions of another brain in this one, or a whole brain as one region (`into=`) | the donor's synapses, biases and gains among the grafted regions; everything else is this brain's own | the joints to the rest of this brain (`joints="zero"`), the grafted synapses' optimizer history, and the streams |
| [`Brain.compose(..., trained=[module])`, `brain.graft(module)`](#a-trained-module) | A trained module's regions in a new brain, or in a brain that holds them | the module's synapses, biases and gains, held unless `freeze=False`; everything else is this brain's own | the synapses that read the module (`joints="kept"` keeps a graft's), and the streams |
| [A second skill through lessons](grow.md#combine-the-skills-of-two-brains) | Two brains whose layouts differ | grow a slot on one, then teach it with the other's answers | the new slot |
| [`brain.save(path)`, `Brain.load(path)`](start.md#8-save-and-load) | The same life continued later, or on another backend | everything: weights, memories, streams, a pending action, a map the brain holds | nothing |
| [`brain.retune(...)`](tune.md#retune-the-same-life) | Another value of a setting in a life under way | everything | nothing; it refuses a setting that builds a part |

`grow(recall=True)` gives a brain the memory a new brain holds, and with it the heard history's
one block where the brain has none. `recall_founder=True` beside it grows the memory at its
founder settings and no history.

```python
rng = np.random.default_rng(0)
kinds = np.eye(6)[:4]                                     # four kinds of observation
donor = Brain.compose(inputs=6, actions=4, modules=(32,), seed=1, recall=False)
for _ in range(100):                                      # the donor learns the four kinds
    kind = rng.integers(0, 4, size=16)
    donor.lesson(kinds[kind] + 0.1 * rng.normal(size=(16, 6)), kind)
    if (donor.predict(kinds) == np.arange(4)).all():
        break
assert (donor.predict(kinds) == np.arange(4)).all()

bigger = donor.grow(recall=True, slots=(4, 2))            # a memory and a second slot of two
assert bigger.recall is not None and bigger.act(kinds, greedy=True).shape == (4, 2)
assert (bigger.predict(kinds)[:, 0] == np.arange(4)).all()   # what it knew is kept

host = Brain.compose(inputs=6, actions=4, modules=(32,), seed=2, recall=False)   # a newborn
grafted = host.graft(donor, ["sensory", "association", "motor"], freeze=True)
assert (grafted.predict(kinds) == donor.predict(kinds)).all()   # the skill arrives
assert not grafted.learner.plastic_synapses.all()         # the grafted synapses are frozen
```

### What `graft` carries from a donor brain

With the donor brain in hand, `graft` carries its regions into another brain
([graft trained regions](grow.md#graft-trained-regions-into-a-larger-brain)).

- **The donor's weights are kept.** The grafted neurons take the donor's biases and gains, and
  the synapses among them take the donor's contact counts, efficacies and plasticity masks. They
  drive their neurons as they did in the donor.
- **The joints start at zero, or are kept.** A joint is a synapse of the host between a grafted
  neuron and the rest. With `joints="zero"` the graft settles at first on what it reads from its
  own regions, and learning gives the joints weight. With `joints="kept"` the joints keep the
  host's own weights, so the graft is read at once and the host changes at once.
- **`freeze=True` holds the graft.** It is on for a module unless given. The grafted synapses
  and neurons stop learning, while the joints and the rest of the host learn. Set `brain.learner.plastic_synapses` and
  `plastic_neurons` back to `True` to let the graft learn again.
- **What a graft carries.** Weights, biases and gains of the regions you name. Each grafted pair
  of regions holds the same number of neurons, and every synapse of the donor among them is a
  synapse of the host.
- **What a graft leaves.** The memories and their records, the settings, the actor, the critic,
  the arousal and a map the brain holds are the host's own. The streams start afresh.
- **A limit.** A donor region that settled with its donor's motor feedback, as an association
  region does, settles in the host without that feedback
  ([how a new part joins the brain](grow.md#how-a-new-part-joins-the-brain)).

The example above grafts a trained pathway into a newborn and checks that the skill arrives:
the grafted brain answers as its donor does, before any lesson.

## Parts for an anatomy of your own

The tables above are the parts `Brain.compose` assembles. The same parts are public classes, for
a brain you wire yourself: your own regions, a measured connectome, evolved wiring. `grow` takes
no custom anatomy, and `graft` takes one. A name written alone is at the top level (`cd.Genome`);
the others are imported from the module written before them.

| Part | For | Guide |
| --- | --- | --- |
| `Genome`, `Region`, `Projection`, `develop` | List regions and projections, then lay them out into one `Connectome` | [your own anatomy](anatomy.md#genome-development-brain) |
| `cadence.regions`: `visual_cortex`, `cortex`, `motor_cortex`, `prefrontal_cortex` | The standard regions, as builders | [the catalogue of regions](anatomy.md#the-catalogue) |
| `Brain.compose(inputs, actions, connectome=...)`, `Brain(connectome, ...)` | Give a custom anatomy the composed founders, memories and learners | [genome, development, brain](anatomy.md#genome-development-brain) |
| `Genome.composed`, `Genome.observation_width` | The layout `compose` develops, to edit or evolve; the key width of its memories | [genome, development, brain](anatomy.md#genome-development-brain) |
| `evolve`, `genes`, `cadence.genome.mutate` | Selection over genomes and settings | [evolve a brain](anatomy.md#evolve-a-brain) |
| `Connectome` | A measured or hand-made wiring with named populations | [brains from a connectome](anatomy.md#brains-from-a-connectome) |
| `NeuralGraph`, `NeuronModel`, `BrainState`; `cadence.brain`: `Apical`, `Equilibrium`, `Nudge`; `cadence.neuron`: `Adaptation` | The runnable graph of graded neurons and what a settle returns | [how the brain settles](settling.md), [the API](api.md#neuralgraph-cadence) |
| `cadence.blocks`: `layout`, `BlockTransport`, `block_contrast` | The cut of a graph into dense blocks that a settle sums over | [the API](api.md#blocks-cadenceblocks) |
| `Learner`, `LearnerConfig`, `LearningPhaseError`, `layered`, `learning_neuron_model`; `cadence.learning`: `GraphHolder`, `embedded` | The lesson's learner over any graph, and graphs to try it on | [the free/nudged rule](settling.md#learning-the-freenudged-rule), [the API](api.md#learning-cadencelearning) |
| `ActorCritic`, `ActorCriticConfig`; `cadence.plasticity`: `Maturity` | The reward learner over any learner | [a custom reward learner](reward.md#a-custom-reward-learner) |
| `ArousalConfig`; `cadence.arousal`: `Arousal` | The arousal law of one stream, usable alone | [the API](api.md#arousal-cadencearousal) |
| `Trace`, `Message`; `cadence.stream`: `Efference`, `History`, `Recall` | The per-stream memories on any graph | [traces](memory.md#traces), [a held message](memory.md#a-held-message), [the API](api.md#streams-cadencestream) |
| `FastSynapses`, `SynapticMemory`, `PatternSeparator` | Delta-rule stores and the code that keeps their keys apart | [standalone memory stores](memory.md#standalone-memory-stores) |
| `LearnedCode`, `cadence.fields.LearnedFields` | The tables and rules of the learned code and of the learned receptive fields | [the API](api.md#the-learned-code-cadencecode), [what the stage is](senses.md#what-the-stage-is) |
| `LongTermMemory`, `LongTermRead`, `cadence.longterm.LongTermRecords` | The store of records, what a read of it returns, and a brain's own records | [the API](api.md#streams-cadencestream) |
| `cadence.memories`: `Memories`, `Moment`, `EpisodicRecords` | The one contract every memory of a composed brain keeps, and the episodic records | [the API](api.md#the-memories-cadencememories) |
| `calibrate_bias`, `naive_efficacy`, `preflight`, `seam_report` | Checks and starting points before the first lesson | [check before the first lesson](reward.md#check-before-the-first-lesson) |
| `certificate`, `ep_structure`, `row_mass`, `lipschitz_constant`, `conformance`; `cadence.certificate`: `Certificate`, `EPStructure` | What a settle guarantees, and a neuron-by-neuron reference to check a backend against | [the settling certificate](settling.md#the-settling-certificate) |
| `record_settlements`; `cadence.recording`: `SettlementRecord` | Every settling step, for a display or an audit | [record every settling step](api.md#record-every-settling-step) |
| `Receipt`, `canonical_json` | A result with its sources, verifiable later | [receipts](evaluate.md#receipts) |
| `cadence.checkpoint`: `save`, `load` | A learner's checkpoint (`Brain.save` keeps a whole brain) | [checkpoints](api.md#checkpoints-cadencecheckpoint) |
| `load_module`, `cadence.modules`: `names`, `load`, `save`, `host`, `Module` | A module file read; the modules the library ships listed and loaded; a trained module written, and its regions named in a brain | [modules](#modules-parts-that-arrive-as-files), [the API](api.md#modules-cadencemodules) |
| `cadence.space.map`: `Map`, `Sense`, `sparse_codes` | The map of things, a taught projection of a reading onto its cells, and codes of several units a kind | [space](space.md), [the API](api.md#the-map-of-things-cadencespacemap) |
| `cadence.space.physics`: `Physics` | What a map learns of how things move, shared by maps or kept in a map's file | [learned physics](space.md#learned-physics-on-the-map), [the API](api.md#learned-physics-on-the-map-cadencespacephysics) |
| `cadence.space`: `Space`, `Interface` | The earlier form, a program that holds a row a thing, kept as the baseline | [the baseline](space.md#the-baseline-places-held-by-a-program) |
| `available_backends` | The backends this machine can run | [backends](backends.md) |

```python
genome = cd.Genome.composed(6, 4, modules=(16,))           # the layout compose develops, to edit
anatomy = cd.develop(genome, seed=0)                       # one connectome, the same for one seed
custom = Brain.compose(6, 4, connectome=anatomy, seed=0, episodic=False)
names = [region.name for region in genome.regions]
assert names == ["sensory", "association", "prefrontal", "motor"]
assert custom.act(np.eye(6)[[0]], greedy=True).shape == (1,)
```

## Brains for a purpose

Whole brains, each taken from a guide or a benchmark, so every figure has a receipt. Each
lists the parts it uses and why. The code is small enough to run in seconds; the readings come
from the full runs named beside them.

### A transcriber

The composition of the [speech recipe](speech.md): it hears recorded speech and says one letter,
a space or nothing every 40 ms.

| Part | Why |
| --- | --- |
| `frontend.Hearing` | Audio becomes a small image of 40 bands by 24 frames every 40 ms |
| `learned_fields=64` | The fields read the image the same at every moment and in every band. They double the letter read from the sound, from .18 to .35 |
| `fields_motor=1.0` with `learning_surprise=False` | A pathway from the fields straight to the motor, with every row taught: the letter said, given the letter held, rises from .42 to .78 |
| `modules=(256,)` | A wider association holds more of what the fields hold: on spoken words .575 at 256 neurons against .431 at 64, where the fields hold .626 |
| The actor's rates at zero | The brain learns from lessons alone |
| `align.Alignments`, `decode.WordBeam`, `stream.StreamReader` | A teacher that places the letters, text through a word list, and live audio |

```python
from cadence.speech.align import Alignments
from cadence.speech.decode import Alphabet, WordBeam
from cadence.speech.frontend import Hearing, log_mel
from cadence.speech.stream import StreamReader

rng = np.random.default_rng(0)
recording = rng.standard_normal(16000) * np.abs(np.sin(np.linspace(0, 20, 16000)))  # stands in
frames = log_mel(recording)
hearing = Hearing.fit([frames])                       # per-band statistics of the training audio
alphabet = Alphabet()                                 # blank, a-z, the apostrophe, space
ears = Brain.compose(hearing.shape, alphabet.size, seed=0,
                     learned_fields=64, modules=(256,), fields_motor=1.0,
                     learning_surprise=False,
                     actor_eta=0.0, actor_eta_bias=0.0, actor_eta_critic=0.0)
assert ears.parameters() == 1_288_284

rows = hearing.steps(frames)                          # one row per 40 ms step
labels = Alignments().even("first", len(rows), alphabet.encode("go on"))  # an even split to begin
ears.reset()
for row, label in zip(rows, labels, strict=True):
    ears.step(row[None], teacher=[label])             # one lesson and one act per step

ears.fields.learning = False                          # read without moving the fields
reader = StreamReader(ears, hearing, words=WordBeam(["go", "on", "no"]))
for start in range(0, 16000, 1600):
    reader.push(recording[start : start + 1600])      # 100 ms blocks, as a microphone gives them
assert len(reader.actions) == 24 and isinstance(reader.finish(), str)
```

Readings of this composition: on 2.5 hours of read speech it reads .33 characters after two
passes, level with a CTC transformer of its size at two passes, where CTC controls trained
offline to their stopping rule read .44
([letters chamber](../benchmarks/letters/README.md),
[#304](https://github.com/muellerberndt/cadence/issues/304)). At that letter level no learner
forms words. It answers a 40 ms step in 1.05 ms on one core and trains an hour of audio in 126
seconds on an NVIDIA A10G ([#314](https://github.com/muellerberndt/cadence/issues/314)). The
full recipe, with training from transcripts by forced alignment and corrections for a new
speaker, is `benchmarks/letters/recipe.py` ([the recipe script](speech.md#the-recipe-script)).

### An agent that answers from facts it read once

The brain of the memory-scale benchmark's
[third declaration](../benchmarks/memory_scale/README.md#the-third-declaration-a-brain-that-writes-and-reads-its-own-records),
at a small size. It hears a fact as four moments (who, did what, a turn, to whom), files it as a
record of its own, and answers a question about it in a later episode.

| Part | Why |
| --- | --- |
| The default brain | Its association learns, by lessons, to answer from what a memory holds |
| `message=70` | The held message is the key: what the episode is about, the same for a fact and its question |
| `message_boundary=TURN, message_boundary_holds=True` | The key is taken at the turn, before the fact says what it says, so a fact that changes keeps its key |
| `longterm=64` | Each stream's records: the moment after the turn is written under the key, and read back before the settle of a later answer |

```python
AGENTS, VERBS, PATIENTS, TURN = 6, 4, 4, 14     # agents 0-5, verbs 6-9, patients 10-13, the turn
STREAMS = 8                                     # eight streams, each with records of its own

def fact(agent, verb, patient=None):
    """Four moments: who, did what, the turn, and to whom (silent in a question)."""
    rows, moments = np.arange(STREAMS), [np.zeros((STREAMS, 15)) for _ in range(4)]
    moments[0][rows, agent] = 1.0
    moments[1][rows, AGENTS + verb] = 1.0
    moments[2][:, TURN] = 1.0
    if patient is not None:
        moments[3][rows, AGENTS + VERBS + patient] = 1.0
    return moments

def tell(brain, about, patient):
    brain.reset()                               # a new episode: the notebook's slots are emptied
    for moment in fact(about // VERBS, about % VERBS, patient):
        brain.act(moment, greedy=True)          # the moment after the turn becomes a record

def ask(brain, about, answer=None):
    brain.reset()
    *heard, silent = fact(about // VERBS, about % VERBS)
    for moment in heard:
        brain.act(moment, greedy=True)
    if answer is not None:
        brain.lesson(silent, answer)            # taught to answer from the record it reads
    return brain.act(silent, greedy=True)

knower = Brain.compose(15, PATIENTS, seed=0, message=70,
                       message_boundary=TURN, message_boundary_holds=True, longterm=64)
rng = np.random.default_rng(0)
pairs = rng.permutation(AGENTS * VERBS)
nursery, fresh = pairs[:16], pairs[16:]         # eight pairs that no lesson asks about
for _ in range(60):                             # the nursery: a fact is told, asked and taught
    about = rng.choice(nursery, size=STREAMS)
    patient = rng.integers(PATIENTS, size=STREAMS)
    tell(knower, about, patient)
    ask(knower, about, patient)

told = {}
for about in fresh:                             # eight new facts, each told once, no lesson
    told[about] = rng.integers(PATIENTS, size=STREAMS)
    tell(knower, np.full(STREAMS, about), told[about])
right = np.mean([ask(knower, np.full(STREAMS, about)) == told[about] for about in fresh])
print("facts told once, answered:", right)      # chance is .25
assert right > 0.6

records = knower.longterm.stores[0].count      # the first stream's records
changed = (told[fresh[0]] + 1) % PATIENTS       # the first new fact changes
tell(knower, np.full(STREAMS, fresh[0]), changed)
assert knower.longterm.stores[0].count == records           # revised in place: no second record
assert (ask(knower, np.full(STREAMS, fresh[0])) == changed).mean() > 0.6
```

Readings at full size: a brain with a 280-unit message answers facts it heard once among 10,000
records a stream at .980 to 1.000, and the same brain without `longterm` at .1025 to .1425, where
chance is .125 (six fresh founders,
[#288](https://github.com/muellerberndt/cadence/issues/288)). With the address of pairs it
answers .960 to 1.000 of 100,000 facts, and a revised fact is current at .995 to 1.000 and never
stale (twelve fresh founders, [#310](https://github.com/muellerberndt/cadence/issues/310)). For a
conversation, where one episode tells many facts and a question shares few words with its
statement, add `longterm_turn`, `longterm_distinct` and `longterm_best`
([turns in a conversation](memory.md#turns-in-a-conversation-opt-in),
[encyclopedia](../benchmarks/encyclopedia/README.md)).

### A body taught by a demonstrator

A hand that reaches a target and grips it, taught by a demonstrator that knows how. The recipe
is the [coaching chamber](../benchmarks/coaching/README.md)'s: watch first, then act on its own
path while the demonstrator labels every state it reaches.

| Part | Why |
| --- | --- |
| `cd.PopulationCode` | Each continuous reading is spread over tuned inputs, so "the target is close" has inputs of its own. As one raw number a reading drives the cortex in one direction only |
| `slots=(3, 2)` | One choice per motor: the arm (back, hold, forth) and the grip (open, close) |
| The default brain | Its lessons teach only the moments it answers wrong |
| `lesson`, then `act(greedy=True)` | Teach a moment before acting on it. A greedy act awaits no reward, so the next lesson is legal |

```python
STEP, NEAR, MOMENTS, BODIES = 0.1, 0.1, 16, 32
senses = cd.PopulationCode([(-0.3, 0.3), (0.0, 1.0)], per=16)   # the gap to the target, the hand

def demonstrator(hand, target):
    """One command per motor: the arm (0 back, 1 hold, 2 forth) and the grip (0 open, 1 close)."""
    gap = target - hand
    near = np.abs(gap) < NEAR
    return np.stack([np.where(near, 1, np.where(gap > 0, 2, 0)), near.astype(int)], axis=1)

def world(hand, target, command, rng):
    """The arm moves; a grip closed at the target takes it, and the next target appears."""
    hand = np.clip(hand + STEP * (command[:, 0] - 1), 0.0, 1.0)
    taken = (command[:, 1] == 1) & (np.abs(target - hand) < NEAR)
    return hand, np.where(taken, rng.random(len(hand)), target), int(taken.sum())

def episode(body, rng, own, teach=True):
    """Sixteen moments of 32 bodies; returns the targets taken. `own`: the brain's moves run."""
    body.reset()
    hand, target, takes = rng.random(BODIES), rng.random(BODIES), 0
    for _ in range(MOMENTS):
        seen = senses(np.stack([target - hand, hand], axis=1))
        shown = demonstrator(hand, target)
        if teach:
            body.lesson(seen, shown)                    # teach the moment, then act on it
        command = body.act(seen, greedy=True)
        hand, target, taken = world(hand, target, command if own else shown, rng)
        takes += taken
    return takes

def held_out(body, own=True):
    """A frozen copy on the same held-out starts: greedy acts, nothing taught."""
    return episode(copy.deepcopy(body), np.random.default_rng(100), own, teach=False)

body = Brain.compose(inputs=senses.inputs, actions=5, slots=(3, 2), seed=0)
rng = np.random.default_rng(0)
newborn, demonstrated = held_out(body), held_out(body, own=False)
for _ in range(8):
    episode(body, rng, own=False)                       # watch: the demonstrator's moves run
watched = held_out(body)
for _ in range(4):
    episode(body, rng, own=True)                        # its own path, every moment labelled
coached = held_out(body)
print("targets taken:", newborn, "newborn,", watched, "watched,", coached, "coached,",
      demonstrated, "by the demonstrator")
assert coached > 0.6 * demonstrated and coached > newborn
```

Readings of the recipe on a cart-pole (three founders, 32 held-out starts,
[coaching chamber](../benchmarks/coaching/README.md),
[#309](https://github.com/muellerberndt/cadence/issues/309)): the four raw readings balance 0
starts of 32 after watching, and through the population code 1 to 22. The first round on the
brain's own path drops every founder to 0 starts, and two of three reach 32 of 32 by the fourth
round. Following each of its own episodes with a watched one, no founder falls below 259 steps
of 500. The rounds swing, so read several founders and keep the best checkpoint
([teach on the brain's own path](teach.md#teach-on-the-brains-own-path)). A body with a camera
adds `learned_fields` and `ports` ([senses](#senses)). A body with many senses by name and a
code its memories key on reads its senses beside the code (`cortex_reads="both"`,
[what the cortex reads](senses.md#what-the-cortex-reads)).

### A creature that lives on what the world pays

One continuing life with no teacher: the `live` arm of the
[odour nursery](../benchmarks/reversal/README.md). It meets one of four odours at each trial and
approaches or avoids. Approaching the sugar odour pays, approaching another costs, and the sugar
moves without notice.

| Part | Why |
| --- | --- |
| `arousal=True` and `live` | The creature answers calmly from one settle and learns while young, surprised or short of its usual income |
| The actor and the critic, as composed | They learn from every aroused outcome |
| The associative store, at `consolidation=0.25` | One paid outcome is a record at once, which carries the repair after the sugar moves |
| `working_memory_amplitude=0.3, working_memory_decay=0.2, scales={"trace": 12.0}` | The nursery's working trace: quiet, slow and read strongly |
| `recall=False` | Every odour shows what to do, so no notebook is needed |

```python
odours = np.eye(4)
creature = Brain.compose(4, 2, modules=(32,), seed=0, recall=False, arousal=True,
                         working_memory_amplitude=0.3, working_memory_decay=0.2,
                         scales={"trace": 12.0}, consolidation=0.25)
rng = np.random.default_rng(0)
odour = int(rng.integers(4))
action = creature.live(odours[[odour]])
right, modes = [], []
for trial in range(600):
    sugar = 0 if trial < 300 else 1                     # the sugar moves, unannounced
    best = int(odour == (sugar if odour < 2 else 2))    # approach (1) the sugar odour only
    right.append(int(action[0]) == best)
    reward = 0.0 if action[0] == 0 else (1.0 if best else -1.0)
    odour = int(rng.integers(4))
    action = creature.live(odours[[odour]], reward=[reward])
    modes.append(creature.last_arousal["mode"])

assert sum(right[260:300]) >= 36 and modes[260:300].count("routine") >= 36   # calm and right
assert "aroused" in modes[300:]                                              # the change wakes it
assert sum(right[-40:]) >= 36 and modes[-40:].count("routine") >= 36         # repaired, calm again
```

Readings of this composition: over 40 lives on ten fresh seeds, 40 acquire the rule, 39 reverse
when the sugar moves, 39 return when it moves back and 40 keep the unrelated pair of odours
([odour nursery](../benchmarks/reversal/README.md)). For a life of many thousands of moments in
which skills come and go, add `maturity=True` and `memory_fade`
([maturity](reward.md#maturity-opt-in),
[records that fade](memory.md#records-that-fade-with-disuse-opt-in)).

<a id="a-brain-that-holds-the-map"></a>

### A brain that knows where things are

A brain whose camera looks at a kitchen and then turns away. The map it holds keeps where each
thing was last seen, and answers where a thing is and what is at a place. This section is the
one home of a map held in a brain; the [space guide](space.md) holds the map itself.

| Part | Why |
| --- | --- |
| `trained=["place"]` | The place module by its name: the map of things, each thing's kind and last known place, held while the camera looks elsewhere. It becomes `brain.space`, and `save` and `load` keep it with the brain |
| `senses={"touch": 8}` | The brain's own senses, declared by name ([senses by name](senses.md#senses-by-name)). The map's read joins them as the sense `space`: `where`, one value a cell, and `what`, one a code unit |
| `live({"touch": touch})` | An observation carries the brain's own senses. The brain reads its map itself at every moment |
| `lit=` at each moment | The places the camera sees. A turn that reports nothing leaves each thing where it was |

```python
APPLE, BREAD = 0, 1

def ahead(points):                                       # the camera looks to the right
    return points[:, 0] > 0.0

def behind(points):                                      # and then turns to the left
    return points[:, 0] < 0.0

kitchen = Brain.compose(senses={"touch": 8}, actions=2, arousal=True, seed=0,
                        trained=["place"])               # the built-in map, by its name
assert kitchen.senses == {"touch": slice(0, 8),
                          "space": {"where": slice(8, 840), "what": slice(840, 856)}}
touch = np.zeros((1, 8))
touch[0, 2] = 1.0
kitchen.space.moment(seen=[(APPLE, [0.3, 0.6]), (BREAD, [0.6, 1.0])], lit=ahead)
action = kitchen.live({"touch": touch})                  # the brain reads its map itself
for _ in range(20):
    kitchen.space.moment(lit=behind)                     # the camera turns away: no report
action = kitchen.live({"touch": touch}, reward=[1.0])
assert np.allclose(kitchen.space.where_is(APPLE), [[0.3, 0.6]], atol=0.001)   # held unseen
read = kitchen.observation_code({"touch": touch})        # the row the brain reads
assert read.shape == (1, 856) and read[0, kitchen.senses["space"]["what"]][APPLE] > 0
assert kitchen.space.what_is_at([0.6, 1.0]) == BREAD     # "what is at this place?"
assert kitchen.space.what_is_at([-0.5, 0.5]) is None     # in view, and nothing there
again = Brain.load(kitchen.save("kitchen.npz"))          # the map and the names are saved
assert again.space.what_is_at([0.3, 0.6]) == APPLE and again.senses == kitchen.senses
```

The camera sees none of the places where the apple and the bread were last seen, so each stays
at its last known place for any number of moments. The brain reads `where` and `what` at every
moment; what it does with them is its own task, taught by lessons or rewards as any brain's is.

The long form sizes the inputs by hand, assigns the map and passes its read:

```python
place = cd.modules.load("place")                         # the built-in map
by_hand = Brain.compose(inputs=place.count + place.units, actions=2, seed=0)
by_hand.space = place                                    # the brain holds the map
by_hand.space.moment(seen=[(APPLE, [0.3, 0.6])], lit=ahead)
by_hand.act(by_hand.space.observation()[None])           # the caller passes where and what
assert by_hand.senses == {}                              # no sense is named
```

Both forms compose one brain: `senses={"touch": 8}` with the map in `trained=` is the brain of
`inputs=8 + place.count + place.units` with the map assigned and its read placed after the
touch in every row, to the bit.

**The map's read is small.** A thing held on the built-in map reads `where` at length .010
and `what` at length .019, beside a touch at length 1: the row the brain reads with an apple on
the map lies at cosine .9998 from the row with the map empty, and a brain without a code
settles on that row and keys its memories on it. With `code=units` the brain's senses are equal
([equal senses](senses.md#equal-senses-in-the-fixed-code)): `where` and `what` enter the code
at unit length beside the touch, and the code with the apple on the map lies at cosine .56 from
the code of the empty map.

```python
coded = Brain.compose(senses={"touch": 8}, actions=2, seed=0, code=256, trained=["place"])
empty = coded.observation_code({"touch": touch})         # the map holds no thing
bare = np.hstack([touch, np.zeros((1, 848))])            # the row of the empty map
coded.space.moment(seen=[(APPLE, [0.3, 0.6])], lit=ahead)
map_read = coded.space.observation()
assert np.isclose(np.linalg.norm(map_read[:832]), 0.010, atol=0.001)   # where
assert np.isclose(np.linalg.norm(map_read[832:]), 0.019, atol=0.001)   # what
row = np.hstack([touch, map_read[None]])                 # the row with the apple on the map
assert float(bare[0] @ row[0]) / np.linalg.norm(row) > 0.9997
apple = coded.observation_code({"touch": touch})
assert abs(float(empty[0] @ apple[0]) - 0.56) < 0.02     # at unit length the map moves the code
```

**The map read as a sense.** `Map(read="sheet")` gives the brain every unit's picture of the
plane in place of `where` and `what`: which kind is where, for every kind at once, at a gain the
map is born with, the gain at which one thing whose code lights one unit (a kind of its own unit,
no named value) reads at length 1 at a cell's middle, at the founder `level`; a thing whose code
lights k units reads at about the root of k, and a larger `level` reads shorter. With
`overlap=1.0` each picture is read a second time through overlapping fields (a cell's activity
spread over its neighbours by a bell one cell wide), which helps where an answer lies between
places a lesson lit. The brain then reads the sense `space` as the fields `sheet` and `fields`.
No `code=` and no hand gain is needed: a brain of two cortices taught to face a thing out of
view answers right 0.98 of the time from this read, as from a sheet scaled by hand, against 0.67
from the settled read.

```python
sensed = Brain.compose(senses={"touch": 8}, actions=2, seed=0,
                       trained=[Map((0.0, 2.0, 0.0, 2.0), (12, 12), units=4, read="sheet",
                                    overlap=1.0)])
assert sensed.senses["space"] == {"sheet": slice(8, 584), "fields": slice(584, 1160)}
sensed.space.moment(seen=[(APPLE, [0.3, 0.6])], lit=ahead)
assert abs(np.linalg.norm(sensed.space.observation()[:576]) - 1.0) < 0.001
```

What holding a map means:

- **Held by the brain.** A map in `trained=`, by the name the library ships it under
  (`trained=["place"]`) or as an object (`trained=[map]`), becomes `brain.space`; `brain.space
  = map` assigns one by hand. The map is a graph of its own inside the brain object, beside the
  brain's connectome. A brain holds one map.
- **Saved with the brain.** `brain.save` writes the map's settings, codes and carried state
  under `space/`, and `Brain.load` restores them. A brain without a map saves no `space/` key.
- **What the brain reads.** By default, `brain.space.observation()` gives `where`, one value
  per cell (832 for the built-in map), and `what`, one per code unit (16). With
  `read="sheet"` the input consists of `sheet` and optionally `fields`, as above.
  With the map in `trained=` the read is the sense `space`, after the brain's own inputs
  (`brain.senses["space"]`): an observation carries the brain's own senses, as a dict or as
  rows of their width, and the brain reads its map at every operation that takes observations.
  A row of the whole width (`brain.inputs`) is taken as it is, the map's part as given: the
  form of a recorded row, and of a read the caller imagines. A brain composed with
  `inputs=sum(map.reads().values())` and `brain.space = map` takes the read from its caller (the
  long form above).
- **Beside trained modules.** `trained=[module, "place"]` builds the brain around the module
  with the map among its senses: the brain's own inputs, the map's read, then the module's
  inputs. `module.columns(brain)` gives the module's columns of the whole row.
- **Only the senses change it.** The map has no taught synapse, so the brain's lessons and
  rewards do not reach it: `moment` alone writes it.

## Modules: parts that arrive as files

A module is a part that arrives as a file. A brain for a purpose is assembled from modules that
arrive ready, and then lives to learn its own tasks. There are two kinds of module file, and
`cd.load_module(path)` reads both:

| Kind | What it holds | Made by | Joins a brain by |
| --- | --- | --- | --- |
| A map file | A map of things: its settings, codes and carried state ([space pieces](#space-pieces)) | `map.save(path, card=...)`; the library ships `place` | `Brain.compose(..., trained=["place"])` by its name, `trained=[map]`, or `brain.space = map` |
| A trained module | A trained brain's regions with their interface: the regions its own senses drive and the regions a host reads | `brain.save_module(path, name=, inputs=, published=, regions=)` | `Brain.compose(..., trained=[module])`, `brain.graft(module)` |

`cd.modules.names()` lists the modules the library ships and `cd.modules.load(name)` returns
one. The library ships the place module, a map file; a trained module of your own loads the
same way from wherever it lies.

### A module file

A module file is one NumPy archive of arrays and one JSON record. The record holds the format
(`cadence-space-map/1` for a map, `cadence-module/1` for a trained module), the library version
that wrote it, a card that says what the module is and what it reads, and a checksum of every
array. A map's record holds its settings. A trained module's record holds its name, its regions
and their sizes, its `inputs` (the regions its own senses drive), its `published` regions (those
a host reads) and an `interface` of its own; its arrays are the trained brain's, floats in 32
bits.

Loading one runs no code from the file:

- The archive is read without pickled objects, and the record is plain JSON.
- The record is checked field by field, every array against its checksum, and the arrays
  against the map's cells or the trained brain's regions. A file that fails is refused with a
  `ValueError` that says what is wrong with it.
- The checksums catch a damaged or changed file. They are no signature and do not say who
  wrote it.

```python
from cadence.space.map import Map

assert cd.modules.names() == ["place"]                   # the modules the library ships
built_in = cd.modules.load("place")                      # a new map at every call
assert built_in.things() == [] and built_in.cells == (32, 26) and len(built_in.codes) == 16

built_in.moment(seen=[(APPLE, [0.3, 0.6])])
kitchen_file = built_in.save("kitchen-map.npz", card={"what": "a kitchen with an apple"})
taken = cd.load_module(kitchen_file)                     # a map file from outside the library
assert taken.what_is_at([0.3, 0.6]) == APPLE             # with the state it carried
assert Map.card_of(kitchen_file)["what"] == "a kitchen with an apple"
```

The built-in `place` map starts empty with learned physics disabled. Use the
[learned physics guide](space.md#learned-physics-on-the-map) to build and teach a predicting map.

### A trained module

Train a brain on a skill, save its regions with `save_module`, and build a new brain around
them: the skill arrives before any lesson.

```python
rng = np.random.default_rng(0)
kinds = np.eye(6)[:4]                                    # four kinds of thing, six readings each

def sample(count):
    kind = rng.integers(0, 4, size=count)
    return kinds[kind] + 0.1 * rng.normal(size=(count, 6)), kind

donor = Brain.compose(inputs=6, actions=4, modules=(32,), seed=1, recall=False)
readings, kind = sample(64)                              # held out
for _ in range(200):                                     # the skill: which kind the readings show
    donor.lesson(*sample(16))
    if (donor.predict(readings) == kind).mean() >= 0.95:
        break
assert (donor.predict(readings) == kind).mean() >= 0.95

kinds_file = donor.save_module(
    "kinds.npz", name="kinds",
    inputs=["sensory"],                                  # the regions its own senses drive
    published=["motor"],                                 # the regions a host reads
    regions=["sensory", "association", "motor"],         # every region from the first to the last
    card={"trained on": "noisy readings of four kinds"},
)
module = cd.load_module(kinds_file)
assert module.record["format"] == "cadence-module/1" and module.width == 6

host = Brain.compose(inputs=3, actions=2, seed=5, trained=[module])   # three inputs of its own
assert module.columns(host).tolist() == [3, 4, 5, 6, 7, 8]   # the module's inputs follow its own
host.act(np.hstack([rng.random((64, 3)), readings]), greedy=True)
motor = host.connectome.populations["kinds/motor"]       # the module's regions: kinds/<region>
arrived = host.basal_ganglia.state.activation[:, motor].argmax(axis=1)
assert (arrived == donor.predict(readings)).mean() >= 0.9    # the skill arrives, before any lesson
host.reset()
```

What a hosted module does, and what it does not:

- **It stands beside the host's own regions.** Every population of the module is a population
  `name/region` of the host, and its inputs follow the host's own in the observation
  (`module.columns(host)`).
- **The host reads it.** One-way synapses from the published regions to the host's association
  region start at zero, and the host's lessons and rewards give them weight.
- **It is held.** A module's synapses and biases do not learn unless `freeze=False` is given.
  No synapse leads from the host into the module, so the host's own senses do not reach it and
  the host's lessons leave it as it arrived, to the bit.
- **It carries weights, and no memory.** The donor's trace, heard history and recall memory stay
  behind. Check the skill with `predict` before you save it: a skill that `predict` does not
  show does not travel.
- **Its inputs are a sense under its name.** In a brain composed with `senses=` the module's
  inputs are the sense `name` (`brain.senses["kinds"]`), given by name as the brain's own
  senses are; a module of several input regions is a sense with a field a region
  ([senses by name](senses.md#senses-by-name)).
- **Into a brain that holds its regions.** `brain.graft(module)` grafts it into the populations
  `name/region`, or into populations of the regions' own names in a brain laid out as the donor.
  With `joints="kept"` a host keeps what it learned to read from an older file of the module.
- **A brain built around a module records no construction**, so `grow` refuses it. It saves,
  loads and retunes as any brain.

A file that does not fit is refused by name. Every refusal is a row of
[what does not go together](#what-does-not-go-together):

```python
def refused(call):
    """The sentence the library refuses a call with."""
    try:
        call()
    except ValueError as error:
        return str(error)
    raise AssertionError("the library took the call")

with np.load(kinds_file, allow_pickle=False) as held:
    arrays = {name: held[name] for name in held.files}
np.savez("changed.npz", **{**arrays, "efficacy": arrays["efficacy"] + 1.0})   # one array changed
assert "array 'efficacy' differs from its checksum" in refused(
    lambda: cd.load_module("changed.npz"))
np.savez("pickled.npz", record=np.array({"format": "x"}, dtype=object))   # a pickled object
assert "no pickled object" in refused(lambda: cd.load_module("pickled.npz"))
assert "ships no module 'kitchen'" in refused(lambda: cd.modules.load("kitchen"))
narrow = Brain.compose(inputs=6, actions=4, modules=(16,), seed=2)
assert "'association' holds 16 neurons and the module's 'association' 32" in refused(
    lambda: narrow.graft(module))
assert "records its construction" in refused(lambda: host.grow(slots=(2, 2)))
```

### Modules the library ships

| Module | What it holds | Size | Status |
| --- | --- | --- | --- |
| `place` | A map of things over a plane of 2 m by 1.6 m: 32 by 26 cells and 16 kinds, one code unit a kind, holding no thing ([space](space.md)) | a file of 2.0 KB | ships with the library |
| A visual system | Sight, from the learned receptive fields of [#284](https://github.com/muellerberndt/cadence/issues/284) | | in the backlog of [#321](https://github.com/muellerberndt/cadence/issues/321) |
| The hearing of letters | Letters heard in speech, from [#304](https://github.com/muellerberndt/cadence/issues/304) | | in the backlog of [#321](https://github.com/muellerberndt/cadence/issues/321) |

The place module is read against gates M1 to M5 of
[#321](https://github.com/muellerberndt/cadence/issues/321), the map in a host brain by
[`hosts.py`](../benchmarks/tracking/hosts.py).

## What does not go together

The library refuses these combinations with a `ValueError` of one sentence that names the part.
Each row below was read from the library's own refusal.

| Part | The library refuses | Do instead |
| --- | --- | --- |
| `grow` | A part inside the brain's own loop: `modules`, `observers`, `code`, `cortex_reads`, `learned_code`, `lateral`, `apical`, other `inputs`. At zero such a part learns nothing, and at any other start it changes the brain | Compose the larger layout and `graft` the trained brain into it |
| `grow` | `arousal`, `maturity`, `memory_choice`, `memory_fade`, `message`, `longterm`, `learned_fields`, `tied`: choices of a brain's construction | Compose the brain with them |
| `grow` | New slots where a memory is laid out per action (`recall_action`, `recall_tokens`, `memory_choice`), where a tie cuts the motor region into blocks, or where observers sit above the motor of a deep brain | Compose the slots at birth |
| `grow` | A recall memory with `recall_tokens`, and heads for a brain with them | Compose the memory with its tokens |
| `grow` | A brain that records no construction (`compose(connectome=...)`), and rates set by hand | Graft a custom anatomy into a larger one; set the rates on the grown brain |
| `grow`, `graft` | A brain with a held message, long-term records, records of bound moments or learned fields, as host or as donor | Compose the brain that needs them, and teach it |
| `graft` | A brain with tied projections or rates set by hand, as host or as donor | Graft untied brains |
| `graft` | A learned code's `code` region, or a joint that lands on it | Graft the regions above the code |
| `graft` | Regions that share no synapse; regions of different sizes; a donor synapse the host lacks; another neuron model or apical compartment | Graft the regions a trained pathway runs through, into a host laid out alike |
| `Lives` | `tied`, `memory_choice`, the efference copy, a held message, long-term records, a fixed or learned code and `cortex_reads`, image inputs, an apical compartment, rehearsal, qualified teaching, `actor_entropy`, and a recall memory with several heads, a window, the command, the read of when, tokens, the cortex at unit norm or a slot's strength | One brain's streams, or lone brains in a process pool |
| `Lives` | `trained=`, with a module or a map; `senses=` | Brains composed with them, one by one |
| `Lives` | `backend="mlx"` and the MPS device | `backend="torch"` on CUDA or the torch CPU device, or `backend="cpu"` |
| Learned fields | A vector brain; `code` or `learned_code` beside them; an image under 8 by 8 pixels; fewer than 2 fields | An image `inputs` with `learned_fields` alone |
| `ports`, `fields_motor` | A brain without `learned_fields` | Add `learned_fields=features` |
| A learned code | An image brain; `code` beside it | A vector brain, on any backend |
| `cortex_reads` | A value other than `"code"`, `"both"` and `"observation"`; `"both"` or `"observation"` without `code=units`, beside a learned code, on an image brain or beside a trained module; `"observation"` beside a held message; a custom anatomy that reads both without a population `observation` of one neuron per input | `code=units, cortex_reads="both"` on a vector brain; `Genome.composed(..., cortex_reads="both")` lays out an anatomy |
| `attention=True` | A brain without `learned_code`, or with `recall=False` | `learned_code=units, attention=True` |
| A held message | An image brain; a learned code | A vector brain, with or without `code=units` |
| Long-term records | A brain without `message=units`, or without a turn | `message_boundary=channel, message_boundary_holds=True`, or `longterm_turn=channel` |
| Episodic settings | `memory_choice` or `memory_fade` with `episodic=False`; `memory_context_hold` or `memory_extinction` without `memory_choice` | Keep the store, and name `memory_choice=True` |
| The recall memory | Above 4,096 observation-code coordinates `compose` asks you to choose; any `recall_` setting with `recall=False`; `recall_gain` without `recall_tokens`; `recall_tokens` on a coded brain | `code=units` bounds the memory's maps |
| A tie | The sensory region of `learned_fields` with `ports`; a learned code's own projections; blocks that do not divide a region | Tie the pools without ports ([tied projections](tune.md#tied-projections-opt-in)) |
| A custom anatomy | `modules`, `observers`, `lateral`, `scales`, `features`, `field` or `fields_motor` beside `connectome=` | The anatomy brings its own layout |
| `live`, `wait` | A brain without `arousal=True`; several streams; `wait` with no action awaiting its outcome | `step` for many streams |
| `lesson` | `targets=` with `recall_tokens` or rehearsal; `weights=` with rehearsal; any lesson while a sampled action awaits its outcome | Report the outcome first, or replace the action with a greedy `act` |
| `actor_entropy` | An outcome on a torch device | `backend="cpu"` or `"mlx"` |
| `retune` | A setting that builds a part: `modules`, `tied`, `message`, `history_decays`, `carried_gain`, `memory_choice`, `memory_fade`, `maturity`, `arousal`, `recall_capacity` and the other construction settings | `grow` for the parts it adds; `compose` for the rest |
| `StreamReader` | A brain whose motor neurons do not match the alphabet | `actions=alphabet.size` |
| `cd.load_module`, `Map.load` | A file that is no archive of arrays, holds a pickled object or holds no record (a brain's checkpoint); a record of another format; a map's record without checksums; a trained module's record without its name, library, regions, inputs, published regions or checksums; an array that differs from its checksum, or that the file or the record holds alone; arrays that do not fit the map's cells; a region the trained brain lacks at that size | Write the file again with `Map.save` or `save_module` |
| `save_module` | A name that is empty or holds `/`; a region that is no population of the brain; no inputs or no published regions; an input region that is no input of the brain; a donor with a learned code | Name populations of the brain's own senses as inputs |
| `compose(..., trained=)` with a trained module | Image `inputs` or `ports`; `code`, `learned_code`, `learned_fields`, `tied` or `connectome=` beside it; `message`; anything in `trained` that is no trained module, map or name of a module the library ships; two modules of one name; a module named as a region of the brain or as a sense; a module whose donor has an apical compartment | A vector brain with inputs of its own, or `graft(module)` into an anatomy of your own |
| `compose(..., trained=)` with a map | Two maps; image `inputs`, `learned_fields` or `ports`; a brain without an input of its own; a name the library ships no module by | One map a brain, beside `inputs=count` or `senses=` |
| `compose(bound=)` | A brain without `senses=` or without a code (`learned_code=units` or `code=units`) | `senses={...}, learned_code=units, bound=records` |
| `compose(voice=)` | A voice without `bound=`; a sense with fields; a name that is no declared sense | `voice="ear"` naming a declared sense of one width, beside `bound=` |
| `say`, `complete` | `say` on a brain without a voice; `complete` on a brain without records | `voice=` and `bound=` at `compose` |
| `compose(senses=)` | `inputs=` beside it; a sense or a field without a name or with a width below 1; a sense without a field; the name `space`; `learned_fields` or `ports` | `senses={name: width}` alone; an image brain takes `inputs=(height, width)` |
| Observations by name | A dict for a brain composed without `senses=`; a sense or a field the brain does not have; another width than the sense declared; senses that give different numbers of rows; `space`, which the brain reads from its map; with a map, rows that are neither the brain's own senses nor the whole row; a brain whose `space` holds no map, or a map of another size | A dict of the declared senses, or rows of their summed width |
| `compose(..., trained=)`, `graft(module)` | A module whose donor held a message or tied projections | A donor without them |
| `graft(module)` | A brain that lacks one of the module's regions, by that region's name; a region held at another size | A brain that holds the regions as `name/region` or under their own names |
| A brain composed around a module | `grow`: the brain records no construction | Compose it with every part it needs |
| `Map` | A plane whose low is not below its high; under 3 cells an axis; an `empty` other than `"near"`, `"clear"` and `"keep"`; codes that are not zeros and ones with a one in every row | `Map((x low, x high, y low, y high))` with 3 cells or more an axis |
| `cd.modules.load` | A name the library ships no module by | `cd.modules.names()` lists them; `cd.load_module(path)` reads a file |

A few of them, read with the `refused` helper of [a module file](#a-module-file):

```python
assert "pass one of the two" in refused(
    lambda: Brain.compose(inputs=8, senses={"touch": 8}, actions=2))
assert "no sense 'smell'" in refused(lambda: kitchen.act({"smell": touch}))
assert "sense 'touch' takes 8 values per row, got 5" in refused(
    lambda: kitchen.act({"touch": np.zeros((1, 5))}))
assert "reads its sense 'space' from its map itself" in refused(
    lambda: kitchen.act({"touch": touch, "space": np.zeros((1, 848))}))
assert "a brain holds one map" in refused(
    lambda: Brain.compose(inputs=8, actions=2, trained=["place", "place"]))
tie = {("sensory", "association"): (3, 1)}
trained = Brain.compose(inputs=6, actions=4, modules=(16,), seed=0)
tied = Brain.compose(inputs=12, actions=3, seed=0, recall=False, tied=tie)
speaker = Brain.compose(inputs=6, actions=3, modules=(16,), seed=0, message=12, message_winners=2)

assert "changes the brain's own loop" in refused(lambda: trained.grow(modules=(16, 16)))
assert "without tied synapses" in refused(lambda: tied.graft(tied, ["sensory", "association"]))
assert "no tied projections" in refused(lambda: cd.Lives(12, 3, 2, recall=False, tied=tie))
assert "a message is not grown" in refused(lambda: speaker.grow(slots=(3, 2)))
assert "needs learned_code" in refused(lambda: Brain.compose(6, 3, attention=True))
```

A tied brain does grow where no tied region gains neurons, and a brain with a learned code, an
episodic choice, maturity or arousal grows the parts `grow` adds
([compatibility](grow.md#compatibility)).
