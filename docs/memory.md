# Memory

A memory is anything the brain keeps from an earlier moment and can use in a later answer.
Everything else is computed again from the present observation. A new brain holds four memories
(a working trace, a heard history, a recall memory and an associative store;
[the default brain](modules.md#the-default-brain) lists all it holds), and more are a setting
away. This page starts with what each memory is, in plain words, then helps you choose, with a
minimal example of each; the reference for every memory follows.

- [Choose a memory by task](#by-situation) and [check what it contributes](#check-that-a-memory-does-the-work).
- [Configure the recall bank](#recall-settings), [read several facts](#several-heads-opt-in)
  or [combine multiple heads with consolidation](#multi-head-consolidation).
- [Keep frequently needed answers](#consolidation-what-the-memory-is-used-for-often-opt-in)
  and [replay them at rest](#consolidation-at-rest-opt-in).

Here a brain hears a name stated with a value, then something else, and later the name alone: the
recall memory brings the value back into the settle.

```python
import numpy as np
from cadence import Brain

notebook = Brain.compose(inputs=4, actions=2, modules=(16,), seed=1)
assert list(notebook.memories) == ["working_memory", "history", "recall", "hippocampus"]
notebook.act(np.array([[1.0, 0.0, 0.0, 1.0]]), greedy=True)   # a name (0) stated with a value (3)
notebook.act(np.array([[0.0, 1.0, 0.0, 0.0]]), greedy=True)   # something else
drive = notebook.stimulus(np.array([[1.0, 0.0, 0.0, 0.0]]))    # the name alone, later
recalled = drive[0, notebook.connectome.populations["recall"]]
assert recalled[3] > recalled[1]                               # the value comes back
```

## The memories in plain words

- **Working trace: what I was just thinking.** After each moment the brain copies its
  interpretation and feels it again in the next settle. It carries a cue across a short delay. On
  by default.
- **Recall memory: a notebook of recent moments.** Every moment of a stream is written as a slot.
  When the present asks for something heard before (a name stated with a value, the word after a
  cue), the brain reads the matching slot back, and lessons teach it where to look. On by default.
- **Associative store: what paid where.** For each situation it keeps one value per action, the
  outcome that action brought, and feeds it to the motor neurons. It learns a payoff in one
  experience. On by default.
- **Episodic memory: one-shot records that vote.** Records of what happened in a situation and in
  its history, including demonstrations shown once, vote in every choice beside the slow cortex.
  Opt-in, `memory_choice=True`.
- **Learned weights: skill.** The synapses themselves, changed slowly by every lesson and
  outcome. They are the long-term memory and survive everything but learning.
- **Long-term memory: a library of records kept by use.** A store beside the brain that holds
  thousands of encoded records under a fixed budget of slots, finds the right one from a partial
  reminder, keeps what is used often, lets the rest go and revises a fact that changed. Opt-in:
  `cd.LongTermMemory`, a standalone store, or `longterm=records`, the brain's own records keyed by
  its held message.
- **Records of bound moments: what the senses held together.** Each moment a named sense holds
  something is a record; a part (a sound heard alone) brings back the rest (the thing it was heard
  with), and a voice says the sound that stands for a thing. Opt-in, `bound=records` with
  `senses=` and `code=`.

A memory's **strength** is a law some of them follow: a record told again or written at a moment
of surprise grows deep, one deep enough is kept for good, one never used fades. It is on for the
records of bound moments and opt-in for the recall memory and the long-term records.

Three smaller carriers: the **heard history** of the raw observations (`history_decays`), whose one
block of the moment before a new brain holds, and two opt-ins, the **efference copy** of the actions
the brain issued (`efference_amplitude`) and the **held message**, the whole episode as one state
(`message`).

## Which memory should I use?

| Memory | Think of it as | On in a new brain | Use it when | Switch |
| --- | --- | --- | --- | --- |
| Working trace | what I was just thinking | yes | a cue must last a few moments | `working_memory_amplitude=0.0` silences it |
| Recall memory | a notebook of recent moments | yes | a moment heard once must come back by its content or its position: names and values, look back, copying, sentences | `recall=False` removes it |
| Recall heads | several readers of the notebook | one head | one answer needs two or more remembered facts | `recall_heads=2` |
| Recall "when" | the time stamp of what was read | no | "how long ago?", "was A told before B?" | `recall_when=True` |
| Recall value path | read a token, answer that token | no | the answer is the token the read found, tokens never taught included | `recall_tokens=..., recall_gain=1.0` |
| Recall of own actions | the notebook keeps what I did | no | what the brain did matters, where the observations look alike | `recall_action=True` |
| Learned-code attention | a notebook indexed by meaning | no | keys should match where meanings do, beyond raw overlap | `learned_code=units, attention=True` |
| Associative store | a ledger of what paid where | yes, averaging its outcomes (`memory_rate=0.2`) | which action pays in a situation, with quick reversal | `episodic=False` removes it; `memory_rate=1.0` keeps the last outcome |
| Episodic memory | one-shot records that vote | no | a demonstration shown once, a chain paid at its end, a cue that is gone | `memory_choice=True` |
| Long-term memory | a library of records kept by use | no | thousands of facts asked long after they were told, facts that change, a fixed budget of slots | `longterm=records` with a held message ([long-term records](#long-term-records)), or `cd.LongTermMemory` beside the brain ([a large memory](#a-large-memory)) |
| Records of bound moments | what the senses held together, read back by a part | no | a sound must bring back the thing it was heard with, and a voice say what the records bind to a thing | `bound=records` with `senses=` and `code=` ([records of bound moments](#records-of-bound-moments-opt-in)) |
| A memory's strength | what comes again or came with a surprise is kept | no (always on in bound records) | a fact told often, or once with a surprise, must outlast a full notebook | `recall_strength=True` ([a slot's strength](#a-slots-strength-opt-in)), `longterm_strength=True` ([a record's strength](#a-records-strength-opt-in)) |
| A memory's importance | what was paid to know is kept | no | a fact told once must outlast a full notebook because facts like it paid, while what never paid makes way | `recall_strength=True, recall_importance=True` ([a slot's importance](#a-slots-importance-opt-in)) |
| Consolidation | what the notebook is used for often is learned by heart | no | a fact or an act used again and again must be answered without the read, and its slot freed | `recall_consolidation=2.0, recall_match=m` beside the two above, with `learning_rehearsal=1.0` ([consolidation](#consolidation-what-the-memory-is-used-for-often-opt-in), [a cache's read](#a-caches-read-opt-in)) |
| Efference copy | what I just did | no | sequencing the brain's own actions under identical input | `efference_amplitude=1.0` |
| Heard history | what I just heard | one block, the moment before | the same observation needs different answers after different earlier observations | `history_decays=(0.2, 0.8)` for slower blocks; `history_decays=()` removes it |
| No memory | the control | | always measure a memory against the brain without it | `recall=False, episodic=False, working_memory_amplitude=0.0` |

<a id="start-with-the-need"></a>
<a id="find-your-situation"></a>

### By situation

| The situation | Write | Section |
| --- | --- | --- |
| The present observation holds the answer | `recall=False, episodic=False, working_memory_amplitude=0.0` is the control to compare against; add one memory at a time | [check that a memory does the work](#check-that-a-memory-does-the-work) |
| A moment heard once has to return by its content: a name stated with a value, look back, n-back, copying | nothing: a new brain holds the memory | [recall memory](#the-recall-memory-in-full) |
| Whole sentences or stories, read at lengths no lesson reached | nothing: a new brain's memory is this composition | [one composition for sequences](#one-composition-for-sequences) |
| A position nothing marks, past the table: a period of 40, n-back at 400 | `recall_capacity` about 2.5 times the distance: a new brain holds the grid and 128 slots | [reads over long context](#reads-over-long-context) |
| A sound heard alone must bring back the thing it was heard with; a voice says it; a reward makes a said sound the answer | `senses=`, `code=units`, `bound=records`, `voice="ear"` | [records of bound moments](#records-of-bound-moments-opt-in) |
| A fact told often, or once with a surprise, must outlast a full notebook | `recall_strength=True` (`surprise=True` counts the surprise) | [a slot's strength](#a-slots-strength-opt-in) |
| A fact told once must outlast a full notebook because facts like it paid or hurt; what never paid makes way | `recall_strength=True, recall_importance=True`, the outcomes through `step` or `live` | [a slot's importance](#a-slots-importance-opt-in) |
| What the memory is used for again and again must be answered without the read | `recall_consolidation=2.0, recall_match=m, learning_rehearsal=1.0` beside `recall_importance` | [consolidation](#consolidation-what-the-memory-is-used-for-often-opt-in), [a cache's read](#a-caches-read-opt-in) |
| Thousands of facts, asked long after they were told | `cd.LongTermMemory` beside the brain; or `recall_position=0, recall_temperature=0.05` and a `recall_capacity` that holds them | [a large memory](#a-large-memory) |
| Two or more facts in one answer | `recall_heads=2` | [several heads](#several-heads-opt-in) |
| One answer needs several of the brain's long-term records | `longterm_heads=k, longterm_attention=1.0, longterm_motor=0.05` | [several heads, each with a record of its own](#several-heads-each-with-a-record-of-its-own-opt-in) |
| A read that depends on what another read found | a "think" moment between the two reads | [several heads](#several-heads-opt-in) |
| "How long ago?", "was A told before B?" | `recall_when=True` | [when a read item happened](#when-a-read-item-happened-opt-in) |
| The answer is the token the read found, tokens no lesson used included | `recall_tokens=..., recall_gain=1.0` | [the learned value path](#the-learned-value-path-opt-in) |
| What it did itself, where the observations are alike | `efference_amplitude=1.0` for its last command; `recall_action=True` to find commands with their moments | [efference copy](#efference-copy), [its own actions](#its-own-actions-in-the-slots-opt-in) |
| How strongly each carried region is heard, per task | nothing: a new brain with the memory learns it (`carried_gain=0.01`) | [carried gain](#how-strongly-a-carried-region-is-heard) |
| How strongly the read drives the settle, per task | nothing: a new brain with the memory learns it with the carried routes' gains (`carried_gain=0.01`) | [the read's route](#the-reads-drive-as-a-route) |
| A cue carried across a short delay | nothing: the working trace is on, with or without a recall memory | [working trace](#working-trace) |
| One cue held over a delay and replaced by a later one | no measured memory: the trace alone does not serve it | [working trace](#working-trace) |
| Which action pays in a situation, with quick reversal | nothing: the associative store is on | [associative store](#associative-store-the-hippocampus) |
| Noisy or signed pay | nothing: a new brain's store averages its outcomes (`memory_rate=0.2`) | [associative store](#associative-store-the-hippocampus) |
| A demonstration remembered once, or a chain paid at its end | `memory_choice=True` | [episodic memory](#episodic-memory-what-happened-in-this-situation-before) |
| A paid action stops paying and its failures pay 0 | the store alone: leave `memory_choice` off; beside the vote, `memory_extinction=0.5` | [extinction](#a-paid-action-that-stops-paying-extinction) |
| Stages that look alike, where a miss changes nothing | `memory_context_hold="unchanged"` beside `memory_choice=True` | [the context hold](#stages-that-look-alike-the-context-hold) |
| The same observation needs different answers after different earlier observations | `history_decays=(0.2, 0.8)` | [heard history](#heard-history) |
| An action paid a few moments later; a chain whose stage is observed | nothing: the actor's eligibility is on | [learned weights and eligibility](#learned-weights-and-eligibility) |
| A wide observation | `code=units` bounds every key | [the observation code](senses.md#the-observation-code) |
| Keys that overlap where meanings do | `learned_code=units, attention=True` | [single-head attention](#single-head-learned-code-attention-opt-in) |
| Types taught one after another | `learning_rehearsal=1.0` | [rehearsal](teach.md#teach-several-types-in-sequence-rehearsal) |
| A memory for a brain trained without it | `brain.grow(recall=True)` | [grow and combine brains](grow.md) |
| Situations whose keys overlap strongly, outside a brain | a standalone store behind a centered, habituated separator | [pattern separation](#pattern-separation) |

Every memory changes the answer through the same composed brain: the working trace, the efference
copy, the heard history and the recall memory drive neural regions the association region reads;
the associative store drives motor neurons; the episodic records add a vote to the motor readout.
The answer has to [qualify](life.md#qualification-and-refusal) whichever of them shaped it.

Start with the default brain. Add one memory at a time and compare it with the same brain
without that memory, on held-out moments, through `act`, `step` or `live`: `predict` reads no
memory ([check that a memory does the work](#check-that-a-memory-does-the-work)).

One minimal example per memory follows. Each builds a brain of its own.

**Working trace.** The settled interpretation of one moment is held in the next:

```python
import numpy as np
from cadence import Brain

thinker = Brain.compose(inputs=3, actions=2, seed=0)
thinker.act(np.array([[1.0, 0.0, 0.0]]), greedy=True)      # a cue
assert thinker.working_memory.trace.any()                   # carried into the next settle
quiet = Brain.compose(inputs=3, actions=2, seed=0, working_memory_amplitude=0.0)
```

**Recall memory.** A moment heard once comes back when the present shares its content: the
example at the top of this page.

**Recall options.** Each is one setting at `compose`:

```python
two_facts = Brain.compose(6, 4, seed=0, recall_heads=2)                 # two reads in one settle
timed = Brain.compose(6, 4, seed=0, recall_when=True)                   # when the read item happened
tokens = Brain.compose(6, 4, seed=0, recall_tokens=[0, 1, 2, 3],        # inputs 0-3 name actions 0-3
                       recall_gain=1.0)
doings = Brain.compose(6, 4, seed=0, recall_action=True)                # slots keep the actions taken
meaning = Brain.compose(6, 4, seed=0, learned_code=16, attention=True)  # keys by a learned code
assert len(two_facts.recall.head_maps) == 2
```

**Associative store.** One rewarded outcome is recorded under the situation:

```python
ledger = Brain.compose(inputs=4, actions=2, seed=7)
here = np.array([[1.0, 0.0, 0.0, 0.0]])
taken = ledger.step(here)                                  # a sampled act
ledger.step(here, reward=[1.0])                            # its reward, recorded under `here`
assert np.isclose(ledger.hippocampus.recall(here)[0, taken[0]], 0.28)  # a fifth of the way, and C
last_only = Brain.compose(inputs=4, actions=2, seed=7, memory_rate=1.0)  # keeps the last outcome
```

**Episodic memory.** A demonstration shown once votes in the next choice:

```python
episodic = Brain.compose(inputs=3, actions=2, arousal=True, memory_choice=True, seed=0)
place = np.array([[1.0, 0.0, 0.0]])
assert episodic.act(place, greedy=True)[0] == 0   # the newborn's answer
episodic.step(place, teacher=[1])                 # shown once: recorded
assert episodic.live(place)[0] == 1               # the record votes for the shown action
```

**Long-term memory.** A record told once comes back by a noisy reminder, and a key told again
revises its record:

```python
import cadence as cd

rng = np.random.default_rng(0)
library = cd.LongTermMemory(width=32, value_width=4, capacity=1000)
names = rng.standard_normal((500, 32))
names /= np.linalg.norm(names, axis=1, keepdims=True)
for name in names:
    library.write(name, np.array([1.0, 0.0, 0.0, 0.0]))
    library.moment()                                           # one moment of the stream passes
reminder = names[7] + 0.05 * rng.standard_normal(32)
read = library.read(reminder)                                  # a read deepens what it attends
assert read.first() == 7 and library.value(read)[0] == 1.0
slot, revised = library.write(names[7], np.array([0.0, 1.0, 0.0, 0.0]))   # the fact changed
assert revised and slot == 7 and library.count == 500
assert library.value(library.read(names[7]))[1] == 1.0         # the record is current
```

**Efference copy and heard history.** What the brain did, and what it heard:

```python
doer = Brain.compose(inputs=3, actions=2, seed=0, efference_amplitude=1.0)
listener = Brain.compose(inputs=3, actions=2, seed=0, history_decays=(0.2, 0.8))
assert doer.efference is not None and listener.history is not None
```

**No memory, the control.** The same brain with every memory removed or silenced:

```python
control = Brain.compose(inputs=3, actions=2, seed=0,
                        recall=False, episodic=False, working_memory_amplitude=0.0)
assert control.recall is None and control.hippocampus is None
```

A trained brain without a recall memory can be given one later: `brain.grow(recall=True)`
([grow and combine brains](grow.md)). Types taught one after another are kept by rehearsal,
a training setting ([curriculum and rehearsal](teach.md#curriculum-and-rehearsal)).

<a id="memory-in-the-composed-brain"></a>
<a id="complete-memory-inventory"></a>

## What each memory holds

| Memory | On by default | Switch | Holds | Keyed by | Written | Survives `reset()` | Home |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Working trace | yes | `working_memory_amplitude=0.0` silences it | the settled association activity of the moment before | none | after each act and each moment `wait` senses | no | [below](#working-trace) |
| Efference copy | no | `efference_amplitude=1.0` | a fading one-hot of the commands issued | none | after each issued act | no | [below](#efference-copy) |
| Heard history | yes, one block of decay 0 | `history_decays=()` removes it; `history_decays=(0.2, 0.8)` | the observations as heard, one fading block per decay | none | after each act and each moment `wait` senses | no | [below](#heard-history) |
| Associative store | yes | `episodic=False` removes it | one value per action per situation, in reward units | observation code | each outcome of the chosen action | yes | [below](#associative-store-the-hippocampus) |
| Episodic memory | no | `memory_choice=True` | place and context records that vote in the choice | observation code, and code with the temporal context | known outcomes, demonstrations, replay of the path to a reward | records and trust yes, context no | [below](#episodic-memory-what-happened-in-this-situation-before) |
| Recall memory | yes | `recall=False` removes it; `attention=True` selects its learned-code contextual recipe | the stream's recent moments as slots, and a learned address map | observation code | a slot per moment; the map at lessons | map yes, slots no | [below](#the-recall-memory-in-full) |
| Learned code | no | `learned_code=units` | a dictionary, a predictor and thresholds: the code region's synapses and biases | none | every accepted moment, by local rules | yes | [the learned code](senses.md#the-learned-code) |
| Learned weights | yes | learning rates of zero freeze them | synapse scales and biases, actor and critic | none | lessons, and outcomes (aroused ones under `live`) | yes | [the free/nudged rule](settling.md#learning-the-freenudged-rule) |
| Actor eligibility | yes | `actor_lam=0.0` credits the last action only | each synapse's credit for recent sampled acts | none | each sampled act | no | [reward.md](reward.md#eligibility-traces-and-dopamine) |
| Long-term memory | no: a standalone store | `cd.LongTermMemory(width, value_width, capacity)` beside the brain | records, a key with a value, under a budget of slots | the caller's key | when the caller writes; a key told again revises its record | yes: the brain does not hold it | [below](#a-long-term-memory-of-records) |
| Records of bound moments | no | `bound=records` with `senses=` and `learned_code=units` (or `code=units`) | what each named sense gave at a moment, its depth and its pay | the learned code of the named senses, kept current as the code learns (or the fixed code, each sense at unit length) | every moment a named sense holds something; a reward pays the moment it follows | yes: one store all streams share (`brain.bound`) | [below](#records-of-bound-moments-opt-in) |
| Long-term records | no | `longterm=records` with `message=units`, `message_boundary` and `message_boundary_holds=True` | each stream's records: the held message at a turn and the moment after it | the held message at the turn | the moment after a turn, where it says more than the record the key finds | yes | [below](#long-term-records) |

`predict`, `accuracy` and `fit` answer independent samples and read none of these except the
learned weights; `fit` starts by resetting the streams and keeps the arousal state. Test a
memory through `act`, `step` or `live` on a continuing stream. `save` keeps every memory the
brain holds, per-stream traces included, and `Brain.load` continues the stream where it
stopped. The long-term memory stands beside the brain, so its caller saves it (`arrays()`).

`brain.memories` holds the present memories by name, in the order the brain reads them before
a settle and writes them after it: `working_memory`, `efference`, `history`, `recall`,
`hippocampus` and, with `memory_choice=True`, `episodic` (the episodic records: their vote,
the temporal context and the paths a reward is replayed along); `brain.memories["recall"]` is
`brain.recall`. The records of bound moments are `brain.bound`, beside `brain.memories`. Every member keeps one contract (`cadence.memories`):

- `stimulus(drive, moment)` adds what it holds to the drive of a moment;
- `branch()` gives an imagined branch a private copy;
- `reset(batch, rows=None)` and `keep(rows)` act on streams (`Brain.reset` begins every stream
  afresh this way, and the stores keep their records);
- `to_dict()` and `arrays()` are what a checkpoint keeps of it, under `memories/<name>/`.

Stores used directly, outside a composed brain (`FastSynapses`, `PatternSeparator`,
`SynapticMemory`, the `Trace` family), are listed
[at the end](#standalone-memory-stores).

Memories have three lifetimes:

- **Per stream**, cleared by `reset()` and by an ended episode: the working trace, efference
  copy, heard history, recall slots and actor eligibility.
- **Across resets**: the associative and episodic records, the trust in each read of the
  episodic vote and the recall address map.
- **Permanent until learning changes them**: the learned weights.

The per-stream traces advance at every moment. Under
[`live`](life.md#routine-and-repair-live) a calm brain reads its records and weights and
changes neither; an aroused one learns and writes. `reset()` keeps the arousal state,
including the income and error references that decide when a `live` brain wakes;
`reset(keep=())` clears them ([reset and save](life.md#reset-and-save)).

## Check that a memory does the work

Save the acquired brain, load two copies, erase one memory in one copy and compare their
answers on the same query. If they never differ, the brain answers without that memory.
Here the actor is frozen, so only the records can change the answer:

```python
import os
import tempfile

import numpy as np
from cadence import Brain

frozen = {"actor_eta": 0.0, "actor_eta_bias": 0.0, "actor_eta_critic": 0.0}
paid = Brain.compose(inputs=3, actions=2, memory_choice=True, seed=0, **frozen)
x = np.array([[1.0, 0.0, 0.0]])
assert paid.act(x, greedy=True)[0] == 0          # the newborn's answer
action = paid.step(x)
for _ in range(6):                               # only action 1 pays
    action = paid.step(x, reward=[1.0 if action[0] == 1 else 0.0])
path = os.path.join(tempfile.mkdtemp(), "brain.npz")
paid.save(path)
remembering, forgetting = Brain.load(path), Brain.load(path)
forgetting.hippocampus.clear()                   # erase the place records
forgetting.context_memory.clear()                # and the context records
assert remembering.act(x, greedy=True)[0] == 1   # the records choose the action that paid
assert forgetting.act(x, greedy=True)[0] == 0
```

If the answers never differ, the cortex has consolidated what the records held, or they hold
nothing for that key.

| Memory | Erase it on a copy |
| --- | --- |
| Any member of `brain.memories` | `brain.memories[name].reset(1)` empties its stream: the trace, the history, the recall memory's slots, the associative store's `F`, the episodic context and path |
| Associative store | `brain.hippocampus.clear()` erases `C` too |
| Episodic memory | `brain.hippocampus.clear()` and `brain.context_memory.clear()`, as above |
| Any memory read | `brain.retune(<memory>_amplitude=0.0)` silences it and keeps what it holds |

<a id="the-recall-memory-in-full"></a>

## Recall memory

A new brain's recall memory keeps each stream's recent moments as slots and gives one back when
the present asks for it: a moment heard once returns by its content (a name stated with a value,
asked for later), and the brain reads what followed an earlier moment that matches the present.
`recall=False` builds the brain without it, the control, and a custom anatomy (`connectome=`) names
`recall=True` to hold one. Above 4,096 observation-code coordinates `Brain.compose` refuses to choose:
the address map grows with the square of the width (140 MB at 4,096, 549 MB at 8,192), so it asks for
`code=units` to bound it, `recall=False`, or `recall=True` to take it. Each
slot holds a key (the event as heard), a value (the event) and a next (the value of the moment
that followed). Two source regions, `recall` and `next`, carry the recalled value and next into
the association region.

Every head also reads how long ago each slot was written. This position term is on by default:
it starts at zero, so a new brain reads exactly as it would without it, and lessons teach each
head how far back to look, depending on what the moment hears
([position](#position-how-long-ago-a-moment-happened); `recall_position=0` turns it off).
`reset()` empties the slots and keeps the learned address map; `reset(keep=("slots",))` keeps
both. `attention=True` selects the memory's learned-code recipe
([single-head attention](#single-head-learned-code-attention-opt-in)).

```python
import numpy as np
from cadence import Brain

brain = Brain.compose(inputs=4, actions=2, modules=(16,), seed=1, recall=True)
fact = np.array([[1.0, 0.0, 0.0, 1.0]])          # a name (0) stated with a value (3)
brain.act(fact, greedy=True)                     # each act writes one slot per stream
brain.act(np.array([[0.0, 1.0, 0.0, 0.0]]), greedy=True)
name = np.array([[1.0, 0.0, 0.0, 0.0]])
drive = brain.stimulus(name)                     # the name addresses the slots before its settle
recalled = drive[0, brain.connectome.populations["recall"]]
assert recalled[3] > recalled[1]                 # the moment that shares the name comes back
report = brain.lesson(name, [0])                 # a lesson also steps the address map
assert report["address_rows"] == 1.0
brain.reset()                                    # slots emptied, the learned address map kept
assert brain.recall.slots == 0 and brain.recall.head_map(0)[0].any()
```

### How a moment is addressed

Before each settle the present moment computes its address

```text
q = x + x W_x + c W_c + b
p = softmax(q . K / temperature - recency * age + a(x, c)[bucket(age)])
```

`x` is the observation as the memory hears it, `c` the settled association activity of the
moment before, `K` the stored keys, and `W_x`, `W_c`, `b` a learned map that starts at zero, so
before any lesson the address is the key and a name finds the moment it was stated in. `a` is
the [position term](#position-how-long-ago-a-moment-happened), also zero until a lesson moves
it. `p` is kept in `brain.recall.attended_heads`, one array per head. The `recall` region is
driven at `amplitude * sum p V` and the `next` region at `amplitude * sum p N`, held through
the settle as a sensory drive is: the settle answers on the mixture the address chose and
cannot revise the choice. Both regions reach the association region through one-way plastic
synapses of initial magnitude 1.2 (a constant).

**When input energy swamps a relevant match.** Start a new brain with `recall_key_norm=True`
to compare directions in the order-sensitive recall keys. Use it as a separate trial if dense
observations, a learned code, or a clock alongside it make newer keys much larger than old ones.
Each nonzero stored key and the key used as the fixed part of the query have unit Euclidean
norm. For a window this is one normalization of the entire ordered window. A silent key
stays zero. Values, successors, learned address terms and the inputs to their maps are unchanged.
After learning, the full address is not itself forced to have unit norm. Key normalization
does not force equal attention by age and is not a distinct memory bank or a value path into
the motor. It does not compose with `recall_action`. The read, map lesson and bank run on the
host for this option, though the graph can use its usual device.

This choice changes the coordinate scale of the learned attention. An existing checkpoint
continues with the geometry it saved. Compare fresh brains and held-out earlier-cue swaps before
adopting it, and keep the baseline's attention temperature and data fixed in the first comparison.

### How it writes and how the address learns

After each act, and after each moment `wait` senses, every stream writes one slot and the
slot before learns the new value as its next. Beyond `recall_capacity` the oldest slot is
dropped (with `recall_strength` the weakest outside the newest half:
[a slot's strength](#a-slots-strength-opt-in)). Imagination writes none. The slot arrays (`recall.keys`, `recall.values`, `recall.nexts` and the
others) are views that a write changes in place; code that holds them across a write takes
`recall.snapshot()`, whose arrays the next write leaves alone.

The address lesson runs after each teacher lesson (`step(..., teacher=...)` or
`brain.lesson`). It reads the movement of each port's actual receiving neurons between the
nudged phases back through the recall and next synapses. These are association neurons in a
standard composition. A custom recall port that drives an instrument plan or another hidden
region takes its lesson locally from those receiving neurons. The coordinator's previous
activity still supplies the query context. The lesson scores each slot's value and next against it, weighs
the scores by `softmax(score / T + log p)` at the temperature `T = 0.1`
(`Recall.address_temperature`, a constant of the memory) and steps the map on the keys so
weighted less the keys the read attended,

```text
error = sum_i (p*_i - p_i) K_i
```

at the taught rows, each at the rate `min(recall_address, 1 / |z|^2)` on `z = [x, c, 1]`. The error
is the gradient of the content logits, zero where the read is what the lesson names, as the position
maps' step is. The report gives `address_rows`, `address_error` and `address_refused` (rows whose
non-finite step was refused), and with the position term `position_rows` and `position_refused`.

At the founder `recall_address_reward=0` rewards leave the map as it is. Above zero, each
sampled act keeps the step the address lesson would take on the rows of the event heard, were
its action a lesson's label, as the map's eligibility; the rows of the cortex of the moment
before and the bias, which every moment's address shares, learn from lessons alone
([position](#position-how-long-ago-a-moment-happened) gives the reason). The actor holds the
eligibility in a trace of its own (decaying by `gamma * lam`, see [reward](reward.md)), and
each outcome steps the map by `recall_address_reward` times the dopamine times that trace;
`learn` reports it as `address_reward_step`. At 1.0 a unit of dopamine moves the event's rows by one lesson's step.
`retune` refuses a change of `recall_address` or `recall_address_reward` while a sampled
action's address contrast is pending.

### Episodes, keys and windows

Each stream has its own slots. A plain `reset()` empties them and keeps the address map. When
an episode ends, that stream's slots are emptied with its working trace and heard history,
and the cortex of the moment before, the history and the window begin afresh.
`brain.reset(keep=("slots",))` keeps the slots across a reset: each stream ends an episode
there (`Recall.end`), and the ended episode's last slot learns no successor from the next
stream's first moment.

**The episode's boundary (`recall_boundary`, on in a new brain).** A slot's next is taught by the
moment that follows it, so every event but the first has a predecessor whose next holds it, and
a read can find an event through two ports: its own slot's value, or the slot before's next.
The first event of an episode has only the first. A brain that learns to answer one cue through
the next port then has no route to the start of an episode. With it each stream that
begins holds a boundary slot first, a silent moment of zero key and zero value whose next the
first event teaches, so both routes exist for every position. A stream begins when the memory
empties its streams, when some of them are reset (their boundary takes the latest slot, the
moment the others wrote last) and when every stream ends an episode with its slots kept. A
stream that ends its episode alone begins the next one without a boundary, and a memory of one
slot (`recall_capacity=1`) holds none. The boundary is no written moment, and its logit is its
age's alone: a cue finds it through the position term, or with an address that points away from
every stored key.

The founder key is the present event alone, so where an event recurs with different
continuations the read returns a mixture of every occurrence's successor. One construction
setting widens the key:

| Key | Holds | Address width |
| --- | --- | --- |
| the founder key | `x_t` | `code` |
| `recall_window=k` | the ordered last k events, each at its full weight | `k * code` |

`code` is the width of the [observation code](senses.md#the-observation-code), and
`brain.recall.address_width` reports the result. Keys, address, map outputs and a reward
eligibility take that width; values, nexts and the two regions keep the value width.

### What `recall=True` gives a new brain

`Brain.compose(..., recall=True)` gives a new brain these settings over the founders of
[the settings table](#recall-settings). Each is an ordinary setting: name its founder to opt out of
one, or pass `recall_founder=True` for every founder at once. A saved brain keeps the values it was
saved with, since a setting a file does not hold means its founder. `Brain(connectome, recall=True)` and
`attention=True` name their settings and take none of these, and `learning=` keeps its whole
configuration.

| Setting | Founder | A new brain's | What it gives |
| --- | --- | --- | --- |
| `teaching` | `"founder"` | `"deep"`, no apical | Whole nudged phases ([the deep point](tune.md#deep-brains)) |
| `learning_surprise` | `False` | `True` | [Lessons only where the answer differs](teach.md#lessons-only-where-the-answer-differs) |
| `learning_fast_settle` | `False` | `True` | [The free solves' fast form](settling.md#settling-and-equilibrium): the same equations, order and tolerance in fewer neuron updates, with other bits |
| `recall_recency` | `0.25` | `0.0` | No age charge: position is learned ([positions at lengths no lesson reached](#positions-at-lengths-no-lesson-reached)) |
| `recall_boundary` | `False` | `True` | A silent first slot, so a stream's first event has a predecessor |
| `recall_anchor` | `False` | `True` | Each slot's place in its episode |
| `recall_slope` | `0.0` | `0.1` | A lean by age |
| `recall_position_rate` | `0.1` | `0.01` | The slow position table |
| `recall_relative` | `False` | `True` | Each slot's age relative to the previous read's focus |
| `recall_grid` | `()` | `(7, 8, 9, 11)` | Past the table of 32 a term per residue, for a period longer than the table ([long context](#reads-over-long-context)) |
| `recall_capacity` | `64` | `128` | Slots that hold the first period of a stream that repeats ([how many slots](#reads-over-long-context)) |
| `recall_position_reward` | `0.0` | `4.0` | Reward trains the position maps, which ordered recall under `live` needs |
| `carried_gain` | `0.0` | `0.01` | [A learned gain per carried route](#how-strongly-a-carried-region-is-heard), from the trace's 3.0, and [one for the read](#the-reads-drive-as-a-route), which quiets where it does not pay and stays at or below its amplitude |
| `memory_rate` | `1.0` | `0.2` | [The store's write](#associative-store-the-hippocampus) a fifth of the way toward each outcome: its records average over the outcomes they see (#169); `memory_choice` keeps its own 0.5 |
| `history_decays` | `()` | `(0.0,)` | [A heard history](#heard-history) of one block: the observation of the moment before, heard as it was, with its own gain (`history_0`) |

Above an association of 64 a new brain also [steps at its width](tune.md#wide-brains): `recall_address` is .01 times
`64 / w` and the two projections that grow with the width step at `64 / w`, each until you name its rate.

`recall_when=True` stays an opt-in, for tasks that ask "before?": it carries that question and it costs
the grammar chamber's paths and two hops ([one composition](#one-composition-for-sequences)).

A new brain with the memory also settles on dense blocks where it can: it names no `dense_limit`, so it
takes a limit as wide as its blocks wherever at least half of their entries are synapses
([implementation notes](backends.md#implementation-notes)).

### Recall settings

Each gene is passed as `recall_<name>` to `compose`. A new brain holds the memory, so the names need no
`recall=True` beside them; with `recall=False` every `recall_` name is refused. Retune genes change in a life through `brain.retune`; construction genes are fixed
when the brain is built. The options from `recall_address_reward` on are described and saved
only where they differ from their founder. A saved brain keeps its genes, slots and address map.

| Setting | Founder | When | What it sets |
| --- | --- | --- | --- |
| `recall` | `True` in `Brain.compose` up to 4,096 code coordinates, `False` in `Brain(connectome)` | construction | Adds the memory and its `recall` and `next` regions |
| `recall_amplitude` | `3.0` | retune | Drive of a slot that holds the whole weight |
| `recall_temperature` | `0.25` | retune | Softmax temperature over the slots |
| `recall_recency` | `0.25` | retune | Logit cost per moment of age |
| `recall_address` | `0.01` | retune | Address lesson rate, bounded per row by `1 / \|z\|^2`; `0.0` freezes the map. A new brain's association of `w` above 64 takes .01 times `64 / w` |
| `recall_capacity` | `64` | construction | Slots per stream, oldest dropped first |
| `recall_next` | `True` | construction | The `next` region and each slot's next |
| `scales["recall"]` | `1.2` | construction | Initial magnitude of the two projections (a `compose` argument) |
| `recall_address_reward` | `0.0` | retune | Rate at which reward trains the address map |
| `recall_position_reward` | `0.0` | retune | Rate at which reward trains the position maps, and with the anchor its maps ([position](#position-how-long-ago-a-moment-happened)); it needs the position term and `recall_position_rate` above 0 |
| `recall_window` | `1` | construction | Window of the last k events |
| `recall_heads` | `1` | construction | Heads reading the one bank, each with its own port and address map ([several heads](#several-heads-opt-in)) |
| `recall_position` | `32` | construction | Ages below it get a bucket each, older ones one per doubling; every head learns a term per bucket ([position](#position-how-long-ago-a-moment-happened)); `0` builds none |
| `recall_position_rate` | `0.1` | retune | Rate of the position term's lesson step; `0.0` freezes it |
| `recall_when` | `False` | construction | Every head's read also delivers when its slots happened, on a region of its own ([when a read item happened](#when-a-read-item-happened-opt-in)) |
| `recall_gain` | `0.0` | construction | One learned scalar per read port on the tokens' identity into the motor region's drive, starting at zero and taught at this rate; needs `recall_tokens` ([the gain](#the-learned-value-path-opt-in)) |
| `recall_founder` | `False` | `compose` | `True` composes the memory at the founders of this table, whatever `recall=True` gives a new brain; no setting of the memory, so neither described nor saved |
| `recall_slope` | `0.0` | construction | Above 0, every head's position term also leans by age at every length, taught at that rate ([the slope](#positions-at-lengths-no-lesson-reached)); needs `recall_position` |
| `recall_grid` | `()` | construction | Past `recall_position`, every head's position term also reads each slot's age modulo each of these coprime numbers, and the slope takes no step on a stream whose own slots pass the table (a shorter stream beside it steps it) ([long context](#reads-over-long-context)); needs `recall_position` |
| `recall_relative` | `False` | construction | Every head's position term also reads each slot's age relative to the slot the previous read attended most ([the relative read](#positions-at-lengths-no-lesson-reached)); needs `recall_position` |
| `recall_gain_after` | `0` | construction | With `recall_gain`, the gains drive nothing and learn nothing through the memory's first this many lessons, and start then, every next port's at 10 and every recall port's at zero ([the value path released late](#the-value-path-released-once-the-read-has-formed-opt-in)) |
| `recall_cortex_norm` | `False` | construction | Every map reads the cortex of the moment before at unit norm per stream, so what every moment shares cannot outweigh the event in the address lesson ([the cortex at the event's weight](#the-cortex-at-the-events-weight-opt-in)) |
| `recall_key_norm` | `False` | construction | Normalize nonzero observation keys and windows to unit norm. Keep the original values and successors. |
| `recall_anchor` | `False` | construction | Every head's position term also reads each slot's place in its episode, so "the first told" holds at every story length ([the anchor](#positions-at-lengths-no-lesson-reached)); needs `recall_position` |
| `recall_boundary` | `False` | retune | Each stream that begins holds a silent boundary slot whose next the first event teaches ([the episode's boundary](#episodes-keys-and-windows)); a retune applies from the next stream that begins |
| `recall_tokens` | `None` | construction | Per action the observation coordinate of the same token (`-1` for none). No synapse is added: a lesson whose answer has no token leaves the read's maps as they are, and `recall_gain` reads the tokens ([declared tokens](#declared-tokens)) |
| `recall_action` | `False` | construction | Every slot carries the executed command in its key and value, and the maps read the command of the moment before ([its own actions](#its-own-actions-in-the-slots-opt-in)) |
| `recall_strength` | `False` | construction | Every slot keeps a depth, and a full bank gives up its weakest slot outside the protected newest half in place of its oldest; a slot told to a depth of 8 is kept whole ([a slot's strength](#a-slots-strength-opt-in)) |
| `recall_again` | `0.95` | retune | With `recall_strength`, the cosine at or past which a moment's key is a held slot's told again |
| `recall_importance` | `False` | construction | With `recall_strength`, the memory learns which moments matter from what its reads were paid and writes such moments deeper, by 6 tellings at most, below the depth at which a slot is kept whole ([a slot's importance](#a-slots-importance-opt-in)) |
| `recall_consolidation` | `0.0` | retune | With `recall_importance`, the share of a lesson's step, times the read's need, that the cortex takes of an act that paid before and that the brain does not give without the read; a paid read the brain did not need is released, and `brain.rest()` teaches the paid acts of a calm life ([consolidation](#consolidation-what-the-memory-is-used-for-often-opt-in), [at rest](#consolidation-at-rest-opt-in)) |
| `recall_match` | `0.0` | retune | With `recall_strength`, a read takes only from the slots whose key is alike the moment's at this cosine or more and below `recall_again`; a moment with none reads silence ([a cache's read](#a-caches-read-opt-in)) |
| `recall_sense` | `0` | construction | With `recall_strength`, the neurons of a region that holds how alike the moment is to what its read found ([the read's match as a sense](#the-reads-match-as-a-sense-opt-in)) |

The [API reference](api.md#recall-memory-genes) gives the `Recall` class signature.

### Position: how long ago a moment happened

A key says what a moment was; nothing in it says when. Two moments with the same event and
the same key differ to a read only by the recency charge, which always prefers the newer one,
so a question that depends on order ("at the beginning", "now", "the same beat one bar back")
cannot be answered from keys alone. Every head therefore reads each slot's age, the moments
since the slot was written, and adds a term to that slot's logit:

```text
logit_i = q . K_i / temperature - recency * age_i + a(x, c)[bucket(age_i)]
a(x, c) = x P_x + c P_c + p        (one map per head)
```

- **Buckets.** Ages below `recall_position` P (founder 32) have a bucket each; older ones share
  one bucket per doubling (`[P, 2P)`, `[2P, 4P)`, ...) up to the capacity.
  `Recall.position_count(P, capacity)` gives their number.
- **Read from the moment.** The term comes from the event heard `x` and the cortex of the
  moment before `c`, the same inputs the address map reads. A question word can therefore
  choose how far back its head looks: one head can look back to the oldest record of a name
  when it hears "beginning" and to the newest when it hears "now". A fixed preference per head
  could not serve both.
- **Zero at birth.** The maps start at zero. Until a lesson moves them, a brain reads exactly as
  one built with `recall_position=0`.
- **Taught by lessons.** After each lesson the address lesson's target, the slots whose stored
  events the lesson's movement names, gives each taught row the gradient of its terms toward
  that target, and each head's maps take a bounded least-mean-squares step at
  `recall_position_rate`. This happens whatever `recall_address` is: a frozen address map does
  not freeze the position term.
- **Trained by reward.** A new brain holds `recall_position_reward=4.0`. Above zero, each sampled act
  keeps the step the position lesson would take, were the act's action the lesson's label, in
  the eligibility the actor traces, and dopamine steps the maps by `recall_position_reward`
  times one lesson's step at the founder's rate of 0.1, whatever `recall_position_rate` the
  lessons take (with the anchor, its maps too): the recipe's slow table (0.01) left the reward
  step a tenth as large, and the read learned order from reward on 3 of 6 development founders
  against 5 of 6 at the founder's step. The reward step moves only the rows
  of the event heard, in the position, anchored and address maps alike, each row's rate bounded
  by the event's energy; the rows of the cortex of the moment before and the bias, which every
  moment shares, learn from lessons alone. Stepped by reward, those shared rows would carry one
  question's learned look to every question asked after the same moment.

**Order from reward alone.** In the
[ordered recall world](../benchmarks/sequence/README.md#ordered-recall-orderpy) (two values
written, the first or the latest asked, reward through `live`) the founder answers near chance:
0.47 to 0.59 of its last 256 answers on 12 fresh founders, none at .90. The benchmark's
`reward_recipe`:

```text
recall_position_reward=4, recall_address_reward=1, recall_anchor=True, recall_next=False
```

answers it at 1.00 of the last 256 answers on 12 of 12 fresh founders (and on 12 of 12
development founders). The
[anchor](#positions-at-lengths-no-lesson-reached) finds the first write at the same place in
the episode whether a gap falls between the writes or not; `recall_next=False` holds each
payload on one port, so the two cases of one question settle on the same port; the address
reward finds the writes by what they hold. Its costs: in the recall world, where the latest of
one or two values is asked, two of 12 fresh founders stay at chance for their whole life (the
founder none), and the others answer the latest of two adjacent writes less often than the
founder (0.20 against 0.79). On 0.93.0 it failed the
[preservation panel](../benchmarks/credit/README.md#preservation): the odour nursery passed 9
lives of 12 against 11 through `live` and 4 against 7 through `step`. Use it only where order
must be learned from reward.

```python
brain = Brain.compose(inputs=8, actions=3, modules=(16,), recall=True, seed=0)
assert brain.recall.position == 32                       # on by default
assert not any(m.any() for maps in brain.recall.position_maps for m in maps)
plain = Brain.compose(inputs=8, actions=3, modules=(16,), recall=True, seed=0,
                      recall_position=0)                 # the memory without it
```

The maps are saved with the brain when the term is on.

In the [look-back benchmark](../benchmarks/attention/look_back.py) a stream of five random
symbols is followed by a cue, `first` or `last`, and the answer is the symbol at the cued place.
Taught on the cue moment alone, the term learns to look back to the start of the episode on
`first` and to the newest slot on `last`. With `recall_boundary=True` every founder answers both
cues at 1.00, against 0.29 to 0.80 per cue without the term and 0.25 for uniform random
([receipt](../benchmarks/attention/results/look-back.json)); without the boundary `first` can
fall short on some founders.

### Positions at lengths no lesson reached

**The anchor (`recall_anchor`, on in a new brain; it needs the position term).** An age counts back
from the present, so the first moment of a story has a different age in every story of another
length: a head that learned "the first told" on stories of 12 reads the wrong slot in stories of
36. With the anchor every head's term also reads each slot's place in its stream's current
episode, the moments from the episode's first to the slot:

```text
logit_i += e(x, c)[anchored(place_i)]      e(x, c) = x E_x + c E_c + e   (one map per head)
```

The anchored buckets follow the age buckets, and one more holds every slot written before the
episode began. Each stream counts the moments written in its episode (`brain.recall.told`);
`Recall.end`, a reset and `done` start it again. The maps start at zero, so a newborn reads as
without the option; lessons step them with the position maps, and rewards with
`recall_position_reward`. On stories of 24 to 60 events with the cues `first`, `second` and
`last` mixed ([sequence battery](../benchmarks/sequence/README.md)), the anchor answers `first`
and `second` at 0.99 to 1.00, against 0.31 to 0.45 without it; induction, n-back, periodic
continuation and copying read the same with and without it.

**The relative read (`recall_relative`, on in a new brain; it needs the position term).** Some reads
are placed where an earlier read pointed: copying a sequence, the token after the one just
said is the slot written after the slot the previous read found, whatever the length. With the
option every head's term also reads each slot's age relative to the slot the stream's previous
read attended most (`brain.recall.focus`, the age of that slot, which ages with every written
moment): offset 0 for that slot, -1 for the one written after it, +1 for the one before,
offsets beyond `Recall.RELATIVE` (8) sharing the outermost buckets, and one more bucket for a
stream with no read before. The maps start at zero and the lesson steps them with the position
maps. Copying sequences with repeated tokens, taught at lengths 3 to 6 and tested at 8 to 12,
the relative read answers 0.54 to 0.74 of the tokens in closed loop against 0.10 to 0.14
without it; with the recipe below it answers 0.92 to 0.94.

**The slope (`recall_slope`, 0.1 in a new brain; it needs the position term).** The table holds one
term per age bucket, and an age no lesson reached keeps its zero: a head taught to look back to
the first of 5 to 12 symbols does not look back past 12. With the slope every head's term also
leans by age at every length:

```text
logit_i += s(x, c) * age_i / 8      s(x, c) = x S_x + c S_c + s   (one map per head)
```

One number per moment says "lean old" (positive) or "lean recent" (negative), and the table
keeps the exact offsets beside it. The maps start at zero, so a newborn reads as one without
the option, and the lesson steps them by the table's gradient read along the ages, at the rate
`recall_slope`; rewards do not train them.

**The recipe for lengths no lesson reached.** A new brain combines the anchor, the slope at 0.1 and the table
taught slowly beside it, `recall_position_rate=0.01` (with `recall_recency=0` and the boundary;
[sequence battery](../benchmarks/sequence/README.md), 1,500 lessons):

```python
long_stories = Brain.compose(inputs=8, actions=3, modules=(16,), recall=True, seed=0)
assert long_stories.recall.anchor and long_stories.recall.boundary
assert long_stories.recall.slope == 0.1 and long_stories.recall.position_rate == 0.01
assert long_stories.recall.recency == 0.0
```

| Recall settings beside the position term | Copying unique tokens: taught 3 to 6, read at 8 to 12, closed loop | Look back: taught 5 to 12, read at 24 to 60, "first" |
| --- | --- | --- |
| the founder table | 0.30 to 0.36 | 0.25 to 0.27 |
| the table at 0.01 | 0.86 to 0.99 | 0.31 to 0.35 |
| the slope at 0.1 | 0.47 to 0.88 | 0.62 to 0.93 |
| the slope at 0.1, the table at 0.01 | 0.99 to 1.00 | 0.70 to 0.81 |
| the anchor | | 0.72 to 0.75 |
| the anchor, the slope at 0.1, the table at 0.01 | | 1.00 (every cue 0.97 to 1.00) |

With the recipe every head reads "the first told", "the second" and "the latest" at two to five
times the longest length it was taught. On six fresh founders, look back taught at 5 to 12 and
read at 24 to 60 answers "first" and "second" at 0.99 to 1.00, and copying unique tokens at
unseen lengths 0.99 to 1.00. On induction and n-back it stays within 0.014 of the founder
table. A period longer than `recall_position` needs a code past the table: for a period of 40 a new brain holds
`recall_grid=(7, 8, 9, 11)` and `recall_capacity=128` (it continues it at .999 on six fresh
founders, [reads over long context](#reads-over-long-context)), or a table exact that far with
`recall_position=64` (0.86 to 0.94 against 0.35 to 0.39 at 32 exact ages).

**What the recipe costs.** On the
[panel of position changes](../benchmarks/sequence/README.md#the-panel-of-position-changes-232)
it keeps n-back, two hops with a think moment and ordered recall, and it costs:

- **Periodic continuation at a period of 24.** 0.83 against 0.92 after 1,000 lessons; no single
  part of the recipe causes it.
- **Content shortcuts the slow table gives up.** The slower table makes the brain take the
  position route where content would serve: a hidden route cue of the Stone Age sequence
  instrument falls to 0.25 against 0.43, and in the
  [ordered recall world](../benchmarks/sequence/README.md#ordered-recall-orderpy) taught by
  lessons the recipe answers 0.875 to 1.00 where the founder table answers every query.
- **Music.** The slope costs a composer of C64 tunes about 0.1 nats on its answer.

Use the recipe where the stories run longer than the lessons did. Where they keep the taught
lengths and few lessons must teach exact ages, the founder table serves.

### One composition for sequences

A new brain is one composition for sentences and sequences alike: the positions recipe at
`teaching="deep"`, a position code past the table, learned gains on what is carried and on the read, and the
reward's position read. It takes no setting, and [the table above](#what-recalltrue-gives-a-new-brain) lists
what it holds.

```python
speaker = Brain.compose(inputs=35, actions=18, modules=(64,), seed=0, recall=True)
assert speaker.recall.anchor and speaker.learner.config.nudged_fixed
```

Three blocks of fresh founders read it, each under a protocol declared before its first life, on one machine,
with no refused lesson and no exhausted act. The first block read the composition without
[the read's route](#the-reads-drive-as-a-route). The second read it paired, with the route and without, both at the ordinary solve. The
third read what a new brain composes, with the fast solve. Each column of the sequence battery is six founders,
ordered recall twelve, and a reading holds at its bar on at least 5 of 6:

| Reading | Bar | First block, no route | Second block, no route | Second block, the route | Third block, this composition |
| --- | --- | --- | --- | --- | --- |
| Look back, `first`, at 24 to 60 | .90 | .98 to 1.00, 6 of 6 | .98 to 1.00, 6 of 6 | .99 to 1.00, 6 of 6 | .88 to 1.00, 5 of 6 |
| Look back, `second` | .90 | .98 to 1.00, 6 of 6 | .98 to 1.00, 6 of 6 | .97 to 1.00, 6 of 6 | .82 to 1.00, 5 of 6 |
| Look back, anchors erased: the fall of `second` | .30 | .39 to .53, 6 of 6 | .43 to .50, 6 of 6 | .43 to .48, 6 of 6 | .34 to .49, 6 of 6 |
| Copying unique tokens at 8 to 12 | .95 | 1.00, 6 of 6 | 1.00, 6 of 6 | 1.00, 6 of 6 | 1.00, 6 of 6 |
| Copying repeated tokens | .90 | .91 to .93, 6 of 6 | .90 to .93, 6 of 6 | .90 to .94, 6 of 6 | .91 to .93, 6 of 6 |
| A period of 40 | .85 | 1.00, 6 of 6 | 1.00, 6 of 6 | 1.00, 6 of 6 | 1.00, 6 of 6 |
| "Was A told before B?", with `recall_when=True` | .90 | .69 to 1.00, 5 of 6 | .99, 6 of 6 | .84 to .99, 5 of 6 | .97 to .99, 6 of 6 |
| Two hops with a think moment, second hop | .90 | .99 to 1.00, 6 of 6 | .99 to 1.00, 6 of 6 | .99 to 1.00, 6 of 6 | .99 to 1.00, 6 of 6 |
| Induction at 24 to 60 | .90 | .98 to 1.00, 6 of 6 | .93 to .99, 6 of 6 | .95 to .99, 6 of 6 | .95 to 1.00, 6 of 6 |
| N-back at 24 to 60 | .90 | .98 to 1.00, 6 of 6 | .99 to 1.00, 6 of 6 | .99 to 1.00, 6 of 6 | .99 to 1.00, 6 of 6 |
| Ordered recall under `live`, reward alone | .90 on 10 of 12 | 12 of 12 | 11 of 12 | 12 of 12 | 12 of 12 |

In every column the lowest paired mean against the founder memory is n-back, at -.006, -.004, -.004 and -.004 against
a limit of -.03. Cues taught one after another read at least .96 of the same cues taught mixed. The read less
the answer stays at or under .05 on every token task on at least 5 of 6 founders. Answers with tokens no
lesson used read 0.00; [the learned value path](#the-learned-value-path-opt-in) is the opt-in that produces them.

The grammar chamber, one online pass, twelve lives per column (six founders, each on its own newborn and on
one further seed), the mean with the least life:

| Panel | Bar | First block, no route | Second block, no route | Second block, the route | Third block, this composition | Transformer, one pass | Transformer, offline |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Clauses | .95 | .98 (.91) | .98 (.89) | .99 (.88) | .99 (.98) | .99 | 1.00 |
| Two distractors | .90 | .95 (.75) | .94 (.75) | .94 (.50) | .97 (.94) | .97 | 1.00 |
| Held-out | .90 | .94 (.81) | .93 (.78) | .93 (.70) | .93 (.67) | .98 | 1.00 |
| Roles | .90 | .93 (.62) | .87 (.62) | .93 (.66) | .98 (.91) | .99 | 1.00 |
| Brackets | .80 | .85 (.39) | .92 (.69) | .87 (.48) | .92 (.64) | .60 | 1.00 |
| Paths | .90 | .95 (.88) | .90 (.38) | .92 (.38) | .96 (.89) | .33 | 1.00 |
| Two hops | .85 | .91 (.75) | .84 (.09) | .86 (.03) | .92 (.81) | .18 | 1.00 |
| Three hops | | .46 (.17) | .36 (.00) | .38 (.00) | .38 (.00) | .00 | .00 |

Without the route the second block reads roles, paths and two hops under their bars, and the first block holds
them. With the route the second block holds every bar, and the third block, with the fast solve, holds every bar on
founders of its own. Paired on the second block, every difference is inside two standard errors, and the read's gain
settles at .99 there and at 1.00 on the third, so the two forms read alike on this chamber and the blocks show the
founder spread. One newborn of the second block reads paths at .38 in both forms. The transformer is read on the third
block's founders, scored independently at the composition's parameter count: one pass is the brain's exposure, and
offline replays those batches to its stopping rule. Fresh batches for the seconds of the brain's life, four to five
passes, read brackets .93, paths .69, two hops .62 and three hops .00.

At two distractors a verb the read delivers is said. The first head attends most to the verb's moment, or to the
moment before it whose next it is, at .75, .75, .72 and .69 across the columns, and the brain says the verb at .98,
.98, .99 and 1.00, so delivered less said is at most .05 on 12, 11, 12 and 12 of 12 lives.

A life of this composition takes 82 seconds on one thread of a shared machine, where the ordinary solve took 154, and
87 sweeps per act by its slowest row. It takes at most 9.4e11 multiply-accumulates, counting each row at the act's
slowest, and holds 28,716 parameters on these words: 630 the associative store, 3,500 the grid and two the gains. The
transformer takes 29 seconds and 6.9e10 for one pass, and 289 seconds and 1.2e12 offline.

Six founders per column at width, on their own newborns, at whole steps with the read map at .01, the mean with
the least life:

| Width | Panel | First block, no route | Second block, no route | Second block, the route | Transformer, one pass, offline |
| --- | --- | --- | --- | --- | --- |
| 128 | Clauses | .97 (.89) | .96 (.86) | .93 (.69) | 1.00, 1.00 |
| 128 | Brackets | .80 (.38) | .86 (.69) | .80 (.58) | .45, .98 |
| 128 | Paths | .76 (.30) | .90 (.56) | .91 (.64) | .35, .94 |
| 128 | Two hops | .64 (.00) | .82 (.22) | .85 (.34) | .17, .91 |
| 256 | Clauses | .97 (.92) | .98 (.92) | .98 (.94) | .99, 1.00 |
| 256 | Brackets | .79 (.39) | .92 (.81) | .95 (.91) | .36, 1.00 |
| 256 | Paths | .96 (.92) | .88 (.38) | .76 (.33) | .25, .89 |
| 256 | Two hops | .94 (.88) | .80 (.06) | .65 (.03) | .04, .88 |

A low life on paths comes and goes with the founder at every width. A new brain [steps at its
width](tune.md#wide-brains). On the third block, twelve lives per width, it reads:

| Width | Clauses | Two distractors | Held-out | Roles | Brackets | Paths | Two hops | Three hops | Least paths | Lives under .80 | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | .99 | .98 | .95 | .97 | .89 | .96 | .93 | .43 | .91 | 0 | 111 |
| 256 | .99 | .97 | .96 | .96 | .93 | .97 | .96 | .30 | .88 | 0 | 147 |

The same brain meets look back, copying, induction, n-back, periodic continuation and two hops with no
further setting. "Was A told before B?" asks when a read item happened, and takes
[`recall_when=True`](#when-a-read-item-happened-opt-in):

```python
sequences = Brain.compose(inputs=26, actions=16, modules=(64,), seed=0, recall=True)
assert sequences.recall.position_reward == 4.0 and not sequences.recall.when
before = Brain.compose(inputs=26, actions=2, modules=(64,), seed=0, recall=True, recall_when=True)
assert before.recall.when
```

Ordered recall under `live` from reward alone needs `recall_position_reward`: the [ordered
recall](../benchmarks/sequence/README.md#ordered-recall-orderpy) chamber composes the working trace at an
amplitude of 0.3, and there the `reward_recipe`, which carries it, answers at .90 on 12 of 12 fresh
founders, and the founder, without it, on 0 of 12. `recall_when=True` earns "before", 260
parameters, and costs the chamber's paths. `recall_grid` with 128 slots earns a period of 40, .999 on six
fresh founders against .870 with a table of 64 at 64 slots, the other sequence gates to the digit, and it
costs the place in a long story past the table ([long context](#reads-over-long-context)).

### The heard history in a new brain

A new brain also hears the moment before: `history_decays=(0.0,)`, one block that holds the last observation as
heard, read through its own plastic projection at its own gain (`history_0`). A fourth block of fresh founders
read it paired against the same brain without it (`history_decays=()`), on one machine, with no refused lesson
and no exhausted act. On the grammar chamber's words the brain holds 30,992 parameters against 28,716.

| Reading | With the history | Without | With less without, paired, ± two standard errors |
| --- | --- | --- | --- |
| Clauses, twelve lives | .997 (.97) | .964 (.73) | +.034 ± .045 |
| Two distractors | .995 (.94) | .943 (.75) | +.052 ± .048 |
| Held-out | .995 (.97) | .868 (.61) | +.126 ± .070 |
| Roles | .987 (.94) | .904 (.56) | +.083 ± .069 |
| Brackets | .882 (.56) | .794 (.47) | +.087 ± .094 |
| Paths | .978 (.94) | .904 (.23) | +.074 ± .127 |
| Two hops | .958 (.91) | .872 (.03) | +.086 ± .162 |
| Three hops | .656 (.44) | .397 (.00) | +.259 ± .140 |
| Ordered recall under `live`, twelve founders at .90 | 12 of 12 | 12 of 12 | .000 |
| "Was A told before B?", `recall_when=True`, six founders at .90 | 4 of 6 (.55 and .82) | 5 of 6 | -.059 ± .147 |
| "How long ago?", `recall_when=True` | .72 to .88 | .56 to .76 | +.097 ± .093 |

Every other gate of the sequence battery holds on 6 of 6 founders in both forms, within two standard errors of each
other. Two readings fall past two standard errors, each far inside its bar: the read less the answer on n-back
rises by .008 (at most .013 against .05), the answer .006 to .013 below the read on five founders, and
cues taught one after another read .005 less of the mixed reading on the last cue (.984 and above against .9).
The chamber's pass takes about the seconds it took (195 against 194 on a shared machine); a battery life takes
85 seconds against 69. The credit and key-door chambers move inside two standard errors (the key-door at delay 2,
9 against 7 of 24 lives, and at 5, 13 against 10). The compiled moment (`learning_compiled_moment`) carries the
history, its write and its gains per block, in its one-call act and lesson ([the compiled moment](tune.md#the-compiled-moment-opt-in)).

### What the composition gives up

Against the brain with no memory, `recall=False`:

| Chamber | Reading | `recall=False` | This composition |
| --- | --- | --- | --- |
| Key-door, delay 2, 32 development founders | rule A acquired | 18 of 32 | 13 of 32 |
| Key-door, delay 2, 24 fresh founders | rule A acquired | 13 of 24 | 10 of 24 |
| Observed chain, 48 lives | clean greedy | 38 of 48 | 34 of 48 |
| Observed chain, 48 lives | sampled success | .91 | .74 |
| Competing ring, hard nursery, six lives | skill A after its reset: full ring, ring alone | .67, .70 | .55, .55 |
| Competing ring, soft nursery, six lives | skill A after its reset: full ring, ring alone | .53, .60 | .51, .53 |
| Odour nursery `step` at 1,000, 30 lives | every learning check | 22 of 30 | 18 of 30 |

Against the founder memory, `recall_founder=True`, where a task names the memory:

| Chamber | Reading | `recall_founder=True` | This composition | `recall=False` |
| --- | --- | --- | --- | --- |
| Hidden route, guided, 30 founders | sampled success | .40 | .22 | .21 |
| Hidden route, guided, 30 founders | greedy success | .25 | .08 | .00 |

Lessons that read a binding read lower than the founder memory (the library at the ordinary solve,
no `recall=False` reading where the chamber needs a memory to erase):

| Chamber | Reading | `recall_founder=True` | This composition | `recall=False` |
| --- | --- | --- | --- | --- |
| Binding token, six lives | held-out answers | .97 | .89 | |
| Binding token, six lives | a name restated | .76 | .59 | |
| Binding continuing, six lives | held-out answers | .99 | .92 | |
| Sequence battery, four founders | "How long ago?" | .64 | .56 | .38 |

At width 256 the rates cost brackets: on six fresh founders at the ordinary solve, twelve lives a cell, brackets read .82 at the
width's steps against .94 at whole steps, a paired fall of .12 (±.09), and the other panels hold or rise
([wide brains](tune.md#wide-brains)). On the third block, with the fast solve, brackets read .93 at the width's steps.

At the key-door's delay 5 it rises: 9 to 12 of 32 on development founders, 4 to 7 of 24 on fresh ones. On six
lives each it holds the odour nursery `live` at 300 and 1,000 and through `step` at 300, the bandit (blocks won 27
to 28 of 30), the contextual bandit (3 to 6 of 6) and delayed response (6 of 6). These read at the ordinary solve. On the
third block, with the fast solve, no chamber falls by the panel's rule: the key-door at delay 2 reads 5 to 5 of 8 on the
development founders and 9 to 10 of 24 on fresh ones, at delay 5 reads 3 to 3 of 8 and 6 to 9 of 24, and the bandit
wins 27 to 26 blocks of 30. Pass `recall=False` for a world paid by reward alone that gives the brain nothing to look up,
and `recall_founder=True` for the founder memory.

#### Where each fall comes from

A declared run on fresh founders ([#280](https://github.com/muellerberndt/cadence/issues/280))
silenced one part of the composition at a time and read the falls again. A part is a fall's cause when silencing it
brings the composition back to its control:

| Fall | Control | Composition | Cause | Composition with the cause silenced |
| --- | --- | --- | --- | --- |
| Key-door, delay 2, rule A acquired | 14 of 24 | 7 of 24 | the read's drive | 12 of 24; with the working trace silenced too, 14 |
| Competing ring, hard nursery, skill A | .79 | .50 | the read's drive and the working trace, in part | .67 with both silenced |
| Binding continuing, held-out | .98 | .78 | lessons teaching only the rows that surprise | .98 with every row taught |
| Binding token, a name restated | .69 | .49 | the same | .83 |
| "How long ago?" | .69 | .54 | the read's recency of 0 | .70 at the founder's .25 |
| Hidden route, guided, sampled and greedy | .64, .58 | .19, .05 | none of the four parts alone or the two lesson parts together | at most .23, .15 |

The control is `recall=False` on the first two rows and `recall_founder=True` on the rest. On
these founders the observed chain (34 and 38 of 48), the odour nursery `step` at 1,000 (16 and
18 of 30), the chain whose stages look alike (5 and 9 of 48) and binding token's held-out answers
(.96 and .92) do not fall.

No cause can be removed without a larger cost. Each of the three removals was read against the
gates the composition holds:

- **Every row taught** (`learning_surprise=False`) gives binding back and fails the grammar
  chamber: paths .29 and two hops .05 against bars of .90 and .85.
- **The founder's recency** (`recall_recency=0.25`) gives "how long ago?" back and fails induction
  at unseen lengths (.66 to .73 against .90), "was A told before B?" and copying.
- **The read starting closed**, its learned gain at 0 in place of 1, does not give the key-door
  back (7 of 24). It costs the bandit (5 to 2 lives passing of 6) and the odour nursery `step`
  at 300 (3 to 0).

### Two heads on this composition (opt-in)

Two heads at about one head's parameters: width 33, the read's temperature at .15, no heard history.

```python
two = Brain.compose(
    inputs=35, actions=18, modules=(33,), seed=0, recall=True, recall_heads=2, recall_temperature=0.15,
    history_decays=(),
)
assert two.recall.heads == 2 and two.parameters() == 30395
```

The first block read this form without [the read's route](#the-reads-drive-as-a-route), one parameter
fewer. It holds every reading of the sequence battery above on six founders and ordered recall at 12 of 12. On the grammar
chamber, twelve lives, it reads clauses .98, two distractors .93, held-out .94, roles .94, brackets .79 under
their bar of .80, paths .95, two hops .91 and three hops .54, at 147 seconds and 5.0e11 multiply-accumulates
against one head's 182 seconds and 8.5e11. Paths read .93 (least .84) at width 84 and .90 (least .75) at width 196,
six lives each. It gives up more of the panel against `recall=False`, on the six to eight lives of each chamber: the
odour nursery at 1,000, `live` 6 to 4 and `step` 6 to 2, and the key-door at delay 2, 5 to 1.

### Reads over long context

A read reaches what the slots hold, so `recall_capacity` bounds it: past the capacity the oldest
slot is gone. Inside the capacity three things decide how far a read holds as the context grows.

- **The position code.** Past `recall_position` the table's buckets double, so neighbouring ages
  share a term and no term singles out one slot: at distances past the table the read falls to
  chance. A table exact to the distance separates them at `width + association + 1` numbers per age
  and per table.
- **The slope's step.** The slope's feature is `age / 8`, and its step is bounded by the row's energy
  alone, so past a few hundred slots one lesson moves a logit further than every other term holds.
  A lean any function of age could hold can also drift against the tables while the read stays where
  it is.
- **The lesson's size.** A lesson names the slots by what they hold. Over a spread read it names
  every slot that holds the answer, and the gradient at the right slot is about `(tokens - 1) /
  slots`, so the lessons a distance takes grow with it.

**The grid (`recall_grid`, `(7, 8, 9, 11)` in a new brain; it needs the position term).** Every head's term also reads each
slot past the table by its age modulo each of a few coprime numbers:

```text
logit_i += sum_m g(x, c)[m, age_i mod m]      for age_i >= recall_position
g(x, c) = x G_x + c G_c + g                   (one map per head)
```

Two ages share every residue only at the moduli's product apart, so `(7, 8, 9, 11)`, 35 terms,
separates every age to 5,544. The slots below the table's exact range read the table alone, so a
brain reads and learns as without the option until a slot passes it. The maps start at zero. The
lesson steps them at `recall_position_rate` with the table's gradient at those slots, each row's
gradient over the larger of the target's peak and the attention's, so the right slot's terms move by
the same step at every length; rewards do not train them. Once the slots pass the table the slope
takes no step and keeps what stories within the table taught it.

```python
far = Brain.compose(
    inputs=12, actions=8, modules=(64,), seed=0, episodic=False, teaching="deep",
    recall=True, recall_recency=0.0, learning_surprise=True, recall_boundary=True,
    recall_anchor=True, recall_slope=0.1, recall_position_rate=0.01, recall_relative=True,
    recall_capacity=1280, recall_grid=(7, 8, 9, 11),
)
assert far.recall.position == 32 and far.recall.grid_maps[0][2].shape == (35,)
```

**How many slots.** The slots hold the distance and more. On a stream that repeats, a read one period
back meets a noisy copy; with about 2.5 times the period the slots hold the first period and the
read lands on it, on about 2 slots at a period of 40: the sequence composition reads that period at
.999 with the grid at 128 slots and at .821 to .925 with table 64 at 64. The grid's parameters stay fixed as the slots
grow, at `35 (width + association + 1)` per head; an exact table's grow with them, to 206,733 at 1,280
slots and 12 inputs against 18,160 with the grid. An act at 12 inputs takes .67 ms at 128 slots and
.80 ms at 1,280, on one stream.

**What it reads and what it costs.** On three lives n-back reads 1.00 at 400 by 6,000 answers and .96
to 1.00 at 1,000 by 12,000, where an exact table stays at chance past 100. A period of 100 at 256 slots holds its
bar on six fresh founders at .937 to .968, where an exact table at 128 slots reads .585 to .936 and
fails it. Periods of 400 and 1,000 do not hold: they read .247 .961 .180 and .947 .200 .911 at 90,000
answers and pass through chance on the way, with the relative term holding the read near its last
focus. Lessons on short stories never pass the table and leave the grid at zero, so a brain taught there
reads as without it. Lessons on long stories move the place in the episode from the slope to the grid:
dense look back at 400 reads `first` 1.00 in the form taught and .16 to .36 on stories with one cue,
where the slope's own reading stays .95 to 1.00.

The readings, the cost against the slots and the matched networks are in the
[long-context benchmark](../benchmarks/long_context/README.md).

### A large memory

A new brain's slots are a notebook of recent moments: 128 of them, the oldest dropped first, read
with a position code. Asked to hold thousands of facts and give one back long after it was told,
it binds in three places. The readings are declared on six fresh founders, with records of random
unit codes 64 coordinates wide ([memory-scale benchmark](../benchmarks/memory_scale/README.md),
#288).

- **The read's spread.** For an exact cue the read's first choice is the right record at every
  size read, to 100,000 records. At the temperature .25 and keys of unit length the right record holds .27 of
  the read's mass at 128 records, .05 at 1,000 and .005 at 10,000, and the settle answers on the
  mixture the read holds. At `recall_temperature=0.05` an exact cue holds its record whole to
  100,000.
- **The position maps.** A brain taught on facts a few moments old learns to look near. Read on
  facts no lesson taught, its first choice is right on .27 to .38 of the questions at 128 records
  and .04 to .07 at 1,000. The key favours the right slot at every size (a margin of +2.8 to +3.3
  in the read's logits), and the position maps' bias and cortex columns outvote it: by 3.3 and 1.3
  at 128 records, 28 and 10 at 1,000, 280 and 96 at 10,000. Where the read does find the record,
  the brain answers with it (.76 to 1.00).
- **Cost and the oldest slot.** Every read scores every slot. On one core the read takes .14 ms
  at 128 slots beside .12 for the rest of the moment, 1.5 ms at 10,000 and 13.6 at 100,000. A fact
  older than the capacity is gone, whatever its use.

Two ways hold a large memory:

| Way | Write | Found and used at 10,000 and 100,000 records | Read, one core | Keeps |
| --- | --- | --- | --- | --- |
| The notebook read by content alone | `recall_position=0, recall_temperature=0.05` and a `recall_capacity` that holds the facts | 1.00 and 1.00 | 1.1 ms and 11 ms: every slot scored | the latest moments, to the capacity |
| A long-term memory beside the brain | `cd.LongTermMemory`, its read held on input coordinates | 1.00 found, .99 to 1.00 used | .09 ms with every slot scored, and .54 ms through its address | what is used; a fact told again is revised |

```python
content = Brain.compose(inputs=72, actions=8, modules=(64,), seed=0, episodic=False,
                        recall_position=0, recall_temperature=0.05, recall_capacity=10_001)
assert content.recall.position == 0 and not content.recall.grid_maps
assert content.recall.temperature == 0.05 and content.recall.capacity == 10_001
```

Read by content alone, the notebook gives up what the position code reads: a place in an episode,
a distance, an order ([position](#position-how-long-ago-a-moment-happened)). On a device the
read as one product in float32 scores 100,000 slots in .4 ms, read by the benchmark on one A10G
([backends](backends.md)). The long-term memory is a
[standalone store](#a-long-term-memory-of-records): the caller tells it the records and holds its
read on the moment's input.

### Several heads (opt-in)

One head returns a record or a weighted mixture of records. Set `recall_heads=k` to read
the same bank through k heads in one moment. Choose the kind of key first.

| Each slot represents | Settings |
| --- | --- |
| A single event | `recall_heads=2` with the default window of 1. This supports [consolidation](#multi-head-consolidation). |
| A sequence of events | `learned_code=8, attention=True, recall_heads=2` as below. This recipe requires a window of at least 2. |

```python
heads_brain = Brain.compose(
    inputs=12, actions=4, modules=(24,), learned_code=8, attention=True, recall_heads=2,
    seed=0,
)
assert heads_brain.recall.heads == 2
assert heads_brain.recall.ports(2) == (("recall", "next"), ("recall_1", "next_1"))
assert heads_brain.recall.address == 0.01 and heads_brain.recall.temperature == 0.25
heads_brain.act(np.eye(12)[[3]], greedy=True)
heads_brain.act(np.eye(12)[[5]], greedy=True)
assert len(heads_brain.recall.attended_heads) == 2
```

Each head is a copy of the held read: a read port of its own (the regions `recall_h` and
`next_h`, wired into the association like the first) and an address map of its own, which
starts at zero. The heads compete for the slots: a slot
can be read in full once per moment, so the heads read in turn and each takes of every slot
at most the share the heads before it left. A head keeps the shape of its own attention where
the slots allow and gives what a taken slot cannot give to the slots it prefers next, with
its whole mass while enough is left; a head whose slots the heads before took whole reads
nothing. Over any number of heads the shares of a slot sum to at most one, so k heads read at
most k slots' worth of a bank and no more than the bank holds: with fewer slots than heads the
last heads read nothing. At birth, with every address map at zero, head 0 reads the
best-matching moment and head 1 the best of what head 0 left. Heads taught toward the same
slot divide it in their order: the head that reads first takes its share and a later head at
most the rest, and the later head's next lesson names the best of what it was left.

The address lesson after a teaching step reads the receivers' movement back through each
head's own synapses, so each head's map moves toward the records whose values would have
helped through that head, among the shares it reads with. Reward trains the maps only at
`recall_address_reward` above zero, with one eligibility block per head; in a life of rewards
alone at the founder 0 the maps stay at zero. One bank is written per moment, and the heads
read it before the settle and hold their reads through it. With several heads the recipe
learns the addresses (`recall_address=0.01`) at the Recall founder's
`recall_temperature=0.25`.

In the [held-heads benchmark](../benchmarks/attention/held_heads.py) each trial witnesses four
facts `role -> value` with fresh values, and one question asks for two of them in one settle;
some value pairs are never taught.

| Answer | Two heads | One head | Uniform random |
| --- | --- | --- | --- |
| two reporting slots, taught pairs | every pair, on four founders | 21 to 24% | 3% |
| two reporting slots, untaught pairs | 77 to 98% | | |
| one combined action, taught pairs | every pair | 59 to 76% | 10% |
| one combined action, untaught pairs | 98 to 99% | | |

The combined action goes to the food, or, when the predator stands at an odd position, to
the position five steps from it. On every trial each head attends most to a different fact
([receipt](../benchmarks/attention/results/held-heads.json)). This is component evidence for
reading several facts in one settle; a decision in which one fact matters only together with
another is not covered.

**A read that needs another read.** The address is fixed before the settle, so a read that
depends on what another read found takes a second moment: a "think" moment chains the reads,
the first read landing in the cortex and the second moment's address reading from there. In
two hops (`a -> b`, `b -> c`, ask `a`) two heads with a think moment answer the second hop at
0.98 to 0.99 ([sequence battery](../benchmarks/sequence/README.md), three development seeds).

Use several heads when one answer needs several witnessed facts at once, and compare them with
one head and with the facts asked one per moment (one head reads one fact per moment through
the working trace). Long lesson curricula drive the shared readout into saturation once the
answers are right, and founders can collapse onto one action: teach with
`learning_surprise=True` from the first lesson, or use `live`, whose arousal does it
([lessons only where the answer differs](teach.md#lessons-only-where-the-answer-differs)).

### When a read item happened (opt-in)

**`recall_when=True`.** A read delivers what its slots hold and what followed them; the
position term only chooses the slots. With the option every head's read also delivers when the
read items happened, so a question such as "was A told before B?" has something to compare. Each
head gets a region of its own (`recall_when`, `recall_1_when`, ...), driven at the read's
amplitude by the attention-weighted features of its slots' ages,

```text
when = sum_i p_i [log(1 + age_i) / log 9, exp(-age_i / 8)]
```

and with the anchor the same two features of each slot's place in the episode (zero for a slot
written before it began). The regions reach the association through synapses that start at
zero, so a newborn settles as one without the option, and lessons give them weight. The address
lesson names the slots to read by what they hold and does not read the movement back through the
when regions; the region says when the slots read happened.

**Keep the read on its items.** "Was A told before B?" needs the read at A to land on A's slot
and the read at B on B's. The position lesson, and less so the address lesson, take their target
from the slots whose contents the lesson's movement points to; a yes or no answer is no slot's
content, so the lessons pull the read off the items. Freeze the position term and sharpen the
softmax:

```python
when_sharp = Brain.compose(
    inputs=8, actions=3, modules=(16,), recall=True, seed=0,
    recall_when=True, recall_position_rate=0.0, recall_temperature=0.1,
)
assert when_sharp.recall.temperature == 0.1
```

With these settings (the [sequence battery](../benchmarks/sequence/README.md)'s `when_sharp`)
the read lands on the item's slot, the working trace carries A's report to B's moment, and
"before" answers 0.94 to 0.97 on fresh founders. "How long ago was X told?" (one of four age
buckets) answers 0.87 to 0.95, against 0.51 to 0.80 without `recall_when`.

The age features at ages no lesson reached enter the association through synapses taught at
short ages: beside the recipe for unseen lengths, a look back read at 24 to 60 holds at 0.99 on
five founders of six and falls to 0.93 on one.

### The learned value path (opt-in)

A held read reaches the motor region only through the association region, which learns which
answer each read deserves. A token taught as an answer is then produced from its read; a token
never taught as an answer is read as well as any and never produced, because no lesson ever
raised its action. `recall_gain` gives the read a path of its own to the motor region: one learned
scalar per read port of every head (`recall`, and `next` where it is on), on the identity that
`recall_tokens` declares. At every moment the memory adds to each token's motor neuron

```text
drive[motor_j] += sum over the ports of  g r[token_j],    r = amplitude * sum_i p_i V_i  (a next port: N_i)
```

`r` the read as the port holds it, held through the settle as the port's own drive is. Lessons on
some tokens teach the gains, and the gains hold for every token, so a token no lesson used drives
its own action.

```python
TOKENS, HEAR, ASK, NOISE = 6, 6, 7, 8
speaker = Brain.compose(
    inputs=9, actions=TOKENS, modules=(16,), seed=3, episodic=False, recall=True, recall_founder=True,
    recall_gain=1.0, recall_tokens=range(TOKENS),   # observation i and action i: one token
)
assert (speaker.recall.gains == 0.0).all()          # a newborn acts as one without the path
speaker.recall.gains = np.array([1.0, 0.0])         # as lessons would leave a copy-back task
for token in range(TOKENS):                          # no lesson used any of these tokens
    speaker.reset()
    speaker.act(np.eye(9)[[token]] + np.eye(9)[[HEAR]], greedy=True)  # a token is heard
    speaker.act(np.eye(9)[[NOISE]], greedy=True)                       # something else
    assert speaker.act(np.eye(9)[[HEAR]] + np.eye(9)[[ASK]], greedy=True)[0] == token
```

- **Its lesson.** After each teacher lesson, beside the address lesson, each gain takes the mean
  over the taught rows of the row's rate times the sum over the tokens of the port's read of the
  token times its motor neuron's movement between the lesson's two nudged phases: the contrast
  every synapse learns by, with the source held. A row's rate is `min(recall_gain, 5 S / E)`, `E` the
  energy of the row's reads over every port and `S` the number of motor slots (`Recall.GAIN_BOUND`,
  a constant of the memory, is the 5). A lesson nudges each of `S` motor slots at `beta / S`, so
  that `eta` means the same at any number of slots. Each slot then moves that much less, while `E`
  sums the reads of all of them. With `S` in the bound the gains of a brain of many motor slots
  rise about as fast as those of a brain of one, and the drive a row taught alone adds on the
  motor neurons is at most `5 S` times their movement. Where several slots read one coordinate
  as their token, `E` counts it once for each motor neuron that reads it. Above the bound the
  rate moves nothing, and without the bound a large rate collapses the read. A step that is not
  finite is refused whole; the report gives `gain_rows` and `gain_refused`.
- **The gains learn which port holds the answer.** Nothing assigns a port. On six fresh founders the
  next port's gain ends at 1.5 to 1.9 on a period of 8 and the recall port's near zero; on two hops
  the recall port's falls to -1.6 to -1.8 while the next port's rises to 3.3 to 3.5, which removes
  the echo of the cue's own token.
- **The address lesson is untouched.** The address and position maps step on the association's
  movement read back through the port synapses; nothing is read back through the gains.
- **Under reward.** Each sampled act keeps the step the lesson would take were the act's action the
  lesson's label, in one column per port of the read's eligibility (`reward_blocks`); the actor
  traces it and a unit of dopamine moves each gain by one such step. A sampled act's nudge carries
  the whole `beta` on every motor slot, so this step's rate is `min(recall_gain, 5 / E)` at any
  number of slots, each coordinate counted once. `learn` reports the whole read's step as
  `address_reward_step`.
- **A newborn is the founder.** The gains start at zero, so a newborn settles, acts and saves as one
  without the path: the motor drive gains exactly nothing. They are saved as the array `gains`,
  counted by `parameters()`, kept by `graft` and `grow`; `retune` refuses the setting. `grow` adds no
  recall memory with tokens.
- **Limit.** The drive is a term held through the settle, which is sound for a held read. A read
  revised by the live association inside the settle would have to carry it in the reciprocal force,
  or the settle leaves the descent of one energy; the two are not composed.

Read on six fresh founders beside [one composition for sequences](#one-composition-for-sequences), at
`recall_gain=1.0`, in the [sequence battery](../benchmarks/sequence/README.md) (1,500 lessons, 16 streams)
and the [grammar chamber](../benchmarks/grammar/README.md) (4,000 batches, the means of the founders, its
recipe in the place of the composition):

| Reading | Without the path | With the path |
| --- | --- | --- |
| Answers on tokens no lesson used: induction | 0.00 | 0.92 to 1.00 |
| a period of 8 | 0.00 | 0.93 to 0.97 |
| copying | 0.00 | 0.76 to 0.97 |
| two hops | 0.00 | 0.70 to 0.82 |
| n-back | 0.00 | 0.08 to 0.50 |
| look back | 0.00 | 0.00 |
| Look back, `first` and `second` at lengths no lesson reached | 0.98 to 1.00 | 0.98 to 1.00 |
| Copying unique tokens, closed loop | 1.00 | 0.99 to 1.00 |
| Copying repeated tokens, closed loop | 0.91 to 0.95 | 0.82 to 0.85 |
| Two hops, the second hop | 0.99 to 1.00 | 0.94 to 0.96 |
| Induction | 0.97 to 1.00 | 1.00 |
| N-back | 0.86 to 0.99 | 0.83 to 0.99 |
| Chamber: clauses | 0.70 | 0.75 |
| held-out combinations | 0.56 | 0.64 |
| agreement | 0.83 | 0.89 |
| the verb said at two distractors | 0.64 to 0.82 | 0.74 to 0.90 |
| Dyck sentences | 0.45 | 0.36 |
| paths | 0.30 | 0.21 |

- **The read stops being taught.** A surprise lesson teaches a row only where the answer is wrong, and
  the path answers early. On copying repeated tokens the read's lesson takes 406 rows against 971 on a
  development founder, and each moves the association a third as far or less. The read then falls at
  positions no lesson reached, and the answer follows it. On a path's hop the read's delivery falls the
  same way.
- **An action no lesson taught loses the vote.** On look back the read names the held token
  (0.46 to 0.98) and the answer is 0.00. Lessons on other actions push the association's drive on that
  action down, and the read is spread over the slots it holds, so the path's edge for the right token
  is smaller than the association's for the taught one.

Use it for a brain that has to say tokens no lesson used where the answer is what the read holds:
continuing, copying and inducing from what was heard. Leave it out of a brain that relies on repeated
tokens at lengths no lesson reached, on Dyck sentences or on chained facts.

Use it also where the answer repeats much of what was sensed over many motor slots, which the
regions are too narrow to carry. The read holds the moments before the present one, so a state
the answer repeats is sensed as a moment of its own before the answer is asked
([the error falls fast and then stays flat](teach.md#the-error-falls-fast-and-then-stays-flat)).

### The value path released once the read has formed (opt-in)

The learned gains answer for the read from the first lesson. A gain that answers early takes the
lessons the read itself needs: a surprise lesson teaches only rows that are wrong, so once the gain
says the answer the read is taught less, and a read that depends on a read (a second hop) never forms.
`recall_gain_after=n` holds the gains at zero through the memory's first `n` lessons: they drive
nothing and learn nothing, and the read is taught on every row it gets wrong. At the `n`-th lesson
every next port's gain starts at 10, a constant, and every recall port's at zero, and they learn at
`recall_gain` from there. The next port is the one that carries a successor, which is what a read
lands one slot before; a recall port's gain would say the token the read is addressed by.

```python
import cadence as cd

brain = cd.Brain.compose(
    20, 12, recall=True, recall_cortex_norm=True,
    recall_gain=1.0, recall_tokens=list(range(12)),
    recall_gain_after=1000,
)
```

`brain.recall.gain_lessons` counts the lessons the gains have seen, and a saved brain keeps it.

Declared on the indirect-object chamber with `recall_cortex_norm`, twelve fresh founders: never-taught
names are said at .97 to 1.00 on 7 lives of 12, every life whose circuit forms, and the taught second
hop reads .99 to 1.00 on 12 of 12. With the gains from birth the circuit forms on 1 or 2 lives of 6 and
the second hop reads .00 to .45 (development); with both ports released at 30 the second hop reads
.00 to .05. The five lives that miss fail at the read's selection, before the gains are released.

### Declared tokens

Where an observation coordinate and an action are the same token, declare it:
`recall_tokens[j]` is the observation coordinate of action `j` (`-1` for none). The declaration
adds no synapse. It tells the read's lessons which answers a slot can hold, and
[the learned value path](#the-learned-value-path-opt-in) (`recall_gain`) reads it.

- **Answers that are no token.** The read's lessons take their target from the slots'
  contents. With tokens declared, a lesson whose answer is an action without a token (`-1`: a
  yes or a no, a count) leaves the address and position maps as they are; the cortex learns
  from it as from any lesson. "Was A told before B?" needs the read to stay on the items asked
  about, and a yes or no lesson pulled it off them. Under
  [surprise lessons](teach.md#lessons-only-where-the-answer-differs) such a row is taught at every
  lesson, answered right or not: judged only where wrong, the lessons of a judgment between two
  classes carry one class at a time and never the comparison that separates them ("before"
  stays at chance after 4,500 lessons, against 0.97 at every row). Lessons at every row collapse
  the token answers of induction, copying and two hops (0.11 to 0.68 on development founders),
  so those stay judged by surprise. An action list without any token
  (`recall_tokens=[-1] * actions`) declares that no answer is a slot's content: no lesson moves
  the read and every row is taught.
- **The tokens must be in the recall values:** a brain without a code, or a learned code joined
  to an observation no wider than it. A fixed code is refused where the gains read them.

### Its own actions in the slots (opt-in)

The recall slots hold what the stream sensed. What the brain did is in the working trace only
through the margin its motor region settled at, and nothing of a sampled choice.
`recall_action=True` writes the executed command into every slot, one coordinate per motor
neuron (one-hot within each motor slot; zero for a moment `wait` senses):

- **Key and value.** The slot's key gains the command after the window's events, and its value
  holds the event and the command, so the next port carries what was done at the moment after.
  Each head's read port holds the command on regions of its own (`recall_action`,
  `next_action`, `recall_1_action`, ...), whose synapses into the association start at zero.
- **The maps read the command before.** The address and position maps read `[x, a_prev]`, the
  event and the command the stream executed at the moment before, so a lesson can teach a head
  to look for the slot where the brain did what it just did. The address's fixed part is zero on
  the command coordinates.
- **A newborn reads as one without it.** Every new synapse and map entry starts at zero: a
  newborn with the option settles, attends and acts as the same founder without it until
  learning gives them weight.

```python
mover = Brain.compose(inputs=4, actions=2, modules=(16,), seed=0, recall=True,
                      recall_action=True)
x = np.eye(4)[[0]]                                     # the same observation every moment
done = [int(mover.act(x, greedy=True)[0]) for _ in range(3)]
assert (mover.recall.values[0, -3:, 4:] == np.eye(2)[done]).all()  # what it did, slot by slot
assert (mover.recall.acted == np.eye(2)[done[-1:]]).all()        # the command of the moment before
```

For a brain that needs only its last command, the [efference copy](#efference-copy) is the
simpler mechanism. Use the slots when a read has to find the commands with their moments, by
content and position. In the [own-action benchmark](../benchmarks/attention/own_action.py),
under one repeated observation:

| Task | Commands in the slots | Founder recall | No recall | Uniform random | Efference copy |
| --- | --- | --- | --- | --- | --- |
| alternate its own last action | 1.00 | 0.78 | 0.47 | 0.48 | 1.00 |
| press every third moment | 0.97 | 0.65 | 0.36 | 0.46 | 1.00 |

Erasing the commands before every test moment brings the slots to 0.26 and 0.33
([receipt](../benchmarks/attention/results/own-action.json); the copy at
`efference_amplitude=3.0, efference_decay=0.5`).

The [episodic memory](#episodic-memory-what-happened-in-this-situation-before) keys its context
records on the issued commands: each decision's command joins the stream's temporal context at
the share `1 - memory_context`, so the option does not change the vote.

### Single-head learned-code attention (opt-in)

`attention=True` is the shortest supported path from learned meanings to contextual recall. It
combines the learned code and the recall memory:

```text
observation -> learned meaning code -> two-moment Recall lookup
                                          |
                                          v
                         held event and successor -> neural settle -> action
```

The learned code compresses the observation using experience. Recall joins the current and
previous code into an ordered query, compares it with stored two-moment keys and returns a
weighted event and successor. That read drives its own regions while the rest of the brain
settles. Turn it on explicitly:

```python
attention_brain = Brain.compose(
    inputs=12, actions=2, modules=(24,), learned_code=8, attention=True, seed=0,
)
assert attention_brain.attention
assert attention_brain.recall.window == 2
assert attention_brain.recall.next
assert attention_brain.describe()["layout"]["composition"]["attention"]
```

The preset supplies `recall=True`, `recall_window=2`, `recall_next=True`,
`recall_address=0.0`, `recall_recency=0.0` and `recall_temperature=0.1` where they are not
given. Other `recall_*` genes can be set beside it; the window must be at least two and the
successor read must stay on. Choose the learned-code width for the task: eight is the capacity
the small benchmark tests.

The address map is frozen (`recall_address=0.0`), so selection comes from similarity between
learned-code windows. The [position term](#position-how-long-ago-a-moment-happened) is built
and learns as everywhere, so after the first lesson the read also weighs each slot's age.
`attention` neither enables nor disables the associative store or `memory_choice=True`.

In the [contextual-choice benchmark](../benchmarks/attention/contextual_choice.py) every final
observation is the same literal ASK, and two stored episodes differ only in their earlier
context and successor. Four founders answer 32 of 32 queries; present-only and memory-off
controls answer 16 of 32, as does uniform random. Erasing the relevant record breaks the
answer; erasing the other leaves it intact.

The head selects once before the neural settle, and the equilibrium interprets the read; the
interpretation cannot revise the query while that settle forms. The benchmark establishes a
bounded contextual lookup. Compare it on the task with attention off, episodic memory alone and
uniform random. Several facts in one answer take [several heads](#several-heads-opt-in).

### The cortex at the event's weight (opt-in)

The read's address and position maps step on what they read: the event heard and the cortex of the
moment before, `z = [x, c, 1]`. A one-hot event has an energy of 1, and the cortex can hold twenty
times that while it changes little from one moment to the next. A lesson's step then lands mostly on
the cortex columns, and what it teaches at the answer applies at every moment, since every moment
shares most of that cortex. `recall_cortex_norm=True` gives every map the cortex at unit norm per
stream, so the event and the cortex weigh alike in the lesson and in the read. The keys, the values
and the settle are unchanged; the option keeps the memory off the device path.

On the [indirect-object chamber](../benchmarks/heads/README.md#the-cortex-at-the-events-weight-and-a-value-path-released-late)
("when Mary and John went out, John gave a drink to"), declared on twelve fresh founders, the read's
circuit forms on 7 lives of 12 with the option against 2 without it, and the taught second hop of a
read on a read holds on 12 of 12. It does not carry the crossing of a question with a context
([the crossing chamber](../benchmarks/attention/README.md#the-crossing-a-question-whose-fact-depends-on-the-context-crossingpy)),
and at 1,000 raw words the read falls ([the vocabulary chamber](../benchmarks/vocabulary/README.md)).

```python
import cadence as cd

brain = cd.Brain.compose(20, 12, recall=True, recall_cortex_norm=True)
```

### A slot's strength (opt-in)

A full memory drops its oldest slot, whatever that slot holds. With `recall_strength=True` every
slot keeps a depth, and a full bank gives up its weakest slot in place of its oldest: a moment
that came up again and again, one that came with a large surprise and one the reads keep
fetching outlive the moments beside them
([#336](https://github.com/muellerberndt/cadence/issues/336)). It is the law of
[a record's strength](#a-records-strength-opt-in) on the memory every new brain holds. It is off
unless you set it, and off a brain is the brain without it, to the bit. The read is unchanged:
the option decides which moments a full bank holds.

**A slot's depth** is one number, in `brain.recall.depth` per stream and slot, oldest first.

| What happens | Its depth |
| --- | --- |
| The slot is written | One telling, 1. In a brain composed with `surprise=True`, 1 plus the brain's surprise at the moment in tellings: the ratio of the most surprised neuron's residual to its tolerated size, less one ([surprise](life.md#surprise-and-the-focus-it-draws-opt-in)). A moment nine times the tolerated size is written at 9 |
| A later moment tells it again | Plus 1. A moment tells a slot again where their keys lie at cosine `recall_again` (.95) or above; where several slots hold the moment, the deepest gains the telling. The moment is a slot of its own all the same, so the bank keeps its order |
| A later moment's read attends it with weight `p` | `depth + p * max(1 - depth, 0)`: a read renews a slot that has faded, by its share of the read, and deepens none past one telling |
| A later moment is written | Times `1 - 1 / (8 * capacity)` below a depth of 8 (`brain.recall.kept`, a constant), the time scale of a record's depth; at or past it the depth stays whole |

A written moment acts on the depths: first the fade, then its read, then its telling. A read that
writes nothing (`stimulus`, `predict`, a lesson, imagination) and a refused attempt leave every
depth as it was.

**The drop.** A full bank gives up the slot of least depth among the slots older than its
protected newest half (`brain.recall.protected` slots, 64 of a new brain's 128), the oldest among
equals.

- A moment told once, without surprise and unread, is held for at least half the capacity. Past
  that half it leaves when it is the weakest slot there: at the capacity where the other slots are
  no stronger, as without the option, and sooner where they are.
- A moment told n times in a row is held for about `8 ln(n / 0.9)` capacities of other moments:
  6 for two tellings, 12 for four. Past 8 tellings it is kept. A kept slot leaves only
  where every slot outside the protected half is kept, and then the weakest kept one goes.
- A slot's age is its place in the order held. Within the protected half that is its time, as
  without the option. Past it a slot that outlived a younger one sits at its rank, and every term
  that reads an age reads the rank (the position table, the slope, the grid, the anchor, the
  relative read). An episode shorter than the protected half reads every place as without the
  option.

```python
import numpy as np
from cadence import Brain

def life(brain):
    rng = np.random.default_rng(0)
    fact = np.eye(12)[[0]] + np.eye(12)[[7]]         # a name (0) stated with a value (7)
    for _ in range(3):
        brain.act(fact, greedy=True)                 # told three times
    for _ in range(24):                              # three capacities of other moments
        brain.act(rng.standard_normal((1, 12)), greedy=True)
    return (brain.recall.keys[0] == fact[0]).all(axis=1)

deep = Brain.compose(inputs=12, actions=2, modules=(16,), seed=1, recall_capacity=8,
                     recall_strength=True)
held = life(deep)
assert held[:4].any() and deep.recall.protected == 4   # held, outside the newest half
assert deep.recall.depth[0, held].max() > 1.5          # deeper than a moment told once
plain = Brain.compose(inputs=12, actions=2, modules=(16,), seed=1, recall_capacity=8)
assert not life(plain).any()                           # without the option the oldest left first
```

**What it buys and what it costs.** The chamber
[`benchmarks/recall_strength`](../benchmarks/recall_strength/README.md) reads a new brain's bank
of 128 slots with and without the option. Without it no fact outlives one capacity of other
moments, however often it was told. With it a fact told twice is held about 6 capacities, four
times about 12 and sixteen times for good, and read right while held; one told at a large
surprise is kept at once; one asked for again and again by parts of its name stays. The price is
recent moments. Every read renews the slots it attends, so an older slot a read touched outlives
a younger one no read touched: in a life where no moment comes up again the bank holds 84 to 89
in a hundred of its last 128 moments, and a taught answer about a fact told once and never read
since falls from .93 to .33 right at a gap of 0.875 of the capacity. Within the protected half
the answers are those of the bank without the option.

**Several heads.** With `recall_heads` above 1, `p` is the sum of the heads' shares of that
slot. Each head takes only what earlier heads left, so a slot can be renewed or released at most
once per moment. Importance credits the same combined shares. The relative focus and the optional
match sense still follow the first head.

**Where it holds.** The law holds over single events:
`recall_window` above 1 (so `attention=True`), `recall_action` and `recall_when` are
refused beside it by name, and so is `Lives`. Its bank stays on the host. With
`learning_compiled_moment` its moments run in turn on the general path, and on a torch device
the solve runs there and the bank beside it on the host. `recall_again` retunes
in a life; `recall_strength` is a construction setting. A brain with the option saves checkpoint
format `cadence-brain/5` with the feature `recall_strength` in its record and each slot's depth
in `memories/recall/depth`, which 0.99.1 and earlier refuse by the format's name.

### A slot's importance (opt-in)

A slot's strength keeps what came again, what came with a surprise and what the reads keep
fetching. It cannot know that a fact told once will be needed: by the time the question comes, a
full bank has given the fact up. With `recall_importance=True` (beside `recall_strength=True`)
the memory learns which moments matter from what its reads were paid, and writes a new moment of
that kind deeper at once, so a full bank gives up what never paid first
([#391](https://github.com/muellerberndt/cadence/issues/391)). It is off unless you set it, and a
brain with it that is never paid writes every slot as `recall_strength` alone writes it. The read
is unchanged.

| What happens | What it does |
| --- | --- |
| A moment's read | Keeps its attention over the held slots' keys at unit length, one row per stream |
| An act that awaits its outcome (`step`, `live` sampling) | Marks the read it was chosen on; a greedy act marks none and gives a mark up |
| The act's outcome (`step(..., reward=)`, `live(..., reward=)`) | The memory's worth (`brain.recall.worth`, one number per key coordinate) gains the marked read times the outcome's salience: the absolute reward, or the `salience=` given. A pay and a hurt count alike; a zero outcome credits nothing |
| A moment is written | The worth first fades by `1 - 1 / (8 * capacity)`, the time scale of a slot's depth. The moment's key at unit length is scored against it, and the score joins the running mean and spread of the written moments' scores (`brain.recall.worth_stats`). The slot is written as many tellings deeper as the score stands above that mean in standard deviations, from 0 to 6 (`brain.recall.importance_most`, a constant) |

A slot written deeper is given up later by the strength law's drop, and fades as every depth
below 8 does: what was paid long ago makes way in its turn. The worth is learned per
brain, not per stream, and stays through `reset`.

```python
import numpy as np
from cadence import Brain

brain = Brain.compose(inputs=8, actions=2, modules=(8,), seed=1, recall_capacity=16,
                      recall_strength=True, recall_importance=True, recall_position_reward=0.0)
paid = np.eye(8)[[0]] + np.eye(8)[[5]]           # a fact of the kind that pays (cell 5)
brain.act(paid, greedy=True)
brain.step(np.eye(8)[[0]])                        # asked again by its name: an act on a read
brain.step(np.eye(8)[[2]], reward=np.array([1.0]))  # the answer paid
assert brain.recall.worth[5] > 0                  # the kind that paid is worth more
brain.act(np.eye(8)[[1]] + np.eye(8)[[5]], greedy=True)   # a new fact of that kind
assert brain.recall.depth[0, -1] > 1.0                    # written deeper than one telling
```

**What it buys.** The chamber
[`benchmarks/recall_strength/keep.py`](../benchmarks/recall_strength/keep.py) tells facts once in
three contexts at one strength: one whose facts are asked again by name and pay, one asked and
unpaid, and chatter. Which context pays turns with the founder. In a bank of 128 slots the paid
facts are answered past the bank's capacity, where the bank without the option and the strength
law alone have given them up, and the unpaid ones make way; when the context that pays changes
halfway through the life, the bank follows. The readings are in the chamber's
[README](../benchmarks/recall_strength/README.md).

**What it needs and where it holds.** It reads what the reads attend: credit goes to what the
read found. A brain whose read finds facts by their content credits their kind; the position
maps that learn from the reward (`recall_position_reward`) can teach a read that is paid to look
at a place instead, and then the place's moments are credited. A memory keyed on raw observations
credits their raw cells; keyed on a learned code (`learned_code=units`), it credits what the code
holds. A hurt credits a read as a pay does, so a memory whose read avoided harm is kept only where
that read was followed by an outcome. Importance requires [strength](#a-slots-strength-opt-in).
One or more heads read single events on the host, outside `Lives`. With several heads the
combined attention on each slot determines its credit.
`recall_importance` is a construction setting. A brain with the option saves the feature
`recall_importance` in its record and the worth in `memories/recall/worth` and
`memories/recall/worth_stats`.

### Consolidation: what the memory is used for often (opt-in)

The recall memory is a cache: it stores a moment at once and gives it back by its content, its
bank is finite, and every read costs work. What a brain uses often should become its synapses'
own, as a walk a body takes every day does, and leave the memory free for what is new
([#420](https://github.com/muellerberndt/cadence/issues/420)). A lesson does not do this by
itself: under `learning_surprise` it skips every row the brain's act answers as shown, and the act
reads the memory, so a row the memory answers teaches the cortex nothing however often it is used.
With `recall_consolidation=rate` (beside `recall_importance`) an act that keeps paying because of
the memory's read is taught to the cortex, one small lesson at each payment after the first. It is
off at 0, and off a brain is the brain with importance alone, to the bit.

#### Multi-head consolidation

The combination below needs 0.109.0 or later; 0.108.1 and earlier reject several heads with
strength.

```python
import numpy as np
from cadence import Brain

reader = Brain.compose(
    inputs=8, actions=2, modules=(16,), seed=1,
    recall_heads=2, recall_strength=True, recall_importance=True,
    recall_consolidation=0.25,
)
observations = np.eye(8)
choice = reader.step(observations[[0]])
reward = np.array([0.25, 1.0])[choice]
reader.step(observations[[1]], reward=reward)
assert len(reader.recall.attended_heads) == 2
assert reader.last_learning["consolidation_taught"] == 0.0
```

Here either action pays, with a larger reward for action 1. Strength helps a slot survive
repeated use. Importance credits the records that contributed
to an outcome. Consolidation compares the chosen action with what the brain would do if
**all** heads were silent. The first payment can enter the journal. A later payment for
the same observation and action can teach one lesson, even when several heads contributed.
The longer example below shows how to check that learning occurred.

Use the default single-event keys or add `learned_code` on its own. Leave `attention=True`
off because its [windowed keys](#single-head-learned-code-attention-opt-in) require at least
two events. The separate settings `consolidation` and [`actor_consolidation`](reward.md#consolidation-opt-in)
control the associative store and actor respectively.

#### When a payment teaches the cortex

| What happens | What it does |
| --- | --- |
| An outcome pays a sampled act (a reward above zero) | The act is judged against what the brain does on the same moment without the recall memory's read: the settle of the act's own drive with the read at zero (`brain.recall.silenced(drive)`), the senses, the working trace, the heard history and the copy of the last command as the act had them. The read's **need** is how much more often the brain gives the paid act with the read than without it: the probability its policy gave the act, less the probability it gives the act there, at the act's temperature, never below zero. With several motor slots each slot is judged on its own choice, and the need is the most any slot rises ([over several motor slots](#consolidation-over-several-motor-slots)) |
| The read's worth | The read is paid its need's share of what importance pays it |
| The need is below a twentieth | The brain gives the act without the read. The slots the read attended give up their depth by their share of the read (`depth * (1 - p)`), so a full bank lets them go first |
| The need is a twentieth or more | The act joins the brain's journal of paid acts: one row per moment, with the act and how often it paid there (`brain.paid_moments`, `brain.paid_actions`, `brain.paid_counts`) and the recall memory's key of the moment (`brain.paid_keys`, the brain's code of its senses, `brain.observation_code`). A moment pays a row again where its key lies at the memory's `again` (cosine .95) or above to the row's, as the memory reads a moment told again |
| The need is a twentieth or more, and the act paid on that moment before | The cortex takes one lesson of the act on that moment without the read, at `rate` times a lesson's step times the need. With several motor slots "the act" is its choices in the slots the read decided, and the lesson leaves the others open. With `learning_rehearsal` a replay of earlier lessons' rows follows, so what was taught stays |
| An outcome of zero or a hurt | Nothing is consolidated |

An act that paid once moves nothing: a fact used once stays in the memory alone and costs the
cortex nothing. An act that pays again and again is taught a little each time, less as the cortex
comes to give it, until the brain gives it without the read. From then on its uses release the
read's slots.

The judge is the brain as it lives the moment. A brain's answer rests on more than the
observation: the heard history holds the moment before and the working trace what the brain was
thinking. The lesson is therefore given on the act's own moment, with only the recall memory's
read taken out. If the episodic memory voted in the choice, its vote at issue time enters both
comparisons. A brain that draws its acts gives an act only as often as its policy does, so the
need is read from the policy at the temperature the act was drawn at, and the lessons go on, each
smaller, until the brain gives the act as often without the read as with it. A calm act under
`live` is the brain's best guess: its need is one where the best guess without the read is another
act, and zero where it is the act.

<a id="consolidation-over-several-motor-slots"></a>
**Over several motor slots.** A brain composed with `slots=` draws each slot's choice apart, so
the share of a whole act is the product of its slots' shares: on a body of four slots of 27 choices
an act comes about once in two million draws, and the read could never raise it by a twentieth.
Each slot is therefore judged on its own: its rise is how much more often the brain gives the
slot's choice with the read than without it, and the need is the most any slot rises, so a read that
decides one slot is needed for the act (for a calm act this is the one or zero above). The read
decided the slots that rise a twentieth or more. An act paid before is one with the same choices in
those slots, and the lesson teaches those slots and leaves the others open
([`OPEN`](teach.md#a-slot-the-lesson-leaves-open)), so the choices the brain drew at random in the slots the read did not decide
are not taught. With one slot all of this is the act's need as above.

```python
import numpy as np
from cadence import Brain

NAME, VALUES = 12, 4
brain = Brain.compose(inputs=NAME + VALUES, actions=VALUES, modules=(8,), seed=1,
                      episodic=False, recall_capacity=16, recall_strength=True,
                      recall_importance=True, recall_position_reward=0.0,
                      actor_eta=0.0, actor_eta_bias=0.0)   # no reward step: the lessons teach
rng = np.random.default_rng(0)

def telling():                                           # a name of three cells and a value
    x = np.zeros((1, NAME + VALUES))
    x[0, rng.choice(NAME, 3, replace=False)] = 1.0
    x[0, NAME + rng.integers(VALUES)] = 1.0
    return x

def asking(x):                                           # the name alone
    return np.concatenate([x[:, :NAME], np.zeros((1, VALUES))], axis=1)

for _ in range(120):                                     # taught to answer a name from its read
    x = telling()
    brain.act(x, greedy=True)
    brain.lesson(asking(x), [int(np.argmax(x[0, NAME:]))])
    brain.act(asking(x), greedy=True)

brain.retune(recall_consolidation=2.0, temperature=0.05)
fact = telling()
question = asking(fact)
value = (int(brain.predict(question)[0]) + 1) % VALUES   # a value the cortex alone does not give
fact[0, NAME:] = np.eye(VALUES)[value]
owed, lessons = None, []
for _ in range(40):                                      # told and asked again and again
    brain.step(fact, reward=owed)                        # the outcome of the answer before
    if owed is not None and owed[0] and brain.last_learning["consolidation_needed"] >= 0.05:
        lessons.append(brain.last_learning["consolidation_taught"])
    brain.step(telling())                                # another moment between
    owed = np.array([float(int(brain.step(question)[0]) == value)])
assert lessons[0] == 0.0 and all(lessons[1:])            # the first paid use teaches nothing
assert brain.paid_counts.tolist() == [len(lessons)]      # the journal: one row, its payments
```

**What it buys.** The chamber
[`benchmarks/recall_strength/hierarchy.py`](../benchmarks/recall_strength/hierarchy.py) tells a
set of facts again and again through the first half of a life, among facts told once, and then
only asks for them. It reads, long after their last telling has left the bank, how often the
acting brain answers them, how often it does with the read cut, and the cortex alone; a fact used
once as the control; the taught skill of answering from the read; and the lessons given. A
lookup table of the facts told answers none of them by then.

On the twelve founders of the declared gate, with `recall_consolidation=2.0, recall_match=0.75`
and `learning_rehearsal=1.0`, every bar holds
([the protocol and its outcome](../benchmarks/recall_strength/PROTOCOL.md#outcome)):

| Reading, the mean of twelve founders (their range) | With consolidation | Without |
| --- | --- | --- |
| Known facts asked 31 capacities or more after their last telling, the acting brain | .75 (.59 to .89) | .31 (.20 to .41) |
| The same, the share of its acts with the read cut | .75 (.59 to .89) | .13 (.11 to .18) |
| A fact used once, asked again, with the read cut | .13 (.08 to .16) | .13 (.11 to .17) |
| Facts told once and asked 4 to 40 moments later (the taught skill) | .84 (.68 to .97) | .82 (.58 to .95) |
| Names of a rule no life told, the cortex alone ([`shared.py`](../benchmarks/recall_strength/shared.py)) | .97 (.88 to 1.00) | .11 (.02 to .23) |

A life takes about 760 consolidation lessons with as many replays and three times the seconds of
the life without them. Without the rehearsal replay the facts told once fall to .63 (.25 to .82).
A chance answer is right one time in eight.

**What it needs and where it holds.** The brain must answer from its read: an act the read does
not make more likely has no need and moves nothing. The acting brain gives what its cortex has
come to hold only where the read does not answer in its place, so beside consolidation the memory
is read as a cache ([`recall_match`](#a-caches-read-opt-in)). The journal holds one row per moment, keyed as the
memory keys it, on the brain's code of its senses (the observations themselves for a brain without a
code): a moment whose key lies at cosine .95 or above to a row's (`again`) pays that row again, so
senses that never repeat bit for bit still count what pays again, and with a code two moments that
mean alike count as one; at most `recall_capacity` rows, and the row paid least
recently leaves; an act that pays again after its row left begins anew. The lesson is judged and given on the moment
without the recall memory's read alone: the associative store's read and every carried trace stay
in it. `predict`, which reads no memory and no trace, is another reading and can differ from it.
When a sampled action pays and the comparison settles, `brain.last_learning` includes
consolidation counters. Otherwise those keys are absent. `"consolidation_paid"` counts the paid rows,
`"..._needed"` sums their need, and `"..._taught"` and `"..._rehearsed"` count the rows taught and
replayed. In a batch, the lesson rate uses the mean need of the rows taught.
`recall_consolidation` requires `recall_importance` and can be retuned during a life.

### Consolidation at rest (opt-in)

Under `live` a calm brain answers and learns nothing, and consolidation at the moment of use
teaches on a sampled act alone. What a calm brain's memory is used for every day would stay in
the memory for good. `brain.rest()` therefore teaches the journal's acts to the cortex while the
life pauses, as sleep replays the day
([#420](https://github.com/muellerberndt/cadence/issues/420), the night of
[#419](https://github.com/muellerberndt/cadence/issues/419)).

| What happens | What it does |
| --- | --- |
| A calm act under `live` is paid | It joins the journal as a paid sampled act the brain needed its read for does. A row holds the observation, the act, how often it paid (`brain.paid_counts`), the drive of its latest paid moment without the recall memory's read (`brain.paid_drives`), how the act was drawn (`brain.paid_heats`: its temperature, zero for a calm act) and how often the brain gave it there (`brain.paid_shares`: one for a calm act; with several motor slots one share a slot, shaped as `brain.paid_actions`). Another paid act on the same moment begins its row anew |
| `brain.rest()` | Every row is judged on its kept drive, as a paid outcome is judged: its need is how much more often the brain gave the act at its paid moment than it gives it there without the read, with several motor slots the most any slot rises |
| The need is below a twentieth | The act has moved: its row leaves. Where the brain follows one stream, the slots a read of the observation attends give up their depth by their share, as a paid read that was not needed releases them |
| The need is a twentieth or more, and the act paid more than once | One consolidation lesson on that drive at `recall_consolidation` times a lesson's step times the need, in the motor slots that rise a twentieth or more, followed by its rehearsal replay as at the moment of use |
| The act paid once | Nothing: a first paid use teaches nothing, and the row stays |

`lessons=n` bounds the lessons of one rest. The rows take them by how often their act paid times
its need, the most first. A rest writes no moment. It can teach the synapses, remove a journal
row and lower the depth of its recall slots. `rest()` is refused while a sampled action awaits its
outcome.
`step(..., rest=True)` and `live(..., rest=True)` rest inside a moment, after the preceding
action's outcome is taken and before the moment's act; a count there is `lessons`. The report is
returned by `rest()` and kept as `brain.last_rest`: the rows held (`rest_acts`), those the brain
needs its read for (`rest_needed`), the lessons taught and the rows rehearsed (`rest_taught`,
`rest_rehearsed`) and the rows that left (`rest_moved`).

```python
brain.act(telling(), greedy=True)                        # no sampled action awaits an outcome
report = brain.rest()                                    # the brain above, at rest
assert report["rest_acts"] == 1.0                        # the journal's one row
assert report["rest_taught"] == report["rest_needed"]    # taught where the read is needed
```

**What it buys.** In the consolidation chamber lived through `live`, with reward only, the cortex
alone answers the known facts at .66 with a rest every 500 moments, against .36 with
consolidation at the moment of use alone and .12 without consolidation; the acting brain at .53,
.40 and .31. The mean of twelve founders, with no bar
([the outcome](../benchmarks/recall_strength/PROTOCOL.md#outcome)). With nights the facts told
once fall by more than .05 on three of the twelve.

**What it needs and where it holds.** It needs `recall_consolidation` above 0 and holds where
that holds. A rest judges and teaches on each paid moment without the recall memory's read, as
consolidation at the moment of use does. The journal keeps one drive row of the brain's neurons
per paid observation, the latest. A rest releases depth from a single stream's bank using the
same observation encoding as recall. If a learned code cannot settle for that read, the moved
rows still leave the journal and `release_refused` records that the slots kept their depth. With
several streams a moved row leaves and the slots keep their depth. A saved brain keeps its
journal (`rest/moments`, `rest/keys`, `rest/actions`, `rest/counts`, `rest/drives`, `rest/heats`
and `rest/shares`, with `rest/votes` for episodic votes, counted under `rest_acts` in its record),
and names the feature `paid_keys`, which 0.108.1 and earlier refuse by name. `grow` begins the
grown brain with an empty journal. Moments of no length (a blank moment) are one moment to the
journal. Where the learned code's settle of a paid moment's key is refused, the payment joins no
row.

### A cache's read (opt-in)

A read takes its whole mass from the slots held, whatever the moment brings. A moment the memory
holds nothing of reads the nearest slot at full strength, and a question asked before reads its
own earlier asking, which returns the question. For a memory of single moments in a sequence both
are what the read is for. For a memory that serves as a cache of what was told they are noise on
the ports, and a brain whose cortex holds the answer gives the read's answer in its place
([#420](https://github.com/muellerberndt/cadence/issues/420)).

`recall_match=m` (0 to 1; 0 is off), beside `recall_strength=True`, makes the read a cache's. A
read takes only from the slots whose key is alike the moment's at the cosine `m` or more and
below `recall_again` (.95). The slots at `recall_again` or more are the moment told again, the
strength law's own reading of one telling repeated: they hold what the moment brings itself.

The attention sums to one over the slots that are left. A moment with none reads silence on
every port, and the brain acts on what it holds without the read, which is what
[consolidation](#consolidation-what-the-memory-is-used-for-often-opt-in) teaches it. The address
lesson, the position lesson and the reward's step read the same slots, so a moment with none moves
no map. The write is unchanged: every moment is a slot.

```python
import numpy as np
from cadence import Brain

brain = Brain.compose(inputs=12, actions=4, modules=(16,), seed=0, recall_capacity=8,
                      recall_strength=True, recall_match=0.75)
fact = np.eye(12)[[0]] + np.eye(12)[[1]] + np.eye(12)[[2]] + np.eye(12)[[8]]   # a name, a value
question = fact - np.eye(12)[[8]]                                              # the name alone
brain.act(fact, greedy=True)
brain.act(question, greedy=True)                       # asked once: the asking is a slot too
port = brain.recall.recall_neurons
read = brain.stimulus(question)[0, port]               # asked again
assert read[8] == brain.recall.amplitude               # the telling, whole: not its own asking
other = np.eye(12)[[0]] + np.eye(12)[[6]] + np.eye(12)[[7]]
assert not brain.stimulus(other)[0, port].any()        # a name the memory holds nothing of
```

**What it needs and where it holds.** It needs `recall_strength`, holds where that holds and
retunes in a life; `m` lies below `recall_again`. The match is the cosine of the keys as written,
so `m` is chosen for the keys: a question that is a part of what was told is alike it at the
square root of that part's share (.87 for six cells of eight). A memory read for what followed a
moment like the present one (a sequence, the `next` port) keeps it off: that read is the slot the
moment tells again. A brain with the setting saves the feature `recall_cache` in its record.

[The consolidation chamber](../benchmarks/recall_strength/README.md#consolidation-what-the-memory-is-used-for-often)
reads the same life with the founder's read (`consolidation, the founder's read`): there the
acting brain gives the read's answer where its cortex holds the right one. It answers the known
facts at .22 where its cortex alone answers .78, against .78 and .89 with the cache's read, six
founders.

### The read's match as a sense (opt-in)

A read takes its whole mass from the slots held whatever the moment brings, so the ports cannot
say whether the memory holds the moment or the read fell on the nearest thing. With
`recall_sense=n` (beside `recall_strength=True`) the memory reads that itself and holds it on a
region of `n` neurons, `recall_sense`, which a region that watches the brain's own thinking can
read ([#419](https://github.com/muellerberndt/cadence/issues/419)). It belongs to System 2, which is
experimental: the setting may change in a later release
([observers](life.md#add-optional-observers)).

| What happens | What it does |
| --- | --- |
| A moment's read | Its match is the cosine of the moment's key to each held slot's key, never below zero, weighed by the read's attention: one number per stream from 0 to 1 (`brain.recall.matched`), 0 for a stream that holds no slot |
| The drive | The region holds the match as a thermometer: neuron `j` holds `recall_amplitude * clip(n * match - j, 0, 1)`, so a higher match lights more neurons and a threshold on the match is one synapse's weight |
| Who reads it | The observer regions where the brain has them (`observers=`), the association otherwise, through synapses that start at zero: a newborn with the sense settles as one without it, and lessons and rewards give the sense its weight |

Nothing else of the read changes: the ports, the write and the lessons are as without it.

```python
import numpy as np
from cadence import Brain

brain = Brain.compose(inputs=8, actions=2, modules=(8,), observers=(4,), seed=1,
                      recall_capacity=16, recall_strength=True, recall_sense=4)
brain.act(np.eye(8)[[0]] + np.eye(8)[[5]], greedy=True)             # a fact of two cells
region = brain.connectome.populations["recall_sense"]
held = brain.stimulus(np.eye(8)[[0]])[0, region]                    # asked by one of them
assert 0.6 < brain.recall.matched[0] < 0.8 and held[0] == 3.0 and held[3] == 0.0
unknown = brain.stimulus(np.eye(8)[[3]])[0, region]                 # a cell no moment held
assert brain.recall.matched[0] == 0.0 and not unknown.any()
```

**What it buys.** In [the System 2 chamber](../benchmarks/system2/README.md) a brain may pass a
question for half pay. An observer region that reads the sense and returns to a second motor slot
alone comes to pass the questions the memory has given up: the answers it takes are right at .89
to .94 where all the offered answers are right at .34 to .91, and it reaches .76 of an oracle's
gain against .31 for the same slot on System 1 alone, the mean of the twelve founders of the
declared gate. With the sense of another question less than half of the
gain is left on eleven founders, and none in the mean. Two of the gate's six bars do
not hold. On the same answers, a fixed threshold given the match earns .684 per question,
against the observer's .686 ([the protocol and its outcome](../benchmarks/system2/PROTOCOL.md#outcome)).
The chamber builds the one-way return by setting and freezing the relevant synapses after
composition.

**What it needs and where it holds.** The sense requires [strength](#a-slots-strength-opt-in)
and reads single events on the host. With several heads it reports the first head's match.
Choose it at construction. A brain with it saves the feature `recall_sense` in its record.

### Recall cost

The two regions add one neuron per value coordinate each: `compose(250, 2)` grows from 380 to
880 neurons and from 20,352 to 52,352 synapses. `recall_action` adds one neuron per motor
neuron to every read port region, their synapses into the association, and as many rows to the
address and position maps and columns to the address. Each further head adds its two regions, their projections and one more address map.
The address map is `code` by `address_width` plus the association width by `address_width`;
with compose's 64 association neurons it is 0.66 MB at 256 inputs, 1,322 MB at 12,824 inputs
on the uncoded observation and 8.9 MB with `code=1024`. One stream's slots hold `capacity`
keys, values and nexts, 0.79 MB at 256 inputs and a new brain's 128 slots, in arrays of up to twice the capacity: a write adds a
slot in the room behind the others and moves them when the room runs out. A new brain's position, anchored, relative, slope and
grid maps add 39,483 numbers at 256 inputs beside the address map's 82,176, 0.32 MB against 0.66. The map is learned: a
reset keeps it, `parameters()` counts it and a checkpoint saves it. The keys are the observation
code, so changing the code makes the stored keys inconsistent with new addresses.

### In a custom anatomy

`Brain(connectome, recall=True, ...)` needs a `recall` and a `next` region (or `recall` alone
with `recall_next=False`), each with one neuron per value coordinate,
`Genome.observation_width(inputs, code)`, and with `recall_heads=k` the regions `recall_h`
and `next_h` for h from 1 to k - 1 (`Recall.ports(k)` names them). With `recall_action` each of
those regions has a `<region>_action` region of one neuron per motor neuron
(`Recall.action_ports(k)`). Without `recall=True` populations of those names are
ordinary ones. `tests/test_recall_memory.py` checks that the library with `recall_position=0`
reproduces the reference memory `benchmarks/binding/index_read.py` moment for moment. To check
that the memory does the work, erase a copy's slots with `brain.recall.reset(batch)` before the
query ([ablation](#check-that-a-memory-does-the-work)).

### Recall limits

- The address is fixed before the settle, so a second recall takes a second moment.
- Chained recall, where the address depends on a recalled token and the question together,
  reaches the linear map only through conjunctions held in the cortex of the moment before.
- The slots are a record within one stream. Nothing consolidates across streams except
  through the plastic synapses that read them.
- With `recall_action` the commands reach the answer through synapses that start at zero; under
  reward alone the address and position maps do not learn (`recall_address_reward` 0), so only
  the values' commands are read.
- The position term is learned. Its preferences are as general as the lessons that shaped them:
  a brain taught only on stories of one length can learn "about twenty moments back" where
  "the oldest record" was meant. Vary the lengths when order matters. Ages are counted in
  moments of the stream, so a term learned at one moment rate does not transfer to another.

The benchmark-only [direct-route attention candidate](../benchmarks/attention/DIRECT_ROUTE.md)
addresses the first limit: a live route reads the learned meaning, and a locally learned map
turns it into a new query inside the same equilibrium. It is no `Brain.compose` option.

## Working trace

After each moment the trace copies the settled activity of the association region (the last
entry of `modules`) into the `prefrontal` region. The next settle holds those neurons at
`working_memory_amplitude` times the copy, and the association region reads them through
plastic synapses that start quiet, so a newborn answers mostly from the present. The copy is
fixed; learning strengthens the synapses where the carried interpretation predicts the
outcome.

```python
import numpy as np
from cadence import Brain

brain = Brain.compose(inputs=3, actions=2, seed=0)        # the trace is on by default
brain.act(np.array([[1.0, 0.0, 0.0]]), greedy=True)       # a cue
carried = brain.working_memory.trace.copy()               # the settled association activity
drive = brain.stimulus(np.array([[0.0, 0.0, 1.0]]))       # the next moment's drive
prefrontal = brain.connectome.populations["prefrontal"]
assert np.allclose(drive[0, prefrontal], 3.0 * carried[0])  # held at the amplitude
brain.reset()                                             # a new stream starts without it
assert not brain.working_memory.trace.any()
```

| Setting | Founder | Changed by | Raise it when | Lower it when |
| --- | --- | --- | --- | --- |
| `working_memory_amplitude` | 3.0 | `retune` | the copy should weigh more in the settle and in learning | the carried context should fade (0 silences it); beside a recall memory at `teaching="deep"`, 0.3 ([the amplitude beside a read](#the-amplitude-beside-a-read)) |
| `working_memory_decay` | 0.0, in [0, 1) | `retune` | the context changes slowly and should be averaged over moments | 0 carries the last interpretation only |
| `scales["trace"]` | 1.2 | construction (`compose` argument) | the past must matter from the first moment, before learning | the brain repeats itself and ignores what it sees |
| `modules` | `(64,)` | construction | more items or distractors: `modules=(128,)` | a narrow last module such as `(48, 24)` carries little |

`Brain(connectome, ...)` has a trace when the connectome has a `prefrontal` region.
`done=True` clears a stream's trace, so mark episodes only where the world restarts, and
teach with `learning_surprise=True` so lessons touch only the moments answered wrongly
([learning](teach.md#lessons-only-where-the-answer-differs)). The synapses that read the
trace learn only where the outcome or the lesson depends on something the brain saw earlier,
so the task has to make the past matter; distinct cues, such as one marking new information
and one marking noise, help. The trace costs 64 neurons and 4,096 synapses at the founder. Two
pasts that settled alike are one context to it, and a distractor that looks like evidence can
overwrite the context of a small brain.

What it serves, from [`tests/test_context_defaults.py`](../tests/test_context_defaults.py):

- **A cue carried across a short delay to its reward.** The founder trace does it (0.96 to 1.00
  in the delayed-response test).
- **Answers from the present alone.** The actor has to learn the trace away (a continuing
  contextual bandit with `actor_gamma=0.0, actor_lam=0.0` reads mean 0.60 against chance 0.25).
  `working_memory_amplitude=0.0` is the control.
- **One cue held and replaced by a later one over a delay.** The working trace alone does not
  serve it: a loop strong enough to hold a cue resists the next write
  ([recall benchmark](../benchmarks/recall/README.md)).

### The amplitude beside a read

The founder's 3.0 is the amplitude at which the trace alone carries a cue across a delay. Beside
a recall memory at `teaching="deep"` the read carries the cue, and at 3.0 the taught brain answers
through the trace: on the [grammar chamber](../benchmarks/grammar/README.md#state-across-moments),
emptying the trace before every act takes clauses from 0.96 to 0.38. It also falls with width. A
tenth of the amplitude removes both, on the synapses as they stand. Twenty-four lives on
development founders, widths three lives each at whole steps with the read map at .01:

| Width, amplitude | Clauses | Held-out | Roles | Brackets | Paths | Three hops |
| --- | --- | --- | --- | --- | --- | --- |
| 64, 3.0 | .95 | .90 | .87 | .72 | .88 | .18 |
| 64, 0.3 | .98 | .95 | .95 | .87 | .96 | .46 |
| 128, 3.0 | .92 | .88 | .82 | .42 | .54 | .06 |
| 128, 0.3 | .98 | .96 | .98 | .89 | .97 | .16 |
| 256, 3.0 | .62 | .58 | .41 | .15 | .25 | .00 |
| 256, 0.3 | .97 | .96 | .95 | .95 | .94 | .31 |

The optimum is broad: 0.1 reads .99 .95 .93 .86 .96 .44 and 1.0 reads .95 .89 .93 .75 .96 .33 at
64. The contextual bandit passes on 30 lives of 30 against 26, and the bandit on 26 against 18. It
costs "before" (0.82 to 0.875 on six founders against 0.84 to 0.93, bar 0.90), copying repeated
tokens (about 0.91 against 0.95) and n-back on one founder of six (0.886 against 0.974). With no
recall memory the trace has to hold the cue itself: a delayed response at 0.75 passes on 0 lives of
3, so the founder keeps 3.0. A
[learned gain](#how-strongly-a-carried-region-is-heard) finds the strength per task instead.

## Efference copy

A positive `efference_amplitude` at construction adds an `efference` region of one neuron per
motor neuron, holding `c <- d c + (1 - d) onehot(action)` for the command each stream issued
(`d = efference_decay`), read through a plastic projection of fixed initial scale 12.0. The
working trace carries the executed action only through the margin the motor competition
left, and nothing of a sampled choice; the copy holds the command itself.

```python
brain = Brain.compose(inputs=3, actions=2, seed=0, efference_amplitude=1.0)  # opt-in
action = brain.act(np.array([[0.0, 1.0, 0.0]]))           # a sampled act issues a command
copy = brain.efference.trace                              # fading one-hot, decay 0.2
assert np.isclose(copy[0, action[0]], 0.8)
```

`efference_amplitude` (0.0) adds the region only at construction; `retune` changes it
afterwards and refuses it on a brain built without the copy. `efference_decay` (0.2, in
[0, 1)) can be retuned. The copy costs one neuron per action and as many synapses into each
association neuron.

Use it to alternate or sequence the brain's own actions under identical input: in the
[rhythm chamber](../benchmarks/rhythm/README.md) (`modules=(32,)`, `episodic=False`,
`working_memory_decay=0.1, scales={"trace": 12.0}`, the copy at `efference_amplitude=3.0,
efference_decay=0.0`) alternation reads 0.97 and 0.93 against 0.50 and 0.40 with the trace
alone and 0.50 for uniform random. Leave it off for delayed credit: in the
[key-door chamber](../benchmarks/keydoor/README.md) a copy at amplitude 0.3 feeds less at every
delay, and at 3.0 the creature does not feed. Taught on its own path, a brain with the copy learns
more slowly at first: on the [cart-pole chamber's ablation](../benchmarks/coaching/README.md#which-opt-ins-a-coached-brain-needs)
its first round balanced 23, 4 and 0 starts of 32 against 32, 13 and 21 without the copy, and both
balanced 32 of 32 by the third. On a default brain with the copy (the chamber's `coach+efference`
arm) one founder of three stays at 0 of 32 through four rounds.

## Heard history

<a id="hear-the-past-at-several-timescales"></a>

The heard history keeps the observations themselves, where the trace keeps what the brain
made of them. `history_decays` adds a `history` region of one block of sensory width per
decay. After each act and each moment `wait` senses, the block of decay `d` moves
`h <- d h + (1 - d) x`, `x` the values the sensory neurons were driven with, so at a decision
it holds the past and the sensory drive the present. A plastic projection reads it. Add it
when the same observation needs different answers after different earlier observations.

```python
brain = Brain.compose(inputs=3, actions=2, seed=0, arousal=True, history_decays=(0.2, 0.8))
brain.live(np.array([[1.0, 0.0, 0.0]]))                   # a cue
brain.live(np.array([[0.0, 0.0, 1.0]]), reward=[0.0])     # the cue is gone
trace = brain.history.trace                               # two blocks of three heard values
assert trace.shape == (1, 6) and trace[0, 3] > 0          # the slow block holds the cue
```

`history_decays` (each in [0, 1); `()` at the founders, `(0.0,)` in [a new brain with the
memory](#what-recalltrue-gives-a-new-brain): one block that holds the moment before, heard as it was;
`history_decays=()` removes it) is a construction setting and the projection's initial
magnitude 1.2 a constant; `history_amplitude` (3.0) can be retuned. On a coded vector brain the
blocks hold the code. Three decays at 256 inputs and four actions add 768 neurons and 49,152
synapses to a founder of 20,992 synapses.

## Held message

The recall memory keeps one slot per moment, and the brain looks each one up. `message=units` adds
a region that holds the whole episode at once, so the brain can answer from what it holds. It is
opt-in: without it a brain is built and settles as the founder does, to the bit.

- **What is written.** After each moment the brain hears, the moment is given a fixed sparse code
  of `units` units (the `message_winners` units that read most of the moment's active inputs are
  set to one), and the code joins one of `message_phases` blocks of the region: block `t mod
  phases` for the `t`-th moment of the episode. The units stay on until the episode ends. The
  write is fixed, as the working trace's is, and holds no learned parameter.
- **What is read.** The association reads the region through plastic synapses at
  `message_amplitude` times what it holds, so what the brain makes of its message is learned, and
  [a learned gain](#how-strongly-a-carried-region-is-heard) per block sets how loudly.
- **When it ends.** `reset()` and the end of an episode (`done`) empty a stream's message. With
  `message_boundary=channel` a heard moment with that channel on is a boundary the brain can see:
  the message is emptied and that moment begins it again, or with `message_boundary_holds=True`
  the message keeps what it heard before the boundary and nothing from the boundary on joins.

```python
speaker = Brain.compose(inputs=6, actions=3, modules=(16,), seed=0, message=12, message_winners=2)
for moment in np.eye(6)[[0, 3, 5]]:
    speaker.act(moment[None], greedy=True)                # each moment joins its block
held = speaker.message.state                              # four blocks of twelve units
assert held.shape == (1, 48) and held.sum() == 6 and speaker.message.told.tolist() == [3]
drive = speaker.stimulus(np.eye(6)[[1]])
region = speaker.connectome.populations["message"]
assert np.allclose(drive[0, region], 1.5 * held[0])       # held at the amplitude
speaker.reset()
assert not speaker.message.state.any()                    # a new stream starts without it
```

| Setting | Founder | Changed by | What it sets |
| --- | --- | --- | --- |
| `message` | `None`, off | construction | Units of a block; the region holds `message_phases` times as many neurons |
| `message_phases` | `4` | construction | Blocks: that many neighbouring moments stay apart |
| `message_winners` | `5` | construction | Units set to one per moment |
| `message_fan_in` | `16` | construction | Channels each unit reads, raised until two units read every channel |
| `message_amplitude` | `1.5` | `retune` | Drive of a unit that is on; `0.0` at construction, beside `message_read`, builds no synapses from the region |
| `message_gains` | `1` | construction | Learned gains per block under `carried_gain`: one per `units / gains` neurons |
| `message_boundary` | `None` | construction | An input channel; a heard moment with it on empties the message and begins it again |
| `message_boundary_holds` | `False` | construction | At the boundary the message keeps what it heard and nothing after joins, until the episode ends |
| `message_roles` | `()`, off | construction | Groups of input channels: a moment's role chooses its blocks, below |
| `message_read` | `False` | construction | The read of one block at a time, below |

**A read of one block (`message_read=True`).** A port of `units` neurons holds one block of the
message, chosen by the present moment: the moment as heard and the association's activity of the
moment before address the blocks by their content and by a term per block. The maps start at zero,
so a newborn reads the blocks' mean. After each lesson the blocks are scored against the
association's movement between the nudged phases, read back through the port's synapses, and the
maps step toward the blocks the scores name: the
[recall memory's address lesson](#how-it-writes-and-how-the-address-learns) on the message's own
blocks. Three constants: the read drives its port at 3.0, learns at the rate 0.01 and attends at the
temperature 0.25.

```python
reader = Brain.compose(inputs=6, actions=3, modules=(16,), seed=0, message=12, message_winners=2,
                       message_read=True, message_amplitude=0.0)
for moment in np.eye(6)[[0, 3, 5]]:
    reader.act(moment[None], greedy=True)
drive = reader.stimulus(np.eye(6)[[1]])
port = reader.connectome.populations["message_read"]
blocks = reader.message.state.reshape(4, 12)
assert np.allclose(drive[0, port], 3.0 * blocks.mean(axis=0))   # a newborn reads the mean
report = reader.lesson(np.eye(6)[[1]], [2])                     # a lesson also steps the read
assert "message_rows" in report
```

`brain.message` is a `HeldMessage` (the standalone [`cd.Message`](#a-held-message) on the brain's
neurons): `state`, `key()`, `told`, and with the read `maps` and `last`. A checkpoint keeps the
streams and the read's maps. `grow` and `graft` refuse a brain with a message, and a message needs
a vector brain without a learned code.

**What it reads.** In the grammar chamber's
[second declared run](../benchmarks/grammar/README.md#the-brains-own-message) (six fresh founders,
the recall memory's slots of the meaning emptied at `GO`, every row taught), a brain with
`message=280` and 256 association neurons says trained clauses from its message at .99, held-out
combinations at .95 and role twins at .90 (6, 5 and 4 founders of 6 at .90), paraphrases a heard
sentence into a second grammar at .97 (.92 held out) and says clauses of four distractors at .90;
the same brain with `history_decays=(0.0,)` in the message's place says .07, .00 and .00. At the
default composition's 64 association neurons the message alone reads .79, .47, .30 and the read of
one block beside it .89, .72, .74. Beside a free recall read, a quiet message (70 units at
amplitude .15) keeps paths and lifts clauses, brackets and roles, and costs three-hop paths .22;
the wide message costs paths .26. Held from `GO` (`message_boundary`, `message_boundary_holds`)
the quiet message costs paths and three hops on twelve founders, and beside the previous word
(`history_decays=(0.0,)`) it costs no panel and lifts clauses
([the third run](../benchmarks/grammar/README.md#the-quiet-messages-cost)). With `message_read=True`
and `history_decays=(0.0,)` beside `message=280` at 256 association neurons, the brain says
clauses, held-out combinations and role twins from its held state at .90 on 23, 18 and 20 of 24
fresh founders, and longer or deeper sentences at .00
([the fourth run](../benchmarks/grammar/README.md#held-out-combinations-said-from-the-state)).
None of these is a default.

## Long-term records

A brain with a [held message](#held-message) can keep what episodes said in records of its own,
keyed by its message: `longterm=records` gives each stream a long-term memory of that many
records. It is opt-in: without it a brain is built and settles as the brain without it, to the
bit.

- **The turn.** The message is held from a turn (`message_boundary=channel` with
  `message_boundary_holds=True`): from the moment that channel is heard, the message keeps what
  the episode heard before it. Its key, the union over its blocks, says what the episode is
  about, and nothing heard after the turn changes it.
- **What is written.** The moment after the turn is what the episode says. It is written only
  where it says more than the record the key finds: the same key and the same value write
  nothing, another value revises that record, and a key no record holds takes a slot. A silent
  moment after the turn writes nothing, so a question (the turn, then the brain's answer) leaves
  the records as they are.
- **What is read.** Before every settle after a turn the key reads the stream's records by
  cosine, so a record whose key holds the message's and more scores below the message's own, and
  the record found is held on a region the association reads through plastic synapses, as it
  reads the recall memory's ports. `longterm_heads=k` reads k records in turn, each on a region of its
  own. A head holds a record only where the record's key lies at cosine `longterm_match` or above
  to the message's key; before a turn the regions are silent.
- **What stays.** Each stream's records are a [`cd.LongTermMemory`](#a-long-term-memory-of-records):
  a read deepens the records it holds, idle records fade, a full memory replaces the most faded
  one. The records survive `reset()` and the end of every episode; `brain.longterm.clear()` empties
  them. `reset()` and an episode's end (`done` given to `step`, `learn` or `live`) begin the
  stream's turn afresh, so the next episode's turn writes its own record; a stream that goes on
  beside one that ended keeps its turn.

```python
TURN = 14                                  # agents 0-5, verbs 6-9, patients 10-13, the turn 14

def seen(*on):
    x = np.zeros((1, 15))
    x[0, list(on)] = 1.0
    return x

knower = Brain.compose(inputs=15, actions=4, modules=(32,), seed=0, message=70,
                       message_boundary=TURN, message_boundary_holds=True, longterm=64)
for moment in (seen(0), seen(6), seen(TURN), seen(12)):     # agent 0, verb 0, the turn, patient 2
    knower.act(moment, greedy=True)
records = knower.longterm.stores[0]
assert records.count == 1 and np.array_equal(records.values[0], seen(12)[0])
knower.reset()                                               # a new episode: the records stay
for moment in (seen(0), seen(6), seen(TURN)):                # the question: the same moments
    knower.act(moment, greedy=True)
drive = knower.stimulus(np.zeros((1, 15)))                   # the answer's moment reads the record
assert np.allclose(drive[0, knower.connectome.populations["longterm"]], 3.0 * seen(12)[0])
knower.reset()
for moment in (seen(0), seen(6), seen(TURN), seen(13)):      # told again: patient 3
    knower.act(moment, greedy=True)
assert records.count == 1 and np.array_equal(records.values[0], seen(13)[0])   # revised
```

The brain learns to answer from what the region holds by its lessons, as it learns to use the
recall memory's read.

| Setting | Founder | Changed by | What it sets |
| --- | --- | --- | --- |
| `longterm` | `None`, off | construction | Records a stream holds |
| `longterm_heads` | `1` | construction | Heads: records read in turn, each on a region of its own |
| `longterm_match` | `0.75` | construction | The cosine at which a record holds the message's key for a read |
| `longterm_pairs` | `0`, off | construction | Files each record under the pairs of this many units: [a million records](#a-million-records-opt-in) |
| `longterm_fade` | `True` | construction | `False` for records written once: the fading touches every slot each moment |
| `longterm_strength` | `False` | construction | Records grow strong: kept for good past 8 tellings, the rest forgotten in time, the brain's surprise counted as tellings: [a record's strength](#a-records-strength-opt-in) |

Two constants beside them: a record's value drives its region at 3.0, and a write at a cosine of
.999 or above to a record is that record told again, which for keys of zeros and ones is the same
key.

**A stream of a million records.** A stream of more than 16,384 records reads through an
address. `longterm_pairs=16, longterm_fade=False` gives each stream's store the address of pairs, at
the sizes it was read at (16,384 units, 256 winners a cue, 4,096 slots scored by a read), so
a read's cost grows far slower than the records. At these sizes a stream of up to 32,768 records is
read whole, without the address. The read before the settle is the write's
recognition, as in the bank.

`brain.longterm` is a `LongTermRecords`: `stores` (one `cd.LongTermMemory` per stream),
`read_slots` (each head's record at the latest read, -1 for none), `counts` (writes, revisions,
statements agreed, reads) and `clear()`. `save` keeps every stream's records and turns, in
checkpoint format `cadence-brain/4`, which 0.96.0 and earlier refuse, and `load` continues the
streams where they stopped. `grow` and `graft` refuse a brain with records, as they refuse a
message.

The streams' records are read, written and faded as one bank. Each stream's keys are kept as an
index of the slots that hold each unit, and a read sums the index rows of the cue's units over
every stream at once; the read before the settle is the write's recognition, so a write reads
nothing itself; the streams' depths, recent uses and fadings fade in one pass. The bank holds to
the stores read one by one to the bit. A key of values other than zeros and ones, or a store of
more than `direct` slots (16,384; with `longterm_pairs` 32,768), reads the stores one by one.

**What it reads** ([memory-scale benchmark](../benchmarks/memory_scale/README.md#the-third-declaration-a-brain-that-writes-and-reads-its-own-records),
#288; declared on six fresh founders). A brain with a 280-unit message hears facts of a lexicon of
64 nouns and 96 verbs (the act, the agent, the turn, the patient), each episode after a `reset()`
that empties the recall memory's slots, and is taught for 1,500 rounds to answer questions about
facts it heard. Then it hears N facts about pairs no lesson asked, a tenth of them again with
another patient, and answers 400 questions of each kind without lessons:

| Records a stream | Found and answered, facts told once | Revised facts: current, stale | The same brain without `longterm` |
| --- | --- | --- | --- |
| 1,000 | .9975 to 1.000, .9975 to 1.000 | .9975 to 1.000, .000 | .1025 to .155 (chance .125) |
| 10,000 | .980 to 1.000, .980 to 1.000 | .990 to 1.000, .000 | .1025 to .1425 |

The misses are keys that name two facts: two facts whose key is one key, or, scored by the dot
product, a key another contains. Read by cosine (a declared amendment on six more founders),
found at 10,000 records reads 1.000 on every founder over the facts whose key is their own and
.9875 to 1.000 over all facts: two facts whose key is one key are one record. On one core a
moment with 10,000 records a stream costs 1.3 times a moment without them over one stream and 1.7
times over 16 streams; on a GPU, with the stores read one by one, 1.7 times over one stream.

### Turns in a conversation (opt-in)

In a conversation one episode tells many facts, and a question shares few words with the
statement it asks about: "mary went to the kitchen" and "where is mary ?" share "mary" alone.
`longterm_turn=channel` keys the records for that. Every heard moment with the input channel on
is a turn, and an episode holds as many turns as it hears.

- **The key is what the turn is about.** A turn's key is made of the moments heard since the
  last value: their codes under the message's code, kept only on the units that are rare. A
  unit counts as rare when it has been on in at most 3% of the moments the
  brain has heard, a constant. The frequent words ("the", "is", "where") drive units that drop out, so a
  statement and a question about one person share the person's units.
- **Every turn writes.** The moment after a turn is its value, written under the turn's key
  as any record is: the same key with another value revises the record. The next key starts
  after the value. No reset is needed between facts, so the recall memory keeps the episode.
- **The read** happens at the moment after a turn: the answer's moment after a question, or
  a fact's value. Lessons at that moment see the record on its region, so the association
  learns to answer from it.

The message needs no boundary here; it is held over the episode as without records.

```python
TURN = 14                                  # agents 0-5, verbs 6-9, patients 10-13, the turn 14
talker = Brain.compose(inputs=15, actions=4, modules=(32,), seed=0, message=70, longterm=64,
                       longterm_turn=TURN)
for on in (6, 7, 8) * 100:                                      # verbs the brain hears often
    talker.act(seen(on), greedy=True)
for on in (0, 6, TURN, 12, 1, 7, TURN, 13):                     # two facts in one episode
    talker.act(seen(on), greedy=True)
assert talker.longterm.stores[0].count == 2                     # a record at each turn
for on in (0, 8, TURN):                                         # agent 0 asked about in other words
    talker.act(seen(on), greedy=True)
drive = talker.stimulus(np.zeros((1, 15)))
assert np.allclose(drive[0, talker.connectome.populations["longterm"]], 3.0 * seen(12)[0])
```

| Setting | Founder | Changed by | What it sets |
| --- | --- | --- | --- |
| `longterm_turn` | `None`, off | construction | The input channel that marks a turn; several turns in an episode |

`save` keeps the turns' windows and keys and the units' counts.

**Records read by what tells them apart (`longterm_distinct`).** A bar on how often a unit is on
depends on the lexicon: with four people, a name is as frequent as the bar and drops out.
`longterm_distinct=share` (with `longterm_turn`) reads by what tells the stream's records apart
instead.

- Each distinct heard moment is one entry of a codebook, so two words whose codes share units
  stay two entries. A record holds the whole statement: its window's entries and its value's.
- An entry weighs `log((n + 1) / (records holding it + 1))` among the stream's `n` records: an
  entry every record holds ("the", ".") weighs nothing, one that only a person's records hold
  weighs most. An entry no record holds ("where", "?") weighs nothing.
- A question's cue keeps its entries of at least `share` times its heaviest weight, and the read
  takes the latest record holding at least `longterm_match` of the cue's weight. Every value is a
  record of its own, so a fact told again is read from its latest telling.
- With `longterm_heads=2` the second head chains: of the first record's entries outside the cue,
  the one the most records hold (what the record is about: a person recurs in more records than
  the words around them) cues the latest other record holding it. "Where is the football?" reads
  "john picked up the football" and then where john went.

A stream's records are kept as lists: each record's entries, and for each entry the records
that hold it. A read touches only the records that hold the cue's entries, so the records and the
codebook grow to a hundred thousand records and more.

**The record that holds the most (`longterm_best=True`).** A question that names a subject and a
relation ("what is the capital of italy ?") shares its subject with every fact about the subject
and its relation with every fact of the relation. The latest record above the match may hold only
one of them. With `longterm_best=True` the read takes the record that holds the largest share of
the cue's weight, at least `longterm_match`, and the latest among records holding the same share.
The record of both the subject and the relation is read, and a fact told again is read from its
latest telling, which holds the same share as the earlier one.

**What the question asks beyond the first record (`longterm_rest=True`).** A question of two
facts ("what is the capital of the citizenship of ada lovelace ?") is answered by two records: the
first names the country, the second holds the country's capital. With `longterm_rest=True` a
second read is cued by the first record's entries outside the question (its value, the country)
together with the question's entries the first record does not hold and that weigh at least
`longterm_distinct` of the question's heaviest ("capital"). The regions hold the chain from its
end: the record that answers (the capital) on `longterm`, and with `longterm_heads=2` the first
record (the country) on `longterm_1`, so the brain says an answer from one region whether the
question asks one fact or two. Where the first record holds every such entry, the question asks
one fact and that record is the chain.

| Setting | Founder | Changed by | What it sets |
| --- | --- | --- | --- |
| `longterm_distinct` | `None`, off | construction | A cue keeps its entries of at least this share of its heaviest weight |
| `longterm_best` | `False` | construction | The read takes the record holding the most of the cue's weight; needs `longterm_distinct` |
| `longterm_rest` | `False` | construction | A second read takes what the question asks beyond the first record; the answering record on `longterm`; needs `longterm_distinct` |
| `longterm_attention` | `None`, off | construction | The rate of the heads' lesson: each head reads a record of its own in one answer ([below](#several-heads-each-with-a-record-of-its-own-opt-in)); needs `longterm_distinct` |
| `longterm_motor` | `0.0`, off | construction | The scale of a plastic projection from each head's region to the motor region |

### Several heads, each with a record of its own (opt-in)

A transformer answers from several places of its context at once: each attention head reads a
position of its own. `longterm_attention=rate` gives the brain's records the same: in one
answer each of the `longterm_heads` heads reads a record of its own, and what each head holds
to is learned by the brain's lessons. "What is the home of ada and bo and cy ?" reads three
records in one settle, ada's on the first head's region, bo's on the second's, cy's on the
third's, and the brain says the three places with three motor slots.

- **Each head takes the question's next telling word.** A word few records hold (a name) tells
  records apart; a word many records hold (a relation) is context. The heads read in turn, and
  each takes as its focus the first telling word of the question, in the order heard, that no
  head before it took. Its records are those whose key holds that word, and a record is read
  once. A record is found by its key, what was heard before its turn, so a record that only
  says a name as its value is no record about that name.
- **Gates say which context a head holds to.** A head holds one gate per place in the question,
  counted from the question's first word and from its last, read from a map of the question's
  key. A record's level is the share its key holds of what the head looks for: the focus and
  the context words, each at its gate. The head takes the record of the highest level and holds
  it where the level reaches `longterm_match`. The maps start at zero, so a newborn head weighs
  every context word alike.
- **A head with no record holds nothing.** A word no record holds and few questions hold is a
  telling word with no record: its head stays silent and the next head reads the next word. A
  head reads only the records that hold some of the question's context, so a subject that lacks
  the one relation asked of it is silent as well: its other records answer other questions.
- **A chain.** A head with no telling word of the question left takes what the head before it
  read as its focus. "The home of the boss of ada" reads ada's boss on the first head, then
  the boss's home on the second. A chain lies on its regions from its end, the record that
  answers on the first, as `longterm_rest` lays its chain.
- **The lesson.** After each lesson every head's choice is scored against what the lesson moved:
  for each record the head could have taken, and for taking none, the heads after it read again
  as they would have, and the records the regions would then hold are scored against the
  movement of the neurons the regions reach, read back through their synapses. The head's map
  steps toward the choices that score above its own. In a chain this teaches each head which
  relation to follow: the word before the subject for the first head, the word before that for
  the second.
- **A pathway to the motor region (`longterm_motor=scale`).** Each head's region also projects
  to the motor region through plastic synapses of that initial scale, taught by the same
  lessons, so a motor slot learns to say what one region holds. With it the heads' lesson reads
  the movement back through these synapses alone.

```python
asker = Brain.compose(inputs=15, actions=10, slots=2, modules=(32,), seed=0, message=70,
                      longterm=64, longterm_turn=TURN, longterm_distinct=0.1,
                      longterm_match=0.6, longterm_heads=2, longterm_attention=1.0,
                      longterm_motor=0.05)
for verb in (6, 7):                                     # two relations of six subjects
    for agent in range(6):
        asker.reset()
        for on in (verb, agent, TURN, 10 + (agent + verb) % 4):
            asker.act(seen(on), greedy=True)
asker.reset()
for on in (6, 0, 3, TURN):                              # relation 6 of subjects 0 and 3
    asker.act(seen(on), greedy=True)
drive = asker.stimulus(np.zeros((1, 15)))
assert asker.longterm.read_slots[0].tolist() == [0, 3]  # a record a head, in the order asked
assert np.allclose(drive[0, asker.connectome.populations["longterm_1"]], 3.0 * seen(11)[0])
report = asker.lesson(np.zeros((1, 15)), np.array([[0, 1]]))   # a lesson also steps the heads
assert "heads_moved" in report
```

`brain.longterm.attended` is a `RecordHeads` (`cadence.record_heads`): `maps` (one per head),
`last` (each stream's latest read: its question, each head's record and levels) and
`parameters`. `brain.longterm.work` counts the accumulates of the latest read, and
`brain.longterm.questions` and `asked_in` the questions heard and how many of them held each
entry. A checkpoint keeps the maps and the counts.

**A cue from the brain's own state (`fetch`).** A turn's question is one cue; what the brain
attends is another. `brain.longterm.attended.fetch(focus, context=(), row=0)` reads the
records with the learned heads where `focus` is what the brain attends, given as a moment the
way the brain hears it (one row of its inputs) or as a codebook entry, and `context` holds
further moments or entries the record looked for holds (a relation, a place). Head 0 reads the
record about the focus among those holding some of the context, at its gates; each further
head follows the head before it. Each head's record comes back as a `Fetched`: its `slot`
(-1 for none), its `level`, its `content` (the moment after its turn, as heard: one row of the
inputs) and its `context` (the entries of its key). A fetch changes nothing: no region, count,
depth or last read. A record holds one moment as its content; a word heard as several frames
is several moments.

```python
found = asker.longterm.attended.fetch(seen(3)[0], context=[seen(6)[0]])
assert found[0].slot == 3                               # subject 3's record of relation 6
assert np.array_equal(found[0].content, seen(11)[0])    # what it says, as heard
assert [f.slot for f in found[1:]] == [-1]              # nothing for the second head
```

Limits: a relation word few records hold reads as a telling word; a question naming two
relations of one subject reads one of them, since a telling word is read once; and the order in
which the heads take the telling words is the order heard, which no lesson changes.

The [several-records chamber](../benchmarks/several/README.md) reads these settings on
questions of two, four and eight parts and on chains of two and three hops, beside a
transformer that holds the records in its context.

The [encyclopedia chamber](../benchmarks/encyclopedia/README.md) reads these settings on facts
from Wikidata.

## Records of bound moments (opt-in)

A brain whose senses are declared by name and coded where they meet (`senses=`, and
`learned_code=units` or `code=units`) can keep records of what its senses held together: `bound=records` gives it one store of that
many records, read back by a part. A sound heard with a thing in view is one record; the sound
heard alone brings the thing back, and the brain settles on it. With `voice=sense` the brain
also says, in that sense's format, the sound its records bind to what it senses, and a reward
that follows makes a said sound the answer. Without the option a brain is as it was, to the bit.

```python
import numpy as np
from cadence import Brain
from cadence.senses import Ear, Things

things = Things({"hue": (0.0, 1.0), "shape": [(0.0, 1.0)] * 3}, per=8)
ear = Ear(frames=8, bands=10)
brain = Brain.compose(senses={"eyes": things.widths, "ear": ear.width}, actions=2,
                      code=512, bound=256, voice="ear", arousal=True, seed=0)
cup = things.rows({"hue": [0.85], "shape": [[0.6, 0.3, 0.2]]})
said_cup = np.random.default_rng(0).normal(size=(20, 10))       # the word's log-mel frames
for _ in range(3):
    brain.act({"eyes": cup, "ear": ear.code(said_cup)}, greedy=True)   # a cup, and "cup"
back = brain.complete({"ear": ear.code(said_cup)})              # "cup" heard alone
assert back["eyes"]["shape"].any()                               # the cup's form comes back
said = brain.say({"eyes": cup})                                 # a cup in view: what it says
assert float(said[0] @ ear.code(said_cup)[0]) > 0.9 and brain.bound.said_from == ["heard"]
```

**A record.** At every moment the brain lives (`act`, `step`, `live`, `wait`) in which a sense
holds something, the moment is written: its value is what each sense gave (not what the records
brought back), its key the brain's code of those senses: its learned code (below), or its fixed
code with each sense at unit length and its fields alike within it, so a sense of one field and a
sense of five weigh alike. The map's read
(`trained=[map]`) is left out: the map is its own store. A moment told again (a key the store
holds at cosine .95) moves its record toward the new take and deepens it; with `surprise=True`
the brain's surprise counts as tellings; a record told past 8 tellings is kept for good, one
told once fades and is forgotten in time (the [strength law](#a-records-strength-opt-in) of
`LongTermMemory(blend=True, keep=8, forget=...)`).

**The key of a learned code.** With `learned_code=units` the records key on the code the region
settles to on what the senses gave, from rest and without a context, so a moment reaches the
records of moments that mean the same to the brain, not only those whose inputs overlap. Where the
observation is no wider than the code, the key also joins the observation's own identity at
weight .9, as every memory's key does there (`LearnedCode.IDENTITY`), and moments whose inputs do
not overlap stay below the reach of a read: give a code narrower than the senses for records
found by meaning. The code keeps learning, and a record's value holds every field its key is made
of: whenever the code has moved, the brain keys every record again from what it holds before it
reads or writes them, and a record a moment moved is keyed by what it now holds. Every record is
found by the present code of what it holds. Under such a code two events of one meaning lie
together, so a moment told again is the same event only where the record also holds each of its
fields as the moment does (a sound or the question alike, cosine .8; any other field the same
again, cosine .95) and none that the moment leaves silent: a red apple and a red cup named
"red" keep a record each, and so do a red ball and an orange one, so "red" said of the orange
ball and refused leaves the red ball's pay; two takes of one apple are one record told twice. The code reads the
senses at the scale they are given in: a sense given as a unit row beside a population code whose
cells reach one weighs little in it, so give the senses at comparable lengths. A code that learns
its thresholds moves at every moment it learns, and each such moment keys every record again, at
a cost that grows with the records held: a brain of 1,380 inputs with a code of 256 units keys
300 records again in tens of milliseconds and 4,096 in about a quarter of a second on a laptop
CPU. A brain with records on a learned code saves the feature `bound_learned_code`, which 0.106.1
and earlier refuse by name.

**A read by a part.** Before every settle the brain reads its records with the code of what its
senses given by name hold (rows of the whole width are taken as given and not completed). The
records read are the known ones: a record at depth .5 or kept for good, a record of something
said only once a reward paid or refused it, none forgotten, at a cosine of .15 or more to the
moment's code. For each field (a sense, or a field of a sense) the eight nearest records that
hold it, those within .7 of the nearest's cosine, form groups that hold the field alike (cosine
.8), weighed by their cosines, and the heaviest group comes back where it weighs more than .3 of
them. A field the senses leave silent is given what came back (the voice apart), and the brain
settles on the moment so completed. `brain.complete(observations)` gives what comes back, sense
by sense, and changes nothing.

**A voice.** `voice="ear"` adds a sense `voice` of the ear's layout: what the brain says, heard
by itself. `brain.say(observations)` gives, one row a stream, the sound that stands for the
moment. The paid records the read reaches fall into groups by the sound they hold, and a group
stands for what its moments share: the fields every one of its records holds alike, a field where
they differ (a place) left out. The group whose shared fields lie nearest the moment's (a mean
cosine of .5 or more, above every other group's) answers (`"said"`); a record of the group's
sound said and not paid refuses the group at a moment that holds each of the fields the group
shares as that record does (cosine .8) and lies at least as near that record as the nearest of
the group's own paid records (the sum of the cosines of those fields, each at the weight the
question gives it): "red" said of a yellow cup and refused still answers for
a red ball of the cup's size asked the same question, since the colour differs, and "red" said
of an orange ball and refused still answers for the red things it was paid at, which lie nearer
their own records than the orange one's. Where no group
answers and the moment holds no sound, the heard sound the nearest records hold alike is said
(`"heard"`), passing over sounds said at moments like this one and not paid: where the sound
they hold alike was refused here, the sound the rest of them hold alike is said, so a word heard
with a thing less often comes back once the word heard more often was refused. Else a sound drawn from the distinct
sounds the records hold, passing over the same (`"babble"`); zeros where no record holds a sound. A
moment like another is one where more than half of the fields it holds are held alike.
`brain.bound.said_from` names each choice. Pass the sound back under `"voice"` at the moment it
is said, so the moment's record binds it.

**A question.** `question="asked"` names a declared sense of one field that holds what the brain
is asked: a code for each question, or the ear itself where what was heard asks. An answer then
belongs to the question it was paid under: at a moment that holds a question, only the records
asked that question (cosine .8) answer and refuse, so a thing's name paid under "what is this?"
does not answer it when its colour is asked. The question also learns what it asks about. For
each field the moment holds, it weighs the mean cosine of the field over the pairs of records
paid under it for one sound, less its mean over the pairs of records of two sounds and the
pairs of a paid record and one of its sound said there and refused, each pair counted once
(from 0 to 1; with no pair of one sound, 1 less the second; with no pair of the second kind,
the first less 0). A field that no such pair holds weighs 0 where another field of the records
is held by one; while no pair holds any (before any reward under a question, and while it has
paid a single record and refused none of its sound) every field weighs 1. A group's match is
the weighed cosine of the fields it shares over their weight, or over the weight of the field
of the moment that the question asks about most where that is more: a group that shares only
what the question asks little about matches little, and a field no word holds alike lowers no
match whose shared weight is at least its own. The question is no field of the match, nor of a moment like another. Where "red"
was paid on a round apple and a long cup and "yellow" on a long banana, all of one size, colour
weighs 1 and shape, material and size 0, so "green", paid once on a round wooden thing, answers
the colour of a green plastic cup, and a name paid when the apple was asked what it is does not
answer its colour. Where nothing answers, the voice passes over only the sounds refused under
the question asked. A moment that holds no question reads every question's words as before. The
weights are read from the records at every answer, with work that grows with the records times
the fields' widths and with the sounds paid under the question times the records, and are kept
nowhere else.

```python
asker = Brain.compose(senses={"eyes": things.widths, "asked": ear.width, "ear": ear.width},
                      actions=2, code=512, bound=256, voice="ear", question="asked",
                      arousal=True, seed=0)
what_is_this = ear.code(np.random.default_rng(3).normal(size=(20, 10)))
what_colour = ear.code(np.random.default_rng(4).normal(size=(20, 10)))
asker.live({"eyes": cup, "asked": what_is_this, "voice": ear.code(said_cup)})  # "cup"
asker.live({"eyes": cup}, reward=[1.0])                         # paid under "what is this?"
asker.say({"eyes": cup, "asked": what_is_this})                 # "cup"
assert asker.bound.said_from == ["said"]
asker.say({"eyes": cup, "asked": what_colour})                  # no colour was paid
assert asker.bound.said_from[0] in ("heard", "babble")          # no paid answer
```

**A reward.** A reward given to `live` or `step` pays the record of the moment the brain acted
at (a moment `wait` sensed in between is written and is not the one paid; `learn` called by
hand pays and refuses no record): it deepens by 4
tellings a unit of reward, counted as its pay (`brain.bound.paid`). A record of something said
answers only once paid; a reward of zero or less refuses it (`brain.bound.refused`), and its
sound is passed over at moments like it until a reward pays it. Telling a said moment again, or
the brain's surprise at it, deepens its record and pays nothing. A life with no reward given
pays and refuses nothing. A moment told again is the same situation with the same sound: a
record that holds another sound, or a sound where the moment holds none, is another event and
the moment takes a record of its own, so a reward pays the sound the brain said, whichever of two
near moments came first. The record awaited keeps its value until the reward comes: a moment
`wait` senses deepens it only where it holds that moment exactly; it is neither replaced nor
forgotten, in a full store a sensed moment replaces another record, and in a store whose every
record awaits a reward the moment is not written. The streams of one moment that act at one
event share its record: a reward any of them is paid pays it, and it is refused only where none
of them is paid.

```python
for word in (said_cup, np.random.default_rng(1).normal(size=(20, 10))):
    brain.act({"ear": ear.code(word)}, greedy=True)             # sounds heard alone
question = {"eyes": cup, "ear": ear.code(np.random.default_rng(2).normal(size=(20, 10)))}
said = brain.say(question)                                      # a guess, or a sound it knows
brain.live({**question, "voice": said})                         # it says it, and hears itself
brain.live({"eyes": cup}, reward=[1.0])                         # paid: that is the answer
assert np.allclose(brain.say(question), said) and brain.bound.said_from == ["said"]
```

**A heard name draws the focus.** With a voice, `surprise=True` and a map of things whose values
are named as the fields of a sense (`Map(values={"hue": 8, "shape": 24})` beside eyes of fields
`hue` and `shape`), a heard sound is read alone at every moment: where its records bring back a
thing's fields, each thing on the map whose values hold more than half of them alike takes a
salience of 8 times their mean cosine in the focus's competition
([the focus](life.md#surprise-and-the-focus-it-draws-opt-in)), at its place, in view or out
of it. `brain.focus.sense` is then `"named"`.

| Setting | Founder | Changed by | What it sets |
| --- | --- | --- | --- |
| `bound` | `None`, off | construction | The records of bound moments a brain keeps; needs `senses=` and a code, `learned_code=` or `code=` |
| `voice` | `None` | construction | The declared sense whose format the brain speaks in; adds the sense `voice` |
| `question` | `None` | construction | The declared sense of one field that holds what the brain is asked; needs `voice` |

The rule's constants are `cadence.bound.BoundRecords`'s (`HEADS`, `NEAR`, `MATCH`, `AGREE`,
`MOST`, `ANSWER`, `KNOWN`, `PAY`, `NAMED`). A checkpoint keeps the records and saves as
`cadence-brain/5` with the feature `bound`, which 0.100.0 refuses by name; `describe()` names
them under `bound`, `voice` and `question`. A voice and a question take a sense of one field. A
brain with a question saves the feature `bound_question`, which 0.107.1 and earlier refuse by
name. `grow`, `graft` and `Lives` refuse a brain with records.

**What it reads.** In the [symbols chamber](../benchmarks/symbols/README.md) (a brain that
starts with no words: eight kinds of things in two colours, seventeen words said by a speaker),
on twelve fresh founders of its fourth declared run (256 association neurons, the code of this
release): a kind's name heard alone brings back its kind from the records at 1.00 and in the
settled state at .975 to 1.00 on every founder (.05 to .175 with the records barred, .00 to .125
with their values dealt to other keys); a reward teaches each of four things' names in 3 to 18
exchanges and the answer to "what colour is this" in 4 to 21, at chance unpaid; a name paid at a
few places is said for the thing at places no exchange used at 1.00; and a heard name draws the
focus to its thing on the map at .83 to 1.00 in view and .92 to 1.00 behind a screen, never after
listening alone. A thing seen alone is named from moments of naming alone, with no reward, at
.80 to .95: those moments do not tell the read which fields a name follows. The first two
declared runs failed (S5 and S6, then S2), each located in the chamber's readings.

## How strongly a carried region is heard

The trace, the copy and the history each drive the settle at a fixed amplitude, and no one
amplitude serves every task: a delayed response needs the trace loud, and a
grammar lesson needs it quiet. `carried_gain=rate` gives every carried route one learned gain,
which multiplies the route's stimulus, and [a new brain with the memory](#what-recalltrue-gives-a-new-brain) holds `carried_gain=0.01`. A route is a held region and its synapses into the
association region: `trace`, `efference`, `history_0`, `history_1`, ... one per block, and
[`read`](#the-reads-drive-as-a-route) in a brain with the memory. Every gain starts at 1, so a newborn
settles as one without the option.

```python
heard = Brain.compose(inputs=3, actions=2, seed=0, carried_gain=0.01, history_decays=(0.5, 0.9))
assert heard.carried_gains == {"trace": 1.0, "history_0": 1.0, "history_1": 1.0, "read": 1.0}
heard.step(np.array([[1.0, 0.0, 0.0]]), teacher=[1])
```

A gain learns from the settle that teaches the synapses. Its derivative of the energy is local to
the route:

```text
c = sum_j f'(v_j) a t_j sum_i W_ij m_i
```

with `t_j` what the region holds, `v_j` its neuron's clamped potential at gain times `a t_j`, `a`
the route's amplitude, `W_ij` the synapse's efficacy and `m_i` the association's movement between
the nudged phases over their span. A lesson steps each gain on the mean of `c` over its taught
rows. A sampled act keeps `c` per stream in an eligibility of its own, which the dopamine steps as
it steps every synapse's. The step is `carried_gain` over the root of the gain's own running
second moment, the normalized teaching point's rule for one number, and a gain stays within
`[0, 8]`.

`carried_gain` (founder `0.0`, off; `0.01` in a new brain with the memory) is a construction setting. It costs one parameter per route, which
`parameters()` counts. A checkpoint keeps the gains, their second moments and the actor's
eligibility. `grow` carries the gains by route, and a route it adds starts at 1; `graft` keeps this
brain's. `brain.carried_gains` reads them by name, and `brain.hearing` is the learner (`None`
without the option).

Under the deep teaching point with the recall memory the gain on the trace settles by task
(development founders): delayed response 5.1 to 7.9, the two-cue chamber about 0.95, a bandit 0.55
to 1.14, "before" about 0.5, induction 0.52 to 0.66, copying 0.38 to 0.47, a contextual bandit 0.39
to 0.49, look back 0.22 to 0.3, how long ago 0.21 to 0.27, two hops 0.21, n-back 0.17 to 0.21,
periodic continuation 0.01 to 0.18 and the grammar chamber 0.09 to 0.17. So from the founder's 3.0
the gain finds [the amplitude beside a read](#the-amplitude-beside-a-read) on the grammar chamber
by itself.

From the founder's 3.0 it reads the grammar chamber at clauses 1.00, brackets .85, paths .98 and three
hops .42 on twelve lives, against .95, .72, .88 and .18 with the amplitude fixed at 3.0, and it holds at
width: clauses 1.00, paths .79 and three hops .32 at 128, 1.00, .97 and .47 at 256, three lives each,
where the fixed amplitude reads .92, .54 and .06, and .62, .25 and .00. The
[chamber's README](../benchmarks/grammar/README.md#state-across-moments) holds the rows.

Beside a trace at 0.3 it reads the grammar chamber as the fixed amplitude does (twenty-four
lives: clauses .98, brackets .83, paths .95, three hops .44 against .98, .87, .96, .46), passes
n-back on all six founders (0.955 at the lowest against 0.886), induction at 0.924 or above against
0.906, and holds paths over a second pass of the same lessons (0.96 against 0.92). The nursery's
teacher steps at 1,000 pass on 18 lives of 30 against 25.

### The read's drive as a route

The read drives the settle at `recall_amplitude`, 3.0 by default. In a new brain that
drive is one more route of `carried_gain`: one learned gain over every port the read holds, `recall`,
`next`, every head's and every `recall_when` region, as one number. The gain starts at 1, so a newborn
settles as one without the route. It multiplies the amplitude and reaches no higher than 1, so the read
can quiet and stays at or below `recall_amplitude`. `carried_gain=0.0` builds a memory without the
route, as `recall_founder=True` and `attention=True` do.

```python
routed = Brain.compose(inputs=3, actions=2, seed=0)
assert routed.carried_gains == {"trace": 1.0, "history_0": 1.0, "read": 1.0}
routed.step(np.array([[1.0, 0.0, 0.0]]), teacher=[1])
assert routed.describe()["memories"]["recall"]["hearing"] == routed.carried_gains["read"]
assert routed.carried_gains["read"] <= 1.0
```

The route's contrast, its rate and its eligibility are the carried gain's: `t_j` is what the ports hold at
amplitude one, and it stays kept while the gain is at zero, so a silent read can come back.

The gain settles by task. At each life's end, on fresh founders where the task has six or twelve, mean with
least and largest:

| Where | The read's gain |
| --- | --- |
| Grammar chamber at 64, 128 and 256 | .99 (.94 to 1.00), 1.00 (1.00), 1.00 (.98 to 1.00) |
| Look back, copying, induction, n-back, two hops, periods of 8 and 40 | 1.00 (.98 to 1.00) |
| "How long ago?" | .94 (.88 to .99) |
| "Was A told before B?" | .33 (.12 to .50) |
| Ordered recall under `live` | .98 (.80 to 1.00) |
| Delayed response, contextual bandit | 1.00 (1.00), .98 (.90 to 1.00) |
| Odour nursery at 1,000, `live` and `step` | .95 (.87 to 1.00), .81 (.50 to .98) |
| Bandit | .49 (.01 to .99) |
| Key-door at delays 2 and 5 | .66 (.09 to .97), .82 (.07 to 1.00) |

On spoken phrases it falls to about .1 by 4,000 phrases.

The grammar chamber holds its read near the amplitude it has, and a rise costs it. Twenty-four development
lives, one online pass, twelve at 0.3:

| The read's drive | Clauses | Two distractors | Held-out | Roles | Brackets | Paths | Two hops | Three hops |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `recall_amplitude=0.3` | .62 | .34 | .55 | .51 | .32 | .43 | .28 | .05 |
| `recall_amplitude=1.0` | .91 | .84 | .81 | .79 | .62 | .86 | .77 | .33 |
| `recall_amplitude=2.0` | .97 | .92 | .92 | .95 | .78 | .96 | .93 | .40 |
| `recall_amplitude=3.0` | .99 | .96 | .93 | .95 | .85 | .96 | .93 | .42 |
| `recall_amplitude=6.0` | .95 | .88 | .88 | .88 | .80 | .85 | .75 | .25 |
| `recall_amplitude=3.0` and the learned gain | .98 | .93 | .91 | .92 | .85 | .94 | .90 | .42 |

A gain free to rise settles at 1.67 to 2.34 on this chamber and reads .97 .92 .87 .89 .86 .87 .79 .31, the
cost the amplitude of 6.0 shows, so the route stops at 1.

`grow` adds the route only with a new memory, where the brain learns carried gains, and a brain saved
without it goes on without it. The route costs one parameter, which `parameters()` counts. A checkpoint keeps the gain, its
second moment and the actor's eligibility. `grow` carries the gain by route over new heads, and `graft` keeps
this brain's. `retune(recall_amplitude=...)` moves the drive under the gain. `recall_gain` is another number: a
gain on the identity from a port's token to its action, which needs `recall_tokens`.

## Associative store (the hippocampus)

`brain.hippocampus` is a `SynapticMemory` from the observation code to the motor neurons, one
value per action in reward units: a persistent matrix `C` shared by every stream plus a fast
residual `F` per stream. Before each settle the read `C + F` drives the motor neurons at
`memory_amplitude`. For a unit-length key `k` and the observed value `v` of the chosen action:

```text
F     *= 0.9                       # the decay, a constant
alpha  = min(1, consolidation * (1 + salience))
C     += alpha * outer(k, v - k @ C)
F     += memory_rate * outer(k, v - k @ (C + F))
```

Salience is `abs(reward)` unless `salience=` supplies a nonnegative vector; the signed value
decides what is stored. A value mask leaves the actions not taken untouched, and a batch
averages the change to `C` over its writing rows. The store writes every outcome of a
sampled act given to `step` and `learn`, zeros included (an all-zero key writes nothing);
under `live`, the outcomes of sampled acts and the routine outcomes that woke a calm brain.
`fit` and lessons write nothing to this store. Reads change nothing.

```python
brain = Brain.compose(inputs=4, actions=2, seed=7)        # the store is on by default
x = np.array([[1.0, 0.0, 0.0, 0.0]])
action = brain.step(x)                                    # a sampled act
brain.step(x, reward=[1.0])                               # its reward is recorded under x
memory = brain.hippocampus
assert np.isclose(memory.recall(x)[0, action[0]], 0.28)   # memory_rate 0.2: a fifth of the way
brain.reset()                                             # a new stream keeps F and C
memory.reset(1)                                           # clear the fast residual F only
assert 0.0 < memory.recall(x)[0, action[0]] < 0.2         # what consolidation kept in C
memory.clear()                                            # erase F and C
assert not memory.recall(x).any()
```

| Setting | Founder | Changed by | What it does |
| --- | --- | --- | --- |
| `episodic` | `True` | construction | `False` builds the brain without a store |
| `memory_rate` | 1.0, in [0, 1]; 0.2 in [a new brain with the memory](#what-recalltrue-gives-a-new-brain) | `retune` | how far a write moves `F` toward the outcome; 1.0 keeps the last one, 0.2 averages over the outcomes a record sees |
| `memory_amplitude` | 1.0 | `retune` | the strength of the read as drive |
| `consolidation` | 0.05, in [0, 1] | `retune` | the slow rate into the shared `C` |

`brain.hippocampus.writes` counts the writes. The store costs key width times actions numbers
for `C` and as many per stream for `F`. It has no separator: a write at key `k` moves the read
at `q` by `q . k` times the correction, so overlapping situations interfere. Under
`memory_choice=True` the same names set both episodic stores, and `compose` starts
`memory_rate` at 0.5.

- **Which action pays, with quick reversal.** The store learns it in one stream faster than the
  graph: in the [reversal chamber](../benchmarks/reversal/README.md), at that chamber's operating
  point (`modules=(32,)`, `working_memory_amplitude=0.3, scales={"trace": 12.0},
  working_memory_decay=0.2, consolidation=0.25`, actor rate 0.1 with bias 0.01), the store
  alone reads 1.00 after 300 exposures against 0.60 to 0.80 for the graph alone.
- **Beside the recall memory.** The read does not stand in for the store. With the
  [composition for sequences](#one-composition-for-sequences) on, six development founders each:
  the odour nursery passes 0 lives of 6 without the store against 5 and 6 with it, a bandit with
  reversal 0 against 4, and a contextual bandit reads .45 against 1.00.
- **Noisy or signed pay.** `memory_rate=1.0` keeps only the last outcome, so one bad outcome
  overwrites the record. A new brain composes `memory_rate=0.2`; in the
  [competing ring](../benchmarks/competing/README.md) it acquires as fast and takes about 0.10
  off the loss, and most of the loss stays.
- **A skill that a competing one meets later, on the default composition.** In the competing
  ring's short life (a skill A learned in a nursery, then a skill B sharing half its inputs under
  noisy signed pay), the default composition loses 51.9 points of A over the ring on twelve fresh
  founders, against 38.6 for a brain without the recall memory. The store's write carries the
  difference: with `memory_rate=0.2` the default loses 41.6 and learns B as well (.394 against
  .369), and with `maturity=True` beside it 37.8 (#169). The same setting leaves every chamber
  from birth, the robot arena's fights, its acquisition and its revision test where the default
  reads them. On 0.97's composition with the heard history the ring reads 46.6 at `memory_rate=1.0`
  against a bar of 42.7 and 39.4 at 0.2, and the twenty-fight league fails 8 of 24 runs against 2
  ([#169, Amendment 3](https://github.com/muellerberndt/cadence/issues/169#issuecomment-6768998711)),
  so a new brain composes `memory_rate=0.2`. Paired on six fresh founders against 1.0, the
  grammar chamber, the sequence battery and ordered recall read the same to the digit, since
  lessons write nothing to the store. The averaged record costs quick reversal: the bandit with
  reversal passes 1 of 6 lives against 4 of 6, the lives at 0.2 keeping the arm that paid
  through a block of 30 after the reversal or reversing later (4 to 163 moments after a reversal
  against 0 to 33); `memory_rate=1.0` keeps the last outcome and reverses sooner.

### Maturity and surprise-gated writes

With `maturity=True` ([reward](reward.md#maturity-opt-in)) the store keeps a noise scale `R` per
consolidated record (`brain.hippocampus.gate_noise`, zero at birth) and gates its writes by the
brain's step factor `m`. The change a write makes without the gate, to the shared `C` and to
each writing stream's `F` alike, is multiplied on each action's column by a gain, and each
writing stream moves the noise of the records its key reads toward its squared error:

```text
gain     = 1 - (1 - m) (1 - g)
g        = mean over the writing streams that observe the action of max(0, 1 - 2 sqrt(k^2 @ R) / |e|)
R[i, a] += 0.05 * k_i^2 / max(k^2) * (e_a^2 - R[i, a])   # each writing stream, its observed actions a
```

where `k` is a stream's key, `e = v - k @ (C + F)` its error on the action against its read
before the write, and `sqrt(k^2 @ R)` the noise of the records along its key. Every other
stream keeps its residual `F` around the shared `C`, as without the gate; with one writing
stream `g` is that stream's own. A young brain (`m` 1) writes as without the gate, within
rounding; a mature one (`m` near 0) moves a record only by the part of its error beyond two
noise scales, so an outcome its records expect leaves them as they are and a surprise moves
them. A record no stream writes keeps its value and its noise scale. A write whose squared
error leaves the floating-point range (an outcome near `1e154`) is refused with `ValueError`
before anything changes, as an overflowing record is.

Every write into the place records is gated: outcomes and, with `memory_choice`, replayed
credit and demonstrations. The context records (`brain.context_memory`) and the direct
payments of `memory_extinction` write as without maturity. The noise scales are saved and
loaded with the store and counted by `parameters()`; `clear()` erases them with the records.

### Records that fade with disuse (opt-in)

A memory nobody uses should fade, and a skill practised for a long time should fade far more
slowly. `memory_fade` gives the store's place records that dynamic. It is off at the founder
(0.0), and a brain without it is the founder's to the bit.

```python
brain = Brain.compose(inputs=6, actions=3, seed=0, recall=False, maturity=True, memory_fade=1.2e-4)
assert brain.hippocampus.fade == 1.2e-4
```

Each key coordinate `k` of the consolidated records keeps two sums of activity, saved with the
store (`brain.hippocampus.fade_depth`, `fade_recent`):

- **its depth**, the magnitude of the unit cue on `k` summed over every moment that cues it and
  every write that uses it;
- **its recent use**, the same sum over the moments, kept at `1 - 1/2,000` each moment.

Every moment of life (`live`, `step`) the records along `k` lose a share of themselves:

```text
idle_k = 1 / (1 + (recent_k / 0.01) ** 2)
lost_k = memory_fade * idle_k / (1 + (depth_k / 2000) ** 4)
```

A record cued every few hundred moments has a recent use far above 0.01 and loses under a
billionth of itself a moment. One left alone for about fifteen thousand moments starts to fade, at `memory_fade` a moment while it
is shallow and far more slowly once its depth passes 2,000. Each stream keeps its residual
around the shared records. No count is kept anywhere: both sums are leaky integrals of
activity, as [maturity](reward.md#maturity-opt-in)'s use is. The constants are
`SynapticMemory.FADE_SCALE`, `FADE_ORDER`, `FADE_IDLE` and `FADE_FLOOR`. A standalone
`SynapticMemory(fade=..., fade_keep=depth)` keeps for good the records along a coordinate whose
depth has reached `fade_keep` ([a record's strength](#a-records-strength-opt-in)); no
`Brain.compose` setting passes it. `memory_fade` is a construction setting: `retune` refuses it, and `grow`, `graft`, `save` and `load` keep it with
its sums. A brain with the setting saves checkpoint format `cadence-brain/3`, which 0.95.2 and
earlier refuse ([checkpoint format](api.md#checkpoint-format)); without it a brain saves the
format it saved before.

**What it does** (#253's declared run, 24 fresh founders of the competing-skills chamber, with
`maturity=True` on every arm). A brain practises skill A under the certain pay, lives 40,000
blank moments with nothing paid, then returns to A. Retention is the right action's probability
at the window's end, `(p - .25) / (p_end - .25)`; relearning is the return's first 500 moments
less the first practice's:

| Practice | Retention with `memory_fade=1.2e-4` | Without | Relearning with it, points (s.e.) |
| --- | --- | --- | --- |
| 2,000 moments (shallow) | .36 | 1.00 | +4.3 (1.1) |
| 40,000 moments (deep) | 1.00 | 1.00 | +4.9 (1.1) |

The shallow skill fades within the window and the deep one keeps it, and relearning after
disuse is faster than first learning at both depths. On the same founders every chamber from
birth reads as the brain without the fade (the key-door at delays 2 and 5, the odour nursery
`live` and `step` at 300 and 1,000, the bandit, the contextual bandit and delayed response), and
so do P4 with a mature skill A (A gains 2.4 points over the ring, B .24) and the short ring
(A loses 28.8 points, B .35), each to the same counts and means as without it.

A sense that is active at every moment keeps its records in use. In a body whose senses stay
busy, only the records of the senses that fall silent fade. Twelve brains of a body that
fights in a ring read this way ([#253](https://github.com/muellerberndt/cadence/issues/253)):
over a nursery the
fade takes records of "outside the ring", a sense that falls silent as a brain learns to stay
inside, and little else. The fights, the acquisition from birth and the revision test there
hold every gate that maturity alone holds.

Use it for a continuing brain whose skills come and go over long lives. In lives shorter than
about fifteen thousand moments it changes nothing.

## Learned weights and eligibility

The learned weights (synapse scales and biases, the actor's readout and the critic) are the
permanent memory. Lessons move them by the free/nudged contrast ([learning](settling.md#learning-the-freenudged-rule)),
outcomes by dopamine times each synapse's eligibility ([reward](reward.md)). The eligibility
trace is the per-stream memory of which synapses produced recent sampled acts,
`e <- actor_gamma * actor_lam * e + contrast` at each outcome (0.9 and 0.8 at the founders),
so a reward a few moments later credits the act that earned it. Greedy acts keep no
eligibility, and a calm `live` moment fades it.

```python
brain = Brain.compose(inputs=4, actions=2, seed=0, episodic=False)  # weights only
x, labels = np.eye(4)[:2], np.array([1, 0])
for _ in range(50):
    if (brain.predict(x) == labels).all():
        break
    brain.lesson(x, labels)                       # the contrast moves the synapses
brain.reset()
assert (brain.predict(x) == labels).all()         # the graph alone answers, after a reset

actor = Brain.compose(inputs=3, actions=2, seed=0)
actor.step(np.array([[1.0, 0.0, 0.0]]))                # a sampled act holds its contrast
actor.step(np.array([[0.0, 1.0, 0.0]]), reward=[0.0])  # its outcome: the contrast joins the trace
assert np.abs(actor.basal_ganglia.trace).sum() > 0
actor.reset()
assert actor.basal_ganglia.trace is None               # a new stream begins without eligibility
```

What the weights and eligibility serve:

- **An action paid a few moments later.** The eligibility credits it: in the
  [key-door chamber](../benchmarks/keydoor/README.md), at the reversal chamber's operating
  point, the creature feeds at 0.92 at delays 2 and 5, and `actor_lam=0` falls to 0.53 at
  delay 5. At delay 10 it reads 0.49 against a tabular learner's 0.83 to 0.90.
- **A multi-step chain whose stage is observed.** The weights and the store learn it together
  when each correct step pays: in the [chain chamber](../benchmarks/chain/README.md), 204
  greedy completions per thousand moments against tabular 250. With pay at the end only it
  reads 42, uniform random's rate; turn on [episodic memory](#when-to-turn-it-on) there.
- **A state the observation does not show.** No memory holds it
  ([what breaks a chain](reward.md#what-breaks-a-chain)); supply the state as an observation.

## Episodic memory: what happened in this situation before

Synapses learn slowly; an animal also learns in one go, from a place where food was found once
or a route a parent showed once. `Brain.compose(..., memory_choice=True)` adds an episodic
memory: records of what happened in a situation, which vote in every choice beside the slow
cortex ([when to turn it on](#when-to-turn-it-on)).

### How it works

```text
observation now ─────────────────────► place records × trust ──────────┐
seen and done before ─┐                                                ├─► vote ─┐
observation now ──────┴─► temporal context ─► context records × trust ─┘         ├─► softmax ─► action
observation now ─► settle ─► motor readout ──────────────────────────────────────┘
```

- **Two keys.** Each record is kept twice. `brain.hippocampus` holds the place records, keyed
  by the present [observation code](senses.md#the-observation-code). `brain.context_memory`
  holds the context records, keyed by the temporal context: the present code with a fixed
  fading trace of past codes and of the brain's own issued actions, where `memory_context` is
  the share the past keeps from one moment to the next. Two moments that look alike after
  different histories get different context keys, so a cue that is gone can decide the vote.
  The place records keep a situation together when a new path reaches it.
- **Records** hold one value per action in reward units. An uncoded key passes a fixed random
  separation first (1,024 cells, the 24 most active kept), so different situations write
  different synapses. A brain with a fixed code keys on its code
  as it is; a learned code's keys pass the separation as an observation's do.
- **What is written.** The outcome of the chosen action, once it is known: a reward or a
  punishment, the end of an attempt (`done`), a surprise that woke a calm `live` brain, or an
  outcome marked with a positive `salience=`. A zero outcome in the middle of an attempt
  writes nothing, unless `memory_extinction` extinguishes a record the action earned by its
  own payments in this place (the settings below). A demonstration (`teacher=`) is recorded
  for its situation as if the shown action had paid 1.0. `done=True` makes the last outcome
  known and starts the next attempt with a fresh temporal context and path.
- **Replay.** A reward replays the stream's recent path backwards, up to 8 decisions, each
  credited up to the reward discounted by the actor's `gamma` per step. Replay only adds
  credit. Its rules:
  - the path keeps one decision per situation, the one that left it; a decision whose own
    outcome was a reward or a punishment stays on the path even in an unchanged situation;
  - replay runs through decisions whose outcome was nothing and stops at the last known
    outcome, so nothing has to mark where an attempt began;
  - a reward with `done=True` is replayed whole into both kinds of record;
  - in a continuing life a reward is replayed in proportion to its surprise (the reward less
    what the memory expected of the paid decision): into each decision's context record, and
    into its place record only as far as the decision was an exploration rather than the
    brain's best guess. An expected reward replays nothing.
- **The vote.** At every choice, greedy or sampled, the place read and the context read, each
  times the trust the brain has learned in it, are added to the motor readout before the softmax.
  The vote never enters the drive, so the settle is unchanged. The cortex learns from the actions
  taken, so what the memory chose and what paid consolidates into its synapses over time.
- **The trust in each read is learned from reward.** A newborn trusts both reads by half, their
  plain mean. An outcome moves the trust in a read by the dopamine on how much more that read
  held for the chosen action than for the policy's choices on average, with the actor's rate and
  eligibility trace (`actor_eta`). So the brain finds out which kind of record its world rewards:
  where every moment stands alone it comes to vote by the place, where the right action lies in
  what came before, by the context, and where the records mislead it leans on both less. The two
  add up to 1 at most, so a vote that has been right for long still leaves a chance to the
  other actions, and the brain finds out when their pay has changed. Only sampled acts move the
  trust: lessons and greedy acts leave it as it is. Read it at
  `brain.memories["episodic"].trust` (place, context). A brain saved by 0.110.0 or earlier has
  `None` there and keeps the plain mean; assign `np.array([0.5, 0.5])` (`np.array([1.0])` where
  `memory_context=0` keeps the place records alone) and it learns from then on.
- **Two speeds.** Each store is a [`SynapticMemory`](#associative-store-the-hippocampus).
  A write corrects the stream's record halfway at once (`memory_rate` 0.5), a correction that
  fades by 0.9 per later write. The record all streams share, which `reset` keeps, moves by
  `consolidation`, faster with a supplied `salience=`. One outcome is remembered at once,
  repetition makes it lasting, and one misleading outcome cannot erase it.

### Turning it on

```python
import numpy as np
from cadence import Brain

brain = Brain.compose(inputs=3, actions=2, arousal=True, memory_choice=True, seed=0)
x = np.array([[1.0, 0.0, 0.0]])
assert brain.act(x, greedy=True)[0] == 0   # the newborn's answer
brain.step(x, teacher=[1])                 # shown once: recorded at 1.0
assert brain.live(x)[0] == 1               # the record votes for the shown action
```

`memory_choice=True` in `Brain.compose` brings the founder values in the table below; each can
be passed beside it, also with `connectome=` for a custom anatomy. `Brain(...)` takes the
same names, but its defaults are 0 (and `memory_rate` 1.0), so name every setting there.
`memory_choice` needs `episodic=True`.

### Episodic settings

All of these are construction settings; `retune` refuses them. To read a loaded brain without
its vote, set `brain.memories["episodic"].trust` to zeros (`np.zeros(2)`, or `np.zeros(1)` with
place records alone): the records still take outcomes, and sampled acts teach the trust back at
`actor_eta`.

| Setting | With `memory_choice=True` | Change it when |
| --- | --- | --- |
| `memory_choice` | `True` (founder `False`) | `False` keeps the [associative store](#associative-store-the-hippocampus), keyed by the senses and read into the motor drive |
| `memory_context` | `0.5` | Raise toward 1 (exclusive) when the answer depends on what came long before, lower when on the last moment alone; 0 keeps the place records alone and builds no `context_memory` |
| `memory_context_hold` | `None` | `"unchanged"` for stages that look alike where a miss leaves the observation as it was; `"punished"` where the world charges for misses ([the context hold](#stages-that-look-alike-the-context-hold)) |
| `memory_extinction` | `0` (off) | Set it (0.5) when a paid action can stop paying without a punishment, a reversal whose failures pay 0 ([extinction](#a-paid-action-that-stops-paying-extinction)). The rule is Sean McClane's |

The separation holds `width x 1,024` floats per store (105 MB at 12,824 inputs). A brain with
[`code=units`](senses.md#the-observation-code) has no separation of its own, so name a code for
a wide observation.

`memory_rate` (0.5 here, 1.0 without `memory_choice`), `memory_amplitude` and
`consolidation` belong to the [associative store](#associative-store-the-hippocampus);
`retune` changes them for both stores together. Constants of both stores: a stream's record
fades by 0.9 per later write, a reward replays up to 8 decisions, a demonstration is recorded
at 1.0, and the separation holds 1,024 cells, 24 active per key.

### One choice for acting, teaching and imagining

The vote joins after the settle, so the most active motor neuron is not always the act. Every
place that asks what the brain would do reads the same complete choice: readout plus vote, with
the context records read under that decision's own temporal context.

- **Lessons only where the answer differs** (`learning_surprise=True`,
  [learning](teach.md#lessons-only-where-the-answer-differs)) judge a row by the act the
  brain would issue. A demonstration corrects a brain whose memory turns a right cortical
  answer into a wrong act. An answer the memory makes right gets no lesson: no cortex update
  and no recorded demonstration. The cortex then learns those rows from the outcomes of its
  own acts.
- **Surprise in `live`** counts only the outcome of the brain's own best guess, the act it
  would issue greedily. A greedy act the vote decided is its own, and its outcome counts.
- **Imagination** (`imagine`) issues privately the act the brain would issue, to its efference
  copy, with the vote read under the branch's own temporal context. A returned state holds
  the cortex's response before the vote; act greedily
  on a [loaded copy](#check-that-a-memory-does-the-work) to read the complete act.

### When to turn it on

- A skill is taught by demonstration or by correcting executed mistakes.
- A chain of actions is paid only at its end ([sequential tasks](reward.md#what-breaks-a-chain)).
- The right answer depends on the situation's history: a cue that is gone, the next step of a
  sequence of the brain's own actions.

On the [Stone Age chains](../benchmarks/context_key/README.md), 48 founders taught by reward and as
many by corrections, the fully observed chain passes greedily in 96 lives of 96 with the vote. The vote
stops earning where the read carries the cue: for [a cue the answer does not
show](reward.md#a-cue-the-answer-does-not-show) the recall memory is enough. It costs two stores of 1,024
cells by the actions, so a brain holds about twice the parameters of one without, and a life takes 1.3 to
1.5 times as long.

In a life that is never cut into episodes ([the chamber](../benchmarks/continuing_life/README.md#with-the-episodic-vote),
ten founders), the mean payment of the last 1,000 moments:

| World | Through | Without the vote | With it |
| --- | --- | --- | --- |
| a chain of five steps paid at its end | `step` | .058 | .080 |
| | `live` | .115 | .154 |
| two acts in turn | `step` | .442 | .488 |
| | `live` | .464 | .445 |
| a lookup, every moment on its own | `step` | .732 | .814 |
| | `live` | .974 | .875 |

Leave the vote off in a `live` brain whose moments stand on their own.

Compare against the composition without it on the task. The mechanism contracts are in
[`tests/test_episodic_memory.py`](../tests/test_episodic_memory.py) (writes, replay, the trust
in each read, the temporal context recalling a cue that is gone) and
[`tests/test_episodic_policy.py`](../tests/test_episodic_policy.py) (the one-choice rule).

### A paid action that stops paying: extinction

The vote holds an old action after it stops paying, where its failures pay 0: an unmarked zero
outcome in the middle of an attempt writes nothing, and replay only adds credit. In a two-armed bandit
through `live` whose paying arm moves ([extinction](../benchmarks/extinction/README.md)), 12 lives of 24
learn the new arm with the vote, and 24 of 24 with `memory_extinction=0.5` beside it, after a median of
31 trials; when the first arm pays again they are back in 1.

With the setting, a zero outcome writes a learned zero for the chosen action where what the
records expect of it (the mean of the two reads, each by its trust) and its direct payment in
this place both reach the setting. Only a known outcome with a reward is a direct payment;
replayed and demonstrated credit is never extinguished. The rule reads the place: where one
observation stands for several situations, an action paid in one of them meets zeros in the
others and is extinguished there as well.

Other remedies and their limits:

- **A cost for misses.** Failures that cost 1 teach the bandit's new arm in 24 of 24 lives. In
  a chain learned from reward alone a miss penalty harms acquisition, since any nonzero
  intermediate reward stops replay at that decision.
- **A salience mark.** `step(..., salience=...)` and `live(..., salience=...)` mark an actual
  zero outcome as known, so the records write it while its reward stays zero for replay. The
  mark belongs to the preceding action's actual outcome, including after `wait`, and is checked
  before feedback changes anything. `live` keeps its arousal gate: a mark alone does not wake
  it or permit a calm write.

Compare with `memory_choice=False` on the same task.

### Stages that look alike: the context hold

`memory_context_hold` changes which temporal context keys a decision:

- **`"unchanged"`** keys a decision taken on the observation of the stream's previous decision
  as if that decision had not been taken, whatever its outcome (the replay path drops such a
  decision only when its outcome was nothing). Use it where a miss leaves the observation as it
  was and the stages look alike. It also takes out a decision that changes nothing visible, so
  it hides a right action that leaves the observation unchanged.
- **`"punished"`** takes a decision whose outcome was below zero, in the middle of an attempt,
  back out of the context. It needs a world that charges for misses.

A moment sensed without a decision (`wait`) ends the run of decisions the hold keys out, and an
imagined branch keys its decisions as the stream does.

On Will Glynn's Stone Age chains ([`benchmarks/context_key`](../benchmarks/context_key/README.md)):

| Chain | Arm | Clean greedy passes | Sampled success |
| --- | --- | --- | --- |
| stages look alike, a miss changes nothing | `"unchanged"` against none | 89 of 96 against 46 | .97 against .85 |
| every stage observed | `"unchanged"` against none | 96 of 96 against 96 | 1.00 against 1.00 |
| the right action changes nothing visible | `"unchanged"` against none | 2 of 96 against 9 | .52 against .69 |
| the right action changes nothing visible, misses cost .05 | `"punished"` against the cost alone | 26 of 48 against 18 | .70 against .68 |

### Episodic limits

- Storage is fixed by the key width and the separation and does not grow with experience;
  correlated keys interfere, as in every delta-rule store.
- The keys are not learned: the memory recalls the same place and the same context, and does
  not discover which part of a history matters.
- Where history matters, the place records of aliased moments average over histories, and the
  trust in them falls only as outcomes are learned from. A calm `live` brain learns from few, and
  its trust stays near the newborn's halves.
- Each kind of record has one trust for the whole brain: tasks that need different reads share it.
- Records are in reward units: rewards of a very different size weigh the vote more or less
  against the readout. `memory_amplitude` scales the read.
- A record that paid is not extinguished by failures that pay nothing unless
  `memory_extinction` is set ([above](#a-paid-action-that-stops-paying-extinction)).
- With motor slots an outcome is written for the choice of every slot, so a slot's record of an
  answer holds what the acts that gave that answer paid, whichever slot earned it. An answer that
  rules out the paying acts (a body lying down does not eat or play) holds only its own pay, and
  the vote leans to the other answer by the difference at every choice. A brain that learns at
  every moment (`live` at an arousal threshold of 0) fills these records as it lives; `act` writes
  none, nor does a `live` moment that stays calm. Where such an answer should hold, raise
  `arousal_threshold` while it holds (a calm moment answers greedily and writes nothing), or leave
  the vote off.
- `predict` and `fit` answer independent samples and read no memory.

## Standalone memory stores

These stores work next to a `NeuralGraph` without `Brain.compose`: `cd.FastSynapses` with
its `cd.PatternSeparator`, `cd.SynapticMemory` used directly, `cd.LongTermMemory`, and the fading
traces of `cadence.stream`. Each writes by one delta-rule correction, a record or a fixed decay,
and none settles. The memories of a composed brain are in [Memory](memory.md); signatures are in the
[API reference](api.md#streams-cadencestream).

### One correction

For a unit key `k`, value `v` and matrix `M`, a write is `M += rate * outer(k, v - k @ M)`
(normalized LMS, close to [delta-rule fast weights](https://arxiv.org/abs/2406.06484)). At
`rate=1` the key reads back `v` at once, a repeated correct observation has zero residual,
and the read at an earlier key `q` moves by `dot(q, k)` times the error: orthogonal records
are kept, overlapping ones interfere. A read is one linear product, with no softmax and no
settling. `FastSynapses(rule="delta")` and `SynapticMemory` scale keys to unit length. A
fixed matrix cannot hold contradictory values, nearly parallel keys or more independent
values than its key rank exactly; measure retention on the streams the store will see.

```python
import numpy as np
import cadence as cd

def write(M, key, value, rate=1.0):
    error = value - key @ M
    M += rate * np.outer(key, error)
    return error

M, q, p, k = np.zeros((4, 2)), np.array([0.6, 0.8, 0, 0]), np.eye(4)[2], np.eye(4)[0]
write(M, q, np.array([1.0, 0.0]))
write(M, p, np.array([0.0, 1.0]))
old_q = q @ M
error = write(M, k, np.array([0.0, 2.0]))                 # k overlaps q, is orthogonal to p
assert np.allclose(k @ M, [0.0, 2.0])                     # read back exactly
assert np.allclose(q @ M - old_q, (q @ k) * error)        # q moved by the overlap
assert np.allclose(p @ M, [0.0, 1.0])                     # p kept its record
assert np.allclose(write(M, k, np.array([0.0, 2.0])), 0)  # a repeat writes nothing
```

### A store or a settling learner

A delta-rule store suffices when the outcome follows its key (the consequence of an action,
the reward of a choice, a fact seen at a place), the key holds what decides it, and keys
that should generalise overlap. Completing a partial reading, carrying context across a
delay and crediting late reward need a settled region ([write a cortex](anatomy.md#write-a-cortex)); the
[certificate](settling.md#the-settling-certificate) covers that settling and not the stores. A dense learner
moves every prediction with each update, which rehearsal of retained real observations
counters. Give a baseline the same replay policy, and never replay obsolete evidence.

### Reading and writing directly

`FastSynapses` ([signature](api.md#streams-cadencestream)) holds one `(pre, post)` matrix per
stream between declared neuron indices.

```python
memory = cd.FastSynapses(np.arange(4), np.arange(4, 6), rule="delta")
keys, values = np.eye(4)[:2], np.array([[1.0, 0.0], [0.0, 1.0]])   # two streams
memory.observe(keys, values)
assert np.allclose(memory.recall(keys), values)
memory.reset(2, rows=np.array([True, False]))          # only the first stream's episode ended

connectome = cd.Connectome.from_synapses(
    6, pre=[0, 1, 2, 3], post=[4, 4, 5, 5], count=[1] * 4,
    populations={"key": range(4), "value": (4, 5)},
)
graph = cd.NeuralGraph(connectome, cd.learning_neuron_model())
drive = np.zeros((2, connectome.n))
drive[:, :4] = keys
state = graph.settle_batch(memory.stimulate(drive))   # the read is added to the value neurons
memory.update(state, write=np.array([True, False]), post=np.array([[1.0, 0.0], [0.0, 0.0]]))
```

`observe(key, value, write=None)` takes `(batch, width)` ports; a boolean `write` gates each
stream, and every observe first decays all strengths by `decay` (reads never do).
`recall(key)` reads keys, `read(drive)` the key columns of a drive, and `stimulate(drive,
inplace=False, key=None)` adds the read of the drive's key columns, or of `key`, into the
post columns. `update(state, write=None,
post=None)` writes from the settled key activation with `post` as the observed value, and
only decays when `write` is `None`. Because `update` keys on activation and `stimulate` on
drive, a nonlinear activation can write under a key direction the read never uses; use
`observe`/`recall` when one external key serves both. Never write the store's own prediction back as evidence.

`rule="delta"` needs `rate` in `[0, 1]`, refuses `normalize` and `replace`, and a zero key
writes nothing. Scaling a key to unit length (`rule="delta"` or `normalize=True`) divides by
the norm of the whole key vector, the one step of the store that reads more than a synapse. The default `rule="hebb"` adds `rate * outer(k, v)`: `normalize=True` uses
unit keys and divides a read by the decayed write mass, and `replace=True` clears the rows of
a key's positive coordinates first, which suits one-hot slots and erases records under dense
keys. `amplitude` scales the read without changing the write target. An overflowing write
raises `ValueError` and changes nothing. `strength` holds the `(batch, key_width, post)`
matrices (`key_width` is the separator's `expansion`, else the pre count) and `writes`
counts rows written. `Learner.save` saves neither these stores nor the traces below; the
caller saves them.

`SynapticMemory(pre, post, decay=0.9, consolidation=0.05, separator=None, ...)` adds a
persistent `consolidated` matrix shared by all streams under the fast residual. Its rule,
salience and `value_mask` are in [the associative store](#associative-store-the-hippocampus).

### Streams and independent episodes

Rows of a batch are independent streams. Score a prediction before revealing its label.
On `FastSynapses`, `SynapticMemory`, every `Trace` and `History`, `reset(batch, rows=mask)`
clears the streams that ended and `keep(rows)` drops streams while the rest keep their
identities; `reset(batch)` without rows, or at a new batch size, clears all. A read at
another batch size returns the empty-stream baseline and leaves live records alone; a write
at another batch size starts fresh streams. `SynapticMemory.reset` clears only the fast
residuals and keeps the consolidated matrix, which is also its baseline; `clear()` erases both.

### Pattern separation

`PatternSeparator(inputs, expansion, winners, seed=0, center=0.0, fan_in=0, cover=0)` codes
keys before a store sees them: a fixed random projection onto `expansion` units, of which the
`winners` strongest positive entries stay. Codes with disjoint winners do not interfere. On
keys of cosine 0.9 a separated delta store revises at least 95 percent of its records
correctly, 50 points above the plain store ([separation tests](../tests/test_separation.py)).

```python
key_neurons, value_neurons = np.arange(32), np.arange(32, 40)
sep = cd.PatternSeparator(inputs=32, expansion=1024, winners=8, seed=0, center=0.99)
sep.habituate(np.random.default_rng(0).standard_normal((256, 32)))   # the environment's keys
separated = cd.FastSynapses(key_neurons, value_neurons, rule="delta", separator=sep)
separated.observe(np.ones((1, 32)), np.eye(8)[:1])
assert separated.key_width == 1024 and np.allclose(separated.recall(np.ones((1, 32))), np.eye(8)[:1])
```

`code(key, learn=False)` returns the `(batch, expansion)` code. With `center` above zero the
running `mean` is subtracted first, writes move it by forgetting factor `center`, and
`habituate(keys)` sets it from a sample before anything is stored; a moving mean can shift a
stored key's code. `fan_in` gives each code unit that many inputs (`index` and `weight` in
place of `projection`); `cover` (needs `fan_in`) reads each input through an ON and an OFF
channel with positive weights, each channel read by `cover` units. The projection is fixed:
it does not learn which differences matter. Storage and capacity grow to `expansion` rows
per stream. `SynapticMemory` refuses `center` other than 0, since a moving mean would move
persistent addresses; apply one fixed centering to inputs and queries instead.

### A long-term memory of records

`cd.LongTermMemory(width, value_width, capacity)` holds records for one stream under a fixed
budget of slots. A record is a key (an encoded meaning: a learned code, an observation code, a
code of a whole sentence) with a value. The memory finds a record from a noisy or partial
reminder, gives several heads several different records, keeps what is used often, lets the rest
go, and revises a record whose key is told again. It is a standalone store: no `Brain.compose`
setting builds it, and a brain without it is unchanged.

```python
import numpy as np
import cadence as cd

rng = np.random.default_rng(1)
memory = cd.LongTermMemory(width=64, value_width=8, capacity=2000)
keys = rng.standard_normal((2000, 64))
keys /= np.linalg.norm(keys, axis=1, keepdims=True)
for i, key in enumerate(keys):
    memory.write(key, np.eye(8)[i % 8])            # a record: a key with a value
    memory.moment()                                # one moment of the stream
half = keys[40].copy()
half[::2] = 0.0                                    # half of the reminder is silent
read = memory.read(half)
assert read.first() == 40 and np.array_equal(memory.value(read), np.eye(8)[0])
two = memory.read(keys[3] + keys[9], heads=2, credit=False)      # a probe: no use is counted
assert {two.first(0), two.first(1)} == {3, 9}                    # two heads, two records
assert memory.deep[40] > memory.deep[41]           # the read deepened the record it attended
```

**The read has two stages.**

- **A sparse address picks candidates.** Every key is coded as [pattern
  separation](#pattern-separation) codes it: a fixed random projection onto `expansion` units,
  each unit's weights at unit length, of which the `winners` most driven are the key's address.
  Each unit lists the slots whose address holds it. A cue activates its own winners, every slot
  sums the active units it listens to, and the `candidates` most driven slots go on. No key is
  read at this stage, so its cost does not grow with what the keys hold. A memory of at most
  `direct` slots skips it and scores every slot, which is cheaper up to about twice the
  address's units.
- **The recall memory's read picks among them.** Over the candidates, `p = softmax(cue . K /
  temperature)`, and the read is `sum p V`. At the founder `temperature=0` the first choice is
  read whole. Several heads read in turn, as the [recall memory's heads](#several-heads-opt-in)
  do: a slot is read in full once per moment, and at temperature 0 each head reads its first
  choice among the slots the heads before it left. `cosine=True` scores each candidate by the
  cosine of its key with the cue: a key that holds the cue's units and more scores below the
  cue's own key, where the dot product ties them.

**What stays.** Every slot keeps three leaky sums and no count or time stamp, in the form #253
gives the fading of the associative store's records:

```text
deep_i    the attention the reads gave the slot, plus one per write; kept at 1 - 1 / hold a moment
recent_i  the reads' attention alone; kept at 1 - 1 / idle a moment
faded_i   grows each moment by  idle_i / (1 + (deep_i / depth) ** 4),
          idle_i = 1 / (1 + (recent_i / 0.01) ** 2);  a read of weight p leaves 1 - p of it
```

A write into a full memory replaces the most faded slot. A record nobody reads fades at the full
rate and goes first; a record in use does not fade; a deep one fades far more slowly. Because
the depth leaks, a fact that fell out of use lets go of its slot in time. `moment()` is one
moment of the stream; the caller calls it once per moment it lives.

**Revision.** A write first reads with its own key. Where its first choice holds a key at cosine
`revise` or above, the write is that record told again: the slot's key and value are rewritten
in place and its depth grows. A fact that changed is current after it is told, and no second
copy stays behind to split the read.

| Setting | Founder | What it sets |
| --- | --- | --- |
| `width`, `value_width`, `capacity` | | The widths of a key and a value, and the slots |
| `temperature` | `0.0` | The fine read's temperature; 0 reads the first choice whole |
| `candidates` | `256` | Slots the address hands to the fine read; 0 scores every slot |
| `expansion`, `winners` | `8192`, `64` | The address's units, and how many of them a key holds |
| `direct` | twice the expansion | A memory of at most this many slots scores every slot |
| `depth` | `2.0` | The depth at which a record fades at half the rate; `inf` reads recent use alone |
| `hold` | 8 capacities | Moments the depth is kept over; `inf` keeps the whole sum |
| `idle` | a sixteenth of the capacity, at least 2 | Moments the recent use is kept over |
| `revise` | `0.9` | The cosine at which a written key is a held record told again; 0 appends every write |
| `fade` | `True` | `False` replaces the slot written longest ago, as the recall memory drops its oldest |
| `seed` | `0` | Draws the address's projection |
| `dtype` | `float64` | The type the keys and values are held in; `"float32"` halves their bytes |
| `cosine` | `False` | Scores the fine read and a write's recognition by the cosine in place of the dot product |
| `pairs` | `0`, off | Files a record under the pairs of its `pairs` most driven units: [a million records](#a-million-records-opt-in) |
| `apart` | `0`, off | The width of a fact's source, whose signature tells two facts with one key apart: [keys held apart](#keys-held-apart-opt-in) |
| `blend` | `False` | A record told again moves toward the new take, so it holds the mean of its takes (needs `cosine=True`): [a record's strength](#a-records-strength-opt-in) |
| `familiar` | `0.0`, off | A read's score gains `familiar * log(1 + deep)`: the deeper of two equal matches is read first |
| `keep` | `0.0`, off | The depth at which a record is kept for good: it stops fading and is replaced last |
| `forget` | `0.0`, off | The fade at which a record below `keep` is forgotten: no read finds it, and it is replaced first |
| `novelty` | `0.0`, off | The tellings a write of a wholly new key counts as, where the caller gives no `surprise` |

`read(cue, heads=1, credit=True)` returns a `LongTermRead` (`slots`, `weights`, `first(head)`,
`mass(slot, head)`); `value(read, head)` is what a head holds; `write(key, value)` returns the
slot and whether the write revised a record. `to_dict()` gives the settings and `arrays()` the
state, which `restore(arrays)` takes back: a saved memory continues as the one it was saved
from. `Brain.save` does not save it; the caller does.

#### A million records (opt-in)

The address above lists every slot under each of its 64 winning units. A cue's units then name
about half of the slots, however many there are, so the address's work grows with the records:
at 100,000 records a read takes .7 ms on one core, at 1,000,000 about 5 ms.

`pairs=units` files a record another way. The record's `pairs` most driven units are taken two at
a time, and the slot is written into a table cell for each pair. A cue's `winners` name the pairs
it reads. A record far from the cue shares a unit with it now and then, and a pair of units far
more rarely, so the slots a read touches grow far slower than the records. The slots found under
the most pairs, `candidates` of them, go to the same competition as before.

```python
rng = np.random.default_rng(2)
keys = rng.standard_normal((3000, 32)).astype(np.float32)
keys /= np.linalg.norm(keys, axis=1, keepdims=True)
values = np.eye(8, dtype=np.float32)[np.arange(3000) % 8]
library = cd.LongTermMemory(width=32, value_width=8, capacity=3000, pairs=8, expansion=512,
                            winners=32, candidates=64, direct=0, cosine=True, fade=False,
                            dtype="float32")
library.fill(keys, values)                         # many records told once, in one pass
read = library.read(keys[40], credit=False)
assert read.first() == 40 and len(read.slots) <= 64               # 64 of 3,000 slots scored
assert np.array_equal(library.value(read), values[40])
```

- **`fill(keys, values)`** writes rows of records told once. Nothing is read, so a key told twice
  holds two records; `write` recognises and revises as before.
- **Sizes.** For a million records the declared reading uses `pairs=16, expansion=16384,
  winners=256, candidates=4096`. A record then costs 960 bytes of table beside its key and value.
  Keep `fade=False` for records written once: the fading touches every slot each moment.
- **Any key.** A key is centred before it drives the units, so a key of zeros and ones (a held
  message's) and a dense key are filed alike.
- **Compiled where Numba is installed.** The count over the pairs runs in one compiled loop with
  the `fast` extra (`pip install "cadence-net[fast]"`), and through NumPy without it. Both give
  the same slots.

**Several parts, and chains.** A question of several parts gives each head a cue of its own:
`read_each(cues)` reads `cues[h]` with head `h`, among the slots the heads before it left. One
cue that sums four unrelated keys holds each of them weakly, and a read of it misses some; four
heads with a part each find all four. A chain reads a record, lays its value on the next cue and
reads again:

```python
entities, relations = np.eye(16)[:8], np.eye(16)[8:]         # 8 entities, 8 relations
facts = cd.LongTermMemory(width=32, value_width=16, capacity=64, cosine=True)
facts.write(np.concatenate([entities[0], relations[0]]), entities[3])   # 0 --r0--> 3
facts.write(np.concatenate([entities[3], relations[1]]), entities[5])   # 3 --r1--> 5
facts.write(np.concatenate([entities[0], relations[2]]), entities[7])   # 0 --r2--> 7
both = facts.read_each(np.stack([np.concatenate([entities[0], relations[0]]),
                                 np.concatenate([entities[0], relations[2]])]), credit=False)
assert [both.first(0), both.first(1)] == [0, 2]               # two parts, two records
hops = facts.chain(np.concatenate([entities[0], relations[0]]),
                   [np.concatenate([np.zeros(16), relations[1]])], credit=False)
assert np.array_equal(facts.value(hops[-1]), entities[5])     # 0 --r0--> 3 --r1--> 5
about = facts.read(np.concatenate([entities[0], np.zeros(16)]), heads=2, credit=False)
assert {about.first(0), about.first(1)} == {0, 2}             # the subject alone: its facts
```

Here a key has two parts on coordinates of their own, the subject beside the relation. A cue with
one part silent reads every record that holds the other, and a value that is an entity's code can
be the next cue's subject (`at` says where it lies).

**What it reads** ([memory-scale benchmark](../benchmarks/memory_scale/README.md#the-fourth-declaration-a-million-records),
#310; declared on twelve fresh founders, the address of pairs at `pairs=16, expansion=16384,
winners=256, candidates=4096`, beside the scan that scores every record):

| Reading among 1,000,000 records | The address of pairs | The scan |
| --- | --- | --- |
| The right record from its exact key | 1.000 | 1.000 |
| From a key with noise of its own energy, codes of 128 | .997 to 1.000 | 1.000 |
| From a key with half of its coordinates silent, codes of 128 | .996 to 1.000 | 1.000 |
| The same, keys of 280 with 15 to 22 units on | .973 to .986 | .982 to .992 |
| The subject alone, 8 heads: 8 different facts about it | .994 to 1.000 | 1.000 |
| A question of four parts, a head for each part | 1.000 | 1.000 |
| The same four parts summed into one cue | .000 to .006 | .000 to .010 |
| A chain of three facts from an exact cue | .998 to 1.000 | 1.000 |
| Records a read scores; bytes a record (codes of 128) | 4,096; 1,783 | 1,000,000; 772 |

On one core a read at 1,000,000 records takes 3.4 ms through the address of pairs (4.6 ms
without Numba), 5.0 ms through the address of units and 48 ms for the scan (codes of 128); from
100,000 to 1,000,000 records the pairs' read grows 1.3 to 1.5 times, the units' about 7 times.
At 100,000 records the address of units is the cheaper read (.7 ms against 2.5 ms).

#### Keys held apart (opt-in)

Two facts whose keys are one key are one record: the second write revises the first. This happens
where a code maps two different sentences to the same units. `apart=width` lets a write take the
fact's `source` as well, a row of `width` values that the key was coded from (the sentence's raw
form, or a second code of it). The memory keeps a small signature of the source. A write whose key
is held revises that record only where the signatures agree; another signature is another fact
and takes a slot of its own. A read that carries its source gets its own fact:

```python
key = np.eye(16)[0]
rome, paris = np.eye(8)[1], np.eye(8)[2]
first, second = rng.standard_normal(20), rng.standard_normal(20)     # two sentences, one key
facts = cd.LongTermMemory(width=16, value_width=8, capacity=32, cosine=True, revise=0.999,
                          apart=20)
facts.write(key, rome, source=first)
slot, revised = facts.write(key, paris, source=second)
assert not revised and facts.count == 2                       # another fact, its own record
assert np.array_equal(facts.value(facts.read(key, source=first, credit=False)), rome)
assert np.array_equal(facts.value(facts.read(key, source=second, credit=False)), paris)
slot, revised = facts.write(key, paris, source=first)         # the first fact, told again
assert revised and facts.count == 2
```

#### A record's strength (opt-in)

A record grows strong in two ways: it comes up again and again, or it came with a large surprise.
Its depth sums both. Every write adds one telling, a told-again write lands on the same record,
and every read adds the attention it gave. `write(key, value, surprise=s)` adds `s` more
tellings, for the caller's measure of how surprising the moment was (a prediction error, a
salience). Without it, a store with `novelty` reads the surprise itself: `novelty` times how far
its nearest record lies from the new key (1 less their cosine, at most 1). Five settings act on
the depth. Each is off unless you set it, and off the memory is the memory it was, to the bit.

- **`keep=depth`: kept for good.** A record whose depth reaches it is consolidated: it stops
  fading and is replaced only when every slot is kept (then the shallowest kept record goes).
  One write at surprise 7 reaches `keep=8` at once, as eight tellings do.
- **`forget=fade`: the rest fades away.** A record below `keep` that fades that far is
  forgotten: no read finds it, and its slot is the first a new record takes. A record told n
  times and never read is forgotten after about `forget * (1 + (n / depth) ** 4)` moments, so
  each doubling of the tellings keeps it about sixteen times longer.
- **`blend=True`: a clean form.** A take told again moves its record toward it by
  `1 / (1 + deep)`, so a record told n times and never read holds the mean of its n takes. Ten
  noisy takes of one sound settle on a record nearer the clean sound than any one take. The
  read is by cosine (`cosine=True`), since a mean of noisy takes is shorter than a take.
- **`familiar=weight`: the stronger first.** A read's score gains `weight * log(1 + deep)`, so
  of two records that match a cue as well, the deeper one is read. A small weight (0.01 to
  0.05 on a cosine) decides near ties and leaves clear matches alone.
- **`revise`** decides what counts as told again: two noisy takes of one pattern meet at a
  cosine well under the founder's 0.9, so a sensory store sets it lower (0.6 in the example).

```python
import numpy as np
import cadence as cd

rng = np.random.default_rng(3)
clean = rng.standard_normal(32)
clean /= np.linalg.norm(clean)

def take():                                          # a noisy hearing, cosine about .86
    t = clean + 0.6 * rng.standard_normal(32) / np.sqrt(32)
    return t / np.linalg.norm(t)

sounds = cd.LongTermMemory(width=32, value_width=4, capacity=100, cosine=True, revise=0.6,
                           blend=True, keep=8.0, forget=50.0, familiar=0.02)
heard = [take() for _ in range(10)]
for t in heard:
    sounds.write(t, np.eye(4)[0])                    # one word, heard ten times
best_take = max(t @ clean for t in heard)
assert sounds.count == 1 and sounds.kept[0]          # told often enough: kept for good
assert sounds.keys[0] @ clean / np.linalg.norm(sounds.keys[0]) > best_take   # the clean form
sounds.write(rng.standard_normal(32), np.eye(4)[1], surprise=7.0)  # one shock: kept at once
sounds.write(rng.standard_normal(32), np.eye(4)[2])                # heard once, no surprise
for _ in range(100):
    sounds.moment()                                  # a hundred idle moments
assert sounds.kept[:3].tolist() == [True, True, False] and sounds.gone[2]  # it is forgotten
```

The [strength chamber](../benchmarks/memory_strength/README.md) reads the dose curve (a record
told 1, 2 and 4 times and never read is forgotten after 54, 100 and 850 idle moments at
`forget=50`; one told 8 and 16 times is kept), the one-shot write (one write at surprise 7 is
kept as eight tellings are; at surprise 0 to 3 it is forgotten) and the clean form (the record's
cosine to the clean pattern .99 after 16 takes, the nearest take's .90).

**In a brain.** `Brain.compose(longterm_strength=True)` gives the brain's own records (with
`longterm_fade`, the founder) these rules as born ones: each stream's store keeps a record for
good past 8 tellings (`LongTermRecords.KEEP`) and forgets one below it once it has faded for as
long as the store keeps its depth (`hold`, eight capacities), so a fact told once and never used
is gone after about eight times as many moments as the store has slots. A fact told again as the record holds it (which writes nothing) counts
one more telling, and a read deepens the record only where it delivers it, once its moment is
accepted: a refused moment deepens none. In a brain composed
with `surprise=True` ([surprise](life.md#surprise-and-the-focus-it-draws-opt-in)) the brain's
own surprise at the moment a record is written counts as tellings: `brain.surprise.moment` is the
log of how many times its tolerated size the most surprised neuron's residual was, and the write
counts that ratio less one. A moment within what every neuron is used to adds nothing, and one
nine times the tolerated size counts as eight tellings more, so its record is kept at once.
Without `surprise` the brain counts each telling as one. The recall memory every new brain holds
takes the same law with `recall_strength=True`: [a slot's strength](#a-slots-strength-opt-in).

Records read by what tells them apart (`longterm_distinct`, with turns, and the learned heads of
`longterm_attention`) grow strong too. There every telling is a record of its own, so a record
deepens by the reads that deliver it and by the surprise at its write; a record the store
forgets leaves the entries the reads look under, and no head finds it.

The associative store's place records have the same threshold: `SynapticMemory(fade_keep=depth)`,
and in a brain `Brain.compose(memory_fade=..., memory_keep=depth)`, keeps the records along a
key coordinate whose [fade](#records-that-fade-with-disuse-opt-in) depth has reached it, so they
stop fading. Repetition sums in its slow matrix, and `salience` raises its slow write rate. A
brain with either setting saves checkpoint format `cadence-brain/5` with the feature `strength`
in its record, which 0.99.1 and earlier refuse by the format's name.

**Beside a brain.** The memory's read of a moment's key is held on input coordinates of its own,
as a recall port is held through a settle, and lessons teach the brain to answer from it:

```python
brain = cd.Brain.compose(inputs=16 + 4 + 4, actions=4, modules=(32,), seed=0, recall=False,
                         episodic=False, backend="cpu")
facts = cd.LongTermMemory(width=16, value_width=4, capacity=64)
name = np.zeros(16)
name[3] = 1.0
facts.write(name, np.eye(4)[2])                                  # a fact: this name, value 2
question = np.concatenate([name, np.zeros(4), facts.value(facts.read(name))])[None, :]
for _ in range(20):
    brain.lesson(question, [2])                                  # taught to answer from the read
assert brain.act(question, greedy=True)[0] == 2
```

**What it reads** ([memory-scale benchmark](../benchmarks/memory_scale/README.md), #288;
declared on six fresh founders, records of random unit codes 64 coordinates wide, the address at
every size):

| Reading | The memory | Reference |
| --- | --- | --- |
| The right record from its exact key, among 10,000 and 100,000 | 1.000 and 1.000 | an exact nearest-neighbour store, 1.000 |
| From a key with noise of its own energy | .999 to 1.000 and .986 to .997 | 1.000 and .991 to .999 |
| From a key with half of its coordinates silent | .998 to .999 and .984 to .993 | .998 to 1.000 and .990 to .998 |
| 4 heads return 4 different records of one family, among 10,000 | 1.00 | 1.00; the recall memory's soft heads, .00 |
| A brain answers from the read, on records no lesson taught, among 128 and 100,000 | 1.00 and .99 to 1.00 | the default composition, .35 to .41 and .12 to .14 (chance .125) |
| Under 1,000 slots, 4,000 facts and 100,000 moments: the 10% most-used facts retrievable | .963 to .980 | least recently used over exact keys, .782 to .823 |
| The same facts after their content changed: current | .971 to .981, none stale | without revision, .203 to .236 current and .56 to .62 stale |
| A read and a write among 100,000 records, one core | .57 ms and .81 ms | the recall memory's read, 13.6 ms; the exact store's, 3.2 ms |

Its limits from the same run: a cue that superposes four unrelated keys finds all four among
10,000 records on .18 to .24 of the trials, where the exact store finds them on .21 to .27, since a
key of 64 coordinates holds no more. With the address in front of 10,000 records a read costs .25
ms, 2.1 times the rest of the default composition's moment (.12 ms), so the declared cost gate
fails there: the address costs more than scoring 10,000 keys. That is why a memory of at most
`direct` slots scores every slot. Read after the declaration, the founder reads 10,000 records in
.09 ms (.06 with `dtype="float32"`) and 100,000 through its address in .54 ms.

**Keyed by a held message.** A record's key can be the key of a [held message](#a-held-message):
what an episode was about, as zeros and ones. The key is taken at the turn where what the fact is
about has been heard, and what it says goes to the value alone, so that a fact that changes keeps
its key:

```python
def told(moments):
    message = cd.Message(inputs=12, phases=4, units=280, winners=5, seed=0)
    for moment in moments[:2]:
        message.hear(moment[None])
    about = message.key()[0].copy()                 # the act and the agent: what the fact is about
    for moment in moments[2:]:
        message.hear(moment[None])
    return about, message.state[0].copy()           # the whole fact, the patient in the third block

chase, dog = np.eye(12)[0], np.eye(12)[3] + np.eye(12)[9]
owl, fox = np.eye(12)[4] + np.eye(12)[10], np.eye(12)[5] + np.eye(12)[10]
facts = cd.LongTermMemory(width=280, value_width=4 * 280, capacity=64, revise=0.999)
key, value = told([chase, dog, owl])                # the dog chases the owl
slot, revised = facts.write(key, value)
question, _ = told([chase, dog])                    # whom does the dog chase?
assert np.array_equal(question, key)                # a question has its fact's key
held = facts.value(facts.read(question))
assert np.array_equal(held[560:840], value[560:840])           # the read holds the owl's code
_, changed = told([chase, dog, fox])                # the dog chases the fox
again, revised = facts.write(key, changed)
assert revised and again == slot and facts.count == 1           # one record, revised
```

Read on six fresh founders with facts of a lexicon of 512 noun stems and 128 verbs (an agent and a
verb say which patient; [memory-scale benchmark](../benchmarks/memory_scale/README.md#the-second-declaration),
#288), beside an exact store over the same keys:

| Facts | Exact key | Noisy key, three units in ten exchanged | Half of the key silent | 4 heads asked with the agent alone |
| --- | --- | --- | --- | --- |
| 1,000 | .998 to 1.000 | .963 to .989 | .809 to .855 | .83 to 1.00 |
| 10,000 | .996 to 1.000 | .852 to .908 | .613 to .646 | .82 to .93 |
| 100,000 | .961 to .991 | .567 to .706 | .335 to .437 | .77 to .96 |
| 100,000, the exact store | .971 to .993 | .593 to .707 | .357 to .422 | .78 to .94 |

- **The key binds first.** A key holds about ten active units in two groups of five, and each
  group is shared with every fact about that agent or with that verb. An exact key finds its fact;
  a key that lost units ties with the siblings, on the exact store as on the memory. Random codes
  of 64 coordinates read 1.000, .986 to .997 and .984 to .993 at 100,000 records.
- **Recognise the same key only.** At the founder `revise=0.9` two keys of ten units that differ
  in one are one record: among 100,000 facts .967 to .987 keep a record of their own, and .981 to
  .995 with `revise=0.999`.
- **Kept and revised as before.** Under 1,000 slots, 4,000 such facts and 100,000 moments the 10%
  most-used facts are retrievable at .968 to .978 and the changed ones current at .970 to .984.
- **Take the key before the fact says what it says.** Told under the key of the whole episode, a
  changed fact has another key and its old copy stays: on three development founders the changed
  facts are current at .22 to .23 and stale at .58 to .61.
- **Words and concepts do not share a key.** The same act and agent heard as words find their
  fact on .00 to .01 of the cues ([a held message](#a-held-message)).

**Limits.** The keys decide what is similar: with random codes two records are alike only where
their codes are, and a learned code or a code of meaning ([learned codes](senses.md#the-observation-code))
is what makes a reminder find a related record. A cue that superposes several unrelated keys
holds each at `1 / sqrt(k)` of its strength, so the width of the key bounds how many such records
several heads can return, and past `direct` slots the address finds fewer of them than a search of
every slot does: among 100,000 records at key width 256, all of four on .60 to .73 of the trials
where an exact store finds them on 1.00. Two different facts whose keys lie at cosine `revise` or above are one
record to the memory. The memory is one stream's; the caller decides which moments are written.

### Traces

Fading traces carry the moment before into the next settle, one row per stream. Each reads
a `source` population and writes `amplitude` times the trace into the paired `target`
population through `stimulate(drive)`; decays lie in `[0, 1)`. `Trace` is at the top level,
`Efference` and `History` in `cadence.stream`.

| Name | Defaults | Behaviour |
|---|---|---|
| `Trace(connectome, decay=0.5, amplitude=1.0, source="hidden", target="context")` | | `update(state)` moves the trace toward the source activation, `t <- decay t + (1 - decay) h`. `ringing(floor=0.1)` gives each source neuron's share of the trace, a salience for `ActorCritic.salience`. |
| `Efference(...)` | `source="motor"`, `target="efference"` | `issue(command)` decays toward the `(batch, motor)` one-hot of the executed action; `update` raises. |
| `History(connectome, decays, amplitude=3.0, source="sensory", target="history")` | | One target block per decay; `hear(observations)` moves block `d` by `h = d h + (1 - d) x`. |
| `cadence.stream.columns(index)` | | A slice for a contiguous range, else the index array; slices avoid gather copies on wide batches. |

Inside a composed brain the working trace, efference copy and heard history are owned by
[Memory](#working-trace).

### A held message

`cd.Message` holds what a stream heard in its episode as one state, where the recall memory keeps
one slot per moment. It stands alone: it has no neurons and reads no brain.

- **The code.** Each heard moment is given a fixed sparse code: `units` code units, each reading
  `fan_in` of the observation's ON and OFF channels, and the `winners` units with the largest sums
  are set to one. A unit wins where it reads several of the moment's active inputs at once, so the
  code binds what one moment holds together.
- **The state.** The `t`-th moment of the episode joins the union of block `t mod phases`. The
  state is `phases * units` zeros and ones. Nothing fades while the episode lasts, neighbouring
  moments lie in neighbouring blocks, and what a block holds is present or absent.
- **The key.** `key()` is the union over the blocks. One set of moments gives one key in whatever
  order it was heard, and episodes that share moments give keys that overlap. A memory of encoded
  meanings files a record under the key.
- **A boundary.** `boundary=channel` names an input channel: a moment with it on empties the
  message and begins it again, or with `boundary_holds=True` the message keeps what came before
  and nothing from that moment on joins.
- **Blocks by role.** `roles=groups` names groups of input channels, one group a role. A moment
  with a channel of group `r` on joins that group's blocks, the `k`-th moment of the role block
  `k mod phases`; a moment of no group joins the last group's. The state holds
  `(len(groups) + 1) * phases` blocks, so an agent lies in the agent's blocks wherever in the
  episode it was heard.

```python
roles = ((0,), (1, 2))                    # two roles; a moment of neither joins a third group
keyed = cd.Message(inputs=6, phases=2, units=24, winners=3, seed=0, roles=roles)
for moment in np.eye(6)[[3, 0, 1]]:       # none, role 0, role 1
    keyed.hear(moment[None])
assert keyed.blocks == 6 and keyed.counts.tolist() == [[1, 1, 1]]
assert np.array_equal(keyed.state.reshape(6, 24)[0], keyed.code(np.eye(6)[[0]])[0])
```

```python
message = cd.Message(inputs=6, phases=4, units=24, winners=3, seed=0)
heard = np.eye(6)[[0, 3, 5]]                             # three moments, one input each
for moment in heard:
    message.hear(moment[None])                           # one row per stream
assert message.state.shape == (1, 96) and message.state.sum() == 9   # three codes, three units each
again = cd.Message(inputs=6, phases=4, units=24, winners=3, seed=0)
for moment in heard[::-1]:                               # the same moments in the other order
    again.hear(moment[None])
assert np.array_equal(message.key(), again.key())        # one key for one content
assert not np.array_equal(message.state, again.state)    # the state keeps the order
message.reset(1)                                         # a new episode begins empty
assert not message.state.any()
```

| Setting | Default | What it sets |
|---|---|---|
| `inputs` | | The width of an observation |
| `phases` | `4` | Blocks of the state: that many neighbouring moments stay apart |
| `units` | `70` | Code units per block; the key has this width |
| `winners` | `5` | Units set to one per moment |
| `fan_in` | `16` | Channels each unit reads, raised until two units read every channel |
| `seed` | `0` | The code's draw; one seed gives one code |

`hear(observations)` takes one row per stream, `reset(batch, rows=None)` begins streams afresh,
`keep(rows)` drops streams, `branch()` copies, and `arrays()` gives `trace` and `told` for a
checkpoint (the code is drawn again from the seed). The write is fixed and holds no learned
parameter.

What it holds and what it does not, measured on the grammar chamber
([a held meaning](../benchmarks/grammar/README.md#a-held-meaning)):

- Every part of a clause's meaning is decodable from the state by a linear probe.
- The key is the same for a meaning heard in either order, and it tells a clause from the clause
  with its roles exchanged.
- The key does not hold the order of two moments of the same kind, and a sentence heard as words
  and the same meaning heard as concepts give unrelated keys.
