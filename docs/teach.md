# Train a brain

A Cadence brain has no separate training mode. It learns while it lives: every lesson you give
it and every outcome the world reports changes its connections a little, and the next answer
comes from the changed brain. Animal and human brains learn from experience and not by
backpropagation with gradient descent. Cadence is designed the same way: its connections change
locally while the brain keeps running.

This guide shows every way to train a brain, how to choose rates and lesson sizes, how to save
and resume, how to check a result without fooling yourself, and what to do when training goes
wrong. Read [start here](start.md) first: it introduces observations, streams, `act`, `lesson`
and `step`.

## Two signals: lessons and outcomes

A brain learns from two kinds of signal.

- **A lesson** says what the right answer was. You know the answer for an observation and show
  it: `brain.lesson(observations, labels)`. This is supervised learning, like a teacher who
  points at the right move.
- **An outcome** says how good the brain's own action was. The world pays a reward for what the
  brain did, and the brain learns which actions pay: `brain.step(observations, reward=...)` or
  `brain.live(...)`. This is reinforcement learning, like an animal that finds food.

A lesson, in its simplest form:

```python
import numpy as np
from cadence import Brain

cues = np.eye(4)                      # four observations, one row each
labels = np.array([0, 1, 1, 0])       # the right action for each

brain = Brain.compose(inputs=4, actions=2, seed=0)
for lesson in range(100):
    brain.lesson(cues, labels)        # "for this observation, the answer is this action"
    if (brain.predict(cues) == labels).all():
        break
assert (brain.predict(cues) == labels).all()
```

An outcome, in its simplest form. The reward passed to `step` always belongs to the action the
brain returned on the call before:

```python
player = Brain.compose(inputs=4, actions=2, seed=0)
rng = np.random.default_rng(0)
cue = int(rng.integers(4))
action = player.step(cues[[cue]])                      # the first moment has no outcome yet
paid = []
for moment in range(200):
    reward = 1.0 if action[0] == labels[cue] else 0.0  # the world scores the action taken
    paid.append(reward)
    cue = int(rng.integers(4))
    action = player.step(cues[[cue]], reward=[reward])
assert np.mean(paid[-100:]) > 0.8                      # it learned which actions pay
```

Lessons learn faster, because every lesson names the answer. Outcomes need no teacher, because
the world itself does the scoring. Many applications use both: lessons to bootstrap, outcomes
to keep improving.

## Which way to train?

| You have | Use | Section |
| --- | --- | --- |
| The right answer for each observation, as a dataset | `lesson(observations, labels)` | [supervised lessons](#supervised-lessons) |
| How good each action is, as a probability per action (a search's visit shares, another brain's policy) | `lesson(observations, targets=p)` | [distill another brain or a search](#distill-another-brain-or-a-search) |
| Some rows that matter more than others (rare classes, critical positions) | `lesson(observations, labels, weights=w)` | [teach a distribution, weigh the rows](#teach-a-distribution-weigh-the-rows) |
| A teacher who answers while the brain lives in a stream | `step(observations, teacher=labels)` | [teaching inside a stream](#explicit-learning-with-step) |
| A world that pays rewards for actions | `step(observations, reward=r)`, or `live` for one creature | [learning from outcomes](#learning-from-outcomes) |
| A demonstrator the brain can ask while it acts on its own | `act(greedy=True)`, then `lesson` on the state it reached | [teach on the brain's own path](#teach-on-the-brains-own-path) |
| A way to improve the brain's own choices: a lookahead, a game result, a stronger copy | `lesson(targets=...)` on the improved choices | [self-play and expert iteration](#self-play-and-expert-iteration) |
| Several tasks taught one after another | `learning_rehearsal=1.0` | [curriculum and rehearsal](#curriculum-and-rehearsal) |

One minimal example per row, on a brain of its own:

```python
demo = Brain.compose(inputs=4, actions=2, seed=3)
x = cues[:2]
demo.lesson(x, labels[:2])                                   # labels
demo.lesson(x, targets=np.array([[0.7, 0.3], [0.2, 0.8]]))   # a distribution per row
demo.lesson(x, labels[:2], weights=np.array([1.0, 3.0]))     # the second row counts three times
action = demo.step(x, teacher=labels[:2])                    # teach inside a stream, then act
action = demo.step(x, reward=np.array([1.0, 0.0]))           # the world scored that act
demo.act(x, greedy=True)                                     # a greedy act: nothing awaits a reward
```

## Supervised lessons

`brain.lesson(observations, labels)` teaches the shown action for each row of observations. It
returns a report and keeps it in `brain.last_learning` under `demonstration_*` keys.

What a lesson does, in plain words: the brain settles on the observation and reads its own
answer (the free phase), then settles twice more with its motor neurons pulled gently toward
the shown answer and away from it (the nudged phases). Every synapse compares its two neurons'
activity across those settles and moves a small step. No error is sent backward through the
network ([the free/nudged rule](settling.md#learning-the-freenudged-rule)).

Things to know:

- **Lessons only where the answer is wrong.** A new brain holds `learning_surprise=True`: rows the
  brain answers right are skipped, and the report counts them in `agreed_presentations`
  ([lessons only where the answer differs](#lessons-only-where-the-answer-differs)). With
  several motor slots a row is right only where every slot is; `agreed_slots` counts the slots.
- **A slot can be left open.** With several motor slots, a label of `-1` leaves that slot open at
  that row: the lesson neither judges the slot nor pulls it
  ([a slot the lesson leaves open](#a-slot-the-lesson-leaves-open)).
- **Rows are streams.** Each row is one stream. Once the brain has acted on a batch, a lesson must
  have the same number of rows (`ValueError` "lesson batch must match the live streams") until
  `reset()`. Lessons on their own, before any act, can take any number of rows.
- **The lesson teaches the state the act starts from.** A lesson's free phase starts from the
  stream's activity, the state the next act settles from. After `reset`, for streams that have not
  acted, and in a curriculum of lessons alone, it starts from rest. A deep brain can hold two
  stable states for one observation, one reached from the stream and one from rest; the lesson
  corrects the one the act answers from
  ([a deep brain whose lessons do not reach its act](#a-deep-brain-whose-lessons-do-not-reach-its-act)).
- **Teach first, then act.** With a recall memory, every act writes its moment into the memory. A
  lesson on the observations the brain just acted on reads that moment back and warns with a
  `RuntimeWarning`. Where you choose the order, teach and then act, as `step(teacher=...)` does.
- **No lesson while a reward is pending.** A sampled action waits for its outcome, and `lesson`
  refuses with `RuntimeError` until the outcome arrives or a greedy `act` replaces the action.
- **What a lesson changes.** The graph's weights and, with a recall memory, its address map.
  With `memory_choice=True` the episodic memory also records the shown action for its situation
  ([episodic memory](memory.md#episodic-memory-what-happened-in-this-situation-before)).

`predict(observations)` answers each row on its own, from rest and without memories, so it
tests what the weights hold. `act` answers inside the stream with every memory
([evaluate without fooling yourself](#evaluate-without-fooling-yourself)).

### A slot the lesson leaves open

A brain with several motor slots answers every slot at every moment, and some moments have no
answer for one of them. A word said as a stem and a number has no number where the word is
`and`; an arm with a gripper has no grip to show while it travels. Teaching the slot a class
that means "nothing here" makes it predict, at every moment, whether the moment has an answer,
and it reads that from the state the brain carries.

A label of `-1` (`cadence.learning.OPEN`) leaves the slot open at that row instead:

```python
from cadence.learning import OPEN

speaker = Brain.compose(4, 5, modules=(16,), seed=2, slots=(3, 2))   # a stem and a number
words = np.array([[0, 1], [2, OPEN], [1, 0], [2, OPEN]])             # stem 2 has no number
speaker.lesson(cues, words)
assert speaker.last_learning["demonstrations"] == 4.0
```

- **Not judged.** Under `learning_surprise` a row is taught where a labelled slot differs from
  its label, whatever its open slot says; `agreed_slots` counts labelled slots.
- **Not pulled.** In the nudged phases the open slot's target is what the slot says in the
  lesson's own free phase, so the pull on it is zero there and the slot moves with the rest of
  the brain. No synapse learns an answer for it from that row.
- **Every row labels a slot.** A row with every slot open is refused, as is `-1` in a brain of
  one slot. `accuracy`, `fit` and the batched lives take labels for every slot.
- `recall_tokens` judges every output slot and requires a complete label. With
  `memory_choice=True`, an episodic demonstration records a complete shown action. Use
  `lesson(..., record_demo=False)` when the teacher knows only some slots. The episodic vote
  still contributes to surprise judgments and subsequent choices. Executed actions continue
  to write their observed outcomes. Native recall uses its ordinary address lesson.

For a batch with both complete and partial actions, pass one boolean per stream. Here the
second row records the complete action. The first row teaches only the first motor slot.

```python
from cadence import Brain
import numpy as np

student = Brain.compose(4, 6, slots=(2, 2, 2), modules=(8,), seed=4,
                        learned_code=4, recall_heads=2, memory_choice=True)
shown = np.array([[1, -1, -1], [1, 0, 1]])
student.lesson(np.eye(4)[:2], shown, record_demo=(shown >= 0).all(axis=1))
```

A lesson that labels every slot is the lesson above to the bit. The grammar chamber reads a motor
of a stem and a number that leaves the number of a word without one open
([a word said by its parts](../benchmarks/grammar/README.md#a-word-said-by-its-parts)).

<a id="explicit-learning-with-step"></a>

## Teaching inside a stream: `step(teacher=...)`

`step` learns from the preceding action's outcome, teaches the label of the present
observation, then samples and returns the next action. Here the teacher labels the second
cue. The body executes the action the brain actually returns.

```python
cue_now, cue_next = cues[[0]], cues[[1]]

stepped = Brain.compose(4, 2, modules=(16, 8), seed=7)
action = stepped.step(cue_now)
reward = (action == 0).astype(float)                # the body pays action 0
action = stepped.step(cue_next, reward=reward, done=np.array([False]), teacher=np.array([1]))
assert stepped.last_learning["demonstrations"] == 1.0
```

| Argument | Describes | Notes |
| --- | --- | --- |
| `reward` | the preceding action | omitted is a real zero-reward transition, never an unknown outcome |
| `done` | the preceding action | for an ended row pass the next episode's reset observation |
| `bootstrap` | an ended row | per-row value of a truncated episode's last observation; omitted, an ended row bootstraps from zero |
| `salience` | the preceding outcome | nonnegative per row; defaults to `abs(reward)` for consolidation |
| `teacher` | the present observation | changes graph parameters |
| `rest` | a pause after feedback and before teaching or acting | with [consolidation](memory.md#consolidation-at-rest-opt-in), pass `True`, a lesson limit or the arguments of `rest()` |

Call `step` once per real transition. `act(observations, *, greedy=False, temperature=None)` and
`learn(reward, done, next_observations, *, bootstrap=None, salience=None)` split the moment when
the body needs that timing ([by hand](tune.md#one-experience-step-by-hand)). Teach from actual
labels; the brain's own guesses can reinforce mistakes. A `teacher` label writes no associative
record, except under `memory_choice=True`, where it is recorded and zero outcomes in the middle
of an attempt write nothing ([episodic memory](memory.md#how-it-works)).

**When the teacher takes control.** If a teacher will execute the move, first deliver any
pending outcome with `learn`. Teach the shown move with `lesson(observations, labels)`, then
use a greedy `act` to advance the stream without awaiting a reward. If the teacher intervened
after a sampled action was issued, a greedy `act` clears that pending action but also records
another moment. Never pay the brain for an action it did not execute. The next `step` after
a greedy act takes no reward.

**Saying a symbol once per event.** A label at one step of an event, with blank on the rest, teaches
the brain *when* to answer as well as *what*. Put that step where the input marks the event: in
the [letters chamber](../benchmarks/letters/README.md) letters taught at their sound's first frame
are said once (.96 of sounds), and letters spread evenly over a word, at steps the sound does not
mark, are held over several steps and half missed. The step is learned as a feature of the context
the lessons showed: after a pair of letters no lesson held, a quarter to a third of letters go
unsaid, by the brain and by an LSTM taught the same labels alike. A label on every step of the
event teaches only *what*, and it carries to new contexts (held-out words .99), with the symbol said
on every step of its event; read the answers with adjacent repeats once and blanks dropped.

Where the teacher knows the sequence and not its timing (the letters of a spoken word), let the
brain's own beliefs place it. Every few hundred events a frozen copy answers the coming stream
greedily, the teacher assigns each event's steps to its known symbols by the monotonic best path
through the copy's log beliefs (`ctc_path` in the chamber, CTC's forced alignment), and teaches
each step its symbol. Started from an even split, the path converges on the true timing (.92 to
.96 of steps right at the first pass, .999 at the last), and held-out words read .994, as with the
true timing. A label that depends on the brain's own sampled act does not work: the same input
then takes both a symbol's lesson and blank's.

### When a deep brain's motor learns but its hidden regions do not

Start with motor labels only and make the signal visible before tuning. This small smoke
check presents one past observation, then teaches only the three motor slots of the next
decision. The reported movement confirms that this lesson reaches a hidden population.
It does not test acquisition of a useful hidden function.

```python
import numpy as np
from cadence import Brain

deep_brain = Brain.compose(
    inputs=8, actions=6, slots=(2, 2, 2), modules=(16, 12, 8),
    apical=0.25, teaching="deep", learned_code=16, attention=True,
    recall_heads=4, recall_key_norm=True, learning_credit_window=15, seed=1, backend="cpu",
)
past, present = np.eye(8)[0:1], np.eye(8)[1:2]
deep_brain.act(past, greedy=True)
deep_brain.step(present, teacher=np.array([[0, 1, 0]]))
credit = deep_brain.last_learning
assert credit["demonstration_credit_motor_contrast"] > 0
assert credit["demonstration_credit_module_0_return_share"] == 1
assert credit["demonstration_credit_module_0_contrast"] > 0
```

For a composed brain that stalls, use
`brain.retune(learning_credit_calibration=64, learning_credit_window=15)` before resuming
the same lessons. The first setting periodically probes the brain's existing return paths
and attempts a bounded correction without labels. The second is optional and logs which
regions see the teaching signal. Neither requires a list of regions or their gains.

If a region has no return path, revisit the wiring. If calibration reports no safe
improvement, it leaves the circuit as it was. Check the actual lesson contrasts, then
compare held-out behavior with and without calibration. A recovered signal shows that a
region can respond, not that it took over a useful function.
[Calibration and diagnostics](settling.md#automatic-deep-credit-calibration).

With an apical graph, `learning_credit_transport=3.0` is an experimental way to strengthen
the correction without raising ordinary return during play. Leave recall and working
context intact. Compare against `1.0`, which gives the paired solves the same precision
but doesn't amplify them, and against an unmodified brain. In a modular brain, also freeze
hidden plasticity during training or mute the coordinator's branch outputs at evaluation.
That separates responding to a correction from learning useful downstream control.
[Teaching-only transport](settling.md#transporting-a-correction-without-amplifying-ordinary-return).
See [Build and test a deep brain](deep-brains.md) for a symptom-by-symptom checklist.

## Learning from outcomes

`step(observations, reward=...)` learns from every outcome it is given. `live(observation,
reward=...)` runs one creature (a brain composed with `arousal=True`) that learns while it is
young or aroused and answers calmly otherwise
([routine and repair](life.md#routine-and-repair-live)). Both learn by a three-factor rule:
each synapse keeps an eligibility trace of what it did recently, and one broadcast prediction
error turns the traces into weight changes ([learning from reward](reward.md)).

Two settings matter most:

- **`actor_eta`, the actor's step.** Keep the composed 0.1, with a bias rate of 0.01. Beside
  `apical=0.1` it can go to 0.3 where the pay follows within a few moments
  ([learning during a continuing life](life.md#learning-during-a-continuing-life)).
- **`actor_lam` and `actor_gamma`, how far back credit reaches.** A reward a few moments after the
  action that earned it needs eligibility that lasts that long
  ([what delayed credit requires](reward.md#what-delayed-credit-requires)).

## Distill another brain or a search

Distillation teaches a student the answers of a teacher: another brain, a search or any program
that plays well. Two forms:

- **Hard labels.** Ask the teacher for its answer and teach it as a label. This is the simplest
  and works whenever the teacher has one best answer.
- **Soft targets.** Ask the teacher for a probability per action and teach it with
  `lesson(observations, targets=p)`. The student learns the teacher's preferences between the
  other actions too, which helps where several actions are nearly as good.

```python
teacher = brain                                     # the brain trained at the top of this page
student = Brain.compose(inputs=4, actions=2, seed=1)
answers = teacher.predict(cues)                     # hard labels: the teacher's answers
for lesson in range(100):
    student.lesson(cues, answers)
    if (student.predict(cues) == answers).all():
        break
assert (student.predict(cues) == answers).all()

visits = np.array([[30, 10], [5, 35], [12, 28], [33, 7]])   # a search's visit counts per action
shares = visits / visits.sum(axis=1, keepdims=True)         # each row sums to one
soft_student = Brain.compose(inputs=4, actions=2, seed=1)
soft_student.lesson(cues, targets=shares)
```

A brain's own policy is a distribution too: after a greedy `act`,
`teacher.basal_ganglia.probabilities(teacher.basal_ganglia.state, temperature=t)` gives one row
per stream, and a smaller `t` makes the targets sharper. Read the teacher where it acts: an
`act` reads its memories, `predict` does not.

## Teach a distribution, weigh the rows

Both are opt-in; a lesson without them is the plain lesson above to the bit.

**`targets=`, a distribution per row.** `lesson(observations, targets=p)` takes `p` of shape
`(rows, actions)` in place of labels: nonnegative, each row summing to one (with several motor
slots, each slot's columns side by side, each slot's summing to one). The nudged phases pull the
motor neurons toward `p` as they pull toward a label's one-hot row, and a one-hot `p` teaches as
its label does.

- A distribution has no single answer to agree with: under `learning_surprise` every row of
  targets is taught.
- An episodic memory records no demonstration from targets.
- A brain with `recall_tokens` or `learning_rehearsal` refuses them: both read a single label.

**`weights=`, one per row.** A nonnegative number per row scales that row's pull, and with it the
row's share of the update: weight one is the lesson without weights, weight zero teaches the row
nothing. A lesson whose rows all weigh zero is the lesson of no row: no teaching phase runs, and
the weights, the optimizer's history and its count of updates stay as they are, on a brain that
has learned as on a new one; an episodic memory records no demonstration for a row of weight
zero. Learned sensory fields also skip zero-weight frames. Positive weights scale the cortical
lesson, and each positive-weight frame supplies one ordinary observation to the fields.
Use weights to balance a curriculum, giving rare classes or critical positions more weight.
Under the [normalized point](#many-lessons-the-normalized-point-for-imitation) a weight common to
every row divides out, so the weights act through their ratios. Under `learning_surprise` the
weights of the taught rows apply. The rehearsal replays its rows at weight one, so a brain with
`learning_rehearsal` refuses weights other than one.

A common choice for classes of unequal size is the inverse of each class's share, so every
class pulls with the same total weight:

```python
student = Brain.compose(4, 3, modules=(16,), seed=2)
student.lesson(cues[[2]], targets=np.array([[0.6, 0.4, 0.0]]))   # 0.6 on action 0, 0.4 on 1
classes = np.array([0, 0, 0, 2])                                  # class 2 is rare
counts = np.bincount(classes, minlength=3)
weights = len(classes) / (3 * counts[classes])                    # rare rows weigh more
student.lesson(cues, classes, weights=weights)
assert student.last_learning["demonstrations"] == 4.0
```

Weights shift where the brain draws its boundaries, and too large a weight costs the common
classes. Choose them on held-out data with per-class accuracy
([evaluate without fooling yourself](#evaluate-without-fooling-yourself)).

## Curriculum and rehearsal

A curriculum is the order in which lessons come. Three rules of thumb:

- **Interleave what must be kept together.** Lessons on a new type move the same synapses the
  earlier types' answers rest on, so teaching types one after another can erase the earlier ones.
  Mixed batches avoid that.
- **Start simple where the task allows.** Short episodes, few distractors and clear cues first,
  then the full task. Check the earlier stages again after the later ones.
- **Rehearse when the order is fixed.** Where the types arrive one after another and cannot be
  mixed, `learning_rehearsal` replays earlier lessons beside the new ones (next section).

<a id="teach-several-types-in-sequence-rehearsal"></a>

### Teach several types in sequence: rehearsal

`learning_rehearsal=r` (opt-in, founder 0) replays earlier lessons alongside the new ones.

- **The reservoir.** A uniform sample of lesson rows, up to `LearnerConfig.rehearsal_capacity`
  (512 by default). Each row holds the latest moments its stream heard since a `reset` or
  `done`, followed by the moment it was taught on. The total **including the taught moment**
  is at most the recall memory's `capacity` (128 in a new brain; 64 without a recall memory).
- **The replay.** After each lesson `r` times the lesson's rows (at least one) are drawn. The rows
  of equally long episodes replay together on fresh streams, as after `reset`. They hear every
  moment before the last as a greedy `act` hears it (a learned code takes no step on them) and are
  taught at the last as a lesson teaches, under the same rule, so with `learning_surprise=True`
  only the rows the brain answers wrong move it. The memories are read under the present
  parameters, and a recall read's maps take their lesson with the cortex. Replay reads
  long-term records without writing them, deepening them or advancing their age.
- **The live streams.** Every stream then returns to the state it was in, the recall memory's
  slots, `told` and `focus` among it, and continues under the parameters the replay taught.
- **Limits.** A replayed lesson writes no demonstration to the episodic records. A refused act or
  lesson ends the replay (`rehearsal_refused` in `last_learning`) while the lesson that called it
  stands. An episode begins on fresh streams, so slots that `reset(keep=("slots",))` carried over
  from an earlier episode are not replayed with it.

The reservoir (`Brain.rehearsal_moments` and `rehearsal_labels`, with `rehearsal_seen` and
`rehearsal_draws`) and the streams' episodes are saved with the brain, the reservoir also while
rehearsal is retuned off. A rate retuned above zero keeps the streams' moments from then on, so an
episode in progress is replayed from the moments heard after the retune. A grown brain starts the
reservoir afresh, a grafted one keeps this brain's.

```python
rehearsing = Brain.compose(7, 4, seed=0, learning_rehearsal=1.0)
assert rehearsing.learner.config.rehearsal == 1.0 and not rehearsing.rehearsal_moments
```

Compare it with the types taught interleaved (the upper control) and in sequence without
rehearsal (the lower control) at matched lesson counts. On look back's three cues taught in
sequence (first, then last, then second, 600 lessons each; the
[sequence battery](../benchmarks/sequence/README.md#cues-taught-in-sequence-238), six development
and six fresh founders):

| Arm | First cue | Last cue |
| --- | --- | --- |
| rehearsal, `r=1` | 0.994 to 1.000 | 0.968 to 1.000 |
| interleaved | 0.998 to 1.000 | 0.998 to 1.000 |
| in sequence without rehearsal | 0.32 to 0.74 | 0.58 to 0.95 |
| in sequence, 3,600 lessons | 0.40 to 0.85 | 0.49 to 0.90 |

The row without rehearsal reads the development founders; the others read both sets. With
rehearsal the newest cue reads 1.000 on the development founders. More lessons alone do not keep
the earlier cues. A life with rehearsal takes about 3.1 times as long, because the replayed rows
settle in small batches, one per episode length.

## Teach on the brain's own path

A brain that only watches a demonstrator learns the states the demonstrator visits. Once it acts,
its own small errors lead it to states no lesson covered, and the errors compound over an
episode. Labels on the states the brain itself reaches cover exactly those. The recipe is DAgger
(Ross, Gordon and Bagnell 2011):

1. Bootstrap by watching: teach the demonstrator's moves with `lesson` and execute them.
2. Let the brain act with `brain.act(observation, greedy=True)` and execute its own move.
3. Have the demonstrator label that same observation and teach it with
   `brain.lesson(observation, label)`.

A greedy act holds nothing for reward, so the lesson is legal. Each batch row below is one
stream:

```python
def observe(position):  # a one-hot position on a line of five cells
    return np.eye(5)[position]

def demonstrator(position):  # the policy the brain watches: 1 steps right, 0 steps left
    return (position < 2).astype(np.int64)

def move(position, action):
    return np.clip(position + np.where(action == 1, 1, -1), 0, 4)

pupil = Brain.compose(inputs=5, actions=2, seed=0, teaching="normalized", recall=False)
position = np.full(32, 2)  # 32 streams, one per batch row, starting in the middle
for moment in range(32):  # bootstrap by watching: the demonstrator's moves are executed
    label = demonstrator(position)
    pupil.lesson(observe(position), label)
    position = move(position, label)
cells = np.arange(5)
assert (pupil.predict(observe(cells)) != demonstrator(cells)).any()  # cells it never saw

pupil.reset()  # new streams, starting anywhere
position = np.random.default_rng(0).integers(0, 5, 32)
for moment in range(32):  # then the brain's own path
    shown = observe(position)
    action = pupil.act(shown, greedy=True)  # its own move is executed; nothing awaits reward
    pupil.lesson(shown, demonstrator(position))  # the demonstrator labels the state reached
    position = move(position, action)
assert (pupil.predict(observe(cells)) == demonstrator(cells)).all()
```

Watching alone, the pupil copies the two cells the demonstrator visits and answers the others
wrongly; on its own path it reaches those cells and learns them.

Teach before acting on the same observation, as `step(..., teacher=labels)` orders them: an act
writes its moment to the recall memory, and a lesson after it reads that moment before its
successor is written. With surprise lessons (a new brain's default) a row the brain answers right
is judged and skipped, so the lesson corrects only where the brain would go wrong. The pupil
above has no recall memory, so its order does not matter.

**The first round on the brain's own path** usually costs some of what watching taught: a brain that
fails early takes its lessons from the moments before a failure, and the ordinary moments go
untaught. On the [cart-pole chamber](../benchmarks/coaching/README.md) every founder fell to 0 held-out
starts of 32 after that round, and two of three stood at 32 by the fourth.

**Corrections beside watched episodes, or many streams.** Two recipes hold the gain from the first
round. In the first, the brain plays each of its own episodes without lessons, and the episode is
then taught as one correction heard beside earlier watched episodes at a lower lesson weight:
`cadence.speech.correct.Rehearsal`, the correction of the
[speech guide](speech.md#adapting-to-a-speaker). Three watched episodes at weight 0.25 put ten
founders of twelve at 32 of 32 after the first round, where the correction alone reads one. In the
second, the brain practises on many poles at once, one a stream, and every lesson holds a row of
each ([the readings](../benchmarks/coaching/README.md#corrections-beside-watched-episodes-and-many-streams)).

```python
import numpy as np

from cadence import Brain
from cadence.speech.correct import Rehearsal

rng = np.random.default_rng(0)
pupil = Brain.compose(inputs=6, actions=2, seed=0)
bank = Rehearsal(rows=3, weight=0.25)
for _ in range(3):  # watched episodes: their moments and the demonstrator's answers
    moments = rng.uniform(0, 1, (20, 6))
    bank.remember(moments, (moments[:, 0] > 0.5).astype(int))
own = rng.uniform(0, 1, (15, 6))  # one of the pupil's own episodes, played without lessons
heard = bank.correct(pupil, own, (own[:, 0] > 0.5).astype(int))
assert heard["streams"] == 4
```

**Leave a policy that works alone.** At the `"deep"` point a lesson moves a synapse about as far
when the answer is nearly right as when it is wrong, so a lesson given after the brain has the skill
can take it away again. Teach after a life of the brain's own only if that life failed, and end the
school once enough lives in a row succeeded. The weights that passed are then the weights that live
on:

<!-- not-run: the world and the demonstrator are your own -->
```python
passed = 0
while passed < 50:
    life = live_alone(brain)        # its own greedy moves; every moment is kept with the right answer
    kept.append(life)
    if life.succeeded:
        passed += 1                 # no lesson: this policy works
    else:
        passed = 0
        teach(brain, kept)          # two passes over the moments of all lives so far
```

How many are enough follows from the failures you can accept: after N good lives in a row fewer than
about 3 in N fail (at 95%), 15% for twenty and 6% for fifty. Read on a Stone Age survival game whose
scripted player is the demonstrator (three lives watched first, then this school; a life succeeds when
it reaches the tenth day), in 50 lives each without a lesson after the school:

| School | Lives of its own | Founders that reach the cap in 45 of 50 or more | Lives at the cap |
| --- | --- | --- | --- |
| a lesson after every life, 22 lives | 22 | 8 of 12 | 474 of 600 |
| a lesson after every life, as many lives as the next row took | 32 to 82 | 10 of 12 | 541 of 600 |
| a lesson after a failed life, until twenty in a row succeeded | 32 to 82 | 10 of 12 | 583 of 600 |
| the same, until fifty in a row succeeded (twelve other founders) | 60 to 117 | 12 of 12 | 596 of 600 |

So more lives help, and the rule says when they are enough. In the second row one founder reads 1 of
50: it had reached the cap in 14 of its last 17 lives, the last one included, and the lesson after
that life took the skill away. In the third the weakest founder reads 44.

**Read agreement per answer.** A watch that stops once the brain agrees with the demonstrator on
a share of moments can stop on the commonest answer alone: a brain that scans everywhere agrees
with a demonstrator that mostly scans. Count each answer's agreement apart, and let the watch run
whole episodes ([every answer is the majority class](#every-answer-is-the-majority-class)). Take the labels from the
demonstrator the brain watched: corrections from a different policy after a bootstrap by watching
lower the agreement with the watched demonstrator
([issue 215](https://github.com/muellerberndt/cadence/issues/215)). Teach many rows at once at the
normalized point ([many lessons](#many-lessons-the-normalized-point-for-imitation)).

### A nursery before life

A brain that will [live on reward](life.md#learning-during-a-continuing-life) needs no school where a
few lucky acts already pay. A body has to walk before it can arrive anywhere, and that is quicker
shown than found. The brain moves the body alone for a while, then the teacher shows the way on from
where it got to, each answer a lesson on the present view:

<!-- not-run: the body, its senses and the teacher are your own -->
```python
for moment in range(10_000):
    if moment % 50 == 0:
        goal = new_direction()
    if moment == 8_000:                           # the last fifth in small steps
        config = walker.learner.config
        walker.retune(learning=replace(config, eta=config.eta / 10, eta_bias=config.eta_bias / 10))
    view = senses(body, goal)
    act = walker.act(view, greedy=True)
    if moment % 1000 >= 200:                      # 200 moments alone, then 800 shown
        act = teacher(body, goal)
        walker.lesson(view, act)
    body.step(act)
walker.reset()                                    # the school is over
paid = None
while True:                                       # the life: a step and its reward, no lesson
    paid = [body.step(walker.step(senses(body, goal), reward=paid))]
```

Twelve spiders of twelve left this school walking. Alone, each turned to goals half a radian to three
radians away in a median of 32 moments, 155 turns of 156 in under 100. Their teacher takes 11 to 55.
What makes a school short and even:

- **The teacher starts from where the brain got to.** One that always moves the body shows only its
  own good states.
- **The senses speak the task.** A compass that reads the heading against the goal makes every goal
  one skill. Taught toward one heading by an absolute compass, a walker holds no other.
- **The rare act is asked for as often as it lasts.** A turn is over in 50 moments. With a goal every
  500 moments one lesson in ten shows a turn, and the gait is learned long before the turn.
- **The last lessons are small.** A lesson at the `"deep"` point moves a synapse about as far when the
  answer is nearly right as when it is wrong, so the last few goals outweigh all before them. Taught
  at the full step to the end, 4 brains of 12 left with a turn to one side unlearned.
- **An act is always shown the same way.** This teacher turns in whole steps. One that spread half a
  turn over several steps answered the same view differently each time, and no brain learned it.
- **Nothing beside the senses that the task does not need.** With a heard history
  (`history_decays`) the spider gave half of the teacher's answers after 6,000 moments, without it 93%.
- **What the life needs is composed at birth.** `apical` is fixed then, and lessons learn under it.
- **The brain is examined alone**, moving greedily, on every kind of task, before its life begins. A
  turn that is slow on leaving the school is slower in a life, where acts are drawn.

## Self-play and expert iteration

When no teacher knows the answer, the brain can improve on its own play. The pattern has three
parts:

1. **Play.** The brain acts in the task, against the world or against a copy of itself.
2. **Improve.** Something turns its choices into better ones: a lookahead search over a model of
   the task, the final result of the game credited to the moves that led to it, or a stronger
   frozen copy that answers the same positions.
3. **Distill.** Teach the improved choices with `lesson(observations, targets=...)`, a
   distribution over actions per position, or with labels where the improvement names one move.

Repeat. The brain's play reaches the positions it will meet, and the improvement makes each
lesson a little better than the brain was. Here a one-step lookahead over a known model of a
line world improves the moves of a brain that should walk to the right end:

```python
def improve(position):  # a lookahead: score each move by how close it lands to cell 4
    scores = np.stack([-np.abs(4 - move(position, a)) for a in (0, 1)], axis=1).astype(float)
    shares = np.exp(scores / 0.5)
    return shares / shares.sum(axis=1, keepdims=True)   # a distribution over the two moves

walker = Brain.compose(inputs=5, actions=2, seed=0)
rng = np.random.default_rng(0)
position = rng.integers(0, 4, 16)                       # 16 games at once, one per row
for moment in range(40):
    seen = observe(position)
    walker.lesson(seen, targets=improve(position))      # distill the improved choice first
    action = walker.act(seen, greedy=True)              # then play the brain's own move
    position = move(position, action)
    position = np.where(position == 4, rng.integers(0, 4, 16), position)  # a finished game restarts
assert (walker.predict(observe(np.arange(4))) == 1).all()
```

For two-player games, keep the opponent fixed while the learner trains: a saved copy
(`Brain.load`) or `copy.deepcopy(brain)`. Promote the learner to be the next opponent only when it
beats the fixed one over enough games, and keep earlier opponents in the pool so the brain does
not forget how to beat them.

## Choosing rates and steps

Start with the defaults. A new brain sets its teaching point, its rates and its width scaling
for you. Change one thing at a time, and compare against the default on held-out data.

### Which teaching point?

The teaching point sets how big a lesson's steps are. Name it at `compose` or move a living brain
with `retune(teaching=...)`.

| Point | Steps | Use it for |
| --- | --- | --- |
| `"deep"` | the normalized steps, a floor relative to each projection, nudged phases that run their whole budget (32 sweeps) | a new brain with the recall memory (its default), and every brain with several `modules` |
| `"normalized"` | 0.003 and 0.0003 under a running RMS of each synapse's contrast | many lessons, as in imitating a demonstrator from thousands of rows |
| `"founder"` | 0.5 and 0.05 on the raw contrast | few lessons; the default of a brain composed with `recall=False` |

```python
few = Brain.compose(4, 2, seed=0, recall=False)                 # "founder": big steps
many = Brain.compose(4, 2, seed=0, teaching="normalized")       # small, normalized steps
assert few.describe()["genes"]["teaching"] == "founder"
assert Brain.compose(4, 2, seed=0).describe()["genes"]["teaching"] == "deep"
many.retune(teaching="deep")                                     # move a living brain
```

### Lesson size and count

- **Rows per lesson.** At the normalized point about 32 rows per lesson; with lessons of 8 rows a
  rate of 0.001 does as well, and a rate of 0.01 overshoots
  ([many lessons](#many-lessons-the-normalized-point-for-imitation)).
- **How many lessons.** Stop when held-out accuracy stops rising. More lessons on rows the brain
  answers right add nothing under surprise lessons and can harm without them.
- **Wide brains.** Above an association of 64 neurons a new brain scales its steps to its width by
  itself ([wide brains](tune.md#wide-brains)). With surprise lessons in a wide brain add
  `learning_surprise_share=True` ([in proportion to the surprise](#in-proportion-to-the-surprise)).
- **Reward rates.** `actor_eta` and `actor_eta_bias` belong to outcomes, the teaching point to
  lessons, and `temperature` to both ([actor rates](reward.md#actor-rates)).

### Lessons only where the answer differs

`learning_surprise=True` at `compose` (`LearnerConfig(surprise=True)` for a learner) teaches only
the rows whose answer differs from the label. The founder is `False`, and a new brain with the memory
holds `True`.

- A standalone learner judges by its free phase, which runs on every row; agreeing rows get no
  nudged phase and no update.
- A caller holding the answer passes `step(drive, labels, answer=...)`, and agreeing rows are
  dropped before the free phase.
- The composed brain passes the act it would issue, warm from the stream. With an
  [episodic vote](memory.md#one-choice-for-acting-teaching-and-imagining) that act includes the
  vote, so rows the memory answers are never taught to the cortex.

The report adds `agreed_presentations`, `LearnedState.taught` marks the taught rows, and an
episodic memory records only those demonstrations.

A row of several motor slots agrees only where every slot does, so a brain of twelve slots that
answers ten of each row's as shown reports no agreed row and skips none. The composed brain's
report also holds `agreed_slots`: the slots its answer gave as shown, counted over every row of
the lesson (with one slot, the agreed rows; with `recall_tokens`, a row whose label names no token is
taught at every lesson and counts no agreed slot). `agreed_slots / (attempted_presentations * slots)`
is the share of the answer that is right. It reads zero where the lesson judges no row: under
`learning_surprise=False` and for `targets`.

**By slot, opt-in: `learning_surprise_slots=True`** (with `learning_surprise=True`;
`LearnerConfig(surprise=True, surprise_slots=True)` for a learner). By rows, a row that is wrong
in one slot is taught in every slot: a brain of two hundred slots that answers nine in ten of them
as shown skips no row and pulls every slot of every row, the ones it had right too. By slot, a
taught row pulls only the slots whose answer differs from their label. A labelled slot the answer
already gives as shown is left open at that row, as
[a slot the lesson leaves open](#a-slot-the-lesson-leaves-open) is: its target is what the slot
says in the lesson's own free phase, the pull on it is zero, and no synapse learns that answer
again from the row. A row that agrees in every slot stays untaught.

```python
import numpy as np
from cadence import Brain

by_slot = Brain.compose(8, 12, slots=(3, 3, 3, 3), seed=0, recall=False,
                        learning_surprise=True, learning_surprise_slots=True)
rows = np.eye(8)[[2, 5]]
shown = np.array([[0, 1, 2, 0], [2, 2, 1, 0]])        # one label per slot
report = by_slot.lesson(rows, shown)
# the slots pulled: the labelled slots of the lesson less the ones the answer gave as shown
assert report["taught_slots"] == 2 * 4 - report["agreed_slots"]
assert by_slot.describe()["genes"]["learning_surprise_slots"] is True
```

- The report adds `taught_slots`, the slots the lesson pulled. `agreed_slots` counts as before.
- The slots are judged by the answer the rows are judged by: the act the composed brain would
  issue, a caller's `answer`, or the lesson's free phase. With `recall_tokens`, a row whose answer
  is no token is taught in every slot. `targets` are not judged and teach every slot. A slot the
  caller leaves open stays open.
- With `learning_surprise_share=True` the step is scaled by the share of the lesson's labelled
  slots it taught, in place of the share of its rows.
- `retune` switches it in a living brain. A brain of one slot is unchanged: its row is its slot.
  A lesson of several slots runs its phases in turn; the lesson in one compiled call
  (`learning_compiled_moment`) is a lesson of one slot.
- A saved brain names the feature `learning_surprise_slots`, and its learner's checkpoint the
  format `cadence-checkpoint/7`: a library without the setting refuses the file by name where it
  would otherwise teach every slot. `Lives` refuses the setting by name.

No chamber of the library has read it. It is for lessons of many slots in which most slots of a
row are already right, where the row rule keeps teaching what the brain holds.

Select surprise lessons where a readout saturates under lessons it answers correctly, or where
streams are shown row by row for many passes;
[benchmarks/stream_words](../benchmarks/stream_words/README.md) uses it with every-row lessons as
the control.

Under the [normalized point](#many-lessons-the-normalized-point-for-imitation), select it from the
first lesson of a long curriculum. Normalized steps do not shrink as an answer becomes right, so
lessons on rows the brain answers correctly keep driving the readout until the nudge stops
moving it. A lapse then leaves the answers on one action with no contrast left to undo it; the
reports show `scale_step` falling toward zero while answers stay wrong. Surprise from the first
lesson prevents that collapse (measured on a two-fact conjunction task,
[EXP-72](https://github.com/WGlynn/cadence-teachers/blob/main/experiments/EXP-72.md), Will Glynn).

### In proportion to the surprise

**Opt-in, `learning_surprise_share=True`.** A surprise lesson's contrast is read over the rows it
teaches, so a lesson with one wrong row of sixteen takes as large a step as a lesson with sixteen.
Under the normalized point that step does not shrink as the answers become right, and a few wrong
rows can undo what the others hold. With the share the step is scaled by the share of the
lesson's rows it taught: three wrong rows of eight move the net three eighths as far as eight
would. The contrast and the optimizer's running moments read the taught rows alone; the scale
applies to the normalized step, since the normalization would divide a scaled contrast out.

The share scales surprise lessons only; set it with `learning_surprise=True` at the normalized
point. On induction over a vocabulary of 128 at
width 1,024 in the [width sweep](../benchmarks/sequence/README.md#the-width-sweep-widthpy) (the
recall memory, the normalized point, each synapse's step scaled to its neuron's fan-in at width
64 through `Learner.synapse_rate`, 1,500 lessons, three development and six fresh founders):

- With the share every life ends at 0.95 to 0.99 held-out, and seven of nine keep every reading
  from 500 lessons on above 0.80; two dip once (to 0.18 and 0.77) and recover.
- Without it every fresh life collapses at least once after 500 lessons (to 0.01 to 0.29) and
  ends at 0.93 to 0.99.

### Many lessons: the normalized point for imitation

For a brain that learns a demonstrator's policy from many lessons, compose it with
`teaching="normalized"` or move a living brain there with `retune(teaching="normalized")`, and
teach about 32 rows per lesson. The point sets the teaching learner's steps to 0.003 and 0.0003
under a running RMS of forgetting 0.99 and floor 1e-4, momentum 0.9. With lessons of 8 rows a
rate of 0.001 does as well; a rate of 0.01 overshoots.

- **Few lessons.** The founder's larger steps acquire faster. In an instrument that teaches a
  chain of steps from a few hundred corrections, the normalized point lowered the taught chain's
  success, and in the token-binding chamber it lowered the held-out answers of the content-memory
  arms at long budgets ([issue 215](https://github.com/muellerberndt/cadence/issues/215),
  [issue 218](https://github.com/muellerberndt/cadence/issues/218)). Measure both on the task.
- **Answers that are right.** Past that point, teach with `learning_surprise=True`
  ([lessons only where the answer differs](#lessons-only-where-the-answer-differs)).
- **The working trace.** At its composed amplitude of 3.0 it lowers teaching fidelity in a
  continuing stream school. Applications that bootstrap by imitation may lower
  `working_memory_amplitude` (0 or 0.3).
- **The actor.** The point sets the teaching learner alone; the actor keeps its rates. Normalizing
  the actor as well kept the reward stream's re-adaptation after a contingency change below its
  contract ([issue 131](https://github.com/muellerberndt/cadence/issues/131)).

### Rates under normalization

With `normalize > 0` each plastic efficacy and bias keeps a running second moment of its raw
signal. Before masks, synapse rates, tying and clipping, the increment is

```text
increment = rate * signal / (sqrt(bias_corrected_second_moment) + floor)
```

with `rate` = `eta` or `eta_bias`, `signal` the raw contrast (its bias-corrected mean under
`momentum`; the second moment always reads the raw contrast) and `floor` = `normalize_floor`. A
first update is `rate * g / (abs(g) + floor)`, so a consistent signal well above the floor steps
by about the rate whatever its size; changing signals can step above it. Momentum with RMS is an
Adam-style update.

A constant floor is no reference for every synapse at once. Credit that reaches a region several
synapses from the output is orders of magnitude fainter than the readout's, so the floor that
keeps the readout's quiet synapses swallows the deep region's whole signal. `normalize_relative`
above zero replaces it by a floor of that share of each synapse's projection (the block of
synapses between its two neuron ranges; a bias reads its range): every projection steps at about
the rate on its own scale, the faint one as the strong one, and a synapse quieter than its
projection steps less. It needs `normalize` above zero. The teaching point `"deep"` sets it at
0.1, with or without the [apical compartment](anatomy.md#the-apical-compartment), the other points
keep `normalize_floor`, and `LearnerConfig.normalize_relative` sets it for an expert
configuration.

The founder point's rates (`eta=0.5`) are unnormalized; normalized at those rates, steps can dwarf
the raw signals and saturate the outputs. Retune `eta` and
`eta_bias` together through an expert `learning=LearnerConfig(...)`; a development sweep might
start at `eta` 0.001 to 0.003, checked against acquisition, retention and actual step sizes.
`LearnerConfig` warns when `normalize > 0` and `eta` or `eta_bias` exceeds 0.05; smaller rates can
also fail. The actor has a step of its own ([actor rates](reward.md#actor-rates)).

## Save, load and resume

`brain.save(path)` writes the whole brain: weights, the optimizer's history, every memory, the
streams' state, the random state and an action that awaits its outcome. `Brain.load(path)`
continues the same life, so training can stop and resume at any moment.

```python
brain.save("training.npz")
resumed = Brain.load("training.npz")
assert np.array_equal(resumed.predict(cues), brain.predict(cues))
resumed.lesson(cues, labels)                     # training continues where it stopped
```

- **Pending outcomes.** A brain saved while a sampled action waits for its reward loads with that
  action pending. Report the outcome once, to the loaded brain
  ([reset and save](life.md#reset-and-save)).
- **The environment is yours to save.** The brain does not save the world it lives in. Save the
  environment's state, and the rows' order, beside the brain.
- **Keep checkpoints to choose from.** Save a copy at a declared schedule, score each copy on the
  same held-out data, and report which copy you chose and why. A later copy is not always the
  better one.
- **Another machine.** `Brain.load(path, backend="cpu")` brings a brain trained on a device back to
  the CPU in float64 ([backends](backends.md#what-runs-where)).

## Evaluate without fooling yourself

A number is only as good as the test behind it.

- **Hold data out.** Split a held-out set before you choose any setting, and never teach on it.
  Tune on a separate development set.
- **Test the right thing.** `predict` and `accuracy` answer each row from rest, without memories:
  they test the weights. A task that needs memory is tested through `act`, `step` or `live` on a
  continuing stream. Compare a greedy `act` with `predict` to see what the memories add.
- **Use enough samples.** An accuracy over `n` held-out answers has a standard error of about
  `sqrt(p * (1 - p) / n)`: at 50 answers and 0.8 that is 0.06. Two runs that differ by less than
  two standard errors have not been told apart.
- **Use several seeds.** A brain's founder seed changes its result. Report the mean over seeds,
  with the least and the largest.
- **Add noise.** Test on observations a little different from the ones taught, so a brain that
  memorised exact inputs shows it.
- **Compare with a control.** Always answering the commoner class, a linear model, the task's
  simplest solver ([evaluate a brain](evaluate.md)).
- **Look per class.** Overall accuracy hides a rare class answered wrong every time.

```python
rng = np.random.default_rng(1)
which = rng.integers(0, 4, 200)                           # 200 held-out answers
held_out = cues[which] + 0.2 * rng.standard_normal((200, 4))   # noisy versions of the cues
truth = labels[which]
correct = brain.predict(held_out) == truth
accuracy = correct.mean()
error = np.sqrt(accuracy * (1 - accuracy) / len(correct))     # its standard error
per_class = {c: round(float(correct[truth == c].mean()), 2) for c in (0, 1)}
majority = max(np.mean(truth == 0), np.mean(truth == 1))       # always the commoner answer
print(f"held out {accuracy:.2f} ± {2 * error:.2f}, per class {per_class}, control {majority:.2f}")
```

## When training goes wrong

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| Every answer is the commoner class | class imbalance | [weights; compare every-row and surprise lessons](#every-answer-is-the-majority-class) |
| The error falls in the first lessons, then stays flat far above repeating what was sensed | what the answer repeats has no path to the motor region, or is asked one moment early | [the value path on a state sensed first](#the-error-falls-fast-and-then-stays-flat) |
| A brain that answered well gets worse as training continues | steps too large for a trained brain | [smaller steps, surprise lessons](#a-trained-brain-gets-worse-with-more-training) |
| After long reward training the greedy answer is the same for every observation | the motor neurons saturated at a raised `actor_eta` | [the composed rate](#reward-training-pins-the-answer) |
| `predict` answers right, `act` answers wrong, and lessons do not change the act | a deep brain with two stable states for one observation | [teach inside the stream](#a-deep-brain-whose-lessons-do-not-reach-its-act) |
| Accuracy stays at chance and the report shows `free_budget_exhausted` | the free phase did not settle | [finite free phases](settling.md#finite-free-phases-that-run-out-of-budget) |
| The actor learns a zero reward from lessons given through `step` | `step(teacher=...)` issues a reward-eligible action | [a supervised-only stream](#a-supervised-only-stream) |

### Every answer is the majority class

When one class is much commoner than another, most of each lesson's pull goes to the common
class, and a brain can settle on answering it everywhere. Overall accuracy then looks good while
the rare class is never answered. Read per-class accuracy, then:

- weigh the rows by the inverse of their class's share (`weights=`,
  [above](#teach-a-distribution-weigh-the-rows)). The weight moves accuracy from the common class
  to the rare one and does not add to both: on the
  [scan-and-fire chamber](../benchmarks/coaching/README.md#the-scan-and-fire-chamber) (the
  commonest answer 73% of the moments, six founders) inverse weights raised the rarest answer on
  the two weakest founders from 0.74 and 0.83 to 0.92 and 0.93 and lowered the commonest from 0.91
  to 1.00 to 0.83 to 0.96, and unweighted lessons agreed best overall (0.90 to 0.98);
- compare `learning_surprise=False`, which teaches every row, the right ones too: on the
  same chamber it agreed best overall (0.97 to 0.99 against 0.90 to 0.98) and raised the weakest
  founder's rare answer from 0.74 to 0.87. Over a long curriculum at the normalized point,
  teaching rows the brain answers right can collapse it
  ([lessons only where the answer differs](#lessons-only-where-the-answer-differs)), so read
  both on the task;
- or sample the lessons so every class appears about equally often.

### The error falls fast and then stays flat

A brain with many motor slots is taught what comes next in a stream that mostly continues: the next
bar of a pattern, the next frame of a scene, the next row of a log. Its error falls steeply in the
first lessons and then stays where it is, however long the training runs. Read the curve against
two controls that need no brain:

- **the commonest answer of each slot**, whatever was sensed. A brain at this level has learned how
  often each answer occurs and nothing of what it senses;
- **persistence**: the answer is what was just sensed. Where the stream mostly continues, this is
  the level to reach first.

A brain that stays between the two carries part of what it senses to its answer and loses the rest.

**What the answer repeats needs a path.** The regions between the senses and the motor region learn
which answer a moment deserves. They are a narrow place for content to pass through: the error
follows the width of the narrowest region, and more lessons do not lower it. The recall memory
carries content. [The learned value path](memory.md#the-learned-value-path-opt-in) reads a held
token straight to its motor neuron, so the regions are left with what changes. Two conditions keep
the path in place, and each is refused with a `ValueError` where it fails:

- the tokens are in the recall values: no learned code, or a learned code at least as wide as the
  observation. A narrower code is a narrow place of its own;
- every slot of a lesson has a label. A slot with no answer at a moment is taught what it last held;
  it is not left [open](#a-slot-the-lesson-leaves-open).

Answer either refusal by widening the code or labelling the slot. A brain composed without
`recall_tokens` is not refused, and the curve above is what it learns. The path's gains start at
zero, and lessons raise them about as fast in a brain of many motor slots as in a brain of few
([its lesson](memory.md#the-learned-value-path-opt-in)).

**Sense first, then ask.** The memory a moment reads holds the moments before it. A brain that
answers at the moment it first senses a state reads the state before that one, so on a slot that
just changed the path gives the value from before the change, one moment late. Give the state a
moment of its own, then teach and ask on the same observation: the memory then holds the state the
answer repeats. `lesson` warns about this order, because a read that should find an earlier moment
finds the present one. Here the present one is what is asked for.

```python
import warnings

SLOTS, VALUES = 8, 4                                   # a state of eight slots, four values each
TOKENS = SLOTS * VALUES


def streams(count, length, seed):                      # each stream keeps its state; now and then one slot changes
    draw = np.random.default_rng(seed)
    out = np.empty((count, length, SLOTS), dtype=int)
    out[:, 0] = draw.integers(0, VALUES, (count, SLOTS))
    for t in range(1, length):
        out[:, t] = out[:, t - 1]
        moved = np.flatnonzero(draw.random(count) < 0.15)
        out[moved, t, draw.integers(0, SLOTS, len(moved))] = draw.integers(0, VALUES, len(moved))
    return out


def sensed(state):                                     # one-hot per slot: observation i and action i are one token
    one_hot = np.zeros((len(state), TOKENS))
    one_hot[np.arange(len(state))[:, None], np.arange(SLOTS) * VALUES + state] = 1.0
    return one_hot


lessons_on, read_on = streams(32, 24, 1), streams(16, 24, 2)
usual = np.array([np.bincount(lessons_on[..., s].ravel(), minlength=VALUES).argmax() for s in range(SLOTS)])
commonest = float(np.mean(read_on[:, 1:] != usual))             # the commonest answer of each slot
persistence = float(np.mean(read_on[:, 1:] != read_on[:, :-1]))  # the state just sensed


def next_state_error(modules=(16,), sense_first=False, **memory):
    learner = Brain.compose(TOKENS, TOKENS, slots=(VALUES,) * SLOTS, modules=modules, seed=0, recall=True, **memory)

    def moment(state, answer=None):
        observation = sensed(state)
        if sense_first:
            learner.act(observation, greedy=True)      # the state is sensed: a moment of its own
        if answer is not None:
            learner.lesson(observation, answer)
        return learner.act(observation, greedy=True).reshape(len(state), SLOTS)

    order = np.random.default_rng(0)
    for _ in range(12):                                # 276 lessons
        rows = lessons_on[order.choice(len(lessons_on), 8, replace=False)]
        learner.reset()
        for t in range(rows.shape[1] - 1):
            moment(rows[:, t], rows[:, t + 1])
    learner.reset()
    return float(np.mean([moment(read_on[:, t]) != read_on[:, t + 1] for t in range(read_on.shape[1] - 1)]))


tokens = dict(recall_tokens=range(TOKENS), recall_gain=1.0)
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)    # the lesson after an act on the same observation is meant here
    narrow, wide = next_state_error(), next_state_error(modules=(64,))
    late, carried = next_state_error(**tokens), next_state_error(sense_first=True, **tokens)
print(f"commonest {commonest:.2f}, persistence {persistence:.2f}; a region of 16: {narrow:.2f}, of 64: {wide:.2f}; "
      f"the value path: {late:.2f}, on a state sensed first: {carried:.2f}")
assert carried < late / 2 and late < wide / 2 and wide < narrow < commonest
```

The example prints the commonest answer wrong on 0.75 of the slots and persistence on 0.01. One
region of 16 between the senses and the motor region stays at 0.48 and one of 64 at 0.28. The
value path reads 0.05 asked as the state is first sensed, and 0.01 on a state sensed first.

### A trained brain gets worse with more training

Large steps that suit a newborn can move a trained brain past what it knew. Signs: held-out
accuracy rises, then falls or swings; `scale_step` in the lesson report stays large while answers
are right.

- Keep surprise lessons on, so right answers are not taught again.
- Teach only after an attempt that failed, and stop once enough in a row succeeded ([leave a policy
  that works alone](#teach-on-the-brains-own-path)).
- Move to smaller steps: `retune(teaching="normalized")`, or `"deep"` for a deep brain.
- At the normalized point in a wide brain, add `learning_surprise_share=True`.
- Let rewards work on at the composed `actor_eta`, beside `apical=0.1` ([the settings of a
  life](life.md#the-settings-of-a-life)).
- Keep the last good checkpoint and compare against it.

### Reward training pins the answer

At an `actor_eta` far above the composed 0.1 a long life of rewards can settle the policy on one
action, with the motor neurons at the limits of their activation. There a nudge has no slope: the
greedy answer is the same whatever the observation, and the contrast that would move it back is
near zero. The reward report shows `saturation` near 1 and `trace` near 0. Live at the composed
rates, or at 0.3 beside `apical=0.1` ([actor rates](reward.md#actor-rates)).

```python
calm = Brain.compose(inputs=4, actions=2, seed=0)
assert calm.describe()["genes"]["actor_eta"] == 0.1
```

### A deep brain whose lessons do not reach its act

A brain of several regions can hold two stable states for one observation: one it reaches from the
stream it lives in, one it reaches from rest. A lesson teaches the state the next act settles from,
so teach inside the same stream the brain acts in: the same rows, without a `reset` between the
acts and the lessons. A lesson after `reset` or on streams that have not acted starts from rest.
For a deep brain use `teaching="deep"` (a new brain's default): its nudged phases run their whole
budget, and the contrast stays a good estimate of the gradient down to the lowest region. A
standalone `Learner` takes the stream's state as `warm=`.

To see whether a brain answers differently in its stream than from rest, compare a greedy `act`
with `predict` on the same rows:

```python
in_stream = brain.act(cues, greedy=True)       # inside the stream, with memories
from_rest = brain.predict(cues)                # each row from rest, without memories
print("stream and rest agree on", float((in_stream == from_rest).mean()))
```

### A supervised-only stream

`step(teacher=...)` issues a reward-eligible action, so the next `step` without a reward teaches
the actor and critic a zero outcome. For demonstrations with no reward protocol, read context with
greedy actions and teach the learner on the memory-bearing drive of
`stimulus(observations, *, memory=True)`:

```python
supervised = Brain.compose(4, 2, modules=(16, 8), seed=7)
supervised.act(cue_now, greedy=True)       # advance context without reward eligibility
_, lesson_work = supervised.learner.step(supervised.stimulus(cue_next), np.array([1]))
assert supervised.act(cue_next, greedy=True).shape == (1,)
```

Direct learner calls leave `Brain.last_learning` untouched; keep their report. Finish any
outstanding real outcome before a reward-driven life switches to greedy actions.
