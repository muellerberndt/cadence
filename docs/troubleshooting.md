# Troubleshooting

Short answers to the problems builders meet first, each linking the page that owns the topic.
[Common missteps](evaluate.md#common-missteps) lists the ways a good-looking number can be wrong.

## Install and run

**`pip install cadence-net==1.0.0rc1`, then `import cadence`.** Python 3.11 or newer and NumPy are
the only requirements.

**Do I need a GPU?** No. A new brain runs on the CPU unless its size makes a GPU faster and one
is installed (`[accel]` for CUDA, `[apple]` for MLX); then it takes the GPU in float32 by itself.
`[fast]` adds Numba and SciPy for the CPU. `backend="cpu"` keeps a brain in NumPy float64
([which backend](backends.md#which-backend-should-i-use)).

**Two runs read different numbers.** For a bitwise comparison, use `backend="cpu"`, the same
seeds, machine, libraries and [thread settings](backends.md#a-reloaded-brain-and-blas-threads).
Automatic backend selection can put a larger brain on a device in float32.
A new brain also holds the recall memory with the
settings of [what `recall=True` gives a new brain](memory.md#what-recalltrue-gives-a-new-brain):
`recall=False` composes it without the memory, and `recall_founder=True` with the memory at its
founders. A saved brain keeps what it was saved with.

**A world paid by reward alone reads lower than without a memory.** That is a stated cost
([what the composition gives up](memory.md#what-the-composition-gives-up)): pass `recall=False`.

**Which interface do I want?** `Brain.compose(..., arousal=True)` and `brain.live(...)` for one
continuing stream; `step` for explicit teaching, batches or learning from every outcome. Other
contracts are in the [specialist guides](README.md#by-situation).

## Training

**`ValueError: lesson batch must match the live streams`.** Once a brain has acted on a batch,
lessons and acts take that many rows until `reset()`
([observations, actions and streams](start.md#2-observations-actions-and-streams)).

**`RuntimeError` from `lesson`.** A sampled action awaits its outcome: deliver the outcome with
`step` or `live`, or replace the action with a greedy `act`
([supervised lessons](teach.md#supervised-lessons)).

**`RuntimeError: feedback needs a preceding action` from `live(..., reward=...)`.** A reward pays
the action the brain sampled at its previous `live`; a greedy `act` samples nothing and awaits no
outcome. Call `live(observation)` once, then pass each reward with the next observation
([which call](start.md#5-which-call-should-i-use)).

**Every answer is the commoner class.** Class imbalance; weigh the rows and read per-class
accuracy ([the fix](teach.md#every-answer-is-the-majority-class)).

**The error falls in the first lessons and then stays flat.** Compare it with the commonest answer
of each slot and with persistence. What the answer repeats needs the recall value path, on a state
sensed as a moment of its own
([the fix](teach.md#the-error-falls-fast-and-then-stays-flat)).

**A trained brain gets worse as training continues.** Its steps are too large for what it holds
([the fix](teach.md#a-trained-brain-gets-worse-with-more-training)).

**`predict` answers right, `act` answers wrong, and lessons do not help.** Teach inside the stream
the brain acts in ([a deep brain whose lessons do not reach its act](teach.md#a-deep-brain-whose-lessons-do-not-reach-its-act)).

**The motor learns but a hidden region stays unchanged.** Set `learning_credit_window=15` and
compare the motor's reported contrast with the region's voltage and activation contrasts.
A missing return path is a wiring problem. If a region receives voltage contrast but its
activation hardly moves and its slope is low, inspect its ordinary input and bias. If its
slope is healthy but it receives little voltage contrast, inspect the returning projections
and the finite teaching budget. Do not treat a larger motor force as a fix for all three.
[Deep-brain checklist](deep-brains.md) · [How to read the fields](settling.md#measuring-credit-and-limiting-taught-drive)

**A high feedback gain changes free answers, or better credit fails to improve the task.**
Do not promote the setting on the contrast alone. Compare free answers on untrained
inputs and record the cost and refusals of both signs. Raising return around a fixed
operating point can be useful for the lesson, while raising its standing current can
change the act or saturate the receiver. Keep recall and learned context in the ordinary
play path. For a delayed decision, compare two histories with the same recent inputs
and different older cues. If changing the old cue barely changes what reaches the deciding
region, test the trace and recall read before trying more teaching gain. Making a lesson
louder cannot supply missing context.
[Teaching-only apical transport](settling.md#transporting-a-correction-without-amplifying-ordinary-return).

**A `RuntimeWarning` about a lesson on the observations the brain just acted on.** Teach first,
then act ([supervised lessons](teach.md#supervised-lessons)).

**A brain of many motor slots is taught at every row, and what it already answered wears away.**
With several slots `learning_surprise=True` judges rows: a row that is wrong in one slot is
taught in all of them, so at a few hundred slots almost no row is skipped and every lesson pulls
the slots that were right. `learning_surprise_slots=True` pulls only the slots whose answer
differs from their label; `taught_slots` in the lesson report counts them
([lessons only where the answer differs](teach.md#lessons-only-where-the-answer-differs)).
One application measured the wearing away
([step 5 of the tutorial](tutorials/minimal-techno.md#5-teach-the-slots-that-are-wrong)); no
chamber of the library has read it.

**A `RuntimeWarning` that credit transport admitted no factor.** `learning_credit_transport`
amplified nothing in any lesson of the window. The warning names what refused the latest: the
reference's residual against its tolerance, the candidates, a graph without an apical
compartment or a signed budget of no sweeps. Where the reference did not qualify, the lesson
is the ordinary one. Where it qualified and no candidate was admitted, the signed phases start
from that reference, which need not give the lesson of the mode switched off. Read
`credit_transport_refused` in the lesson report before comparing a run with transport against
one without
([teaching-only transport](settling.md#transporting-a-correction-without-amplifying-ordinary-return)).

**The error of a stream that mostly repeats stays above repeating the last moment.** Score the
moments that stay and the moments that change apart. If the ones that stay are wrong, the brain
lacks a path that carries the observation to the answer; more lessons do not build one
([a worked case](tutorials/minimal-techno.md#3-give-the-brain-a-copy-path)).

## Shapes and encodings

**`ValueError` on shapes.** A settling brain takes a drive `(batch, n)`, one column per neuron,
and `Learner.step` integer labels `(batch,)`; a composed `Brain` takes observations
`(batch, inputs)` ([shapes](../README.md#shapes)).

**Categorical outputs.** A settling brain's `step` takes the index of the wanted output
neuron ([build from your data](anatomy.md#build-your-own-brain)).

**An absent observation reads as zero drive.** Add a presence input when an observed zero must
differ from no observation.

## The settling brain

**Accuracy stays at chance.** Read `free_budget_exhausted` in the lesson report first
([finite free phases](settling.md#finite-free-phases-that-run-out-of-budget)).
`learner.calibrate(training_drive)` picks the sampled gain whose mean top output per row is
nearest 0.5 ([calibration](settling.md#calibrating-the-operating-point)). Keep output projections
reciprocal (`Projection(..., reciprocal=True)`, the default) so a nudge reaches the hidden
neurons; select `eta`, `eta_bias` and `beta` on development data ([knobs](settling.md#7-every-knob)).

**The phases do not converge.** Raise `free_steps` and `nudged_steps` or lower the gain. A small
movement per step can hide a large equation error under saturation: `brain.residual(drive, state)`
checks the equations at a state, `brain.equilibrate` continues to a tolerance within a budget
([concepts](settling.md#settling-and-equilibrium)), and `cd.certificate(brain)` bounds uniqueness
and distance when its hypotheses hold ([certificate](settling.md#the-settling-certificate)).

**Qualified teaching refuses every lesson.** A `LearningPhaseError` in phase `nudged` or
`opposite` naming a budget mismatch means the nudged budget is below the free one; a composed
brain teaches with 12 nudged steps (32 at `teaching="deep"`, a new brain's) against 1024 free steps. Set `learning_qualified=True,
learning_nudged_steps=1024` through `retune` ([budgets](settling.md#qualified-teaching-budgets)).

**Two learners on one brain.** Build the second with `Learner.sharing(first, outputs, ...)` so
each update reaches the other, and give them disjoint plasticity masks
([two learners](settling.md#two-learners-on-one-graph), [heads](anatomy.md#which-synapses-a-head-owns)).

## Memory

**I get a strength error with several recall heads.** Packages before 0.109.0 refuse this
combination; upgrade to 0.109.0. See [multi-head consolidation](memory.md#multi-head-consolidation)
for an example. Keep `recall_window=1` and leave `attention`, `recall_action` and `recall_when`
off. You can still use `learned_code`.

**The journal has an entry but no lesson ran.** The first qualifying payment records the
action. Check `brain.last_learning.get("consolidation_needed")` on later payments for the same
action and observation. A missing value means there was no paid comparison that settled.
A single paid row needs at least `0.05` for a lesson. With several
streams the report adds up their needs. [How payments work](memory.md#when-a-payment-teaches-the-cortex)

**A memory I switched on changes nothing.** Erase it in one of two loaded copies of the saved
brain and compare answers ([check](memory.md#check-that-a-memory-does-the-work)).

**`predict` ignores the cue shown a moment ago.** `predict`, `accuracy` and `fit` read only the
learned weights; test a memory through `act`, `step` or `live`
([memory](memory.md#memory-in-the-composed-brain)).

**Which memory carries this task?** See [the memory inventory](memory.md#complete-memory-inventory). No memory holds a state the observation never shows.

**What survives `reset()`?** Records, the recall address map and learned weights. The working
trace, efference copy, heard history, episodic context and recall slots are cleared
(`reset(keep=("slots", "arousal"))` keeps the slots too). The arousal state carries on as it
is by default; after `reset(keep=())` an adult brain starts calm with no income or error
references and no reward scale, so at `need=0` only a surprise at its own forecasts rouses it
and the scaled need wants nothing until outcomes enter the new scale
([reset and save](life.md#reset-and-save)).

**Stored keys do not match a brain built with another `code`.** Keys are valid only under the
code they were stored with; `retune` refuses `code` ([the observation code](senses.md#the-observation-code)).

## Evaluation

**Which number do I report?** Held-out data split before tuning, a control (majority outcome,
persistence, a linear predictor), and log loss with calibration beside accuracy
([evaluation](evaluate.md)).

**How do I make a result reproducible?** Pin the release, fix every seed and bind numbers to
sources with a [receipt](evaluate.md#receipts), as the `verify.py` scripts in [benchmarks](../benchmarks/) do.

## Learning from reward

**Before the first lesson.** Run `preflight(brain, outputs, plastic, drives)`; it names a remedy
for each finding ([check before the first lesson](reward.md#check-before-the-first-lesson)).

**The curve is flat, `report["saturation"]` near 1, `report["trace"]` near 0.** The readout
latched ([the traps](reward.md#traps-with-their-measurements)).

**A decision costs ten times a settle on torch.** Clipping efficacies with `with_parameters`
after every decision re-uploads every weight; use `LearnerConfig(scale_cap=...)` instead.

**The policy always picks the same action.** Check that every action has an outcome and that
the outcomes are symmetric before touching the rule.

**The greedy choice ignores the observation.** Read `report["capped"]` (the share of outcomes
clipped at `dopamine_cap`) and `report["saturation"]`, compare `predict` with greedy `act`
([replaying a life](reward.md#replaying-a-life-through-step)), and tune through the
[rate ownership table](tune.md#defaults-and-expert-overrides).
After a long life of rewards at an `actor_eta` far above the composed 0.1 the motor neurons can sit
at their limits ([actor rates](reward.md#actor-rates)).

**A task it had solved comes and goes while it lives on.** Compose `apical=0.1`: with the motor
region's feedback at full strength a trained brain can hold two settled answers to one situation
([the settings of a life](life.md#the-settings-of-a-life)).

**It learns one paying act and never the chain behind it.** Name the horizon (`actor_gamma`), a little
`actor_entropy` and, where a skill is many like acts in a row, `actor_keep`
([the settings of a life](life.md#the-settings-of-a-life)).

**A new life begins with a lesson about the last one's end.** Close each life with `learn(reward,
[True], last)` under `step`, and with `live(first, reward=..., done=[True])` on the next life's
first view under `live`, never with an act on the view that ended it
([ending a life](life.md#ending-a-life)).

**A brain under `live` stopped learning.** A calm brain answers greedily and learns nothing. Read
`last_arousal["mode"]` and `brain.arousal.moments`; lengthen `arousal_youth`, give a positive
`arousal_need`, lower `arousal_threshold` or live through `step`
([which loop learns](life.md#which-loop-learns)).

**`learn` after `live` raises `RuntimeError`.** The moment was calm: its act keeps no
eligibility, and only the next `live` takes its outcome ([ending a life](life.md#ending-a-life)).

**Reward comes only at the end of an episode and the values sit in one band.** Read their
spread across positions beside their mean, and their ranking of positions whose outcomes are
known; a critic school and a value lesson are the measured remedies
([reward at the end of an episode](reward.md#reward-at-the-end-of-an-episode)).

**Every stimulus learns the same lesson.** The state code is shared. Score a `specific` row
between two stimuli where the plastic synapses leave, and select the igniting population's gain
by protocol ([connectomes](anatomy.md#brains-from-a-connectome)).

**A readout never moves under large dopamine.** Its cells saturate; `calibrate_bias` centres
them, and `naive_efficacy` removes a naive preference.

**The plastic set is a few hundred synapses.** `seam_report` shows a seam thinned by the
synapse floor; rebuild the fixture keeping that seam.

## Connectomes

**A `RuntimeWarning` that the connectome is laid out as one block, or a refused update with
`learning_drive_budget`.** The connectome's contiguous populations cut the graph into more
than 256 blocks (the pairs of populations that carry synapses, which a few dozen populations
can reach), so it is laid out as one block of `n * n` entries; a drive budget refuses that
layout and leaves the parameters as they were. Populations that only wired the connectome are
the usual cause: drop them from the developed connectome and the same synapses lie on a block
layout
([measuring credit and limiting taught drive](settling.md#measuring-credit-and-limiting-taught-drive)).

**`ValueError` on a sensory projection beside a learned code.** A connectome of your own may
project the sensory neurons one way to a region that does not read the code, such as the motor
region. A projection onto the neurons that read the code is refused, and so is any synapse into
the sensory neurons ([what the region is](senses.md#what-the-region-is)).

**A predicate over a large population fails.** `active` asks the mean over every member to reach
0.5; use `sparse` for a subset and `lateralized` for a left-right pair ([protocols](../benchmarks/instruments/README.md)).

**A gate passes on the whole brain, fails on the sub-net.** Recruit more hops or lower the
synapse floor, and keep the closure receipt ([connectomes](anatomy.md#brains-from-a-connectome)).

**The brain ignites or is silent at every gain.** Use a gain per cell class, selected by
protocol ([gain selection](../benchmarks/instruments/README.md#gain-selection-under-a-sparsity-cap)).

## Where to ask

Open an [issue](https://github.com/muellerberndt/cadence/issues) with the smallest script that
shows the behaviour, the library version and the platform. [Contributing](../CONTRIBUTING.md)
says how to run the tests.
