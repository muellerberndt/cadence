# Learning from reward

Reward learning lets the world do the teaching. Nobody tells the brain the right action; the world
scores the action it took, and the brain learns which actions pay in which situations. A food
pellet, points in a game, a penalty for a miss: each is a reward, a number per stream, positive
for good and negative for bad.

How it works, in one paragraph: when the brain samples an action, every synapse keeps an
**eligibility trace**, a fading note of how much it took part. When the reward arrives, the brain
compares it with what it expected (its **critic** forecasts the value of each situation). The
difference, one number broadcast to every synapse like dopamine, turns every trace into a weight
change: actions that did better than expected become likelier, actions that did worse less
likely. No error is sent backward through the network.

`Brain.step` and an aroused [`Brain.live`](life.md#routine-and-repair-live) take the reward of the
preceding action and return the next one:

```python
import numpy as np
from cadence import Brain

brain = Brain.compose(2, 2, modules=(16,), seed=0)
rng = np.random.default_rng(0)
cue = np.eye(2)[[rng.integers(2)]]
action = brain.step(cue)                           # the first moment has no outcome yet
for _ in range(300):
    reward = [1.0 if action[0] == cue[0].argmax() else -1.0]
    cue = np.eye(2)[[rng.integers(2)]]
    action = brain.step(cue, reward=reward)        # the reward belongs to the previous action
```

| Use | When | Learns |
| --- | --- | --- |
| `step(observations, reward=...)` | many streams, explicit control, every outcome should teach | from every outcome |
| `live(observation, reward=...)` with `arousal=True` | one creature living one life | while young, surprised or wanting ([routine and repair](life.md#routine-and-repair-live)) |
| `act` then `learn(reward, done, next_observations)` | your body times the two halves of a moment | from that outcome ([by hand](tune.md#one-experience-step-by-hand)) |

Use reward when outcomes pay actions: bandits, reversing rules, rewards a few choices later
([reversal](../benchmarks/reversal/README.md), [key-door](../benchmarks/keydoor/README.md),
[competing skills](../benchmarks/competing/README.md)). Where you know the right answer, a lesson
teaches faster ([train a brain](teach.md)). A brain that lives on rewards for thousands of moments
takes a few settings of its own: [learning during a continuing
life](life.md#learning-during-a-continuing-life) gives them, with their pitfalls.

## Eligibility traces and dopamine

`ActorCritic` wraps a `Learner`. `act` runs the free phase and draws the action from a
softmax over each motor slot. Two nudged phases, toward and away from the action taken,
give every synapse its contrast, an estimate of the score of that action under the
[equilibrium assumptions](settling.md#learning-the-freenudged-rule). The actor always uses a softmax nudge, even when
the learner imitates with a quadratic one. `learn` then applies

```
elig[e]     <- gamma * lam * elig[e] + contrast[e]
delta        = r + gamma * V(s') - V(s)                clipped at dopamine_cap
efficacy[e] += eta * delta * elig[e] / (1 + |elig|^2)
```

`delta` is the same for every synapse and sets the sign and size of each change. The step keeps a
long life of rewards stable in three ways:

- **About the usual.** Every neuron's activity enters its contrast as the difference from its usual
  activity (its mean over the last 3,000 outcomes), and the biases take back the drive the new
  weights carry of that mean. What is always on is learned by the biases alone; the weights learn
  what varies.
- **Over its energy.** `|elig|^2` sums the squares of a stream's whole eligibility, so one outcome
  moves the stream's synapses by at most `eta * |delta| / 2` together, however much credit has built
  up. A sure choice leaves little contrast and moves little: a skill changes least where it is sure.
- **One rate for every region.** Under an [apical compartment](anatomy.md#the-apical-compartment)
  a known share of the teaching signal comes down to each region; the step reads its credit at the
  whole size, so quiet feedback does not slow the lower regions.

`V` is a linear reading of the critic neurons, taken about the usual activity and over its energy in
the same way. In a composed brain they are every region but the motor region, so a value can rest on
a sense, a trace or a memory directly. Its constant follows what a usual moment is worth: the mean
reward, each counted up to `dopamine_cap`, over one minus the mean discount of the outcomes so far.
The actor and the critic step by the same `delta`. At `eta_critic=0` the critic is frozen, its
constant too.

Sampling and eligibility use the same temperature. With temperature `T_i` for slot `i`, its
nudge mask is scaled by `c/T_i`, `c` the smallest of the base and supplied temperatures, so
the contrast estimates `c * grad(log policy)` summed over slots. The trace lives per stream:
it carries across moments, a routine (unaroused) moment of `live` fades it by `gamma * lam`
(`fade`), and `done` or `reset` clears it.

## Settings

`ActorCritic(learner, critic, config=None, seed=0)`. In a composed brain
each field is the named setting `actor_<field>`, set in `Brain.compose` or `brain.retune`;
the composed founders are `gamma=0.9, lam=0.8, eta=0.1, eta_bias=0.01, eta_critic=0.3`, and
`dopamine_cap=10.0`, `eligibility_steps=12` and `centred=True` are constants of the composed brain
([defaults table](tune.md#defaults-and-expert-overrides)).

| `ActorCriticConfig` field | Default | Meaning |
| --- | --- | --- |
| `gamma` | `0.99` | Discount: outcomes count about `1 / (1 - gamma)` moments ahead |
| `lam` | `0.9` | Eligibility decay; credit at a delay of `d` transitions is scaled by `(gamma * lam) ** d` |
| `eta` | `0.5` | Actor step on the synapses, per unit dopamine |
| `eta_bias` | `None` | Bias step; `None` derives `eta / 10` at construction |
| `eta_critic` | `0.05` | Critic step |
| `dopamine_cap` | `1.0` | Clip of `delta`, for the actor and the critic; `0` for none |
| `eligibility_steps` | `None` | Steps of each reward-nudged phase, run whole (no movement tolerance stops it); `None` uses the learner's `nudged_steps` |
| `hold` | `None` | The actor's eligibility decay per moment apart from the critic's; `None` uses `gamma * lam` ([a reward many moments after the decision](#a-reward-many-moments-after-the-decision)) |
| `keep` | `0.0` | The chance that a sampled choice outlasts its moment ([a choice that lasts](#a-choice-that-lasts-opt-in)) |
| `entropy` | `0.0` | The policy's entropy in the step ([exploration](#exploration-over-long-reward-lives-opt-in)); `0`: none |
| `consolidation` | `0.0` | What lessons taught, kept from reward steps synapse by synapse ([consolidation](#consolidation-opt-in)); `0`: none |
| `centred` | `True` | The step above. `False`: `eta * delta * elig` and a critic of the named neurons as they are, the rule of 0.109.0 and earlier, which a brain saved by those releases keeps when it is loaded |

`beta`, the base `temperature` and `tolerance` come from the learner's `LearnerConfig`
(composed: `temperature`; `beta` is 0.1, a constant); the teaching point (`teaching`) sets the steps
of lessons alone.

- `act(drive, greedy=False, temperature=None, *, bias=None)`: one temperature or one per
  slot; `bias` adds a `(batch, motor)` vote before each softmax (the episodic memory votes
  this way) while eligibility scores the readout's own policy.
- `learn(reward, done, next_drive, bootstrap=None, *, observed=None, warm=None)`: `observed`
  marks real rows (at least one); padding rows are left out of plasticity and statistics
  and their traces reset. `warm` is the state to settle the next state from when the
  stream moved on ([`Brain.wait`](life.md#outcomes-that-arrive-later-wait)).
- `value(state)`, `value_of(drive)` (settled cold, cache untouched), `probabilities(state,
  temperature=None, *, bias=None)` (`(batch, slots, max_size)`, zero-padded, for several
  slots), `state` (the latest free phase), `fade(done=None)`, `reset()`. `salience`, a
  `(batch, neurons)` array set before `learn`, weights eligibility by each sender's
  salience. `memory` is a memory with learned parameters (as [`Recall`](memory.md#the-recall-memory-in-full) has)
  that the same dopamine trains beside the synapses; `trace_memory` is its eligibility.
- Report: `td_error` (mean absolute raw error), `delta` (mean absolute actor signal),
  `dopamine` (signed mean), `capped` (share beyond `dopamine_cap` before the clip),
  `saturation` (share of outputs within 0.02 of 0 or 1), `trace` (mean absolute plastic
  eligibility), `value`, `free_steps`, `scale_step`, `bias_step` (mean absolute applied
  steps), `address_reward_step` with a `memory`, and `policy_entropy` (the sampled act's
  entropy in nats, summed over the motor slots) with `entropy`.

## Actor rates

The composed rates, 0.1 for the synapses and 0.01 for the biases, learn while they keep what was
learned. Keep the bias rate a tenth of the synapse rate; a bias rate far above it makes a policy
whose greedy action ignores the observation. A named `actor_eta` in `Brain.compose` or `retune`
keeps the current bias rate; pass `actor_eta_bias=None` to derive `eta / 10` again. Construction
emits a `RuntimeWarning`, and changes nothing, when `eta_bias` exceeds a positive `eta`; the
warning does not cover `eta_critic`.

Raise the rate to 0.3 only beside `apical=0.1`, where the pay follows within a few moments of the
act ([learning during a continuing life](life.md#learning-during-a-continuing-life)). Where the
motor region's feedback comes down at full strength, 0.3 forgets: in the [odour
nursery](../benchmarks/reversal/README.md), learning from every outcome, the pair of odours whose
pay never changes stays right on 8 of 24 lives, on 22 at 0.1 and on 24 at 0.3 with the compartment.
Above 0.3 the policy of a continuing life can settle on one action ([a life without
resets](#a-life-without-resets)). `report["saturation"]` near 1 and one greedy `act` across different
observations show the pinned readout ([troubleshooting](troubleshooting.md#learning-from-reward)).

## Maturity (opt-in)

Maturity ([#253](https://github.com/muellerberndt/cadence/issues/253)) is for a brain that goes
on learning after it has acquired a skill that this learning should not erase
([#169](https://github.com/muellerberndt/cadence/issues/169)).
`Brain.compose(..., maturity=True)` gives the brain one slow variable, the use of its
plasticity. Each actor update adds the synapse change it applied, in the brain's own step units
per synapse: `use += sum |dw| / (eta N)`, with `eta` the actor's synapse rate and `N` its
synapses. Every accepted moment of life (`live`, `step`, or `learn` called on its own) keeps
`1 - 1 / maturity_recovery` of the use. The step factor

```text
m = 1 / (1 + (use / maturity_scale) ** 4)
```

multiplies the actor's synapse and bias steps, and engages the store's surprise-gated writes
with strength `1 - m` ([memory](memory.md#maturity-and-surprise-gated-writes)). The critic,
lessons, rehearsal, a learned code and the recall memory's maps keep their steps, and their
changes add nothing to the use. A young brain learns at the founder's steps; a busy one
matures, its steps falling and its store keeping what it holds unless an outcome surprises it;
one that lives without learning returns toward its youth. No count of updates or of age is kept.

A moment refused before it learns changes neither the use nor the store's records and noise
scales. A `live` or `step` refused after its outcome was learned keeps that outcome, as each
documents, with its step in the use and without the moment's relaxation.

| Setting | Founder | Changed by | What it does |
| --- | --- | --- | --- |
| `maturity` | `False` | construction | the maturity on the actor's steps and the store's writes |
| `maturity_scale` | 10.0 | `retune` | the use at which the step factor is 0.5, in step units per synapse |
| `maturity_recovery` | 200,000 moments | `retune` | the use's time constant: each moment keeps `1 - 1 / maturity_recovery` of it |

`maturity` is a construction setting: `retune` refuses it, and `grow` and `graft` keep the
brain's maturity, its use and its store's noise scales. Without `maturity`, a
`maturity_scale` or `maturity_recovery` other than its founder is refused. A larger scale keeps
a brain young for longer. At the founder scale 12,000 moments of the
[continuing-life chamber](../benchmarks/continuing_life/README.md) use 1 to 2 step units per synapse in
its forage and its chain (`m` above 0.99) and 8 to 9 in its lookup (`m` 0.62 to 0.71).

It costs one noise scale per consolidated record of the store (`brain.hippocampus.gate_noise`),
counted by `parameters()` with the use, a pass over the synapses on each actor update to
measure the step, and the gate's arithmetic on each write of the store. The variable
(`brain.basal_ganglia.maturity`, a `Maturity`) and the noise scales are saved and loaded with
the brain in checkpoint format `cadence-brain/2`, which 0.93.1 and earlier refuse
([checkpoint format](api.md#checkpoint-format); `cadence-brain/3` where the store also fades).
Off, the brain is the founder's to the bit and saves `cadence-brain/1`.

## Consolidation (opt-in)

Consolidation ([#391](https://github.com/muellerberndt/cadence/issues/391),
[#397](https://github.com/muellerberndt/cadence/issues/397)) is for a brain taught by lessons that
then lives on rewards, where the reward steps should not undo what the lessons taught.
`Brain.compose(..., actor_consolidation=1.0)` (or `retune`) divides each synapse's and each
bias's reward step by how strongly the lessons taught it:

```text
step_i <- step_i / (1 + consolidation * F_i / F_ref)
```

`F_i` is the synapse's running mean square of its lesson contrasts, the second moment the
normalized and deep teaching points already keep to normalize its lesson steps (bias-corrected),
and `F_ref` its median over the plastic synapses where it is above zero (for a bias, over the
plastic neurons). A synapse the lessons taught strongly takes a small part of a reward's step; one
they left alone takes it whole, so what reward teaches lands where the lessons wrote least. `F`
orders the synapses much as the lessons' summed movement of them does (a rank correlation of
0.84 in a small brain after twelve lessons), but it reads the lessons' signal, not the movement.
Synapses that learned much becoming less plastic is the role metaplasticity and synaptic
consolidation play in animals; the rule reads only each synapse's own lesson history. The parts
are kept until a lesson changes the second moment; lessons, the critic, the memories and the
carried gains keep their steps. `actor_consolidation` is not `consolidation`, the associative
store's slow write rate ([associative store](memory.md#associative-store-the-hippocampus)).

Measured in the [forager chamber's life](../benchmarks/forager/README.md#life): a taught brain
lives on through `live`, rewarded for each plant it eats. On the chamber's eight declared founders
it eats 3.94 plants per 100 moments as composed and 3.82 with `actor_consolidation=1.0`, where its
frozen twin, playing its greedy answers, eats 6.29. At the composed rate the reward steps cost the
skill little. What that life loses it loses to the aroused play and the store's records, and [two
settings](life.md#the-memories-of-a-continuing-life) keep the whole skill (6.24). Consolidation earns
its pass at a raised rate: at `actor_eta=1.0` on 0.105.0 the life ate 2.16 without it and 3.60 with
it, more on 8 of 8.

It keeps a skill the life seldom asks for. Six [spiders](life.md#three-lives-from-end-to-end) were taught
to walk and to turn, then lived 50,000 moments on the metres they made, one turn in 2,000 moments.
Examined alone and frozen, they made 78 of 78 turns at 1.0 and at 0.3, 76 at 0.1 and 30 without it.
The price is speed: from the second 10,000 moments to the fifth and sixth the kept walkers went
from 513 to 548 metres toward the goal per 10,000. The others went from 605 to 536, and ran 768
to make them.

| Setting | Founder | Changed by | What it does |
| --- | --- | --- | --- |
| `actor_consolidation` | `0.0` (off) | `retune` | how strongly the lessons' synapses are kept from reward steps |

Limits:

- It reads the lessons' second moment: with lessons at the founder teaching point
  (`teaching="founder"`, which keeps none) it keeps nothing and says so once with a
  `RuntimeWarning`. A brain composed with neither `episodic` nor `recall` takes that point.
- It keeps the skill from the reward steps only, not from the play and the records of a life.
- At a rate of 1.0 it kept the skill at the cost of what a brain learns anew in life
  ([#391](https://github.com/muellerberndt/cadence/issues/391)).
- It steps on the host: a brain on a torch device and `Lives` refuse it; MLX takes the host
  path. A brain saved with it is refused by 0.105.0 and earlier.

It costs one pass over the synapses when a lesson has changed the second moment, and one
multiplication a reward step.

## Exploration over long reward lives (opt-in)

A policy that has found one paying act grows sure of it and stops trying the others. The
temperature then leaves every other act the same small chance whatever it would cost, .6% each of
eleven at the composed 0.2, and a skill whose parts pay only together is no longer met by chance.
`Brain.compose(..., actor_entropy=k)` leaves each act the chance its cost leaves it: cheap acts stay
alive, harmful ones go. It adds the policy's entropy to the actor's step, the regularizer a
conventional actor-critic carries. A sampled act keeps its surprise, `-log p(action) - H` under the
policy that sampled it (summed over the motor slots), and its outcome's step adds that act's own
contrast at the weight `k` times the surprise:

```
step[e] = eta * (delta * elig[e] / (1 + |elig|^2) + k * surprise * contrast[e])
```

Over the policy's own acts the surprise averages to zero, so the term is the sampled gradient of
the entropy. It uses the act's own contrast, never the trace, so it credits no earlier decision.

| Setting | Founder | Changed by | What it does |
| --- | --- | --- | --- |
| `actor_entropy` | `0.0` | `retune` | the weight of the entropy term; `report["policy_entropy"]` reads each act's entropy |

- **0.02 where a young life has to find a chain of cheap acts.** In the [survival
  game](life.md#three-lives-from-end-to-end) a fire takes six gathered pieces and pays nothing before it
  burns. Without the term gathering falls to 2 to 5% of the acts first, and one life in sixteen never
  finds the fire; with it sixteen of sixteen do.
- **None where one act at a time pays.** The composed step keeps its choices apart by itself: in the
  aiming world of the [long reward life chamber](../benchmarks/actor_latch/README.md) it lifts six of
  six fresh founders from -0.37 to between +0.83 and +0.94 and holds no button above .55 of its acts
  ([#296](https://github.com/muellerberndt/cadence/issues/296)).
- **None in a body between two skills.** Switched on at 0.02 as six walking spiders met their first
  goals, before any of them could turn, it took the walk from all six within 20,000 moments: until
  the next skill pays, nothing but the entropy speaks.
- **0.1 is too much for most lives.** It keeps every policy near even, no button above .41 in that
  chamber and in the Doom body, and where a good policy presses one button far more than the others
  (Doom's defend the center and health gathering) the brain reads below its frozen newborn.

It learns on the host, with `backend="cpu"` or `"mlx"`; a brain on a torch device and
[`Lives`](backends.md#many-lives-at-once) refuse it.

## A choice that lasts (opt-in)

The policy is sampled afresh at every moment, so a skill made of several like acts in a row is
rarely met by chance: four in a row of an act drawn one time in eleven come once in 14,641 tries.
`Brain.compose(..., actor_keep=k)` lets a sampled choice outlast its moment with the chance `k`, so
it lasts `1 / (1 - k)` moments on average, five at 0.8. Each motor neuron keeps its sampling noise
from moment to moment in place of drawing it anew. Taken one at a time the acts are still drawn from
the policy itself, and a policy that changes its mind takes its choice along.

Use it where the world pays for repeated acts, as in the [Stone Age
life](life.md#learning-during-a-continuing-life): no seed finds fire without it. Leave it at 0 for a
body or a voice that corrects itself many times a second, and where every cue asks for another act:
a bandit whose arms swap is solved in 16 of 24 lives at 0.72 and in 23 at 0.

## A life without resets

A continuing life passes `done=False` at every outcome, so no episode ends and the critic's value
of the next moment carries each payment back to the moves before it. The
[continuing-life chamber](../benchmarks/continuing_life/README.md) reads three such streams on
five founders, with a linear softmax actor-critic on the same observations as the reference.
Mean payment of the last 1,000 moments, the range over founders:

| World (best play) | Composed actor | `apical=0.1, actor_eta=0.3, actor_eta_bias=0.03` | `actor_eta=1.0, actor_eta_bias=0.05` | Linear actor-critic |
| --- | --- | --- | --- | --- |
| Lookup: 11 situations, the matching action pays (1.0) | 0.69 to 0.75 | 0.78 to 0.83 | 0.64 to 0.92 | 0.85 to 0.95 |
| Forage: gather, then eat (0.5) | 0.43 to 0.46 | 0.44 to 0.47 | 0.00 to 0.32 | 0.49 to 0.50 |
| Chain: five steps in order (0.2) | 0.03 to 0.10 | 0.15 to 0.17 | 0.16 to 0.19 | 0.19 |

Quiet feedback at 0.3 learns all three on every founder, the chain included, whose first step lies
four moments before its payment. At the composed rate the lives of 6,000 to 12,000 moments end while
they still improve. At 1.0 the policy finds the forage alternation and loses it again.

## Decision and reset contract

Drives are nonempty finite `(batch, neurons)` arrays, rewards and bootstrap values
`(batch,)`, `done` boolean; validation precedes every update. Each row keeps its own
potential, adaptation and eligibility. `done` rows restart from rest and
bootstrap from `bootstrap`, or zero without it.

`step(x, reward=r, done=[True])` pays the last act and takes `x` as the first moment of the next
episode. That is right for streams that begin again at once. Where the last thing the brain saw is
its end, close the life with `learn`, which pays the last act and issues no other: an act drawn on
the dying view would open the next life. A time limit is no end: pass `brain.value(last)`, what the
life still promised, as `bootstrap`, or the brain learns that the moment was worth nothing.

```python
import numpy as np
import cadence as cd

timed = cd.Brain.compose(4, 2, seed=0)
last = np.eye(4)[[2]]                             # the last observation of a life
timed.step(np.eye(4)[[0]])
timed.learn([-1.0], [True], last)                 # the life ended: pay its last act
timed.step(np.eye(4)[[0]])                        # the next life begins with a fresh stream
timed.learn([0.5], [True], last, bootstrap=timed.value(last))  # only its time ran out
```

Of several streams, `done` and `bootstrap` mark the rows that end or are cut. `Brain.value` reads
what `learn` settles for the next state of a stream that goes on, its memories included, and writes
nothing. With the associative store the two part by the outcome's own record, which `learn` writes
before it settles the next state. On an `ActorCritic` built by hand the value of a drive is
`value_of(next_drive)`, settled cold. `learn` settles the next state before the update, and the next
`act` settles again from it under the new parameters (the cached phase is reused only for an
unchanged drive and parameters): two free and two nudged phases per decision.

`act(..., greedy=True)` is an evaluation read: it keeps no eligibility for its action and
cannot be followed by `learn`. Another `act` replaces the pending action. Finish a reward
transition before changing learner parameters elsewhere, or call `reset`, which clears
stream state and traces and keeps the critic, the actor and the learner's optimizer history.
`Brain.save/load` carries the full state; `Learner.save` does not save a separately built
`ActorCritic`. A shaped reward keeps the task's optimum only in the discounted form
`gamma * Phi(next) - Phi(now)` with terminal handling.

## What delayed credit requires

A reward that follows the reading it belongs to is a record, written in one exposure by the
[associative store](memory.md#associative-store-the-hippocampus). The eligibility trace
serves the policy when the reward arrives after other decisions: it remembers which action
could have caused the reward, never an arbitrary observation. Too short a trace assigns no
useful credit, too long a one credits unrelated actions; choose `lam` from the actual
action-to-reward delays. The [delayed-credit test](../tests/test_child.py) pays a choice
three moments later: the greedy hit rate is at least 0.8 with `lam=0.9` and at most 0.65
with `lam=0` ([policy credit tests](../tests/test_policy_credit.py)). Chains of
prerequisite actions: [sequential tasks](#what-breaks-a-chain).

## Traps, with their measurements

Each is a property of the rule or the readout, with its reading in the `learn` report;
[troubleshooting](troubleshooting.md#learning-from-reward) maps symptoms to them. The pitfalls of a
long life are in [learning during a continuing life](life.md#learning-during-a-continuing-life).

- **The temperature caps the surest choice.** Motor activations lie in [0, 1], so of `K` actions
  the surest is drawn at most `e^(1/T) / (e^(1/T) + K - 1)` of the time: at the composed 0.2 on
  99.3% of the moments of two actions and 93.7% of eleven. At 0.1 it is 99.95% of eleven; at 0.05
  outputs 0.3 apart leave the nudge almost no slope to learn from.
- **Rewards beyond the cap.** A composed brain's `delta` is clipped at 10: past it outcomes teach
  their sign alone (`capped`). Scale rewards so that an ordinary one is about 1.
- **The saturation latch.** With one output saturated and the other silenced the contrast
  `a_pre * (b_plus - b_minus)` is zero whatever the reward: `saturation` near 1 with `trace`
  near 0. Bring the outputs into the sensitive band (gain, `calibrate_bias`) and keep them
  there with `LearnerConfig(scale_cap=...)` below 8.
- **A value on a code that cannot see progress.** A terminal reward on a state code that is
  the same along the approach surprises by a fixed amount every time. Put progress in the code.
- **A shared code, a readout on a rail, a thinned seam.**
  [`preflight`](#check-before-the-first-lesson) finds all three.
- **A raised critic rate.** An outcome moves a value by about `eta_critic` times its error: at 1 it
  overwrites the value, and above 2 the values swing wider with every outcome. Keep the composed
  0.3.
- **Eligibility mixed along one approach.** Several decisions in one episode put approach and
  avoid nudges in one trace; take one decision per episode and credit it.

## Sequential tasks and prerequisite chains

A brain that learns a single step well, food in one move, can fail a chain of steps: gather wood,
gather stone, make fire, warm up. The usual sign is a policy that settles on the one action that
pays most often. The readings come from the [continuing-life
chamber](../benchmarks/continuing_life/README.md), the
[key-door](../benchmarks/keydoor/README.md) and [prerequisite-chain](../benchmarks/chain/README.md)
nurseries and the [competing-skill ring](../benchmarks/competing/README.md).

### What breaks a chain

- **Hidden state.** If the observation does not show what the creature holds, the right action
  depends on history and the chain is a short-term memory task: stages with identical observations
  cannot be told apart. The [working trace](memory.md#working-trace) carries the last moments; give
  the last module enough width when history has to carry the state.
- **Late pay.** Credit crosses the choices in between through the eligibility, which fades by
  `actor_gamma * actor_lam` a moment, and through the critic, which hands the pay back one choice at
  a time. A five-step chain that pays only at its end is completed at .03 to .10 a moment by the
  composed brain and at .15 to .17 with the settings of item 2 below, after the same 12,000 moments
  (the best is .2).
- **A horizon shorter than the chain.** An outcome counts about `1 / (1 - actor_gamma)` moments ahead,
  ten as composed. What pays later than that is not learned.
- **Too few tries.** A skill of many like acts is first met by chance, and a sure policy stops
  trying: [exploration](#exploration-over-long-reward-lives-opt-in), [a choice that
  lasts](#a-choice-that-lasts-opt-in).
- **Senses on unlike scales.** A count to six beside a warmth between 0 and 1 drowns it: divide each
  reading by its range.
- **Readout saturation.** Near saturation a finite update produces little contrast between
  actions. Read the motor activations and the margin between the chosen and the next action before
  changing a rate ([reward traps](#traps-with-their-measurements)).
- **Loud carried context.** The next action depends on what the brain sees now. A carried
  interpretation fed back too strongly makes it depend on the moment before. The founder trace scale
  (`scales["trace"]`) of 1.2 lets the present decide at birth, and learning strengthens the carry
  where the past predicts the outcome ([memory](memory.md#working-trace)).
- **A one-shot record under noisy pay.** At `memory_rate=1.0` one noisy outcome replaces the
  associative store's record of an action. A new brain's 0.2 averages it.

### The pattern the measurements support

1. **Observe the chain's state and pay the need.** Expose the inventory as senses (wood, stone,
   fire) and keep a hidden-inventory condition as a separate memory test. Pay what the body gains or
   loses at each moment, or every correct step. Disclose supplied shaping, and verify the full chain
   from stage zero under end-only pay.
2. **Set the horizon, quiet the feedback, leave the critic alone.** Choose `actor_gamma` so that
   `1 / (1 - actor_gamma)` covers the chain, and compose `apical=0.1`; beside it
   `actor_eta=0.3, actor_eta_bias=0.03` where the whole chain takes a few moments. The critic's
   composed 0.3 is the rate for this: in the key-door nursery the same brain passes 22 of 24 lives
   at 0.3 and 18 at the protocol's 5.
3. **Average or freeze the associative record where noisy pay follows acquisition.** A new brain's
   `memory_rate=0.2` takes about 0.10 off the loss over the competing ring against 1.0, and a smaller
   actor step takes nothing off it. A store frozen where the noisy pay begins
   (`retune(memory_rate=0.0, consolidation=0.0)`) holds the skill there at a cost to a competing one.
4. **Choose `live` or `step` after the caregiver leaves.** `live` learns only while aroused, by a
   surprising outcome or by pay below what life usually brings; `step` learns from every outcome
   ([routine and repair](life.md#routine-and-repair-live)).
5. **Read the greedy policy stage by stage.** Whole-chain success hides a stalled stage. Read
   the greedy answer, the right action's probability and its margin at every stage, and the
   sampled policy's completion rate beside the greedy one.
6. **Declare the probe schedule and freeze the budget.** Probe saved copies at a declared schedule,
   select the training budget in development, freeze it before testing fresh founders and disclose
   any checkpoint selection.

## A cue the answer does not show

When two situations end in the same observation and only an earlier cue tells which action pays, the
brain has to carry the cue to the answer. In the [two-cue
chamber](../benchmarks/credit/README.md) (a cue, events that are the same for both cues, then an
answer paid +1 or -1, every outcome learned through `step`), founders of twelve that answer held-out
episodes at .90 or better after 2,048 episodes, by the events between the cue and the answer:

| Brain | None | One | Two |
| --- | --- | --- | --- |
| As composed: its recall memory carries the cue | 12 | 12 | 9 |
| `recall=False, memory_choice=True` | 12 | 12 | 2 |
| `recall=False, apical=0.1, actor_eta=0.3, actor_eta_bias=0.03` | 10 | 2 | 0 |
| `recall=False` | 2 | 0 | 0 |

Leave the recall memory on where a cue has to be carried. A brain without it can key its associative
store on the stream's temporal context, which keeps half of the cue per moment:

```python
cued = Brain.compose(12, 2, arousal=True, memory_choice=True, recall=False)
assert cued.memory_choice and cued.basal_ganglia.config.eta == 0.1
```

Keyed on the observation alone, the store's record is the same for both cues at the answer, so its vote
is the same for both.

Taught by a lesson at the answer instead, the cue has to reach it through the events in between. The
working trace keeps about half of it per event and fails from two events. The recall memory with no age
charge, `recall_recency=0.0` as in a new brain, carries it through eight (12 of 12 fresh founders at 4
and at 8; the founder recency of 0.25 reads 0 of 6 at 8). The trace, the slots and the settled activity
of the moment before carry it together; with all three cleared every founder answers at chance.

## Reward at the end of an episode

In a game that pays only when it ends, every move's dopamine is the outcome less the critic's
value of the position the move was made in, so the critic decides how the moves of a game share
its outcome. A critic whose values move together across positions gives every move the same
baseline. What it can rank is set by what the regions it reads represent and by the experience it
gets. Read the spread of its values, school it on demonstrated episodes before the brain's own
outcome learning starts, and teach the cortex the outcome with a value lesson.

### Check the spread of the values

The mean value settles near the average return whatever the critic ranks. Read the values of a
fixed set of positions beside their mean and, where the positions' outcomes are known, how well
the values rank them. `brain.basal_ganglia.value_of(brain.stimulus(positions, memory=False))`
settles each position cold and leaves the streams as they are. Keep the composed
`actor_eta_critic` of 0.3: ten times that ranks the positions no better.

### A critic school

Replay demonstrated episodes through `step` before the brain's own outcome learning starts,
with the actor's rates, the associative store's write rate and its consolidation at zero. The
critic is then the only part that learns: the actions `step` issues did not run, and nothing
credits them. `memory_rate=0` alone leaves the consolidated record learning at `consolidation`
(0.05, more with salience), which would record the outcomes of the issued actions.

```python
def walk_school(steps=600):
    """Demonstrated walks on a line of seven cells that pay only at the ends."""
    cells = 7
    walker = Brain.compose(cells, 2, modules=(16,), seed=0, recall=False)
    school = {"actor_eta": 0.0, "actor_eta_bias": 0.0, "memory_rate": 0.0, "consolidation": 0.0}
    kept = {name: walker.describe()["genes"][name] for name in school}
    walker.retune(**school)
    actor = walker.learner.brain.efficacy.copy()
    rng = np.random.default_rng(1)
    place = np.full(4, cells // 2)                  # four streams, each walking from the middle
    walker.step(np.eye(cells)[place])
    for _ in range(steps):                          # the demonstrator's steps run
        place = place + rng.choice([-1, 1], size=4)
        reward = np.select([place == cells - 1, place == 0], [1.0, -1.0], 0.0)
        done = (place == 0) | (place == cells - 1)
        place = np.where(done, cells // 2, place)
        walker.step(np.eye(cells)[place], reward=reward, done=done)
    walker.act(np.eye(cells)[place], greedy=True)   # nothing left awaiting an outcome
    assert np.array_equal(actor, walker.learner.brain.efficacy)  # the actor did not move
    assert not walker.hippocampus.consolidated.any()  # the store recorded no issued action
    walker.retune(**kept)                           # the brain's own outcome learning starts here
    return walker.basal_ganglia.value_of(walker.stimulus(np.eye(cells)[1:-1], memory=False))

values, worth = walk_school(), [-0.63, -0.28, 0.0, 0.28, 0.63]  # an even walk's, at gamma 0.9
assert (np.diff(values) > 0).all() and np.abs(values - worth).max() < 0.16
```

The school ranks the positions of the games it replays. The brain's own games then move the
critic toward the outcomes of its own play, sooner at a raised critic rate.

### A value lesson

During the copy lessons a second motor slot is taught each moment's eventual outcome, so that
the association region has a reason to represent who is winning. The outcome must be known when
the lesson is given: teach a game's moments once it has ended, or replay recorded games.

```python
judge = Brain.compose(7, 4, slots=(2, 2), modules=(16,), seed=0)  # a move of two, an outcome
cells = np.eye(7)[[1, 2, 4, 5]]
moves, won = np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1])        # won: 1 for a won episode
judge.lesson(cells, np.stack([moves, won], axis=1))                # one label per slot
assert judge.predict(cells).shape == (4, 2)                        # one choice per slot
```

Teach the outcome slot 1 for a moment of a game that was won and 0 for one lost or drawn:

- **The taught outcomes must vary.** Taught on a demonstrator's own games, most of them won,
  the slot ranked positions near chance and the association region did not move.
- **On varied outcomes it shapes the region.** Taught at the positions of strong and weak
  players, each labelled with the demonstrator's move there and the player's own outcome, the
  region's readout ranked the eventual winner better and the slot itself ranked well. Outcomes
  shuffled between games barely moved the readout.
- **The critic gains through a school.** After a critic school the critic ranked positions
  better than without the slot, on every seed, at the end of the school and after the brain's
  own games that followed it.
- **The move slot pays a little.** Agreement with the demonstrator falls slightly, with
  shuffled outcomes too, so the cost is the second slot's. On varied outcomes the brain played
  slightly better against fixed opponents.

`probabilities` reads the slot's choice among its two outcomes.

## A reward many moments after the decision

A late reward reaches the decision that earned it along two paths. Where the brain senses the coming
outcome on the way (a key in a pouch, a score on a screen), the critic hands the credit back moment
by moment, as far as its horizon of `1 / (1 - actor_gamma)` moments. Where the moments in between
look the same whichever way the decision went, the actor's eligibility is the one path, and the
composed one fades by `actor_gamma * actor_lam`, .72 a moment: ten moments after a decision .04 of
its contrast is left, fifty moments after it one part in ten million. At a delay of ten the composed
brain learns either. Beyond that, name the path the task has:

| The moments in between | Settings | Founders that answer at .90, fifty moments late |
| --- | --- | --- |
| show the outcome coming | `actor_gamma=0.98, apical=0.1, actor_entropy=0.02` | key-door: 12 of 12, and 1 of 12 as composed |
| look alike | `actor_hold=1.0` | T-maze: 6 of 6, and none of 6 as composed |

The readings are the [delayed-credit chamber](../benchmarks/delayed_credit/README.md)'s after 4,096
episodes through `step`. `actor_hold` sets the actor's decay apart from the critic's:

```python
import numpy as np
from cadence import Brain

held = Brain.compose(9, 2, seed=0, arousal=True, actor_hold=1.0)
config = held.basal_ganglia.config
assert config.decay == 1.0 and config.gamma * config.lam == 0.9 * 0.8  # the critic's own
rng = np.random.default_rng(0)
owed = None
for episode in range(4):                    # a T-maze: the cue at the junction, 10 moments, the outcome
    cue = int(rng.integers(2))
    junction = np.eye(9)[[cue]]
    choice = held.step(junction) if owed is None else held.step(junction, reward=[owed], done=[True])
    for _ in range(10):                     # the corridor looks the same after either choice
        held.step(np.eye(9)[[2]], reward=[0.0])
    owed = 1.0 if int(choice[0]) == cue else -1.0  # paid with the next episode's first moment
```

With `actor_hold=1.0` each act's contrast stays in the actor's synapse, bias, recall and hearing
traces until the episode ends (`done`, or `reset`), and the step a decision gets is the episode's
dopamine summed over the moments from the decision on: the outcome less a baseline of the critic's
values, `V(s_0) + (1 - gamma) * (V(s_1) + ... + V(s_k))`. A hold below 1 gives a horizon of about
`1 / (1 - hold)` moments; in a life with no episode ends, choose one, since a hold of 1 there sums
every act since the last `done`. `None`, the founder, keeps `gamma * lam`, and 0.96.1 and earlier
refuse a brain saved with a hold.

- **Keep the composed actor step with the hold.** A held trace sums the contrast of every act of the
  episode into each outcome's step: at a step of 1.0 the held T-maze is learned on 2 of 6 founders.
- **Leave the hold out where the brain sees the outcome coming.** On the key-door it costs founders:
  3 of 6 with it and 5 of 6 without (0.96.0).
- **Do not raise `actor_gamma` and `actor_lam` to 1 in its place.** The critic shares that discount,
  and its values diverge.

## Replaying a life through `step`

`step` cannot tell a replayed observation from a live one, so replaying a saved copy's day
with the reward each choice earned is more experience at the same rates; a pass boundary is
an ordinary transition unless `done` marks it. `Brain.compose` has no night of its own. In
the [night-replay chamber](../benchmarks/replay/README.md) a night is worth about as many
fresh decisions when the day's updates are sound and harms when they are not: after a day of
40 decisions the composed brain reads 1.00 after its night, and after a day of 144 decisions
three rounds of night keep 1.00 with the default trace, the trace at 1.0 and 0.8, or the trace
off. Before a night, read `capped` (outcomes beyond the cap teach their sign alone),
`saturation` and the [working trace](memory.md#memory-in-the-composed-brain). Gate a slept brain on a frozen copy's dependence on the observation; a constant
greedy choice is right only where no observation pays:

```python
copy = Brain.load(brain.save("slept.npz"))
copy.reset()
policies = []
for observation in np.eye(2)[[0, 1, 1, 0]]:
    copy.act([observation], greedy=True)              # no learning; compare with predict
    policies.append(copy.basal_ganglia.probabilities(copy.basal_ganglia.state)[0])
policies = np.asarray(policies)
dependence = float(0.5 * np.abs(policies - policies.mean(axis=0)).sum(axis=1).mean())
assert 0.0 <= dependence <= 1.0                       # near 0: the choice ignores the observation
```

`predict` reads neither trace nor memory: against the greedy `act` it shows what holds the
choice.

## Check before the first lesson

`preflight(brain, outputs, plastic, drives, *, level=0.5, saturation=0.02, shared_max=0.25,
eligibility_min=10, steps=100, tolerance=1e-4)` settles a `NeuralGraph` under `drives`, one
row per situation, and warns, naming the remedy, about:

| Finding | Remedy |
| --- | --- |
| A readout within `saturation` of 0 or 1 under every drive | [`calibrate_bias`](settling.md#calibrating-the-operating-point) |
| Plastic senders (at or above `level`) sharing over `shared_max` of their code between two drives | an upstream gain selected on the `specific` fact ([connectomes](anatomy.md#brains-from-a-connectome)) |
| Fewer than `eligibility_min` plastic synapses from active senders onto a readout under some drive | a whole seam (`seam_report`) |
| Two drives overlapping on over `shared_max` of their driven neurons | senses that tell them apart |

It returns `{"outputs", "shared", "inputs", "eligibility", "warnings"}`; an empty list
certifies neither equilibrium nor acquisition. `seam_report(connectome, pre, post)` takes
population names or indices and returns `classes`, `synapses`, `coverage_pre` (share of
`pre` with a class onto `post`), `classes_per_post` and `median_count`.
`naive_efficacy(connectome, plastic)` sets each plastic class to its sign times the mean
count over its own count, so every class has the same effective weight, and keeps the sign
elsewhere: a lesson without an inherited preference. Report it, since it changes measured
strengths.

```python
import cadence as cd

wiring = cd.layered(4, 12, 2, density=1.0, seed=0)
graph = cd.NeuralGraph(wiring, cd.learning_neuron_model())
readouts = list(wiring.populations["output"])
plastic = np.isin(wiring.pre, wiring.populations["hidden"]) & np.isin(wiring.post, readouts)
drives = np.zeros((2, wiring.n))
drives[0, wiring.populations["input"][:2]] = 1.0
drives[1, wiring.populations["input"][2:]] = 1.0
check = cd.preflight(graph, readouts, plastic, drives)
assert any("the seam is thin" in warning for warning in check["warnings"])  # senders below 0.5
seam = cd.seam_report(wiring, "hidden", "output")
assert seam["classes"] == 24 and seam["coverage_pre"] == 1.0
start = cd.NeuralGraph(wiring, cd.learning_neuron_model(),
                       efficacy=cd.naive_efficacy(wiring, plastic))
```

## A custom reward learner

Build an actor on a declared output population. `slots=[2, 3]` gives two categorical motor
slots of unequal size that settle together; `act` returns one index per slot.

```python
import numpy as np
import cadence as cd

connectome = cd.layered(2, 8, 5, density=1.0, seed=0)
learner = cd.Learner(cd.NeuralGraph(connectome, cd.learning_neuron_model()),
                     connectome.populations["output"], slots=[2, 3])
ac = cd.ActorCritic(learner, critic=connectome.populations["hidden"],
                    config=cd.ActorCriticConfig(gamma=0.9, lam=0.8, eta=0.01))
drive = np.zeros((4, connectome.n))
drive[:, list(connectome.populations["input"])] = [0.5, 0.8]
for _ in range(3):
    action = ac.act(drive, temperature=[0.2, 0.4])   # (4, 2): one draw per slot
    reward = (action[:, 0] == 1).astype(float)        # from your environment
    report = ac.learn(reward, np.zeros(4, dtype=bool), drive)
assert {"td_error", "delta", "dopamine", "capped", "saturation", "trace"} <= set(report)
```
