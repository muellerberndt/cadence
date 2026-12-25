# A continuing life

A brain composed with `arousal=True` lives one moment at a time through `live`: the body reports
the outcome of the preceding action, and the brain settles on the present observation and issues
the next action. This page gives the whole contract of such a life: when `live` learns and when
it answers calmly, what a refused answer leaves behind and how to retry, frames sensed while an
outcome is on its way, the opt-in settings that learn what the founder's learning does not
reach, surprise and the focus it draws, private imagination, resetting and saving, observers,
and what advances when. [Start here](start.md) introduces each call
([which call](start.md#5-which-call-should-i-use)).

A creature that lives forty moments in a world that pays one action per cue, waits through a
frame while an outcome is on its way, and is saved with that outcome pending:

```python
import numpy as np
from cadence import Brain

creature = Brain.compose(inputs=4, actions=2, arousal=True, seed=0)
cues = np.eye(4)
action = creature.live(cues[[0]])                                # sense, settle, act
for moment in range(1, 40):
    paid = [1.0 if action[0] == (moment - 1) % 2 else 0.0]       # the world pays the act before
    action = creature.live(cues[[moment % 4]], reward=paid)      # learn from it, act again
assert creature.last_arousal["mode"] == "aroused"                # a young brain learns from all
creature.wait(cues[[1]])                                         # a frame; the outcome is pending
resumed = Brain.load(creature.save("creature.npz"))              # the same life, saved and loaded
assert resumed.pending_feedback                                  # the outcome is awaited
```

## Routine and repair: `live`

`live(observations, *, reward=None, done=None, salience=None, decision_id=None, lesson=None,
rest=None)` follows one stream of a brain composed with `arousal=True`. A calm brain answers with
the greedy choice of one qualified settle and learns nothing: no eligibility phases, no parameter
change, no associative write, and earlier eligibility fades by one step. Two things rouse it:

- **Surprise**: the outcome contradicts the forecast made before acting, the critic's value of
  the situation. Only outcomes of the brain's own greedy choices can surprise it or move its
  usual error.
- **Want**: the recent reward falls below what this life usually pays, below the body's `need`,
  or below `need_scale` times the spread of the rewards the brain has learned from. The need's
  want is the unmet share of the need; it never habituates, and a rare reward's small mean cannot
  dilute it. The scaled need applies after youth, once an outcome has entered the spread.

An aroused brain samples its policy, learns from every outcome as `step` does and writes the
outcome that woke it to memory. A drop heats one uniformly chosen motor slot to
`learning.temperature * (1 + heat * drop)`, `drop` the want's first term: the recent reward's
shortfall below what this life usually pays, in reward scales, clipped to `[0, 1]`. A need
that stays unmet keeps the brain aroused and learning at its base temperature, so what it has
learned shows while it wants. Every actual reward updates the income averages, so a brain
habituates to a poorer life unless a positive `need` keeps it wanting.

`salience=[importance]` marks the preceding action's actual outcome, as in `step`, with one
finite nonnegative value. When that outcome is learned, a positive mark makes a zero outcome
known to the episodic records without changing its reward or stopping replay. It also sets
consolidation's importance for the outcome that wakes a calm brain. A mark does not wake the
brain or permit a calm write, and it needs an awaited action (after `wait` or a saved
continuation too). The caller decides what to mark; marking every outcome can harm a reward
chain ([episodic limits](memory.md#episodic-limits)).

`lesson=(targets, weights)` teaches the moment as `lesson(observations, targets=targets,
weights=weights)` does ([supervised lessons](teach.md#supervised-lessons)): `targets` one row of
the actions, each slot's summing to one, and `weights` the row's weight (a number, one row, or
None). It is taught at its place in the moment, after the preceding action's outcome is taken
and before the moment's act, which settles under the taught parameters. There no outcome is
pending, so a lesson given every moment (a young animal shown what its parent does) is taken
where `lesson` before `live` is refused while a sampled action awaits its outcome. An invalid
lesson raises `ValueError` before anything changes. The lesson's report is in
`brain.last_learning` under the `demonstration_` keys, beside the outcome's; its sweeps are
there (`demonstration_total_steps`) and, as with `lesson`, outside `learning_sweeps`. A calm
brain takes the lesson too: it teaches whether or not the outcome roused the brain.

```python
import numpy as np
from cadence import Brain

cues = np.eye(4)
pupil = Brain.compose(4, 2, modules=(16,), seed=0, arousal=True)
rng = np.random.default_rng(0)
cue = 0
action = pupil.live(cues[[cue]])
for moment in range(60):
    reward = [1.0 if action[0] == cue % 2 else -1.0]
    cue = int(rng.integers(4))
    shown = np.eye(2)[[cue % 2]]                       # what a teacher does at this cue
    action = pupil.live(cues[[cue]], reward=reward, lesson=(shown, 1.0))

assert pupil.last_learning["demonstration_accepted"]   # the moment's lesson was taken
assert all(pupil.act(cues[[c]], greedy=True)[0] == c % 2 for c in range(4))
```

```python
import numpy as np
from cadence import Brain

cues = np.eye(4)
observation, following = cues[[0]], cues[[1]]
brain = Brain.compose(
    4, 2, modules=(16,), seed=0,
    consolidation=0.25,                  # lasting memory takes half of a witnessed unit outcome
    arousal=True, arousal_youth=30,      # a short youth for a short life
)
rng = np.random.default_rng(0)
cue = 0
action = brain.live(cues[[cue]])
modes, hits = [], []
for moment in range(600):
    rewarded = cue % 2 if moment < 300 else 1 - cue % 2   # the rule turns over halfway
    hits.append(action[0] == rewarded)
    cue = int(rng.integers(4))
    action = brain.live(cues[[cue]], reward=[1.0 if hits[-1] else -1.0])
    modes.append(brain.last_arousal["mode"])

assert modes[250:300].count("routine") >= 45 and sum(hits[250:300]) >= 45  # calm and right
assert modes[300:340].count("aroused") >= 20                               # the change wakes it
assert modes[-50:].count("routine") >= 45 and sum(hits[-50:]) >= 45        # repaired, calm again
assert brain.arousal.moments["routine"] > 4 * brain.arousal.moments["aroused"]
```

`consolidation` above is one stream's operating point on the
[odour nursery](../benchmarks/reversal/README.md); the actor's rates are the composed ones. Select
them per task; [`retune`](tune.md#retune-the-same-life) changes them in the same life.

The law, per outcome with unsigned temporal-difference error `error`:

```text
surprise = log(error / (tolerance * usual + floor * scale))   when positive, else 0
want     = max(clip((longrun - recent) / scale, 0, 1), clip((need - recent) / need, 0, 1),
               clip((need_scale * scale - recent) / (need_scale * scale), 0, 1))
level    = decay * level + (1 - decay) * (surprise + want)
```

`usual` is the running own-choice error, `recent` and `longrun` the reward at the `fast` and
`slow` rates, and `scale` the spread of learned outcomes around `longrun`. A want term with a
zero denominator is zero. The `need_scale` term reads the scale as it stood before the outcome
entered it, applies after `youth` and is zero while no outcome has entered the scale; the want
and heat read afterwards use the scale as it stands. The surprise is weighted by
`value_surprise`. The brain is aroused while `level >= threshold` and for its first `youth`
moments. Four genes are a brain's settings, named `arousal_<field>` at `compose` or `retune`
([composition](tune.md#defaults-and-expert-overrides)). The others are constants of a composed
brain: an `ArousalConfig` of your own, given whole as `arousal=`, moves them. Construction refuses
values outside their ranges, a negative `need` or `need_scale`, and `fast < slow`.

| Gene | Founder | Named | Effect |
| --- | --- | --- | --- |
| `threshold` | 0.2 | `arousal_threshold` | level at or above which the brain leaves routine |
| `heat` | 2.0 | `arousal_heat` | temperature gain per unit of the reward's drop on the heated slot; a need's want adds none; 0 removes it |
| `youth` | 100 | `arousal_youth` | first moments of a life spent aroused |
| `need` | 0.0 | `arousal_need` | reward per moment the body requires; 0 removes the need's want |
| `decay` | 0.9 | constant | share of the level one moment hands to the next, in `[0, 1)` |
| `tolerance` | 2.0 | constant | errors within this many usual errors are no surprise; large removes surprise |
| `floor` | 0.1 | constant | nor are errors within this many reward scales |
| `fast` | 0.05 | constant | rate of the recent reward; at `slow` it removes the long-run want |
| `slow` | 0.005 | constant | rate of the long-run reward, the usual error and the scale |
| `value_surprise` | 1.0 | constant | weight of surprise at the critic's forecast |
| `need_scale` | 0.1 | constant | the need as a share of the reward scale, after youth |

`brain.last_arousal` snapshots the latest moment: `mode`, `level`, `error`, `surprise`, `want`,
`temperature`, per-slot `temperatures`, `heated_slot`, `learned`, `recorded`, `sweeps` and
`learning_sweeps`. It is `None` after construction, reset or load. `brain.arousal` counts
`moments` and `sweeps` per mode, `learning_sweeps` and `age`
([class methods](api.md#arousal-cadencearousal)). An action that `step` or `act` sampled is
adopted, so a bootstrapped brain continues through `live` without a reset. Under
`memory_choice=True` the greedy choice includes the
[episodic vote](memory.md#one-choice-for-acting-teaching-and-imagining).

What to expect:

- At `need=0` an adult whose life always paid poorly is not roused; bootstrap it with `step` or a
  longer `youth`.
- The scaled need rouses an adult whose income falls below a tenth of its learned reward spread,
  whatever the unit of its rewards, and leaves a life that never paid at all calm (its scale is
  zero). In a world whose income stays below that share, the want stays at the unmet share and
  the brain stays aroused, paying learning sweeps at every moment. It is outside
  `ArousalConfig.space()`, and through `step` it is inert.
- In the nursery the associative memory carries the adaptation, and a minority of lives never
  find the moved reward.
- In an unchanging world, reward noise rouses the founders for a small share of moments.
- At a threshold of 0 every moment is aroused: a moment of `live` is then `learn` on the
  preceding outcome and a sampled `act`. Zero actor rates leave the cortex as it is; under
  `memory_choice` each reward or punishment is still written to the records the vote reads
  ([episodic limits](memory.md#episodic-limits)).
- A routine moment pays one full settle.

### Ending a life

`live(first, reward=[pay], done=[True])` pays the last act as the end of its life and draws the
next life's first act on `first`, calm or aroused. Never pass the view that ended the life: an act
drawn on it would open the next life. `learn` follows an aroused moment alone; after a calm one
it raises `RuntimeError`, since a calm act keeps no eligibility. `live` takes no `bootstrap`, so a
time limit reported there is learned as an end worth nothing. After an aroused moment,
`learn(pay, [True], last, bootstrap=brain.value(last))` closes the life as cut instead
([how a life ends](reward.md#decision-and-reset-contract)).

```python
runner = Brain.compose(4, 2, modules=(16,), seed=0, arousal=True)
action = runner.live(cues[[0]])
action = runner.live(cues[[1]], reward=[0.0])
action = runner.live(cues[[2]], reward=[-1.0], done=[True])  # cue 2 begins the next life
assert runner.pending_feedback                               # whose first act awaits its outcome
```

## Qualification and refusal

Every action, wait and independent prediction must satisfy the full potential/adaptation
equations, observers included, to `learning.tolerance` (`3e-3`) within `learning.free_steps`
(1024). The final residual is always checked against the original model, and the teaching rule
is unchanged by any of the following:

- A hard solve may fall back to half-step numerical damping inside the same budget (a
  `LearnerConfig(qualified=True)` learner uses its `damping` instead).
- A solve that does not qualify within the budget continues once from where it stopped, for
  another `free_steps` sweeps in equal shares at the full step and at successively halved steps
  (the learner's `damping` halvings, at least one). Only then is the answer refused.
  `last_settlement["rescue_steps"]` counts that continuation, and `steps`, `residual_checks` and
  `stagnation_checks` sum both solves.
- A solve that ended on a value that is not finite, and a budget of no sweeps, are refused
  without the continuation. `tolerance=None` is refused with `ValueError`.

`imagine` settles its phases to the same tolerance.

A refused answer raises `RuntimeError` before changing activity, memory, random state or pending
feedback. The retry depends on what was accepted first:

| What refused | State afterwards | Retry |
| --- | --- | --- |
| the forecast settle of `live`, before feedback | unchanged | the same call |
| the answer, after the outcome was accepted (`live`, `step`) | outcome learned and counted | `live(observations)` or `act(observations)` without the outcome |
| the moment's lesson, after the outcome was accepted (`live(lesson=)`) | outcome learned and counted; the lesson changed nothing | `live(observations, lesson=...)` without the outcome |
| learning from the outcome (`learn` feedback solve) | memory writes, trace resets and actor changes rolled back; action pending | the same outcome |

`brain.pending_feedback` says whether the current action awaits its outcome, including a routine
choice; read it before resubmitting.

```python
answer_work = brain.last_settlement
assert answer_work["qualified"] and answer_work["steps"] <= 2 * answer_work["budget"]
assert answer_work["max_residual"] <= answer_work["tolerance"]
```

`last_settlement` holds the latest completed free-answer solve, refused ones included:

- `operation`: `"act"`, `"wait"` or `"predict"` (`step` reports its `act`, `accuracy` and `fit`
  their last `predict` batch);
- `qualified`, per-row `row_qualified` and `residual`, `max_residual`;
- `steps`, `budget`, `tolerance`, `residual_checks`, `damping_halvings` and `stagnation_checks`;
- `rescue_steps` where the solve was continued (`steps` then exceeds `budget`).
- `row_sweeps` under `learning_fast_settle`, the sweeps summed over rows that stop apart.

Validation errors, `learn` and `imagine` leave it as it was; reset and load clear it. It counts
answer work only. Teaching and feedback work, refused teaching included, is in `last_learning`,
and [settlement records](api.md#record-every-settling-step) capture every solver call. Reward
eligibility has its own budget of 12 sweeps (a constant), which both scoring phases run whole;
qualified teaching is opt-in
([budgets](settling.md#qualified-teaching-budgets)).

## Outcomes that arrive later: `wait`

When a body reports an outcome only after more frames, sense those frames with
`wait(observations)`. It settles the frame, advancing activity, working trace, heard history and
recall slots, and issues no action and takes no outcome. The awaited action keeps its forecasts,
eligibility and situation, so its outcome is credited as an immediate one would be.

```python
creature = Brain.compose(4, 2, modules=(16,), seed=0, arousal=True)
creature.live(cues[[0]])
owner = creature.decision_id                 # the action that owns the next outcome
waited = 0
for frame in (cues[[1]], cues[[2]]):         # the reach is under way
    creature.wait(frame)
    waited += creature.last_settlement["steps"]
assert creature.pending_feedback and creature.decision_id == owner
creature.live(cues[[3]], reward=[1.0], decision_id=owner)
assert creature.decision_id == owner + 1     # the outcome was taken once
work = sum(creature.arousal.sweeps.values()) + creature.arousal.learning_sweeps + waited
```

- Waits are outside arousal's counts; add their `steps` to total a stream's work.
- One outcome is one temporal-difference step however many frames were waited.
- `decision_id` is the arousal age of the awaiting `live` action (the first is 1), or `None`. An
  outcome under another identity, or one reported twice, raises `ValueError` and changes nothing.
- Give the awaited outcome an explicit `reward`; an omitted one is a zero outcome.
- There is no deadline. For an outcome that will never come, `act` replaces the action without
  learning and `reset` starts a new stream.
- `wait` refuses without arousal or with several streams (`ValueError`), and with no awaited
  action (`RuntimeError`).

The caller decides which frames are waited and links the late outcome to its action. Where the
brain is to learn that link, as in a delayed key-door reward, report the moments in between
through `live` and leave the credit to eligibility.

## Learning during a continuing life

Teaching and living are two schools. What you can show belongs in a nursery, taught by lessons
before the life begins ([a nursery before life](teach.md#a-nursery-before-life)). This section is for
the life: the world pays, every moment is also a lesson, and the brain has to add to what it can do
and keep what it has. It holds with a nursery before it and without one.

```python
import numpy as np
from cadence import Brain

camper = Brain.compose(2, 3, seed=0, apical=0.1, recall=False)
for life in range(3):
    wood, warmth, paid = 0, 1.0, None
    for moment in range(50):                      # gather wood, burn it, or rest; it gets colder
        seen = np.array([[wood / 6, warmth]])     # every reading between 0 and 1
        act = camper.step(seen) if paid is None else camper.step(seen, reward=[paid])
        before, warmth = warmth, warmth - 0.1
        if act[0] == 0:
            wood = min(wood + 1, 6)
        elif act[0] == 1 and wood >= 3:
            wood, warmth = wood - 3, min(1.0, warmth + 0.6)
        paid = warmth - before                    # the body's need pays
        if warmth <= 0:
            break
    last, died = np.array([[wood / 6, warmth]]), warmth <= 0
    camper.learn([-1.0 if died else paid], [True], last,
                 bootstrap=None if died else camper.value(last))
assert not camper.pending_feedback                # every life was closed
```

### Which loop learns

| Loop | Learns from | Learns nothing while |
| --- | --- | --- |
| `live` with the founder's arousal | every outcome of its first 100 moments (`arousal_youth`), then the outcomes that surprise it or pay less than its life usually pays | outcomes match its forecasts: it is calm, and answers greedily |
| `live` at `arousal_threshold=0` | every outcome | never |
| `step` | every outcome and every label | never |

A brain that stopped learning under `live` reads `routine` in `last_arousal["mode"]`, and
`brain.arousal.moments` counts its moments in each mode. Where it should go on learning, lengthen
`arousal_youth`, give a positive `arousal_need`, lower `arousal_threshold` or live through `step`.
`live(lesson=...)` and `live(rest=...)` teach calm or aroused.

### The settings of a life

Compose `apical=0.1` and leave the rest alone until the life asks for it.

| The life | Setting | Why |
| --- | --- | --- |
| Any long life on reward | `apical=0.1` | [Quiet feedback](anatomy.md#the-apical-compartment) leaves a trained brain one settled answer to a situation. At full strength there can be two, and a solved task lapses |
| The pay follows within a few moments of the act | `actor_eta=0.3, actor_eta_bias=0.03` beside it | Three times the composed rate, and nothing forgotten. Keep the composed rate where one skill has to hold while the next is learned ([pitfalls](#pitfalls-of-a-life)) |
| The pay comes later than ten moments | `actor_gamma` | Outcomes count about `1 / (1 - actor_gamma)` moments ahead: 0.995 for 200 ([fifty moments late](reward.md#a-reward-many-moments-after-the-decision)) |
| A skill is made of many like acts | `actor_keep=0.8` | [A choice lasts](reward.md#a-choice-that-lasts-opt-in) five moments on average |
| A chain of cheap acts pays only at its end | `actor_entropy=0.02` | [A sure policy keeps trying](reward.md#exploration-over-long-reward-lives-opt-in) what costs little |
| A body or a voice that acts many times a second, or many actions | `temperature=0.1` | At the composed 0.2 the surest of two actions is drawn on 99.3% of the moments and the surest of eleven on 93.7%; at 0.1 on all but one in 2,000 |
| The senses show all the choice needs | `recall=False` | A memory of other moments only adds its own reading of the present one |
| Lessons taught it a skill that life seldom asks for | `actor_consolidation=1.0` | [What the lessons wrote](reward.md#consolidation-opt-in) is kept synapse by synapse. It reads lessons given at the `"deep"` or `"normalized"` [point](teach.md#which-teaching-point) |

The delayed response of the [preservation panel](../benchmarks/credit/README.md#preservation), 24 founders
over 4,000 episodes, read greedily every 250: the first reading at .90 or better, and what became of it.

| Brain | First at .90, median and latest | Later readings under .90 | Lives that lapse |
| --- | --- | --- | --- |
| As composed | 1,250 and 3,500 episodes | 4.9% | 8 of 24 |
| `apical=0.1` | 1,500 and 2,000 | none | none |
| `apical=0.1, actor_eta=0.3, actor_eta_bias=0.03` | 500 and 750 | none | none |

`apical=0.1` is a setting and no default, and so is a [threshold](#routine-and-repair-live) of 0, which
the third life below takes: each costs other lives
([the readings](../benchmarks/continuing_life/README.md#two-settings-that-are-no-defaults)). Quiet feedback
alone learns a short task more slowly. A brain that is never calm goes on trying where it already knows:
a taught forager eats 2.6 plants in 100 moments that way, against 4.0.

### Three lives from end to end

**A survival game, with no teacher.** The brain reads its body, its stores and its way to wood, stone,
food and fire in 18 numbers and has eleven acts. The pay is what each act did for hunger, warmth,
energy and health. A fire takes four pieces of wood and two of stone, each several like acts away, and
pays nothing until it burns.

```python
survivor = Brain.compose(18, 11, seed=0, apical=0.1, actor_gamma=0.995, actor_keep=0.8,
                         actor_entropy=0.02, recall=False)
```

Sixteen brains of sixteen live to the game's limit of ten days on at least 20 of 25 lives after 50 to
125 lives, and on 97 of 100 from there to their 200th. A brain that never learns lives three days.

**A walking spider, taught first.** A [nursery](teach.md#a-nursery-before-life) shows it the gait and
the turn. Then it lives on the metres it makes toward a goal that moves every 2,000 moments, a metre
back charged as a metre forward is paid.

```python
walker = Brain.compose(544, 4 * 27, seed=0, slots=(27,) * 4, modules=(64, 32), temperature=0.1,
                       apical=0.1, actor_consolidation=1.0, recall=False, teaching="deep")
```

Twelve spiders of twelve lived 100,000 moments without a fall. Their goals moved to another side of
them 516 times, and they faced every one, in a median of 35 moments and 102 at the slowest. They made
561 metres toward their goals per 10,000 moments at first and 608 at the end, each of the twelve more
than at first.

**The same spider with no teacher.** The pay takes the teacher's place, one skill after the other.
`actor_consolidation` and `teaching` can be left out: without lessons they change nothing. Add
`arousal={"threshold": 0.0}` and live through `live`: the brain is awake at every moment, and while it
earns less than usual one pair of legs at a time [tries more widely](#routine-and-repair-live). For its
first 60,000 moments each metre along its own heading earns 20, wherever that points. Then a metre
earns 5 as far as the body faces its goal, nothing while it faces away, and each radian it turns toward
the goal 10. A metre back and a radian away are charged as much, and a moment earns at most 0.5.

Twenty-four of twenty-four learned to walk and then to go where they are sent, seventeen of them within
30,000 moments of their first goal and all of them within 70,000. At 160,000 moments 97 of every 100
metres they walk lead toward the goal, in the median. Sent 24 new ways each, they faced 568 of 576
goals, in a median of 64 moments. Lived through `step`, without that wider try, twelve of twelve
learned it too, and some took until their 140,000th moment. A teacher is the faster and surer start.
A taught spider knows its way and leaves the arousal out: the wider try costs it 9% of its pace.

### Pitfalls of a life

- **Closing a life with another act.** Where a view ends a life, pay the last act with `learn(reward,
  [True], last)` under `step`, or with the next life's first view under `live` ([ending a
  life](#ending-a-life)). `step(last, done=[True])` draws an act on the dying view, and the next
  life's first outcome pays it ([how a life ends](reward.md#decision-and-reset-contract)). A time
  limit is no death: add `bootstrap=brain.value(last)` to `learn`.
- **A raised critic rate.** 0.3 is the rate of the composed critic. It overshoots from 1 on.
- **A higher actor rate with the full feedback.** Above 0.1 without `apical=0.1` a life learns faster
  and forgets what it had ([actor rates](reward.md#actor-rates)).
- **A horizon shorter than the task.** Pay beyond `1 / (1 - actor_gamma)` moments teaches nothing about
  the acts before it.
- **A policy sure too early.** One paying act takes the whole policy, and the chain that pays more is
  never tried: see `actor_entropy` above. A longer choice does not help: at `actor_keep=0.9` most
  lives of the game above stay at their first skill.
- **A rare skill wears away.** Every outcome moves the weights a little, and a taught skill that comes
  up once in thousands of moments is worn down by all the others. Name `actor_consolidation=1.0`
  before the life begins: of 78 turns six schooled spiders could make, 48 were gone after 50,000
  moments of walking without it, none with it. Asking for the turn four times as often did not keep
  it: 42 were gone.
- **Freezing a brain that lived on reward.** Its learning is part of how it lives. Brains that live
  ten days of the game above with `step` live one to five when the same weights only `act`. Let such a
  brain go on learning; a skill that has to stand still is taught by lessons.
- **A choice that lasts in a body.** A walking body and a voice have to correct themselves at every
  moment: leave `actor_keep` at 0.
- **Nothing left to earn.** Standing still is free, and a brain that stands earns nothing, expects
  nothing and learns nothing: a walk lost that way does not come back. Paid by the metre toward its goal
  alone, a walker that cannot turn is charged at every step while the goal lies behind it, and two of
  twelve stood still. Never charge the skill it has for the one it lacks, pay the next skill by itself,
  and keep the composed rate: at `actor_eta=0.3` three of twelve stood still on the pay of the spider above.
- **A pay the habit earns in full.** Paid alike wherever the walk led, two spiders of twelve walked in
  circles, one of them after it had faced its goals for 50,000 moments: the circle was faster. The way
  to the goal has to be the best paid one.
- **A pay that stops growing.** What earns no more is not improved. At 100 a metre and at most 0.5 a
  moment nothing beyond 50 metres per 10,000 moments is paid, and a spider stays there. Dopamine has
  a limit of its own, 10: scale the pay so that an ordinary outcome is about 1.
- **Readings on unlike scales.** A count to six beside a warmth between 0 and 1 drowns it: divide each
  reading by its range.
- **A narrow last region.** The motor region reads the last region alone. Keep it as wide as the
  composed 64 neurons.

### The memories of a continuing life

Where the founder's learning does not reach a behaviour, these opt-in settings do, each read in the
chamber that measures it (under `live` with reward only where it learns from reward):

| Situation | Settings | Chamber and mechanism |
| --- | --- | --- |
| A reversal whose failures pay nothing: the paid arm's record keeps voting after the pay moves | `memory_choice=True, memory_extinction=0.5` | [extinction](../benchmarks/extinction/README.md); [a paid action that stops paying](memory.md#a-paid-action-that-stops-paying-extinction) |
| A chain whose stages look alike and whose misses leave the observation as it was | `memory_choice=True, memory_context_hold="unchanged"` | [context key](../benchmarks/context_key/README.md); [stages that look alike](memory.md#stages-that-look-alike-the-context-hold) |
| A choice that depends on a cue the answer does not show, from the terminal reward alone | nothing: a new brain's recall memory carries the cue; without it `memory_choice=True` | [credit](../benchmarks/credit/README.md); [a cue the answer does not show](reward.md#a-cue-the-answer-does-not-show) |
| The same cue carried through distractors, taught by a lesson at the answer | nothing: a new brain's memory has no age charge (`recall_recency=0.0`) | the same chamber and section |
| A skill taught by lessons, kept while the brain lives on rewards | `actor_consolidation=1.0, temperature=0.05, arousal_heat=0.0, memory_amplitude=0.0` | [forager life](../benchmarks/forager/README.md#life); [consolidation](reward.md#consolidation-opt-in) |
| Which of two writes a read finds, from reward alone | nothing: a new brain holds `recall_position_reward=4.0` and the anchor; the chamber's recipe adds `recall_address_reward=1.0, recall_next=False` | [ordered recall](../benchmarks/sequence/README.md#ordered-recall-orderpy); [position](memory.md#position-how-long-ago-a-moment-happened) |

The chambers' READMEs give each setting's readings and costs.

```python
import numpy as np
from cadence import Brain

bandit = Brain.compose(1, 2, modules=(8,), seed=0, arousal=True, memory_choice=True,
                       memory_extinction=0.5)
cue = np.ones((1, 1))
arm = int(bandit.live(cue)[0])
for trial in range(24):  # arm 0 pays for twelve trials, then arm 1; failures pay nothing
    reward = 1.0 if arm == (0 if trial < 12 else 1) else 0.0
    arm = int(bandit.live(cue, reward=[reward])[0])
assert bandit.last_arousal is not None
```

## Surprise, and the focus it draws (opt-in)

`Brain.compose(surprise=True)` gives a brain one surprise signal, read from the settle it runs
at every moment. A stream carries its settled state from one moment into the next, and the
moment's settle starts from it. Under the moment's drive that carried state is off its equations
by a residual, which the settle then repairs. A neuron's surprise is the size of its residual at
the start of the settle, against the size that neuron is used to:

```text
r         = |synaptic input + drive + bias - v|     of the carried state, a neuron
surprise  = log(r / (tolerance * usual + floor))    where that is positive, else 0
usual    += adapt * (r - usual)  where r > usual,   else  recover * (r - usual)
```

`r` is the residual of the potential equation, the one a settle's qualification checks; the
largest `r` over the neurons is the residual the settle starts from.

```python
import numpy as np
from cadence import Brain

watcher = Brain.compose(4, 2, seed=0, backend="cpu", surprise=True)
light = np.array([[1.0, 0.0, 0.0, 0.0]])
for _ in range(8):
    watcher.act(light, greedy=True)
assert watcher.surprise.moment[0] == 0.0     # an input held: the settle has nothing to repair
watcher.act(np.array([[0.0, 0.0, 1.0, 0.0]]), greedy=True)
assert watcher.surprise.moment[0] > 2.9      # a change: the carried state is off its equations
senses = watcher.surprise.last[0, watcher.sensory_index]
# the light that went out and the light that came on
assert (senses > 0).tolist() == [True, False, True, False]
```

| Read | What it holds |
| --- | --- |
| `brain.surprise.last` | Each neuron's surprise at the latest moment, `(streams, neurons)` |
| `brain.surprise.moment` | One number per stream, `(streams,)`: the largest of its neurons'. 0: every neuron's residual lies within what it is used to. `k`: the most surprised neuron's residual was `exp(k)` times its tolerated size (`tolerance * usual + floor`) |
| `brain.surprise.usual` | Each neuron's learned usual residual. It is saved with the brain and kept by `reset()` |

**What the residual reads.** For a state that settled within the tolerance, under synapses
unchanged since, a neuron's residual is the change of its drive since that settle: at a sensory
neuron the change of its input, at a neuron a memory drives the change of what the memory reads.
A neuron that no drive enters carries no residual at the start of a settle and reads no
surprise: the association region, and the motor region wherever no record of the place store
reads into it.
So an input held reads nothing at the senses, and nothing anywhere once the memories' own
traces have come to rest with it (the working trace and the heard history are part of the drive
and take a few moments). A change reads at the neurons whose drive changed, and at the
neurons the memories drive one moment later, as the traces take the change in. A change that
recurs becomes usual within a few comings (`adapt`), and after a long rest it surprises again
(`recover`). A lesson taught between two moments adds what the changed synapses move; an outcome
is learned inside its own moment, whose act settles again under the new synapses. `moment` is
the largest over every neuron; `last[:, brain.sensory_index]` is the part the senses bring.

The brain forecasts no next input: what it carries into a moment is its last equilibrium. A
known element in an unknown order therefore reads little, and so does a new arrangement of
inputs whose changes are usual. The [surprise chamber](../benchmarks/surprise/README.md) gives
the readings, beside a second measure (how far the settle moved each neuron's activity).

**Which moments read it.** `act`, `step`, `live` and `wait` are a stream's moments: each reads
the residual once, at its first settle from the carried state (under `step` and an aroused
`live` that is the settle of the outcome, before the outcome moves the synapses), and observes
it before the moment's lesson and its memories' writes. A stream that begins from rest carries
no equilibrium, so its first moment, the moment after `reset()` and a row whose episode ended
read no surprise and teach the usual nothing. `lesson`, `predict`, `value`, `imagine` and a
rehearsal's replays leave the signal as it was, and so does a moment whose settle is refused.

**The focus.** `brain.places` gives each sensory neuron a place in one frame, such as a map's
plane: an array `(sensory neurons, d)` the program sets as its body moves, in the frame of a
held map's cells (places of another frame are refused when set beside a map; give the brain its
map before its places). Every moment then
draws one focus among those places, and among the cells of a held map with surprise
([surprise on the map](space.md#surprise-on-the-map-opt-in)). The place of the largest
surprise wins, the winner keeps `hold` of its salience from moment to moment, and a place the
focus leaves is inhibited for a while before it can win again. `brain.focus` is the `Focus`
(`place`, `sense`, `index`, `salience`, `held`, `turned`) or `None`;
`brain.orienting.bearing(origin)` is the direction to turn to and
`brain.orienting.gains(places)` a gain around the attended place. The library applies neither:
turning the body and weighting a sense are the program's.

```python
watcher.places = np.array([[-1.0, 0.0], [-0.3, 0.0], [0.3, 0.0], [1.0, 0.0]])
watcher.act(np.array([[0.0, 0.0, 0.0, 1.0]]), greedy=True)
focus = watcher.focus
assert focus is not None and focus.sense == "senses" and focus.turned
assert focus.index == 3                      # the light that came on, for the first time
assert watcher.orienting.bearing([0.0, 0.0]) == 0.0
```

`surprise` also takes the genes by name, such as `surprise={"tolerance": 3.0, "hold": 0.5}`.
The founders: `tolerance=2.0`, `floor=0.05`, `adapt=0.5` and `recover=0.01` for the signal;
`hold=0.8`, `least=0.5`, `reach=0.1`, `inhibit=1.0`, `release=0.95` and `gain=1.0` for the
focus ([the reference](api.md#surprise-and-the-focus-cadencesurprise)).

**What it changes and costs.** In a brain without a memory's strength and without records of
bound moments the option reads the settle and changes no action, weight or record: such a brain
chooses, learns and saves as the brain without it, to the bit, beside the signal's own arrays.
With `recall_strength`, `longterm_strength` or `bound=`, a moment's surprise counts as tellings
of the record or slot it writes, so those records differ; the focus a heard name draws reads it
too. The arousal law and the rate of learning take none of it: arousal's surprise is an outcome
measured against the critic's forecast, a measure of its own. Each moment costs one more evaluation of the residual, one
product of the weights with the carried activity; the chamber's table gives the milliseconds.
It runs on `backend="cpu"`: another backend, and `Lives`, refuse the option by name.

## Private imagination

```python
phases = brain.imagine([observation, following], budget=1024)
assert all(phase.qualified for phase in phases)
```

`imagine(observations, *, budget=1024)` settles supplied observations (each a batch of the live
streams) on a private trace and reads durable memory without writing it, each phase to the
learner's tolerance within `budget` sweeps. The branch's efference copy takes in the act the
brain would issue at each phase. A refused phase ends the branch and is returned, so check each
phase's `qualified` flags before using a response. Live state, parameters, records, random state
and pending outcomes are untouched. The composed brain integrates no learned model of the
world's consequences.

## Reset and save

`reset(*, keep=("arousal",))` starts every stream afresh. It clears activity, eligibility, any
pending action, the working trace, the efference copy, the heard history and the episodic
context, along with `last_learning`, `last_settlement` and `last_arousal`. It keeps parameters
and associative records; recall slots survive only with `"slots"` in `keep`
([recall](memory.md#the-recall-memory-in-full)). For the arousal:

- **Kept (the default).** Its level, recent and long-run reward, usual errors, reward scale (and
  with it the scaled need), their counts, its age and its work counts carry into the new stream,
  as if `brain.arousal.to_dict()` saved before the reset were restored with `Arousal.from_dict`
  after it. A brain aroused when it was reset begins the new stream aroused.
- **Not kept** (`keep=()` or `keep=("slots",)`). The arousal starts calm with its references
  cleared and its age kept, as after `brain.arousal.reset()`. An adult at `need=0` is then roused
  only by surprise and can stay calm in a world that stopped paying, and the scaled need wants
  nothing until outcomes enter the new stream's scale.

Keep the arousal when the new stream continues the same life. In a two-armed bandit with one
constant observation whose paying arm moved after 300 moments
(`Brain.compose(1, 2, modules=(16,), arousal=True, recall=False)`, seeds 0 to 4):

- Reset with `keep=()`, adults chose the newly paying arm at none of the next 120 moments.
- Reset keeping the arousal, they fell short of the income they were used to, woke and chose the
  newly paying arm at 38 to 40 of the last 40 moments, as they did living on without the reset.
- Reset into a stream that paid as the old one did, they kept their arm at all 120 moments, calm at
  all but 2 of 600.
- Reset into one whose arm paid 2.0 in place of 1.0, they were awake for 21 to 47 moments, with the
  reset and without it, and calm over the last 40.

Either reset starts the neural state afresh: in the stream that paid as the old one did, the first 7 to 14
moments after a reset settled from rest at 32 sweeps each, where the continuing stream needed no
sweep.

A save carries parameters, critic, the learner's optimizer, random state, every trace and
memory, arousal, an action awaiting feedback and what a waiting stream has sensed; load
validates them ([formats](api.md#brain-cadence)). On the CPU the resumed brain continues with
the same actions in the continuation tests. To compare arrays bit for bit, keep the backend,
machine and libraries fixed and set the BLAS thread variables to 1 before importing NumPy
([a reloaded brain and BLAS threads](backends.md#a-reloaded-brain-and-blas-threads)).
Resume the same rows, supply the pending outcome once and save the environment separately. If `live` refuses an answer, the
[qualification rules](#qualification-and-refusal) say how to retry without reporting an outcome
twice.

```python
brain.save("brain.npz")
resumed = Brain.load("brain.npz")

# Resume the same pending action with the same measured outcome.
reward = (action == 0).astype(float)
continued = brain.live(observation, reward=reward)
replayed = resumed.live(observation, reward=reward)
assert np.array_equal(continued, replayed)
assert brain.arousal.to_dict() == resumed.arousal.to_dict()
assert brain.last_arousal == resumed.last_arousal
```

```python
state = brain.arousal.to_dict()
brain.reset()                                    # the arousal state carries on as it is
assert brain.arousal.to_dict() == state
brain.save("continuing-brain.npz")
resumed = Brain.load("continuing-brain.npz")
```

## Add optional observers

In Cadence, **System 2** is optional feedback from regions that read the brain's own neural
activity. **It is experimental:** its two settings, `observers` and
[`recall_sense`](memory.md#the-reads-match-as-a-sense-opt-in), stand outside the interface that 1.0
freezes and may change in a later release. Compose a brain without them first.

An observer receives activity from the processing regions, motor region and earlier
observers, and sends influence back through synapses during the same settlement. The full
equation check includes its live state and its returns. `Brain.compose` adds these regions with
`observers`:

```python
recursive = Brain.compose(
    inputs=4, actions=2, modules=(16, 8), observers=(8,), seed=7,
    arousal=True,
)
assert recursive.live(observation).shape == (1,)
```

Observers attach to any module count and use the same `act`, `live` and `step` calls.

What is measured so far is one chamber, a brain that [may pass a question instead of answering
it](../benchmarks/system2/README.md). An observer that reads the memory's match learns by lessons
which questions to pass, and a fixed threshold on the same match pays as much (.684 against .686 a
question). That observer speaks to the passing slot alone: its return into System 1 was held at zero. Four of the six declared bars hold. Cutting the match it reads, or what it returns, takes
more than half of the gain away on 8 founders of 12, where the bar asks for 10. Taught by reward
alone, no useful pass came about. Whether recursive feedback does more than such a threshold is
open; to test it on a task, cut the observer's return on a copy of the same trained brain and run the
same observations again. [Compose a brain](tune.md#brain) covers the wiring.

## Defaults and the thinking clock

| Mechanism | Default in `Brain.compose` | Advances on |
| --- | --- | --- |
| Neural activity | retained | each accepted action and each `wait` |
| Memories | working trace, heard history, recall memory and associative store on, the rest opt-in | as listed in [memory](memory.md#memory-in-the-composed-brain); `wait` advances the working trace, heard history and recall slots |
| Arousal | off unless `arousal=True` | each outcome `live` receives |
| Observers | none unless requested | the same neural solve |
| Imagination | explicit call | supplied hypothetical observations |
| Backend | `backend="auto"`: the fastest the machine has for the brain's size, chosen at its first moment; float32 on a device | once, at the first moment ([the default backend](backends.md#the-default-backend)) |

A run that must repeat to the bit names `backend="cpu"`. No hidden thread drives the brain; the application owns scheduling. A `step` consumes a real
transition, so never call it per UI frame; frames before a `live` outcome go to `wait`.
[Memory](memory.md) describes each store.

### What each call changes

| Call | Weights | Records | Stream: activity, traces, recall slots | Afterwards |
| --- | --- | --- | --- | --- |
| `live`, calm | none | the outcome that woke it | advances | its act awaits its outcome, which only `live` takes |
| `live`, aroused, and `step` | from the outcome, and from `step`'s labels | the outcome | advances | its act awaits its outcome |
| `act`, sampled | none | none | advances | its act awaits its outcome, in place of any other |
| `act`, greedy | none | none | advances | no outcome is awaited |
| `learn` | from the outcome | the outcome | settles the next state and writes no moment | no outcome is awaited |
| `lesson` | from the labels, the recall memory's address with them | the taught rows, where the episodic records keep demonstrations | unchanged | refused while a sampled act awaits its outcome |
| `wait` | none | none | advances | the awaited outcome stays awaited |
| `predict`, `value`, `imagine` | none | none | unchanged | unchanged |

Records are the associative store's and the episodic records' (which outcomes they take:
[what is written](memory.md#how-it-works)). `live(lesson=...)` teaches as `lesson` does, calm or
aroused. `rest` teaches the cortex and writes no moment; `reset` clears the streams and keeps the
weights and records ([reset and save](#reset-and-save)).
