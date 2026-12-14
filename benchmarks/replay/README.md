# Night-replay chamber

This bounded instrument asks whether a continuing `Brain.compose` brain gains from
re-experiencing its own day through `step`, the offline replay that
[issue 139](https://github.com/muellerberndt/cadence/issues/139) reported as
collapsing a greedy policy to the resting action, and it supplies the
equal-experience comparison of awake use against replay that
[issue 112](https://github.com/muellerberndt/cadence/issues/112) asks for. It tests
one composed brain on one synthetic world; it does not choose defaults, establish a
consolidation mechanism or complete either contract. Read the
[reward guide](../../docs/reward.md#replaying-a-life-through-step) and the
[world-model guide](../../docs/start.md#one-continuing-equilibrium-brain) before interpreting results.

## What runs

The world is one decision per interval. A cue in {-1, +1} sits in the observation
beside two lagged outcomes, their momentum and magnitude, the time of day and a
constant. The interval's outcome is signed, in small units. The brain can stay, move
left or move right; moving left earns the outcome less a cost of 2, moving right the
negated outcome less the cost, staying nothing. In the `signal` world the outcome is
four times the cue plus noise, so the cue decides which move pays; in the `noise`
world the outcome is noise and the cue a coin, so staying is the best policy. This is
the contract of the reported paper-trading loop: hold, buy and sell; an outcome in
basis points; a fixed cost per trade. Nothing here is a trading claim.

For each seed and setting, `night_replay.py` runs:

1. **The day.** `days` decisions on one stream, `step(observation, reward=...)` with
   the reward of the preceding sampled action.
2. **The night.** A saved copy replays `rounds` rounds of the day: the original day,
   its mirror (directional inputs and outcomes negated) and a half-interval shift.
   Each pass starts by paying the reward owed to the pending action with
   `done=True`, so passes are separate episodes. Nothing but `step` is called; the
   copy cannot tell the night from a day.
3. **The awake control.** Another saved copy continues for exactly as many decisions
   on fresh days of the same world.
4. **The readings**, each on a frozen copy (save, load, `reset`), before the night,
   after it and after the awake control: the greedy choice on each of the day's
   observations in order, with the trace carried as in life; the per-observation
   policies and their *dependence* on the observation, the mean total variation
   between each policy and the mean policy (0 when the choice ignores the
   observation, near 0.5 here when it follows the cue); the *cue agreement*, the share
   of greedy choices that make the paying move in the signal world; the graph-only
   choice (`predict`, without trace or memory); the memory's mean recall drive per
   action; and the shares of outcomes the dopamine cap clipped (`report["capped"]`)
   and of saturated motor outputs during the day.

The brain is `Brain.compose(8, 3, observers=(8,))` with the reported configuration
(`consolidation=0.05`, `gamma=0.9`, `lam=0.8`). Its actor steps 0.1 with a bias step of
0.01, the composed step of 0.109.0; until 0.108.1 the composed actor stepped 1.0 with a
bias step of 0.05. The settings change only what they name: `trace-1-0.8` sets
`working_memory_amplitude=1.0, working_memory_decay=0.8`, `trace-off` sets the amplitude
to zero, `actor-0.1` and `actor-0.03` set the actor's `eta` with `eta_bias` a tenth of it
(`actor-0.1` now composes the same brain as `defaults`), `no-memory` passes `episodic=False`,
`frozen-actor` zeroes the actor and critic rates, `no-cost` removes the cost of a
move and `reward/5` divides every reward by five. The `centered` rows of the tables set
`dopamine_center=0.9`, the centred dopamine that the library removed after 0.84.3; the
arm runs on releases up to 0.84.3, and its readings stay as recorded.

```bash
python benchmarks/replay/night_replay.py --seeds 5 --days 40 --rounds 3 --workers 4 --out night.json
python benchmarks/replay/night_replay.py --world signal --settings defaults,trace-1-0.8+actor-0.1
```

The protocol test in `tests/test_replay_chamber.py` checks that the readings leave the
live brain byte-identical, that the night and the awake control consume the same
number of decisions, and that settings change only the named parameters.

## Measured: a 40-decision day, three rounds, five seeds

The rows of `defaults`, `trace-1-0.8`, `trace-off`, `no-memory`, `no-cost` and `reward/5`
ran on commit 3d016c41, the source of 0.109.0 before its release (the composed actor at a
step of 0.1, bias 0.01), on an AWS c8g (Graviton, Python 3.11, NumPy path), one core a
life. The rows marked 0.73.1 ran on Cadence 0.73.1 source with the `capped` reading;
cadence-net 0.72.1 gives the same numbers, since the composed settlement and learning are
unchanged for three actions, except the `capped` column of `centered`, where the chamber's
fallback on releases without the reading counts the raw error against the cap rather than
the centred signal that is clipped (0.32 and 0.26 there). `actor 1.0` is the `defaults`
row of 0.73.1, whose composed actor stepped 1.0 with a bias step of 0.05
(`actor_eta=1.0, actor_eta_bias=0.05`, the composed step until 0.108.1); `centered` ran at
that step as well. No setting of the chamber composes a step of 1.0 now. On the current
library `defaults`, `trace-1-0.8` and `trace-off` compose the same brains as `actor-0.1`,
`trace-1-0.8+actor-0.1` and `trace-off+actor-0.1` and read the same, so the gap between
such a pair here is the library's change since 0.73.1.
Cells are means over five seeds; "night at 1.00" counts seeds whose greedy choice
agreed with the cue rule on every observation after the night.

### Signal world: the cue decides the paying move

| Setting | Dependence before / night / awake | Cue agreement before / night / awake | Night at 1.00 (seeds) | Capped (day) | Saturation (day) |
| --- | --- | --- | --- | --- | --- |
| `defaults` | 0.45 / 0.48 / 0.47 | 0.93 / 1.00 / 1.00 | 5 of 5 | 0.66 | 0.58 |
| `actor 1.0` (0.73.1) | 0.24 / 0.06 / 0.31 | 0.60 / 0.39 / 0.62 | 0 of 5 | 0.43 | 0.76 |
| `trace-1-0.8` | 0.46 / 0.48 / 0.47 | 0.96 / 1.00 / 0.99 | 5 of 5 | 0.69 | 0.57 |
| `trace-off` | 0.46 / 0.48 / 0.47 | 0.94 / 1.00 / 0.99 | 5 of 5 | 0.70 | 0.58 |
| `actor-0.1` (0.73.1) | 0.43 / 0.46 / 0.48 | 0.78 / 0.98 / 0.99 | 4 of 5 | 0.54 | 0.64 |
| `trace-1-0.8+actor-0.1` (0.73.1) | 0.44 / 0.48 / 0.48 | 0.90 / 1.00 / 1.00 | 5 of 5 | 0.66 | 0.68 |
| `trace-1-0.8+actor-0.03` (0.73.1) | 0.46 / 0.48 / 0.48 | 0.91 / 1.00 / 0.99 | 5 of 5 | 0.63 | 0.64 |
| `trace-off+actor-0.1` (0.73.1) | 0.47 / 0.48 / 0.47 | 0.96 / 1.00 / 0.99 | 5 of 5 | 0.69 | 0.68 |
| `no-memory+trace-1-0.8+actor-0.1` (0.73.1) | 0.07 / 0.11 / 0.05 | 0.31 / 0.12 / 0.25 | 0 of 5 | 0.70 | 0.65 |
| `no-memory` | 0.06 / 0.09 / 0.12 | 0.40 / 0.38 / 0.47 | 0 of 5 | 0.58 | 0.54 |
| `frozen-actor` (0.73.1) | 0.45 / 0.48 / 0.48 | 0.86 / 0.96 / 0.89 | 3 of 5 | 0.56 | 0.62 |
| `no-cost` | 0.46 / 0.48 / 0.48 | 1.00 / 1.00 / 1.00 | 5 of 5 | 0.88 | 0.62 |
| `reward/5` | 0.27 / 0.24 / 0.46 | 0.73 / 0.81 / 1.00 | 2 of 5 | 0.19 | 0.52 |
| `centered` (0.73.1) | 0.15 / 0.13 / 0.31 | 0.39 / 0.52 / 0.62 | 1 of 5 | 0.19 | 0.74 |

### Noise world: nothing pays, staying is correct

| Setting | Dependence before / night / awake | Greedy after the night (stay, left, right; summed over seeds) | Capped (day) | Saturation (day) |
| --- | --- | --- | --- | --- |
| `defaults` | 0.16 / 0.01 / 0.00 | 200, 0, 0 | 0.39 | 0.66 |
| `actor 1.0` (0.73.1) | 0.02 / 0.01 / 0.00 | 200, 0, 0 | 0.19 | 0.74 |
| `trace-1-0.8` | 0.16 / 0.00 / 0.00 | 200, 0, 0 | 0.43 | 0.67 |
| `trace-off` | 0.16 / 0.00 / 0.00 | 200, 0, 0 | 0.43 | 0.68 |
| `actor-0.1` (0.73.1) | 0.04 / 0.01 / 0.01 | 200, 0, 0 | 0.24 | 0.65 |
| `trace-1-0.8+actor-0.1` (0.73.1) | 0.11 / 0.01 / 0.02 | 200, 0, 0 | 0.25 | 0.64 |
| `trace-1-0.8+actor-0.03` (0.73.1) | 0.12 / 0.04 / 0.03 | 199, 1, 0 | 0.36 | 0.70 |
| `trace-off+actor-0.1` (0.73.1) | 0.21 / 0.00 / 0.00 | 200, 0, 0 | 0.41 | 0.64 |
| `no-memory+trace-1-0.8+actor-0.1` (0.73.1) | 0.07 / 0.01 / 0.04 | 200, 0, 0 | 0.37 | 0.58 |
| `no-memory` | 0.04 / 0.00 / 0.00 | 200, 0, 0 | 0.45 | 0.45 |
| `frozen-actor` (0.73.1) | 0.17 / 0.14 / 0.12 | 156, 15, 29 | 0.38 | 0.65 |
| `no-cost` | 0.37 / 0.38 / 0.28 | 33, 84, 83 | 0.48 | 0.59 |
| `reward/5` | 0.09 / 0.00 / 0.00 | 200, 0, 0 | 0.07 | 0.63 |
| `centered` (0.73.1) | 0.02 / 0.03 / 0.02 | 93, 56, 51 | 0.18 | 0.76 |

## What the readings say

- **At the composed step the day learns the cue and a night helps.** In the signal
  world the day's agreement reads 0.93, 0.96 and 0.94 with the default trace, the
  trace at 1.0/0.8 and the trace off, and the night raises it to 1.00 on every seed,
  as the same number of fresh decisions does (0.99 to 1.00). In the noise world the
  day's choice still follows the observation a little (dependence 0.16), and the
  night and the awake control end on `stay` on every seed, the correct answer there.
  On 0.73.1 the same step (`actor-0.1`) read 0.78 after the day and 0.98 after the
  night (4 of 5 seeds at 1.00).
- **A step of 1.0 on one stream walks the policy to a held action.** At
  `actor_eta=1.0, actor_eta_bias=0.05` (`actor 1.0`, the composed step until 0.108.1,
  on 0.73.1) the choice ignores the observation before any night (dependence 0.02
  without a signal), and in the signal world the night lowered the cue agreement from
  0.60 to 0.39 while the same number of fresh decisions kept it at 0.62. The collapse
  the issue reports is a replay of a day whose updates were already destroying what
  the day had learned. That step was selected on batches of 32 streams, where the
  update is an average over the batch; one stream gets the same step on one sample.
- **The cost is what makes staying right in the noise world.** Without a cost
  (`no-cost`) every action pays nothing on average, and the choice keeps following the
  observation through the night (dependence 0.37 after the day, 0.38 after the night):
  no seed ends the night on one action (33 stays, 84 lefts and 83 rights over five
  seeds). In the signal world the cue then decides from the first day, 1.00 on every
  seed.
- **Outcomes beyond the cap teach their sign alone.** `capped` is 0.4 to 0.9 of the
  day's outcomes at the default `dopamine_cap=1.0`: a gain of one unit and a loss of
  six move every synapse by the same amount. Dividing the rewards by five
  (`reward/5`) lowers `capped` to 0.19 in the signal world and 0.07 in the noise
  world, and the day learns less of the cue (0.73 against 0.93). The awake control
  then reaches 1.00 on every seed and the night 0.81: two of five seeds end the night
  choosing one move on 39 or 40 of the 40 observations.
- **The associative memory is the fast learner of this task.** With the actor and
  critic frozen the memory alone reached 0.86 agreement in the day and 0.96 after
  the night (0.73.1): it stores the outcome of the chosen move keyed by the
  observation, and the cue is in the key. Without the memory the composed actor
  reaches 0.40 in the day, 0.38 after the night and 0.47 awake, no seed at 1.00 after
  the night; on 0.73.1 the actor at 0.1 with the trace at 1.0/0.8 reached 0.31 and
  the night lowered it to 0.12. In the noise world the memory leans the choice to
  `stay` (156 of 200 after the night under a frozen actor, 0.73.1), since a move that
  lost is recalled as a loss.
- **The working trace.** At the composed step the trace changes little on this task:
  the day's agreement reads 0.93 at the default, 0.96 at 1.0/0.8 and 0.94 with the
  trace off, and every night ends at 1.00. On 0.73.1 the trace at 1.0/0.8 raised the
  day's agreement at the same step from 0.78 to 0.90. On the continuing bandit below
  it is the deciding setting.
- **A night is worth about as much as the same number of fresh decisions where the
  day's updates are sound, and less than nothing where they are not.** At the
  composed step the night and the awake control both reach 1.00 after a 40-decision
  day. At a step of 1.0 (`actor 1.0`, 0.73.1) the night reached 0.39 against 0.62
  awake. A long night harms at the composed step as well: after a 144-decision day
  with the default trace, three rounds left two of five seeds choosing one move on 143
  of the 144 observations, the night's agreement 0.70 against 1.00 awake
  ([below](#a-longer-day-and-a-longer-night)). The night beat fresh days most
  under the frozen actor (0.96 against 0.89, 0.73.1): the memory's consolidation
  rule rewards repetition of the same keys, which fresh days do not supply.

## A longer day and a longer night

The rows of `defaults`, `trace-1-0.8` and `trace-off` ran on commit 3d016c41, the
source of 0.109.0 before its release (the composed actor at a step of 0.1, bias
0.01), on an AWS c8g (Graviton, Python 3.11, NumPy path), one core a life. The rows
marked 0.72.1 ran on cadence-net 0.72.1; `actor 1.0` is that release's `defaults`
row, whose composed actor stepped 1.0 (`actor_eta=1.0, actor_eta_bias=0.05`, the
composed step until 0.108.1). Five seeds, the settings that matter; the day's
agreement and the night's, with the awake control.

| Setting | 144 decisions, 3 rounds: before / night / awake | 40 decisions, 10 rounds: before / night / awake |
| --- | --- | --- |
| `defaults` (signal, cue agreement) | 1.00 / 0.70 / 1.00 | 0.93 / 1.00 / 1.00 |
| `actor 1.0` (signal, cue agreement; 0.72.1) | 0.12 / 0.20 / 0.12 | 0.60 / 0.32 / 0.54 |
| `trace-1-0.8` (signal, cue agreement) | 1.00 / 1.00 / 1.00 | 0.96 / 1.00 / 1.00 |
| `trace-off` (signal, cue agreement) | 1.00 / 1.00 / 0.99 | 0.94 / 1.00 / 1.00 |
| `trace-1-0.8+actor-0.1` (signal, cue agreement; 0.72.1) | 1.00 / 0.88 / 1.00 | 0.90 / 1.00 / 1.00 |
| `trace-1-0.8+actor-0.03` (signal, cue agreement; 0.72.1) | 0.93 / 1.00 / 1.00 | 0.91 / 1.00 / 1.00 |
| `trace-off+actor-0.1` (signal, cue agreement; 0.72.1) | 1.00 / 1.00 / 1.00 | 0.96 / 0.97 / 1.00 |
| `no-memory+trace-1-0.8+actor-0.1` (signal, cue agreement; 0.72.1) | 0.30 / 0.01 / 0.10 | 0.31 / 0.11 / 0.20 |
| `frozen-actor` (signal, cue agreement; 0.72.1) | 0.87 / 0.96 / 0.97 | 0.86 / 0.97 / 0.91 |
| `defaults` (noise, dependence) | 0.01 / 0.00 / 0.00 | 0.16 / 0.00 / 0.00 |
| `trace-1-0.8+actor-0.1` (noise, dependence; 0.72.1) | 0.07 / 0.00 / 0.00 | 0.11 / 0.02 / 0.00 |
| `trace-1-0.8+actor-0.03` (noise, dependence; 0.72.1) | 0.06 / 0.01 / 0.01 | 0.12 / 0.04 / 0.01 |

At the composed step a 144-decision day reads 1.00 with the default trace, the trace
at 1.0/0.8 and the trace off, and a night of three rounds keeps it at 1.0/0.8 or off.
With the default trace the same night erodes it (1.00 to 0.70): seed 0 ends the night
on `stay` (agreement 0.01) and seed 3 on `right` (0.49), where the awake control keeps
every seed at 1.00.
On cadence-net 0.72.1 with the trace at 1.0/0.8 a night at a step of 0.1 eroded the
day (1.00 to 0.88) and at 0.03 kept it (0.93 to 1.00). Ten rounds of a short day are
no worse than three: at the composed step all three traces end them at 1.00.

## The working trace on a continuing bandit

The chamber's second instrument is the contextual bandit of
`tests/test_generic.py` (four one-hot contexts, the matching action pays one) run as
one continuing life: one stream, no resets, 600 decisions through `step` with
`gamma=0, lam=0`, the greedy hit rate on 200 fresh contexts read from a frozen
copy afterwards (chance 0.25). Every reading here is of release 0.84.3, whose composed
actor stepped 1.0 (the composed step until 0.108.1); the repository holds no driver of
the grid, and it is not rerun. `Brain.build(4, 4)` of that release, which has no working
trace, reached 0.94, 1.00 and 1.00 over three seeds; `Brain.compose(4, 4)` at its
defaults, a step of 1.0, 0.33, 0.21 and 0.29. The grid below varies the composed trace
and the actor rate.

| Working trace (amplitude, decay) | Actor rate 1.0, the composed step until 0.108.1: hit rate per seed | Actor rate 0.1, the composed step of 0.109.0: hit rate per seed |
| --- | --- | --- |
| 3.0, 0.2 (compose default) | 0.24, 0.22, 0.30 | 0.60, 0.66, 0.72 |
| 1.0, 0.2 | 0.23, 0.21, 0.26 | 1.00, 0.95, 0.70 |
| 1.0, 0.8 | 0.27, 0.23, 0.32 | 0.96, 0.85, 0.98 |
| 0.5, 0.8 | 0.67, 0.33, 0.48 | 1.00, 1.00, 1.00 |
| 0.3, 0.8 | 0.72, 0.95, 1.00 | 1.00, 1.00, 1.00 |
| 0.1, 0.8 | 1.00, 1.00, 1.00 | 1.00, 1.00, 1.00 |
| 0.0 (trace off) | 1.00, 1.00, 1.00 | 1.00, 1.00, 1.00 |

Where the previous moment carries nothing the decision needs, the trace of the
association cortex, at amplitude 3.0 into the prefrontal projection of scale 12, holds
that cortex on its own history, and the actor at rate 1.0 cannot learn it away. The
same brain with `gamma=0.9, lam=0.8` gives the same picture (that build 1.00, 0.90,
1.00; the composed defaults of 0.84.3, a step of 1.0, 0.23, 0.28, 0.21; the trace off
1.00, 0.90, 1.00). This is one task; the [vanished-cue chamber](../recall/README.md)
needs the trace the bandit does not, and neither selects a default.

## Limits

One synthetic world with a two-valued cue, one composition, five seeds, no physical
time. The readings are of a frozen copy on the day's own observations; held-out
days are not scored. The bandit grid has three seeds. These numbers describe the
measured settings and nothing beyond them; an application must measure its own
day, its own night and its own awake control before adopting a slept brain.
