# A life without resets

Does the actor learn from reward when no outcome ever ends an episode? Each world is one
continuing stream: `step(x, reward=r, done=[False])` at every moment, so the critic's value of
the next moment is the only route by which a payment reaches the moves before it.

## The worlds

| World | Observation (32 inputs) | Pays | Best play |
| --- | --- | --- | --- |
| `lookup` | one of 11 situations, one-hot, the rest noise in [0, 0.2]; each moment independent | 1 for the action of the situation's number | 1.0 a moment |
| `forage` | the hand, empty or full, one-hot | 1 for EAT (action 1) with food in hand; GATHER (action 0) fills it; 9 actions do nothing | 0.5 a moment, alternating |
| `chain` | the step reached, one of five, one-hot | 1 when the fifth step is taken in order; any other action stays | 0.2 a moment; the first step's credit lies four moments before its payment |

Every brain is `Brain.compose(32, 11, modules=(32, 16), seed=founder)` on the CPU backend.
References learn on the same observations: a linear softmax actor-critic (TD(0), actor step 0.1,
critic 0.05, gamma 0.9) and a Q-table over the situation the observation shows (step 0.1,
gamma 0.9, epsilon 0.1, so its best on `lookup` is 0.9 of the optimum and lower where a random
move breaks a sequence).

## Readings

Mean payment of the last 1,000 moments, founders 1 to 5 (lookup 6,000 moments, forage 8,000,
chain 12,000), one core each. *Quiet* is `apical=0.1, actor_eta=0.3, actor_eta_bias=0.03`:

| World | Composed actor | Quiet | `actor_eta=1.0, actor_eta_bias=0.05` | Linear actor-critic | Q-table |
| --- | --- | --- | --- | --- | --- |
| `lookup` | 0.735, 0.694, 0.750, 0.741, 0.722 | 0.800, 0.818, 0.828, 0.789, 0.777 | 0.920, 0.817, 0.636, 0.884, 0.668 | 0.951, 0.868, 0.852, 0.920, 0.862 | 0.243, 0.252, 0.428, 0.266, 0.170 |
| `forage` | 0.431, 0.463, 0.461, 0.458, 0.436 | 0.463, 0.467, 0.473, 0.440, 0.465 | 0.318, 0.001, 0.007, 0.306, 0.003 | 0.498, 0.494, 0.497, 0.496, 0.499 | 0.456, 0.449, 0.454, 0.451, 0.454 |
| `chain` | 0.089, 0.025, 0.025, 0.095, 0.095 | 0.173, 0.165, 0.169, 0.150, 0.174 | 0.189, 0.186, 0.158, 0.159, 0.175 | 0.192, 0.193, 0.194, 0.190, 0.190 | 0.182, 0.181, 0.184, 0.181, 0.180 |

- Quiet feedback at three times the composed rate learns all three worlds on every founder, the
  chain included, whose first step lies four moments before its payment.
- The composed actor learns `lookup` and `forage` on every founder and is still climbing on
  `lookup` and on the chain when these lives end.
- The step of 1.0 finds the alternation on `forage` and loses it again on every founder; on
  `lookup` its curve falls back for hundreds of moments at a time.
- On 0.109.0 the composed actor read 0.74 to 0.88, 0.46 to 0.47 and 0.02 to 0.17.
- The Q-table is a weak reference on `lookup`, where every wrong action also earns the
  discounted value of the next situation; it is quoted for `forage` and `chain`.

Through [`live`](../../docs/life.md#routine-and-repair-live) (the arm `live`: the composed brain with
arousal and a need of 0.8 of the world's optimum, twice the moments), founders 1 to 10, mean and range:
`lookup` 0.974 (0.927 to 1.000), `forage` 0.464 (0.386 to 0.500), `chain` 0.115 (0.023 to 0.161). With the
want's heat on the unmet need as well, as it was until 0.109.0, the same lives make 0.791, 0.211 and 0.029.

## With the episodic vote

`memory_choice=True` beside the composed brain (the arms `vote` and `live_vote`), founders 1 to 10, mean
and range of the payment of the last 1,000 moments. 0.110.0 counted the place read and the context read
of its records by half each; 0.110.1 learns [how far to trust each](../../docs/memory.md#how-it-works):

| World | Through | Without the vote | The plain mean (0.110.0) | The learned trust (0.110.1) |
| --- | --- | --- | --- | --- |
| `lookup` | `step` | 0.732 (0.694 to 0.756) | 0.470 (0.295 to 0.635) | 0.814 (0.744 to 0.882) |
| | `live` | 0.974 (0.927 to 1.000) | 0.648 (0.442 to 0.743) | 0.875 (0.754 to 0.960) |
| `forage` | `step` | 0.442 (0.417 to 0.463) | 0.488 (0.482 to 0.490) | 0.488 (0.480 to 0.494) |
| | `live` | 0.464 (0.386 to 0.500) | 0.451 (0.399 to 0.498) | 0.445 (0.385 to 0.497) |
| `chain` | `step` | 0.058 (0.025 to 0.117) | 0.073 (0.023 to 0.139) | 0.080 (0.027 to 0.143) |
| | `live` | 0.115 (0.023 to 0.161) | 0.150 (0.135 to 0.164) | 0.154 (0.143 to 0.166) |

On `lookup` the context of a moment says nothing about its answer. The trust learns that through
`step`, where it ends at the place read alone; through `live` a calm brain learns from few outcomes,
the trust stays near the newborn's halves, and the vote costs.

The vote's other readings on the same two releases, the first two rows on 24 fresh seeds (61 to 84), the
rest on the founders and seeds of each chamber:

| Reading | The plain mean (0.110.0) | The learned trust (0.110.1) |
| --- | --- | --- |
| the lookup of [#432](https://github.com/muellerberndt/cadence/issues/432), 11 situations, misses pay 0: right answers in the last 1,000 moments of 4,000 (0.60 without the vote) | 0.40 | 0.70 |
| a chain of four steps paid at its end, no attempt marked, through `step`: completions in 1,000 moments | 179 | 188 |
| [odour nursery](../reversal/README.md) through `live`: lives passing every check, of 24 | 19 | 21 |
| the same, every outcome learned | 16 | 21 |
| [two cues](../credit/README.md), one answer, 0, 1 and 2 events between: founders at .90, of 12 | 12, 7, 0 | 12, 12, 2 |
| [key-door nursery](../keydoor/README.md) through `live`: lives, of 24 | 24 | 24 |
| [delayed credit](../delayed_credit/README.md), the key-door and the T-maze 10 moments late: founders, of 12 | 12, 12 | 12, 12 |

The extinction and the chains of the context key are in the table below.

## Every reward chamber on 0.110.0

The composed reward step of 0.110.0 is taken about each neuron's usual activity and over the energy
of its credit ([the rule](../../docs/reward.md#eligibility-traces-and-dopamine)). Each row is that
chamber's own protocol, on the same founders and seeds for every brain, one core a life:

| Chamber | Reading | 0.109.0 | Composed | Quiet |
| --- | --- | --- | --- | --- |
| [Odour nursery](../reversal/README.md), `live` | lives passing every check, of 24 | 22 | 24 | 23 |
| The same, every outcome learned | the same | 4 | 1 | 0 |
| [Bandit with reversal](../credit/README.md#preservation) | lives winning every block, of 24 | 24 | 23 | 23 |
| [Contextual bandit](../credit/README.md#preservation) | seeds, of 24 | 24 | 24 | 24 |
| [Delayed response](../credit/README.md#preservation) | seeds, of 24 | 21 | 17 | 24 |
| [Key-door nursery](../keydoor/README.md), `live`, the critic at 0.3 | lives, of 24 | | 22 | 22 |
| The same, the critic at the protocol's 5 | the same | 15 | 19 | 18 |
| [Extinction](../extinction/README.md), failures pay 0 | reversals learned, of 24 | 3 | 12 | |
| The same with `memory_extinction=0.5` | the same; median lag | 18; 72 to 87 | 24; 31 | |
| [Chains](../context_key/README.md) whose stages look alike | passes of 96, the hold against none | 38 against 13 | 89 against 46 | |
| Chains whose stages show | the same | 95 against 95 | 96 against 96 | |
| Chains whose right action changes nothing visible | the same | 0 against 3 | 2 against 9 | |
| The same, misses cost 0.05 | passes of 48, `"punished"` against none | 18 against 10 | 26 against 18 | |
| [Two cues](../credit/README.md), one answer, 0, 1 and 2 events between | founders at .90, of 12 | 6, 6, 6 of 6 | 12, 12, 9 | |
| The same without the recall memory | the same | 1 of 18, 0 of 6, 0 of 6 | 2, 0, 0 | 10, 2, 0 |
| [Delayed credit](../delayed_credit/README.md), the key-door 10 and 50 moments late | founders at .90 after 4,096 episodes, of 12 | 12, 11 | 11, 1 | 12, 4 |
| The same, the T-maze 10 moments late | the same | 7 | 10 | 11 |
| The key-door 50 moments late at `actor_gamma=0.98` | the same | 12 | 7 | 11 |
| The same with `apical=0.1, actor_entropy=0.02` | the same | | 12 | 12 |
| The T-maze 50 moments late with `actor_hold=1.0` | the same, of 6 | 6 | 6 | |
| [Forager](../forager/README.md#life), a taught brain living on | plants a body in 100 moments, 8 founders | 3.50 | 3.94 | |
| The same with the settings that keep the skill | the same | 6.00 | 6.24 | |
| [Night replay](../replay/README.md) after 40 and 144 decisions | cue agreement after the night | 1.00, 1.00 | 1.00, 1.00 | |
| [Aim](../actor_latch/README.md), fresh founders | return of the last quarter; founders above the newborn | +0.646; 5 of 6 | +0.905; 6 of 6 | |

An empty cell was not read. The rows of the extinction and of the chains are the [episodic
vote](../../docs/memory.md#how-it-works)'s, read on 0.110.1, whose vote learns how far to trust each of its
two reads; the plain mean of 0.110.0 read 11 and 24 (lag 31), 47 against 19, 96 against 96, 2 against 10
and 20 against 13. The forager's two columns come from two sets of taught brains: their
frozen twins eat 5.77 and 6.29. `preservation.py` of the two-cue chamber reads the first seven rows
(`--settings '{"apical": 0.1, "actor_eta": 0.3, "actor_eta_bias": 0.03}'` for the last column).

Those seven rows are read on seeds 0 to 23, on which the chambers were developed. On seeds 200 to 223,
which no run had read before, the composed brain of 0.110.1 passes 23, 6, 23, 24, 19, 17 and 14 of 24, in
the order of the rows: the key-door is harder there. A life that ends at its bar can fall on either side
of it on another machine: the same code passes the delayed response on 17 seeds on one and 16 on another.

## Two settings that are no defaults

`apical=0.1` and an arousal `threshold` of 0 help the lives that [the guide](../../docs/life.md#the-settings-of-a-life)
names them for. Each was read as a default in the reward chambers above that it can change, beside the
brain as composed on the same fresh founders, and what fell or rose was read once more on as many others.
A default had to fall nowhere. Both fall, on both sets, so both stay settings. The two sets together:

| `apical=0.1` at the composed rates | Founders | As composed | With it |
| --- | --- | --- | --- |
| `lookup` through `step` | 201 to 224 | 0.727 | 0.603, lower on 24 of 24 |
| `lookup` through `live` | 201 to 224 | 0.947 | 1.000, higher on 24 of 24 |
| [Chains](../context_key/README.md) whose right action changes nothing visible, with the hold: passes of 192 | 200 to 295 | 29 | 4 |

| `threshold` 0, through `live` | Founders | As composed | With it |
| --- | --- | --- | --- |
| `lookup` | 201 to 224 | 0.947 | 0.764, lower on 23 of 24 |
| `forage` | 201 to 224 | 0.482 | 0.414, lower on 22 of 24 |
| [Odour nursery](../reversal/README.md): lives that learn every change, of 48 | 200 to 247 | 46 | 7 |
| [Extinction](../extinction/README.md), misses pay 0: reversals learned of two | 12001 to 12048 | 1.33 | 0.42 |
| [Forager](../forager/README.md#life), a taught brain living on: plants a body in 100 moments | 1039200 to 1039215 | 4.04 | 2.57, lower on 16 of 16 |
| The same with the settings that keep the skill | 1039200 to 1039215 | 6.19 | 5.26, lower on 16 of 16 |

Quiet feedback alone learns a short task more slowly; three times the composed rate beside it makes that
up (*Quiet* above). A brain with a threshold of 0 is never calm, so it goes on drawing its acts where it
already knows the answer, and it pays a learning settle at every moment.

## Run

```bash
PYTHONPATH=src python benchmarks/continuing_life/run.py forage composed 1
```

Arms: `composed`, `quiet` (`apical=0.1` at the composed rates), `quiet_fast` (*Quiet* above),
`composed_step1`, `vote`, `live`, `live_vote`, `live_quiet` (`live` with `apical=0.1`), `live_awake`
(`live` with `arousal_threshold=0`), `linear`, `qtable`. A line prints the mean payment of the
last 1,000 moments and the curve by 500 moments.
