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
chain 12,000), on the source of 0.109.0 before its release, NumPy path, one core each:

| World | Composed actor (`actor_eta` 0.1, bias 0.01) | `actor_eta=1.0, actor_eta_bias=0.05` | Linear actor-critic | Q-table |
| --- | --- | --- | --- | --- |
| `lookup` | 0.879, 0.743, 0.862, 0.814, 0.849 | 0.499, 0.340, 0.316, 0.123, 0.439 | 0.951, 0.868, 0.852, 0.920, 0.862 | 0.243, 0.252, 0.428, 0.266, 0.170 |
| `forage` | 0.463, 0.468, 0.469, 0.468, 0.468 | 0.473, 0.475, 0.002, 0.003, 0.004 | 0.498, 0.494, 0.497, 0.496, 0.499 | 0.456, 0.449, 0.454, 0.451, 0.454 |
| `chain` | 0.055, 0.021, 0.173, 0.040, 0.162 | 0.007, 0.053, 0.023, 0.004, 0.001 | 0.192, 0.193, 0.194, 0.190, 0.190 | 0.182, 0.181, 0.184, 0.181, 0.180 |

- The step of 1.0, the composed founder until 0.108.1, finds the alternation on `forage` and
  then loses it on founders 3, 4 and 5 (their curves by 500 moments reach 0.47 and fall to 0.00).
  On `lookup` it holds one action for hundreds of moments at a time: its curve swings between
  0.1 and 0.7.
- The composed step learns `lookup` and `forage` as the linear actor-critic does: within 0.13 of
  it on `lookup` (founder 3 above it) and 0.03 below it on `forage`. On `lookup` founders 2 and 4
  dip in their last 500 moments (to 0.63 and 0.76, from 0.86 and 0.87).
- Credit four moments before its payment is where the composed actor lags: founders 3 and 5
  reach the chain within 12,000 moments; the other three end at 0.02 to 0.06, where random moves
  pay about 0.02.
- The Q-table is a weak reference on `lookup`, where every wrong action also earns the
  discounted value of the next situation; it is quoted for `forage` and `chain`.

## Run

```bash
PYTHONPATH=src python benchmarks/continuing_life/run.py forage composed 1
```

Arms: `composed`, `composed_step1`, `linear`, `qtable`. A line prints the mean payment of the
last 1,000 moments and the curve by 500 moments.
