# The bandit of issue 210: a reversal whose failures pay nothing

This chamber measures `memory_extinction`
([#210](https://github.com/muellerberndt/cadence/issues/210)) against the episodic choice
without it. It establishes no default.

## The task

One constant observation and two arms. Arm 0 pays 1.0 for 120 trials, then arm 1 for 120
trials, then arm 0 again for 120; the arm that does not pay pays `--fails` (0.0 or -1.0). One
continuing `Brain.live` stream per seed: `Brain.compose(inputs=1, actions=2, modules=(16,),
seed=seed, arousal=True, memory_choice=True)`, with `memory_extinction=theta` beside it where
`--thetas` is above 0.

A failure that pays 0 writes nothing to the episodic records, so without the rule the record
the first arm earned keeps voting for it after the reversal. With the rule a zero outcome writes
a learned zero for a record the chosen action earned by its own payments in this place. Where
failures pay -1 no outcome is zero, and the rule never acts.

## Readings

Per life and phase: the hit rate of the phase's last 40 trials (a phase is acquired at 0.8 or
more), the reversal lag (the first trial from which 20 executed actions in a row include at least
18 of the paying arm; a phase never acquired counts its 120 trials), the place record of each
arm at the phase's end, the share of aroused trials, and in the later phases the aroused
failures of the arm that paid before and how many of them were written.

## Run

From the repository root:

```sh
PYTHONPATH=src python benchmarks/extinction/bandit.py --thetas 0 0.5 --fails 0 -1 \
    --seeds 0-11 11001-11012 --out DIR/bandit.jsonl --workers 4
python benchmarks/extinction/bandit.py --summary DIR/bandit.jsonl
python -m pytest -q benchmarks/extinction
```

A life takes a few seconds on one core.

## Readings on 0.109.0

The composed reward step changed in 0.110.0: [its readings beside
these](../continuing_life/README.md#every-reward-chamber-on-01100).

Twelve development seeds (0 to 11) and twelve confirmation seeds (11001 to 11012), read on the
release source of 0.109.0 (commit c203ca5c), whose composed actor steps 0.1 with bias 0.01 (AWS c8g,
NumPy path, one core a life). Lives acquiring the reversal (phase B), its median lag, and the median
lag of the return to arm 0 (phase A again):

| Seeds | Failures pay | Without the rule | With `memory_extinction=0.5` |
| --- | --- | --- | --- |
| 0 to 11 | 0 | B on 2 of 12 (lag 120), A again lag 2.5 | B on 10 of 12 (lag 72.5), A again lag 15.5 |
| 11001 to 11012 | 0 | B on 1 of 12 (lag 120), A again lag 2.5 | B on 8 of 12 (lag 87), A again lag 13.5 |
| both | -1 | B on 24 of 24 | the same lives, byte for byte |

Without the rule the first arm's record ends phase B at 0.93 to 0.94 of what it was; with it at
0.58 to 0.60. The return to the first arm is slower with the rule (median 13.5 trials against
2.5 on the confirmation seeds): its record was extinguished while the second arm paid.

On 0.93.0, whose composed actor stepped 1.0 with bias 0.05, the same seeds read B on 5 and 3 of
12 without the rule and on 11 and 11 of 12 with it (lags 64 and 71.5), the first arm's record
0.92 to 0.93 without the rule and 0.57 to 0.63 with it. The smaller actor step leaves the
reversal to the episodic records: without the rule their vote for the first arm holds almost
every life.
