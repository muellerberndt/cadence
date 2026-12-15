# The context key: Will Glynn's Stone Age chains with credit

This chamber measures `memory_context_hold`
([#202](https://github.com/muellerberndt/cadence/issues/202)) against the episodic choice without
it, on three four-stage crafting chains ported from Will Glynn's
[cadence-teachers](https://github.com/WGlynn/cadence-teachers) (EXP-57 and EXP-66), with
credit. It establishes no default.

## The chains

| Chain | What the brain sees | Why it is hard |
| --- | --- | --- |
| `ambiguous` | the stages look alike, and a miss leaves the observation as it was | a retry is keyed in the context the miss moved on, so the records of the right action never meet the key they were written under |
| `observed` | every stage is observed | the founder key suffices; the hold must not cost it |
| `invisible` | the right action at one stage leaves the observation unchanged | the hold takes that right action out of the key as well |

Two signals teach: `natural` (one continuing stream through `live`, reward alone) and
`corrective` (the stage's right action taught where the brain missed). Arms: `founder`
(`memory_choice=True`), `unchanged` (with `memory_context_hold="unchanged"`), `cost` (misses
cost .05) and `punished` (the cost with `memory_context_hold="punished"`). A life of 120
episodes is read greedily (does it pass the chain exactly, and how many stages does it reach)
and sampled over 100 attempts; `first_try` holds the share of first decisions right at each
stage, after cadence-teachers' EXP-56.

**Reading.** Lives are paired by seed across arms; `--summary` pairs the rows of a results file
against `--against` (the founder by default): clean greedy passes per arm, the discordant pairs
and the exact two-sided McNemar test, and the sampled success with its standard error.

## Run

From the repository root:

```sh
PYTHONPATH=src python benchmarks/context_key/stone_chains.py --chain ambiguous \
    --arms founder unchanged --seeds 48 --out DIR/ambiguous.jsonl --workers 2
PYTHONPATH=src python benchmarks/context_key/stone_chains.py --chain invisible \
    --arms cost punished --seeds 24 --out DIR/invisible_cost.jsonl --workers 2
python benchmarks/context_key/stone_chains.py --summary DIR/ambiguous.jsonl
python -m pytest -q benchmarks/context_key
```

A life takes 5 to 30 seconds on one core.

## Readings on 0.109.0

The composed reward step changed in 0.110.0: [its readings beside
these](../continuing_life/README.md#every-reward-chamber-on-01100).

Seeds declared before the run, 48 per signal (24 for the cost arms), both signals, read on the
release source of 0.109.0 (commit c203ca5c), whose composed actor steps 0.1 with bias 0.01 and runs
the two phases that score a sampled act for their whole budget (AWS c8g, NumPy path, one core a
life). Each row pairs the arms on the same seeds:

| Chain | Arms | Clean greedy passes | Exact McNemar | Sampled success |
| --- | --- | --- | --- | --- |
| `ambiguous` | `unchanged` against `founder` | 38 of 96 against 13 (30 and 5 discordant) | p < .0001 | .81 against .73 |
| `observed` | `unchanged` against `founder` | 95 of 96 against 95 | p = 1.0 | 1.00 against 1.00 |
| `invisible` | `unchanged` against `founder` | 0 of 96 against 3 | p = .25 | .34 against .58 |
| `ambiguous` | `punished` against `cost` | 27 of 48 against 18 | p = .0039 | .60 against .49 |
| `invisible` | `punished` against `cost` | 18 of 48 against 10 | p = .039 | .55 against .54 |

The hold passes the gate of #202 and keeps the fully observed chain. On the chain whose right
action leaves the observation unchanged it passes no life against 3 for the founder (p = .25);
a cost for misses with `"punished"` passes there in 18 lives of 48 against 10 for the cost alone
(p = .039), all of them corrected lives.

On 0.93, whose composed actor stepped 1.0 with bias 0.05, the hold read 35 of 96 against 6 on the
ambiguous chain (sampled .77 against .50), 0 against 9 on the invisible one, and `"punished"`
20 of 48 against 13 there (p = .039).
