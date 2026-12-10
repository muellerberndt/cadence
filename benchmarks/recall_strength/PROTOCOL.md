# Consolidation: the declaration

Declared 9 December 2026 (UTC), before the first run on its founders. Issue:
[#420](https://github.com/muellerberndt/cadence/issues/420): bars on C1, C2 and C4, readings of
C3 and C5. Instruments: `hierarchy.py` and `shared.py`, with the facts and the teaching of
`consolidate.py`; contracts: `tests/test_recall_consolidation.py`, `tests/test_recall_rest.py`
and `tests/test_recall_cache.py`. The law is in
[the memory guide](../../docs/memory.md#consolidation-what-the-memory-is-used-for-often-opt-in).

## The brain

The composed brain with a recall bank of 128 slots that keeps a depth and learns its slots'
importance (`recall_strength=True, recall_importance=True`), its reward steps off and its position
maps unpaid. It is taught by 2,400 lessons to answer a fact's value from its name, the last 600
with `learning_rehearsal=1`. It then lives every moment through `step` at a temperature of 0.02:
its answers are its own sampled acts, a right answer pays 1, and that pay is the only teacher of
the life.

Every arm reads its memory as a cache (`recall_match=0.75`) unless its name says otherwise. An
arm with consolidation sets `recall_consolidation=2.0`; the arm without it is the memory's
importance alone.

## The memory hierarchy (`hierarchy.py`): C1, C2 and C3

A brain of 32 association units and a life of 16,000 moments. Through the first half 36 known
facts are told again and again, each asked by name 4 to 40 moments after a telling. Through the
second half they are only asked (a cold question). Beside them, through the whole life: facts told
once and asked once 4 to 40 moments later (`once`, the taught skill), facts asked once after 0.5
to 2 capacities (`late`), facts asked a second time two capacities after the first (`twice`, a
fact used once) and chatter. The readings are over the last quarter of the life, where a cold
question comes at least 4,000 moments, 31 capacities, after the last telling of its fact.

Arms: `no consolidation`, `consolidation`, `consolidation, no rehearsal`, and, on founders 100 to
105, `no consolidation, 4x` (the bank four times as large), `consolidation, the founder's read`
(without the cache's read) and `consolidation at a quarter of the rate`. Beside every arm, on the same exchanges, the lookups of rule 4 of
[#109](https://github.com/muellerberndt/cadence/issues/109): a table of the latest 128 facts told,
the same table four times as large, and a delta-rule readout of the question's cells that takes a
step toward each act of the brain that paid.

```bash
PYTHONPATH=src python benchmarks/recall_strength/hierarchy.py --founders 100 \
    --arms "no consolidation" "consolidation" "consolidation, no rehearsal" --out h.100.json
PYTHONPATH=src python benchmarks/recall_strength/hierarchy.py --results h.*.json
```

## What many moments share (`shared.py`): C4

A brain of 64 association units and a life of 12,000 moments. For each of eight rule cells 24
ruled facts are met again and again: a name of the rule cell and five plain cells, whose value the
rule cell sets by a permutation drawn for the founder. Twelve known facts with plain names are met
the same way, and facts told once beside them. Three questions follow each telling of a met fact.
At the end the cortex alone (`predict`, which reads no memory) is asked 64 ruled names no life
told, the same names with their rule cell dark, and 64 plain names never told.

Two lives a founder: the chamber's setting with consolidation, and the same with `rate=0`.

```bash
PYTHONPATH=src python benchmarks/recall_strength/shared.py --founders 100 \
    --setting "" --setting rate=0 --out c
PYTHONPATH=src python benchmarks/recall_strength/shared.py --results c.f*.jsonl
```

## Gate

Founders 100 to 111, in no run of any lane. Each bar is held on ten of the twelve. `--results`
prints every bar by founder (`gates`).

| Gate | Reading | Bar |
| --- | --- | --- |
| C1a held, the acting brain | cold questions answered right, with consolidation | .65 or more |
| C1b held without the read | on the same questions, the share of the brain's acts that are the value with the recall memory's read cut | .65 or more |
| C1c the control | C1b's reading without consolidation | .30 or less |
| C1d a fact used once | the second asking of a `twice` fact, the read cut, with consolidation | .30 or less |
| C2a nothing taught is lost | `once` questions answered right over the last quarter of `hierarchy.py`, with consolidation | no more than .05 below the same founder's brain without consolidation |
| C2b the same in `shared.py` | `once` questions answered right over the second half of the life, with consolidation | no more than .05 below the same founder's brain without consolidation |
| C4a what many moments share | ruled names never told, answered by the cortex alone at the end, with consolidation | .65 or more |
| C4b the control | the same without consolidation | .30 or less |
| C4c read from the rule | with consolidation: the same names with their rule cell dark, and plain names never told | .30 or less, both |

A chance answer is right one time in eight. By construction, and reported: the tables answer no
cold question, since a fact's last telling has left them, and they hold no name never told; the
delta-rule readout answers no fact told once, since it keeps no moment.

Reported beside the gate: the cold questions answered by the cortex alone and by the readout; the
`late` facts by delay with consolidation and without (C3); the bank at the end; the bank four
times as large; the founder's read; the lesson's rate; the lessons, the replays and the seconds
of a life;
`consolidation, no rehearsal`, the control of C2.

**Under `live`, with reward only (C5).** The lives of `hierarchy.py` through `live` (`--live`:
`need=0.2`, a youth of 300 moments, no extra heat), on the same founders: `no consolidation`,
`consolidation` and `consolidation, nights` (a rest every 500 moments). A calm brain answers
greedily and learns nothing at the moment of use, so the reading with the read cut is its best
guess there. No bar.

## Expectations, stated before the run

From development on founders 1 to 4 and 6 to 8, the same settings:

- **C1.** With consolidation the cold questions were answered by the acting brain at .80 to .83
  and with the read cut at .79 to .86; without it at .25 to .37 and .12 to .14. A fact used once
  was answered with the read cut at .09 to .12. The tables answered none and the readout .63 to
  .67. The four bars are expected to hold.
  With the founder's read the acting brain answered them at .16 to .39, and at a quarter of the
  rate at .56 in the mean.
- **C2a.** In `hierarchy.py` the facts told once were answered at .92 to .94 with consolidation
  against .89 to .91 without, and at .71 to .83 without rehearsal. The bar is expected to hold.
- **C2b.** In `shared.py`, where three questions follow each telling, the facts told once were
  answered at .89, .73, .95 and .96 with consolidation against .84, .93, .98 and .96 without: one
  founder of four lost .20. The bar is at risk.
- **C4.** The cortex alone answered the names never told at .97 to 1.00 with consolidation and at
  .03 to .20 without; with consolidation the same names with the rule cell dark at .11 to .16 and
  plain names at .12 to .16. The three bars are expected to hold. With one question a telling the
  names never told were answered at .44 to .81 by the end of the same life.
- **Under `live`.** Without nights the acting brain answered the cold questions at .32 to .49
  (.25 to .35 without consolidation) and its best guess with the read cut at .26 to .48; with
  nights at .50 to .67 and .59 to .73.

## Outcome

Run on 9 December 2026 from 16:52 UTC, one founder a process, from a snapshot of the tree. The
[receipt](results/consolidation-declared.json) holds every reading by founder and arm, the SHA-256
of the snapshot's files (the library, the chambers and this file as it stood, which is its first
117 lines) and the SHA-256 of the result files. The result files, about 4 MB a founder of
`hierarchy.py`, are kept outside the repository; on them the chambers print every bar by founder:

```bash
PYTHONPATH=src python benchmarks/recall_strength/hierarchy.py --results h.1*.json
PYTHONPATH=src python benchmarks/recall_strength/shared.py --results c.f1*.jsonl
```

Every bar holds. The readings are the mean of the twelve founders (their range).

| Gate | Reading | Held on | Outcome |
| --- | --- | --- | --- |
| C1a held, the acting brain | .75 (.59 to .89) | 10 of 12 | holds |
| C1b held without the read | .75 (.59 to .89) | 10 of 12 | holds |
| C1c the control | .13 (.11 to .18) | 12 of 12 | holds |
| C1d a fact used once | .13 (.08 to .16) | 12 of 12 | holds |
| C2a nothing taught is lost | .84 with consolidation, .82 without | 11 of 12 | holds |
| C2b the same in `shared.py` | .87 with consolidation, .87 without | 12 of 12 | holds |
| C4a what many moments share | .97 (.88 to 1.00) | 12 of 12 | holds |
| C4b the control | .11 (.02 to .23) | 12 of 12 | holds |
| C4c read from the rule | rule cell dark .11 (.06 to .19), plain .12 (.03 to .20) | 12 of 12 | holds |

C1a and C1b hold on ten founders, the bar: founders 105 and 106 answer their cold questions at
.59 and .64. Founder 106 is also the one that loses on C2a, .70 against .80.

`hierarchy.py` by founder, over the last quarter of the life: the cold questions answered by the
acting brain, and the share of its acts that are the value with the read cut, each with
consolidation and without; a fact used once; the facts told once; the readout on the cold
questions. The tables answer no cold question on any founder.

| Founder | Cold, acting | without | Cold, read cut | without | Used once, read cut | Once | without | no rehearsal | Readout, cold | Holds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | .89 | .38 | .89 | .13 | .14 | .95 | .95 | .66 | .72 | C1a C1b C1c C1d C2a |
| 101 | .81 | .26 | .83 | .13 | .12 | .87 | .86 | .82 | .74 | C1a C1b C1c C1d C2a |
| 102 | .81 | .23 | .81 | .13 | .10 | .73 | .73 | .25 | .73 | C1a C1b C1c C1d C2a |
| 103 | .81 | .36 | .89 | .12 | .16 | .96 | .93 | .81 | .68 | C1a C1b C1c C1d C2a |
| 104 | .74 | .26 | .74 | .13 | .14 | .77 | .58 | .63 | .67 | C1a C1b C1c C1d C2a |
| 105 | .59 | .20 | .59 | .12 | .14 | .75 | .74 | .50 | .54 | C1c C1d C2a |
| 106 | .64 | .25 | .61 | .15 | .14 | .70 | .80 | .52 | .63 | C1c C1d |
| 107 | .75 | .37 | .74 | .18 | .16 | .92 | .91 | .78 | .65 | C1a C1b C1c C1d C2a |
| 108 | .80 | .30 | .82 | .11 | .11 | .97 | .89 | .77 | .63 | C1a C1b C1c C1d C2a |
| 109 | .73 | .40 | .73 | .15 | .08 | .81 | .83 | .41 | .66 | C1a C1b C1c C1d C2a |
| 110 | .71 | .41 | .71 | .12 | .13 | .93 | .92 | .78 | .65 | C1a C1b C1c C1d C2a |
| 111 | .66 | .28 | .68 | .11 | .11 | .68 | .66 | .63 | .64 | C1a C1b C1c C1d C2a |

`shared.py` by founder: what the cortex alone answers at the end, and the facts told once over the
second half of the life with the memory.

| Founder | Never told | without | Rule cell dark | Plain | Ruled, met | Once | without | Holds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | 1.00 | .14 | .09 | .20 | .99 | .97 | .96 | C4a C4b C4c C2b |
| 101 | 1.00 | .02 | .17 | .08 | 1.00 | .92 | .85 | C4a C4b C4c C2b |
| 102 | .88 | .19 | .09 | .03 | .99 | .86 | .91 | C4a C4b C4c C2b |
| 103 | .98 | .23 | .12 | .12 | .99 | .87 | .91 | C4a C4b C4c C2b |
| 104 | .95 | .09 | .06 | .06 | 1.00 | .83 | .86 | C4a C4b C4c C2b |
| 105 | .95 | .12 | .16 | .12 | .99 | .93 | .96 | C4a C4b C4c C2b |
| 106 | .94 | .09 | .12 | .05 | .98 | .82 | .78 | C4a C4b C4c C2b |
| 107 | .98 | .05 | .08 | .17 | .99 | .91 | .91 | C4a C4b C4c C2b |
| 108 | .98 | .08 | .11 | .19 | .99 | .81 | .83 | C4a C4b C4c C2b |
| 109 | .98 | .06 | .08 | .14 | .99 | .79 | .83 | C4a C4b C4c C2b |
| 110 | .98 | .16 | .19 | .11 | .99 | .90 | .93 | C4a C4b C4c C2b |
| 111 | .97 | .06 | .09 | .16 | .99 | .78 | .77 | C4a C4b C4c C2b |

**Beside the gate, `hierarchy.py`.** The mean of the twelve founders (their range), over the last
quarter of the life:

| Reading | No consolidation | Consolidation | Consolidation, no rehearsal |
| --- | --- | --- | --- |
| Cold questions, the acting brain | .31 (.20 to .41) | .75 (.59 to .89) | .67 (.27 to .81) |
| Cold questions, its best guess with the read cut | .12 (.08 to .17) | .83 (.65 to .96) | .74 (.28 to .92) |
| Cold questions, the cortex alone | .12 (.02 to .22) | .86 (.70 to .95) | .75 (.29 to .94) |
| Cold questions, the readout | .41 (.27 to .50) | .66 (.54 to .74) | .62 (.30 to .73) |
| Facts told once | .82 (.58 to .95) | .84 (.68 to .97) | .63 (.25 to .82) |
| Late facts (C3) after 0.5, 0.75, 1, 1.5 and 2 capacities | .84 .27 .23 .16 .14 | .84 .49 .34 .23 .15 | .64 .34 .31 .23 .18 |
| Tellings of known facts in the bank at the end | 9 (6 to 13) | 0 to 2 | 0 to 4 |
| Consolidation lessons, replays | 0, 0 | 762 (591 to 957), as many | 645 (174 to 844), 0 |
| Seconds a life | 147 | 451 | 166 |

- **The lookups.** The tables answer no cold question on any founder, and every fact told once.
  The readout answers the facts told once at .13, chance, and the cold questions at .66 with
  consolidation, below the acting brain on every founder.
- **The bank is freed (C3).** With consolidation the bank holds no telling of a known fact at the
  end on seven founders and one or two on the others, and the late facts are answered at .49
  against .27 after 0.75 capacities and at .34 against .23 after one.
- **The rehearsal replay is what keeps the taught skill.** Without it the facts told once fall to
  .63, on one founder to .25.

**Beside the gate, `shared.py`.** Over the second half of the life the brain with its memory
answers the ruled facts at .97 with consolidation against .73 without, and the known facts at .98
against .86. The names never told are answered by the cortex alone at .50 after 257 consolidation
lessons, .72 after 432, .84 after 538, .90 after 621 and .97 at the end, after 796 with as many
replays. A life takes 533 seconds against 126. The tables hold no name never told.

**Under `live`, with reward only (C5).** The same twelve founders through `live`, no bar:

| Reading | No consolidation | Consolidation | Consolidation, nights |
| --- | --- | --- | --- |
| Cold questions, the acting brain | .31 (.20 to .42) | .40 (.28 to .55) | .53 (.25 to .70) |
| Cold questions, its best guess with the read cut | .12 (.08 to .18) | .34 (.22 to .47) | .62 (.38 to .77) |
| Cold questions, the cortex alone | .12 (.02 to .22) | .36 (.25 to .51) | .66 (.42 to .81) |
| Facts told once | .88 (.79 to .97) | .87 (.75 to .95) | .86 (.66 to .96) |
| Tellings of known facts in the bank at the end | 8 (5 to 12) | 5 (2 to 11) | 0 |
| Consolidation lessons by day, at night | 0, 0 | 149, 0 | 74, 300 |
| Seconds a life | 115 | 180 | 267 |

A calm brain learns nothing at the moment of use, and the nights carry what its days leave: with
a rest every 500 moments the cortex alone answers the cold questions at .66 against .36 without
nights and .12 without consolidation. The acting brain stays below its cortex (.53). With nights
the facts told once fall on three founders (108: .88 against .93; 109: .72 against .91; 111: .66
against .79) and stay within .05 on the others.

**The other arms, founders 100 to 105.** Over the last quarter of the life, the mean of the six
founders (their range), beside the gate's two arms on the same founders:

| Arm | Cold questions, the acting brain | Cold questions, the cortex alone | Facts told once | Consolidation lessons |
| --- | --- | --- | --- | --- |
| `no consolidation` | .28 (.20 to .38) | .12 (.06 to .22) | .80 (.58 to .95) | 0 |
| `consolidation` | .78 (.59 to .89) | .89 (.70 to .95) | .84 (.73 to .96) | 732 |
| `consolidation, the founder's read` | .22 (.14 to .39) | .78 (.57 to .88) | .65 (.49 to .84) | 649 |
| `consolidation at a quarter of the rate` | .55 (.40 to .67) | .70 (.52 to .81) | .85 (.70 to .98) | 1,062 |
| `no consolidation, 4x` | .60 (.18 to .93) | .14 (.05 to .24) | .64 (.25 to .92) | 0 |

- **The founder's read.** The cortex comes to hold the facts (.78) and the acting brain does not
  give them (.22): the read answers in the cortex's place. The facts told once fall as well.
- **A quarter of the rate.** More lessons, each smaller, and the cortex holds less by the end of
  the same life (.70).
- **A bank four times as large** keeps a telling of every known fact to the end and answers the
  cold questions from its read at .60, between .18 and .93 by founder, with nothing in the cortex
  (.14). The facts told once are answered there at .64, between .25 and .92.

**Against the expectations.** C1 holds at the bar and below development's readings (.75 against
.80 to .83 for the acting brain). C2b, named at risk, holds on all twelve. The readings under
`live` reach lower than development's on single founders (.25 for the acting brain with nights).

### Notes of the audit before the merge

An audit of this declaration and its receipt before the merge recomputed every count of the gate
and every mean and range above from the receipt's readings, and the hash of this file's first 117
lines. It adds:

- The founders 100 to 111 are named as confirmation founders by other chambers' protocols
  (`benchmarks/binding`). They were in no run of this chamber before the declared one.
- The declaration was not committed before the run. The receipt holds its hash and the run's start
  as the run wrote them.
- The curve of `shared.py` by lessons and the shares with the memory, given above, are read from
  the result files, which the receipt names by hash and does not contain.
- C4a sets its bar against the brain without consolidation (C4b) and against the rule cell dark
  (C4c). It has no arm of a readout without a brain. The delta-rule readout answers the cold
  questions at .65 or more on seven of the twelve founders, so C1a alone does not separate the
  brain from it; C1b, the reading with the read cut, does.
