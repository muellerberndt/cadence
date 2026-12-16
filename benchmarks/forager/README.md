# Forager chamber: a body taught by imitation, its cortex reading the code or the senses too

A small animal's brain with senses by name and a fixed code where they meet
(`Brain.compose(senses=..., code=128, modules=(32, 32))`) is taught to forage by a teacher that
turns toward the nearest plant in sight, walks to it and bites it. With `code=units` the cortex
reads the code alone; a code of 128 units over 104 inputs holds which senses are on together,
and a body's action here follows a bearing and a distance. The chamber reads, for
[`cortex_reads`](../../docs/senses.md#what-the-cortex-reads), whether the cortex holds that
geometry and whether the brain imitates the teacher, when the cortex reads the code alone and
when it reads the code and the senses.

`world.py` holds the worlds and the teacher: each body on a walled ground of 12 m with plants and
rocks, its senses in the layout of a larger simulation's animals (eyes in eight sectors, the
ears and a heard call, the thing it attends, the nearest food as what, bearing and distance, and
its body; 104 inputs). `chamber.py` holds the life and the readings; its docstring gives each
step, `summary.py` the gates. `summary.py` gives a gate's verdict on the declared panel alone
(founders 1011100 to 1011111, each with its `code` and `both` lives); any other set reads
`incomplete`, and a second life of a founder's arm is refused.

```sh
PYTHONPATH=src python benchmarks/forager/chamber.py --founders 0 1 --out dev.json
python benchmarks/forager/summary.py dev.json
python -m pytest -q benchmarks/forager
```

## The arms

| Arm | The brain |
| --- | --- |
| `code` | `code=128`: the cortex reads the code (the founder) |
| `both` | `code=128, cortex_reads="both"`: the cortex reads the code and the senses |
| `observation` | `code=128, cortex_reads="observation"`: the cortex reads the senses, the memories key on the code |
| `none` | no code: the cortex reads the senses and the memories key on them |

## The life and the readings

Sixteen bodies, one stream each, live 1,200 moments of lessons: at every moment the brain is
shown the teacher's action (`Brain.lesson`, each action's rows weighed so that every action
pulls alike, at most 8) and acts greedily. Half of the bodies move as the brain answers and half
as the teacher shows; every 100 moments the halves change places and the worlds are drawn anew.
Every 300 moments a frozen copy is read on sixteen worlds no lesson used (150 moments each):

- **On its own path:** every body moves as the copy answers; its agreement with the teacher at
  the states it reaches, and the plants it eats (against the teacher's and a random body's on the
  same worlds).
- **On the teacher's path:** the teacher moves every body, and the copy and the founder's newborn
  brain settle on each moment, so every arm is read on the same states: the copy's agreement
  with the teacher, and **the turn in the cortex**, a ridge readout of the teacher's turn (left,
  walk on, right, at the moments a plant is in sight and no bite, a walk toward the plant or a
  turn from a rock or a wall in the way) from the association's settled activity, fitted on every
  other sample, in the order the moments and the bodies give them, and read on the rest;
  balanced accuracy, chance one third. The same readout from the observation and from its code
  reads what the senses hold.
- **While taught:** the agreement of the brain's greedy answers with the teacher's, each right
  after the moment's lesson, over the last 100 moments of lessons before the reading.

A life's reading is the mean over its four readings.

## Declared protocol

Declared before the first life of its founders. Founders **1011100 to 1011111** (twelve, fresh).
Development used founders 0 to 3. One life a founder and arm on the CPU backend
(`backend="cpu"`), one thread.

| Gate | Reading | Bar |
| --- | --- | --- |
| F1 | the turn in the cortex: the state's readout with `both` above the same founder's with `code` | on 10 of 12 |
| F2 | imitation on the teacher's path: the agreement with `both` above the same founder's with `code` | on 10 of 12 |

Reported without a bar: the agreement and the plants eaten on the brain's own path, the agreement
while taught, the newborn's readout, and the `observation` and `none` arms.

**Expectations, from development (founders 0 to 3).** F1 on every founder (`both` .823 to .855
against `code` .637 to .750); F2 on every founder, by .009 to .147 (`both` .636 to .763 against
`code` .616 to .665), and F2 may miss on two or three founders where the code imitates well. On
the brain's own path `both` ate more on 3 of 4 (8.8 plants a body in 150 moments against 6.3,
the teacher 11.8 to 14.0, a random body under 0.2). `observation` read about as `both` (.825 and .711), `none`
below both (.799 and .678).

## Readings

### The declared run: F1 holds, F2 fails

Founders 1011100 to 1011111 at `44f2fed2`, as declared above (Cadence 0.102.0 before its
release; [receipt](results/declared.json)). Founders 1011110 and 1011111 were read in two parts
on a shared machine, the `code` arm and then the other three, with the same source and seeds.
Each cell is a life's mean over its four readings.

| founder | turn in the cortex, `code` | `both` | teacher's path, `code` | `both` | own path, `code` | `both` | plants, `code` | `both` | while taught, `code` | `both` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1011100 | .767 | .806 | .702 | .708 | .386 | .705 | 5.25 | 9.56 | .654 | .704 |
| 1011101 | .726 | .806 | .729 | .659 | .591 | .662 | 8.47 | 8.77 | .642 | .710 |
| 1011102 | .813 | .881 | .693 | .696 | .590 | .661 | 7.03 | 8.30 | .653 | .733 |
| 1011103 | .747 | .852 | .605 | .698 | .513 | .528 | 5.05 | 8.09 | .618 | .675 |
| 1011104 | .791 | .855 | .609 | .713 | .497 | .609 | 5.97 | 8.50 | .650 | .727 |
| 1011105 | .781 | .850 | .716 | .685 | .473 | .577 | 6.88 | 7.86 | .629 | .712 |
| 1011106 | .795 | .869 | .655 | .676 | .510 | .678 | 6.45 | 9.45 | .603 | .713 |
| 1011107 | .696 | .845 | .661 | .658 | .500 | .540 | 4.27 | 6.38 | .588 | .739 |
| 1011108 | .724 | .823 | .690 | .644 | .569 | .654 | 7.95 | 8.78 | .638 | .684 |
| 1011109 | .726 | .823 | .684 | .677 | .410 | .515 | 5.16 | 6.59 | .660 | .717 |
| 1011110 | .782 | .829 | .666 | .697 | .416 | .500 | 5.22 | 6.19 | .591 | .689 |
| 1011111 | .724 | .804 | .650 | .632 | .545 | .584 | 7.30 | 8.05 | .628 | .725 |

| Gate | Founders that hold it | |
| --- | --- | --- |
| F1, the turn in the cortex | 12 of 12 (`both` .804 to .881, `code` .696 to .813; by .039 to .149) | holds |
| F2, agreement on the teacher's path | 6 of 12 (`both` .632 to .713, `code` .605 to .729; mean .679 against .672) | fails |

The declared readout is fitted on every other sample, so moments of one body fall on both
sides of it. Fitted on the even bodies and read on the odd ones (`<source>_bodies`, added after
the run; [receipt](results/bodies.json), founders 1011100 to 1011103 read again, every declared
mean to the last digit), the state reads .806, .810, .884 and .872 with `both` against .737,
.722, .826 and .756 with `code`, and the observation .848 to .903, the code .829 to .888.

Without a bar, `both` against `code` on the same founders: on its own path the brain agrees
with the teacher more on 12 of 12 (.601 against .500 on average) and eats more on 12 of 12 (8.04
plants a body in 150 moments against 6.25; the teacher 11.5 to 14.3, a random body under 0.4);
while taught it agrees more on 12 of 12 (.711 against .630). The newborn's readout is .518
against .498. The observation and its code hold the turn at .875 and .850 for a linear readout.

| Arm | turn in the cortex | teacher's path | own path | plants | while taught |
| --- | --- | --- | --- | --- | --- |
| `code` | .756 | .672 | .500 | 6.25 | .630 |
| `both` | .837 | .679 | .601 | 8.04 | .711 |
| `observation` | .824 | .688 | .571 | 7.53 | .694 |
| `none` | .788 | .671 | .471 | 6.01 | .677 |

**Located (F2).** On the teacher's path the walks make up about three in five moments, and with
`both` the brain turns or bites at more of them. Read by action after the run (the reading's
`by_action`, added for this; [receipt](results/by_action.json), the declared lives read again
with their means to the last digit) on the two founders where `both` falls furthest below `code`
(1011101 and 1011108), `both` agrees with the teacher's walks at .539 and .513 against .739 and
.701, and with its turns and bites at .747 to .939 against .553 to .824. The lessons weigh every
action alike, so a turn's row weighs about three times a walk's; the brain that reads the
bearing learns the turns and moves the border between a turn and a walk off the teacher's. On
its own path that border costs it no plants. Agreement over the actions, each weighed alike,
reads .774 and .764 for `both` against .733 and .674 for `code` on those two founders.


## Life

`life.py` asks whether a brain taught by the chamber's lessons keeps its skill while it lives on
through `Brain.live`, rewarded for each plant it eats ([#391](https://github.com/muellerberndt/cadence/issues/391)).
Each founder's `code` brain, with an apical compartment and arousal genes (`LIVING`), takes the
chamber's 1,200 moments of lessons; then eight copies of it live 1,500 moments each in worlds no
lesson used, one body a copy, the same worlds and sampling seeds in every arm. Its docstring
gives each step.

```sh
PYTHONPATH=src python benchmarks/forager/life.py --founders 0 1 2 3 --jobs 8 --split 2 --out life.json
PYTHONPATH=src python benchmarks/forager/life.py --founders 0 1 2 3 --jobs 8 --split 2 --diagnose --out parts.json
PYTHONPATH=src python benchmarks/forager/life.py --founders 0 1 2 3 --jobs 4 --harmful --moments 3000 --out harmful.json
```

| Arm | The body |
| --- | --- |
| `teacher`, `random` | the references: the teacher's action, a uniform choice |
| `frozen greedy` | the taught brain's greedy answer (`act(greedy=True)`), never learning |
| `live` | `live` as composed |
| `live, consolidation` | `live` with `actor_consolidation=1.0` ([consolidation](../../docs/reward.md#consolidation-opt-in)) |
| `live, kept` | `live` with `KEPT`: `actor_consolidation=1.0, temperature=0.05, arousal_heat=0.0, memory_amplitude=0.0` |

`--harmful` lives in worlds of two kinds of plants, green and red (`Worlds(kinds=2)`, the lessons
given in such worlds too); from the middle of the life a red plant's bite is a reward of -1.

### Declared protocol: life

Declared before the first life of its founders. Founders **1039100 to 1039107** (eight, fresh).
Development used founders 0 to 3. Eight bodies a founder, 1,500 moments a life, on the CPU
backend; the plants eaten a body per 100 moments over the whole life.

| Gate | Reading | Bar |
| --- | --- | --- |
| L1, kept | `live, kept` against the same founder's `frozen greedy` | at least 0.9 of it on 6 of 8 |
| L2, consolidation | `live, consolidation` above the same founder's `live` | on 7 of 8 |

Reported without a bar: `teacher`, `random`, the first and last 500 moments, the share of
aroused moments, and `--harmful` on the same founders (3,000 moments; `frozen greedy`, `live`,
`live, consolidation`, `live, kept`): each kind's bites before and after the red plants turn
harmful.

**Expectations, from development on 0.105.0 (founders 0 to 3,
[receipt](results/life-development.json)).** Plants a body per 100 moments, the founders' mean
and range:

| Arm | Eaten | Range over founders | Aroused moments |
| --- | --- | --- | --- |
| `teacher` | 7.06 | 5.46 to 8.59 | |
| `frozen greedy` | 5.64 | 4.11 to 6.78 | |
| `live` | 1.80 | 1.45 to 2.00 | 67% |
| `live, consolidation` | 3.55 | 3.12 to 4.12 | 46% |
| `live, kept` | 6.28 | 5.45 to 6.99 | 35% |
| `random` | 0.11 | | |

L1 on 4 of 4 (founder 3 at 0.91 of its twin, the others above it), L2 on 4 of 4.

**What takes the skill, from development on 0.105.0 (`--diagnose`,
[receipt](results/life-diagnosis.json)).**
Calm, `live` plays its greedy answer and nothing changes: a brain that is never aroused eats what
its frozen twin eats, to the last plant (5.64). Three things each take a part while it is aroused:

- **the reward steps**: with them as composed the skill falls from 3.50 (no reward step) to
  1.80; with `actor_consolidation=1.0` it holds (3.55), and the steps at a tenth give 3.31. Each
  synapse's reward step is divided by how strongly the lessons taught it
  ([consolidation](../../docs/reward.md#consolidation-opt-in));
- **the aroused play**: with no reward step, sampling at a temperature of 0.01 and no extra heat
  eats 4.26 against 3.50;
- **the associative store**: its records of what an aroused brain did and was paid favour the
  bite, and its slow write (`consolidation` 0.05 in `SynapticMemory`) goes on with
  `memory_rate=0` (3.70). With its records out of the act (`memory_amplitude=0`) and quiet play,
  a brain with no reward step eats 6.06, more than its frozen twin, which reads the store's records
  from the lessons.

`KEPT` without consolidation gives 0.69: at its colder temperature the reward steps take the
skill faster still. With consolidation and quiet play but the store's records in the act, 4.25.

**Learning anew, from development on 0.105.0 (`--harmful`, 3,000 moments,
[receipt](results/life-harmful-development.json)).** No arm learns to leave the red plants
alone. After they turn harmful the living brains bite less of both kinds: `live, kept` bit green
2.96 and red 3.48 a body per 100 moments before and 2.46 and 2.84 after (the red share of the
bites pooled over the founders .54 before and after), `live, consolidation` .53 and .52, the frozen
twin .55 and .55; `live` as composed, the brain whose reward steps move the readout most, .57 and
.51. A plant's hue is four of 104
inputs; the reward's credit reaches it little apart from the bite.

### The declared run at f8af0e40: L1 and L2 hold

Founders 1039100 to 1039107 at `f8af0e40`, as declared above (the source of 0.106.0 before its
release, its version string still 0.105.0; [receipt](results/life-declared.json)). Plants a body
per 100 moments over the whole life:

| founder | `frozen greedy` | `live, kept` | kept over frozen | `live` | `live, consolidation` | `teacher` |
| --- | --- | --- | --- | --- | --- | --- |
| 1039100 | 5.84 | 5.97 | 1.023 | 3.19 | 3.96 | 7.50 |
| 1039101 | 5.33 | 5.71 | 1.070 | 1.83 | 3.00 | 8.10 |
| 1039102 | 7.05 | 6.68 | 0.948 | 2.37 | 3.71 | 7.68 |
| 1039103 | 6.54 | 6.33 | 0.968 | 0.97 | 3.68 | 7.08 |
| 1039104 | 2.36 | 5.71 | 2.421 | 2.50 | 2.65 | 7.43 |
| 1039105 | 6.20 | 6.65 | 1.073 | 1.88 | 4.15 | 7.91 |
| 1039106 | 6.27 | 6.09 | 0.972 | 2.02 | 4.03 | 7.47 |
| 1039107 | 5.81 | 5.16 | 0.888 | 2.54 | 3.62 | 6.54 |
| mean | 5.67 | 6.04 | | 2.16 | 3.60 | 7.47 |

| Gate | Founders that hold it | |
| --- | --- | --- |
| L1, kept | 7 of 8 (0.888 to 2.421 of the frozen twin; 1039107 at 0.888) | holds |
| L2, consolidation | 8 of 8 (`live, consolidation` 2.65 to 4.15 against `live` 0.97 to 3.19) | holds |

L1 reads the whole of `KEPT` against a twin that keeps the composed temperature and reads the
store's records: with those two settings changed alone and no reward step a brain eats 6.06 on
the development founders, above its twin's 5.64, so L1 holds what the settings keep together, and
L2 reads consolidation alone.

Without a bar: a random body eats 0.10; `live, kept` is aroused at 32% to 42% of its moments,
`live` at 66% on average; over the first and the last 500 moments `live, kept` eats 6.07 and
6.04, its frozen twin 6.02 and 5.39. On founder 1039104 the frozen twin eats 2.36 and the
living brain 5.71.

With `--harmful` on the same founders and source (3,000 moments,
[receipt](results/life-harmful-declared.json)), bites a body per 100 moments of each kind before
and after the red plants turn harmful, and the red share of the bites (the founders' mean):

| Arm | green before | red before | green after | red after | red share before | after | founders whose share fell by more than .05 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `frozen greedy` | 2.71 | 2.64 | 2.29 | 2.11 | .498 | .484 | 0 of 8 |
| `live` | 1.10 | 1.08 | 0.86 | 0.63 | .498 | .440 | 5 of 8 |
| `live, consolidation` | 1.75 | 1.59 | 1.39 | 1.22 | .483 | .477 | 1 of 8 |
| `live, kept` | 2.90 | 2.72 | 2.69 | 2.42 | .488 | .481 | 0 of 8 |

`live` as composed comes to leave the harmful plants a little while it loses most of its skill;
the consolidated brains keep the skill and leave them no more than the frozen twin does.


## Readings on 0.109.0

The composed reward step changed in 0.110.0: [its readings beside
these](../continuing_life/README.md#every-reward-chamber-on-01100).

The composed actor step is 0.1 with a bias step of 0.01 from 0.109.0 (it was 1.0 and 0.05). The
arms of the [life](#life) whose actor takes reward steps were read again at that step, on the
source of 0.109.0 before its release (version string 0.108.1): the same founders, worlds,
sampling seeds and budgets, one process a founder on one thread of an AWS c8g machine
(Graviton4, Linux aarch64, Python 3.11.18). `frozen greedy` and `live, no reward step` take no
reward step; they were read again on the same machine because its taught brains are not those of
the receipts to the last plant (on an M4 Mac both arms repeat the 0.105.0 receipts exactly; on
the c8g machine founder 1039104's frozen twin eats 6.88 where the receipt has 2.36). `teacher`,
`random` and the diagnosis arms with no reward step were not read again; the step does not reach
them.

**The declared founders** ([receipt](results/life-declared-0.109.json)). Plants a body per 100
moments over the whole life:

| founder | `frozen greedy` | `live, kept` | kept over frozen | `live` | `live, consolidation` |
| --- | --- | --- | --- | --- | --- |
| 1039100 | 5.96 | 5.65 | 0.948 | 3.97 | 3.95 |
| 1039101 | 6.76 | 6.37 | 0.942 | 3.22 | 3.29 |
| 1039102 | 6.58 | 5.67 | 0.862 | 3.39 | 3.26 |
| 1039103 | 4.22 | 4.77 | 1.130 | 2.38 | 2.36 |
| 1039104 | 6.88 | 6.64 | 0.965 | 3.87 | 3.89 |
| 1039105 | 6.42 | 6.02 | 0.938 | 3.81 | 3.59 |
| 1039106 | 3.58 | 6.12 | 1.711 | 3.52 | 4.19 |
| 1039107 | 5.73 | 6.73 | 1.174 | 3.88 | 4.12 |
| mean | 5.77 | 6.00 | | 3.50 | 3.58 |

| Gate | Founders that hold it | |
| --- | --- | --- |
| L1, kept | 7 of 8 (0.862 to 1.711 of the frozen twin; 1039102 at 0.862) | holds |
| L2, consolidation | 4 of 8 (`live, consolidation` 2.36 to 4.19 against `live` 2.38 to 3.97) | fails |

At the step of 0.1 `live` as composed eats about what consolidation ate at 1.0 (3.50, where
0.105.0 read 2.16 for `live` and 3.60 for `live, consolidation`), so consolidation adds little
(3.58) and L2 holds on 4 of 8 founders where it held on 8 of 8, while L1 holds on 7 of 8 as
before.

Without a bar: `live, kept` is aroused at 36% to 42% of its moments (39% on average), `live` and
`live, consolidation` at 50% on average (45% to 60% and 46% to 61%); over the first and the last
500 moments `live, kept` eats 5.95 and 5.96, its frozen twin 5.84 and 5.75.

**Development, founders 0 to 3** (`--diagnose`, [receipt](results/life-development-0.109.json),
the diagnosis arms that take reward steps beside the expectations' arms; `a tenth` is now 0.01
with a bias step of 0.001):

| Arm | Eaten | Range over founders | Aroused moments |
| --- | --- | --- | --- |
| `frozen greedy` | 5.62 | 5.11 to 6.15 | |
| `live, no reward step` | 3.49 | 2.81 to 3.73 | 49% |
| `live` | 3.20 | 2.31 to 3.91 | 52% |
| `live, a tenth` | 3.31 | 3.07 to 3.72 | 52% |
| `live, consolidation` | 3.49 | 2.81 to 3.75 | 49% |
| `live, consolidation, quiet` | 4.39 | 3.82 to 4.69 | 44% |
| `live, kept without consolidation` | 5.72 | 4.90 to 6.36 | 41% |
| `live, kept` | 5.76 | 5.11 to 6.73 | 40% |

L1 on 4 of 4 (0.96, 1.06, 0.94 and 1.14 of the twin), L2 on 3 of 4. The reward steps as
composed now cost 0.29 of a life with no reward step (3.20 against 3.49), where at 1.0 they cost
1.70 (1.80 against 3.50); consolidation leaves the life where no reward step leaves it, and
`KEPT` without consolidation keeps the skill as `KEPT` does (5.72 against 5.76), where at 1.0 it
gave 0.69.

**Learning anew** (`--harmful`, 3,000 moments). The declared founders
([receipt](results/life-harmful-declared-0.109.json)), bites a body per 100 moments of each kind
before and after the red plants turn harmful, and the red share of the bites (the founders'
mean):

| Arm | green before | red before | green after | red after | red share before | after | founders whose share fell by more than .05 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `frozen greedy` | 2.61 | 2.54 | 2.09 | 2.01 | .488 | .487 | 1 of 8 |
| `live` | 1.75 | 1.61 | 1.43 | 1.16 | .485 | .464 | 2 of 8 |
| `live, consolidation` | 1.76 | 1.68 | 1.37 | 1.17 | .492 | .464 | 2 of 8 |
| `live, kept` | 3.02 | 2.73 | 2.78 | 2.48 | .472 | .475 | 1 of 8 |

On the development founders ([receipt](results/life-harmful-development-0.109.json)) the red share
pooled over the founders reads .53 before and .52 after for `frozen greedy` and `live`, .54 and
.52 for `live, consolidation`, and .56 and .54 for `live, kept` (green 2.62 and red 3.34 before,
2.48 and 2.86 after). At the step of 0.1 `live` keeps more of the skill than at 1.0 (3.36 bites a
body per 100 moments before the turn against 2.18) and leaves the harmful plants as little as
consolidation does (.485 to .464 against .498 to .440 on 0.105.0); no arm learns to leave them
alone.
