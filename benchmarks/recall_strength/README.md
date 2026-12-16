# A slot's strength

Issue: [#336](https://github.com/muellerberndt/cadence/issues/336). A slot of the recall memory
every new brain holds grows strong when its moment comes up again, when it came with a large
surprise and when the reads keep fetching it, and a full bank gives up its weakest slot outside
its protected newest half in place of its oldest. The setting is
`Brain.compose(recall_strength=True)` (`Recall(strength=True)`), with `recall_again` the cosine at
which a moment is told again and 8 tellings, a constant, the depth that is kept whole; the guide is [docs/memory.md](../../docs/memory.md#a-slots-strength-opt-in).

## The chamber

`strength.py` lives one small world. A fact is a name stated with a value: a name is 6 of 32
binary inputs, a value one of 8 inputs, and one more input is a touch no ordinary moment drives.
A cue is the name alone. The other moments of a life are facts of fresh names, each told once,
each acted on greedily. A slot is held where the bank holds the fact's key; a read is right where
the recall region's drive at the cue (`brain.stimulus`, before any settle) is largest on the
fact's value. Two brains of the composed founder (128 slots, without the associative store) live
the same moments:

- **plain**: the brain `Brain.compose` makes.
- **strength**: the same brain with `recall_strength=True`.

```bash
PYTHONPATH=src python benchmarks/recall_strength/strength.py --seeds 0 1 2
PYTHONPATH=src python benchmarks/recall_strength/strength.py --paid --seeds 0 1 2
```

The first runs in about nine minutes on two threads, the second (the paid life) in about five
minutes a seed. `test_recall_strength_chamber.py` runs the readings in short on a bank of 32 slots;
`tests/test_recall_strength.py` holds the law's contract.

## Readings (seeds 0, 1 and 2; a bank of 128 slots)

Each cell is the share held / the share read right; the last column is the capacities of other
moments a fact stayed held, the median over the facts (the range).

**The dose.** A fact told n times in a row, four facts a seed, then capacities of other moments:

| Arm, tellings | 0.5 | 2 | 4 | 8 | 16 | 24 | Held, capacities |
| --- | --- | --- | --- | --- | --- | --- | --- |
| plain, n = 1 | 1.00 / 1.00 | 0.00 / 0.08 | | | | | 0.9 (0.9 to 1.0) |
| plain, n = 2 | 1.00 / 1.00 | 0.00 / 0.08 | | | | | 0.9 (0.9 to 1.0) |
| plain, n = 4 | 1.00 / 1.00 | 0.00 / 0.00 | | | | | 0.9 (0.8 to 1.0) |
| plain, n = 8 | 1.00 / 1.00 | 0.00 / 0.17 | | | | | 0.9 (0.8 to 1.0) |
| plain, n = 16 | 1.00 / 1.00 | 0.00 / 0.08 | | | | | 0.8 (0.6 to 1.0) |
| strength, n = 1 | 1.00 / 1.00 | 0.00 / 0.17 | 0.00 / 0.08 | 0.00 / 0.33 | 0.00 / 0.08 | 0.00 / 0.25 | 0.8 (0.6 to 1.5) |
| strength, n = 2 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.00 / 0.08 | 0.00 / 0.17 | 0.00 / 0.00 | 6.3 (6.1 to 7.1) |
| strength, n = 4 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.00 / 0.00 | 0.00 / 0.00 | 12.1 (11.7 to 13.1) |
| strength, n = 8 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.00 / 0.17 | 17.3 (17.1 to 18.5) |
| strength, n = 16 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | past the longest span |

The plain bank holds no fact past one capacity, however often it was told (its spans past two
capacities are not lived). With the law a fact told n times stays about `8 ln(n / 0.9)`
capacities (6.4, 11.9 and 17.5 for 2, 4 and 8 tellings), and 16 tellings keep it. A held fact is
read right at every span: the read is the plain memory's. A read at chance is right one time in
eight.

**The one shot.** In brains with `surprise=True`, after three capacities of ordinary moments, one
fact told once with the touch struck at 80 beside three facts told once without it:

| Arm, fact | 0.5 | 2 | 8 | 24 | Held, capacities | Tellings the surprise counted |
| --- | --- | --- | --- | --- | --- | --- |
| plain, struck | 1.00 / 1.00 | 0.00 / 0.33 | 0.00 / 0.00 | 0.00 / 0.33 | 0.9 (0.9 to 0.9) | 1599 |
| plain, unstruck | 1.00 / 1.00 | 0.00 / 0.00 | 0.00 / 0.11 | 0.00 / 0.00 | 1.0 (0.9 to 1.0) | 0.00 to 1.27 |
| strength, struck | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | past the longest span | 1599 |
| strength, unstruck | 0.78 / 0.89 | 0.11 / 0.33 | 0.11 / 0.33 | 0.00 / 0.11 | 0.6 (0.5 to 13.7) | 0.00 to 1.29 |

The struck moment is kept at once. Of the ordinary moments of a life (24 capacities), 2, 0 and 2
were written past the kept depth by the brain's own surprise with the law (1, 0 and 1 counted so
in the plain brain, where nothing reads the count).

**The use.** Three facts told once; one is asked for by its name every eighth moment, one by a
part of its name (4 of its 6 inputs, another part each time) every eighth moment, one never:

| Arm, asked | 0.5 | 2 | 8 | 24 | Held, capacities |
| --- | --- | --- | --- | --- | --- |
| plain, by its name | 1.00 / 1.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.9 (0.9 to 0.9) |
| plain, by a part | 1.00 / 1.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 1.0 (1.0 to 1.0) |
| plain, never | 1.00 / 1.00 | 0.00 / 0.00 | 0.00 / 0.33 | 0.00 / 0.00 | 1.0 (1.0 to 1.0) |
| strength, by its name | 1.00 / 1.00 | 0.33 / 0.33 | 0.00 / 0.33 | 0.00 / 0.00 | 1.4 (1.4 to 2.1) |
| strength, by a part | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | past the longest span |
| strength, never | 1.00 / 1.00 | 0.00 / 0.00 | 0.00 / 0.33 | 0.00 / 0.00 | 0.7 (0.7 to 0.7) |

A fact asked for by parts of its name is the one slot each question reads, and it stays. A fact
asked for by its name alone shares the reads with the slots of the earlier questions, which hold
the name exactly, and those questions are one moment told again: the questions stay, the fact
leaves.

**What it costs.** The share of the last 128 moments the bank holds after 16 capacities of a
life, the age of its oldest slot and the slots past the kept depth; 0% or 25% of the moments
tell one of 12 known facts again:

| Arm, life | Recent moments held | Oldest slot, capacities | Kept slots |
| --- | --- | --- | --- |
| plain, 0% told again | 1.00 | 0.99 | 0 |
| strength, 0% told again | 0.84 to 0.89 | 1.74 to 2.71 | 0 |
| plain, 25% told again | 1.00 | 0.98 to 0.99 | 0 |
| strength, 25% told again | 0.77 to 0.84 | 1.56 to 2.05 | 12 |

A task the plain bank does: 2,400 lessons of a fact, 0 to 5 other moments and its name alone
taught to answer the value, then 24 free answers a gap (shares of the capacity; two gaps inside
the protected half, two outside it), the share right:

| Arm, life | Gap 0.0625 | Gap 0.375 | Gap 0.625 | Gap 0.875 |
| --- | --- | --- | --- | --- |
| plain, 0% told again | 0.96 | 0.92 | 0.96 | 0.93 |
| strength, 0% told again | 0.92 | 0.94 | 0.90 | 0.33 |
| plain, 25% told again | 0.97 | 0.94 | 0.97 | 0.96 |
| strength, 25% told again | 0.93 | 0.92 | 0.94 | 0.25 |

A moment once the bank is full: 0.67 ms plain, 0.72 ms with the law (two threads).

**Where the cost comes from.** In a life where no moment comes up again the law gives up 11 to
16 percent of the last 128 moments, and a taught answer about a fact told once and never read is
right one time in three at 0.875 of the capacity. The cause is the read's credit: every read
renews the slots it attends toward one telling, so an older slot any read touched outlives a
younger one no read touched. Development readings with that one line of `Recall._deepened`
replaced, everything else as built (seeds 0, 1 and 2):

| Read's credit | Recent held, 0% / 25% told again | Taught, gap 0.875, 0% / 25% | Asked by a part, held at 2 and 8 capacities |
| --- | --- | --- | --- |
| as built, `p * max(1 - depth, 0)` | 0.84 to 0.89 / 0.77 to 0.84 | 0.33 / 0.25 | 1.00, 1.00 |
| above an even share, `max(p - 1 / held, 0) * max(1 - depth, 0)` | 0.84 to 0.91 / 0.79 to 0.83 | 0.40 / 0.26 | 1.00, 1.00 |
| none | 1.00 / 0.91 to 0.93 | 0.97 / 0.94 | 0.00, 0.00 |

Without the read's credit the law costs nothing where no moment comes up again (the bank of the
25% life gives its 12 kept facts their slots), and a fact asked for by its parts leaves as an
unread one does. A fact told twice is held past 4 capacities without the credit (the longest span
read there), and a struck moment is kept by its depth alone.

**The paid life** (`--paid`). One continuing `Brain.live` life, paid only, of the composed
founder with `arousal`, the associative store and a bank of 16 slots, on the reward recall
chamber's recipe (a need of 0.2 reward a moment over a youth of 300 moments, the delayed-credit
actor point, pay +1 or -1 delivered with the next episode's first moment and `done`). An
episode: a fact of a name (5 of 24 inputs) and one of two values, lived once and sensed three
times more through `wait`, then `gap` other facts through `wait`, then the name alone through
`live`; 3,000 episodes. The share right (chance .5):

| Arm, gap | Episodes 1 to 200 | 2,001 to 3,000 | Per seed, 2,001 to 3,000 |
| --- | --- | --- | --- |
| plain, 4 | 0.54 | 0.61 | 0.56, 0.77, 0.50 |
| strength, 4 | 0.54 | 0.61 | 0.56, 0.77, 0.50 |
| plain, 32 | 0.50 | 0.47 | 0.48, 0.45, 0.49 |
| strength, 32 | 0.51 | 0.75 | 0.95, 0.79, 0.51 |

With the question within the bank (a gap of 4) the law changes no answer: the two arms answer
alike on every seed, and one seed of three learns. With the question two capacities after its
fact the bank without the law holds no fact and answers at chance; with the law the fact told
four times is held (about 12 capacities) and two seeds of three learn to answer from it. The
law's life at the long gap learns more often than either arm at the short one; the chamber does
not say why.

## A slot's importance: what a full bank keeps

Issue: [#391](https://github.com/muellerberndt/cadence/issues/391). The strength law keeps what
came again, came with a surprise or is read again and again. It cannot know that a fact told once
will be needed. With `Brain.compose(recall_strength=True, recall_importance=True)` the memory
learns which moments matter from what its reads were paid and writes such moments deeper; the
guide is [docs/memory.md](../../docs/memory.md#a-slots-importance-opt-in). These are development
readings on founders 0 to 5, with no declared protocol.

`keep.py` tells the chamber's facts once, each with one of three context cells lit at the same
strength. For each founder one context is paid (its facts are asked again by name after a delay,
and a right answer pays 1), one is asked (asked the same way, a right answer pays nothing) and one
is chatter, never asked. Which cell plays which part turns with the founder, over the six orders.
A paid and an asked fact are a fifth of the tellings each. A question comes 0.25 to 6 capacities of
moments after its fact. The brain is taught by lessons to answer a fact's value from its name, then
lives every moment through `step`: the answer is its act and the pay is that act's reward. Its
reward steps are off and its position maps take no step from the reward, so the answers stay as
taught and the pay reaches only the bank.

```bash
PYTHONPATH=src python benchmarks/recall_strength/keep.py --jobs 6 --out keep.json
PYTHONPATH=src python benchmarks/recall_strength/keep.py --jobs 6 --switch --moments 16000 \
    --arms strength importance --out switch.json
PYTHONPATH=src python benchmarks/recall_strength/keep.py --jobs 6 --live \
    --arms strength importance --out live.json
```

Each run takes about 20 minutes on six cores. `tests/test_recall_importance.py` holds the law's
contract.

**What the bank keeps.** The share of questions answered right over the second half of a life of
12,000 moments, the mean of six founders (their range), by the delay in capacities of the bank of
128 slots:

| Arm, facts | 0.25 | 0.5 | 1 | 2 | 4 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| plain, paid | .77 | .80 | .71 (.59 to .79) | .12 (.09 to .15) | .13 | .12 |
| strength, paid | .71 | .74 | .23 (.19 to .27) | .10 (.08 to .13) | .14 | .11 |
| importance, paid | .73 | .77 | .78 (.71 to .92) | .76 (.71 to .87) | .48 (.40 to .57) | .12 |
| importance, asked and unpaid | .77 | .73 | .11 (.08 to .15) | .13 (.11 to .18) | .12 | .12 |
| plain with 512 slots, paid | .42 | .48 | .52 | .51 | .48 | .10 |

At the end the bank of the importance arm holds 72 paid facts, 10 asked ones and 26 of the
chatter; the strength arm holds 21, 23 and 53. A chance answer is right one time in eight.

- The paid facts are answered two capacities after they were told at .76, where the plain bank and
  the strength law have given them up, on every founder, and at .48 after four capacities.
- What never paid makes way: the asked facts, as often read as the paid ones, are given up within
  one capacity, sooner than under the strength law alone.
- The bank four times as large holds every fact to four capacities, and answers fewer of them
  through `step` at this temperature: more held slots compete in each read. The same bank read
  greedily in the development screen answered .81 to .86.

**When what pays changes.** Halfway through a life of 16,000 moments the paid and the asked
contexts trade parts. The share of paid facts answered at delays of one and two capacities, by
eighth of the life:

| Arm | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strength | .21 | .19 | .19 | .14 | .18 | .18 | .18 | .20 |
| importance | .63 | .71 | .77 | .77 | .23 | .73 | .75 | .73 |

The worth fades over eight capacities, the time scale of a slot's depth, so the bank follows the
change within an eighth of the life. Over the last quarter the newly paid facts are answered at
.77, .72 and .41 after one, two and four capacities.

**Under `live`, with reward only.** The same lives through `live` (`--live`: the arousal of this
chamber's paid life, `need=0.2` and a youth of 300 moments, no extra heat when aroused), six
founders: the paid facts are answered at .77, .75 and .46 after one, two and four capacities
against the strength law's .23, .10 and .14, and the asked ones at .13, .12 and .12.

**What these readings do not show.** The context that pays is a single input cell; importance read
from a learned code of meaning is unread. The brain's answering is held as taught; a brain that
also learns its answers from the reward is unread. A read that avoided a harm is followed by no
outcome and earns nothing.

## Consolidation: what the memory is used for often

Issue: [#420](https://github.com/muellerberndt/cadence/issues/420). The recall memory is a cache.
With `recall_consolidation=rate` beside `recall_importance`, an act that keeps paying because of
the memory's read is taught to the cortex a little at each payment after the first, and a read the
cortex did not need is released; the guide is
[docs/memory.md](../../docs/memory.md#consolidation-what-the-memory-is-used-for-often-opt-in).
The declared protocol, its bars and its outcome are in [PROTOCOL.md](PROTOCOL.md).

- `consolidate.py` holds the facts and the teaching: a brain taught by lessons to answer a fact's
  value from its name, the last 600 lessons with `learning_rehearsal=1`, so their rows are in the
  reservoir a consolidation lesson's replay draws from.
- `hierarchy.py` reads what is used often and what is used once. Known facts are told again and
  again through the first half of a life and only asked through the second; beside them facts are
  told once and asked once, asked late, or asked twice. Beside every arm it runs the lookups of
  rule 4 of [#109](https://github.com/muellerberndt/cadence/issues/109) on the same exchanges: a
  table of the latest 128 facts told, the same table four times as large, and a delta-rule readout
  of the question's cells that steps toward each act of the brain that paid.
- `shared.py` reads what many moments share: ruled facts whose value one cell of the name sets
  are met again and again, and the cortex alone is asked ruled names no life told.

Every life is lived through `step` at a temperature of 0.02 with the reward steps off: the answers
are the brain's own sampled acts and their pay is the only teacher. An arm with consolidation sets
`recall_consolidation=2.0` and reads its memory as a cache (`recall_match=0.75`).

```bash
PYTHONPATH=src python benchmarks/recall_strength/hierarchy.py --founders 6 7 8 --jobs 3 \
    --arms "no consolidation" "consolidation" "consolidation, no rehearsal" --out h.json
PYTHONPATH=src python benchmarks/recall_strength/hierarchy.py --founders 6 7 8 --jobs 3 --live \
    --arms "no consolidation" "consolidation" "consolidation, nights" --out live.json
PYTHONPATH=src python benchmarks/recall_strength/shared.py --founders 1 2 3 4 --jobs 4 \
    --setting "" --setting rate=0 --out shared
PYTHONPATH=src python benchmarks/recall_strength/hierarchy.py --results h.json
PYTHONPATH=src python benchmarks/recall_strength/shared.py --results shared.f*.jsonl
```

A life of `hierarchy.py` takes 2 to 12 minutes a founder and arm, and a life of `shared.py` 2 to 8.
`--results` prints the readings and the protocol's bars by founder. The law's contracts are
`tests/test_recall_consolidation.py`, `tests/test_recall_rest.py` and
`tests/test_recall_cache.py`.

### The declared gate (founders 100 to 111)

Every bar of [the protocol](PROTOCOL.md#outcome) holds, each on ten or more of twelve founders
that no development run touched. The mean of the twelve founders (their range):

| Gate | Reading | With consolidation | Without | Held on |
| --- | --- | --- | --- | --- |
| C1a | known facts asked 31 capacities or more after their last telling, the acting brain | .75 (.59 to .89) | .31 (.20 to .41) | 10 |
| C1b, C1c | the same, the share of its acts with the read cut | .75 (.59 to .89) | .13 (.11 to .18) | 10, 12 |
| C1d | a fact used once, asked again, with the read cut | .13 (.08 to .16) | .13 (.11 to .17) | 12 |
| C2a | facts told once, `hierarchy.py` | .84 (.68 to .97) | .82 (.58 to .95) | 11 |
| C2b | facts told once, `shared.py` | .87 (.78 to .97) | .87 (.77 to .96) | 12 |
| C4a, C4b | names of a rule no life told, the cortex alone | .97 (.88 to 1.00) | .11 (.02 to .23) | 12, 12 |
| C4c | the same names with the rule cell dark; plain names never told | .11 (.06 to .19); .12 (.03 to .20) | | 12 |

- **What is used often becomes the cortex's own.** Long after a known fact's last telling has left
  the bank the acting brain answers it at .75, and the cortex alone, which reads no memory, at
  .86. Without consolidation the same brain answers at .31 and its cortex at .12, chance. A table
  of the facts told answers none of them, and a delta-rule readout taught by the brain's paid acts
  .66, below the brain on every founder.
- **What is used once stays in the memory.** A fact asked a second time two capacities after its
  first asking is answered with the read cut at .13 with consolidation and without it.
- **Nothing taught is lost.** The facts told once are answered as before. The rehearsal replay
  carries that: without it they fall to .63, on one founder to .25.
- **The bank is freed.** With consolidation no telling of a known fact is in the bank at the end
  on seven founders, and a fact asked 0.75 capacities after its telling is answered at .49 against
  .27 (C3).
- **What many moments share is read from the rule.** Met with ruled facts three questions a
  telling, the cortex alone answers ruled names no life told at .97. With the rule cell dark it
  answers them at chance, as it does plain names never told.
- **Two founders are below C1's bar.** Founders 105 and 106 answer their cold questions at .59 and
  .64; C1a and C1b hold on ten, the bar.
- **The cost.** About 760 consolidation lessons a life with as many replays, and three times the
  seconds of the life without them.

**Under `live`, with reward only (C5, no bar).** A calm brain answers by its best guess and learns
nothing at the moment of use. The acting brain answers the cold questions at .31 without
consolidation, .40 with it and .53 with a rest every 500 moments; the cortex alone at .12, .36 and
.66. The nights give 300 lessons a life beside 74 by day. With nights the facts told once fall by
more than .05 on three founders of twelve, by .055, .19 and .13.

**The other arms (founders 100 to 105, no bar).** On these six founders consolidation answers the
cold questions at .78 and its cortex alone at .89.

- `consolidation, the founder's read`: the cortex holds the facts (.78) and the acting brain does
  not give them (.22), because the read answers in its place. The facts told once fall to .65.
- `consolidation at a quarter of the rate`: .55 by the acting brain and .70 by the cortex alone
  at the end of the same life.
- `no consolidation, 4x`: a bank four times as large keeps a telling of every known fact and
  answers the cold questions from its read at .60, between .18 and .93 by founder, with nothing in
  the cortex (.14). It answers the facts told once at .64.

**Moments that never repeat (founders 0 to 7, no bar).** With `--noise 0.05` every moment the
brain senses carries independent Gaussian noise of spread .05 on every cell, so no telling or
question repeats bit for bit; two tellings of one fact lie at a cosine of about .98. The journal
of paid acts reads a moment told again at the memory's `again` (.95), so consolidation is
unchanged by the noise: 816 lessons a life, cold questions answered at .65 against .33 without
consolidation, and with the read cut at .76 against .11, higher on 8 of 8 founders. Without
noise the same founders read .71 and .81. The `bank` and `telling held` columns count bit-exact
tellings and read zero under noise.

```bash
PYTHONPATH=src python benchmarks/recall_strength/hierarchy.py --founders 0 1 2 3 4 5 6 7 --jobs 8 \
    --arms "no consolidation" "consolidation" --noise 0.05 --out noise.json
```

**What these readings do not show.** One chamber of facts whose names are raw cells: consolidation
of what a learned code of meaning holds is unread. The lives hold the answers as taught, with the
reward steps off; a brain that also learns its answers from the reward is unread. The lesson's
rate, the cache's match and three questions a telling in `shared.py` were chosen in development.
The acting brain needs the cache's read to give what its cortex holds. Under `live` the acting
brain stays below its cortex, and the reading with nights is weaker than through `step`.

## What a change of the default needs

The law is opt-in. A change of the default puts `strength` in `Recall.COMPOSED` (what
`recall=True` gives a new brain), so a saved memory without the setting keeps its founder, off:
a default brain saved by 0.99.1 loads with the law off and continues as it was saved. A new
brain's life is the brain's without the law until its bank first gives up a slot (128 moments of
one stream since its reset); from that moment the bank differs, and its actions some hundreds of
moments later. Before the change, these readings on the composed founder, beside the same brain
without the law:

- **The paths the law does not run on.** `Lives` refuses it, the compiled moment
  (`learning_compiled_moment`) takes its moments in turn, and a torch or MLX device keeps its
  bank on the host. Changed as it is, the default makes `Lives` refuse every new brain and takes
  every new brain off the compiled moment and off the device memory. The law on
  `_RecallOnDevice`, in `_moment.recall_write` and in `Lives` comes first, each read to the bit
  against the host's law.
- **The options it refuses.** Several heads, a window, the command and the read of when: the
  composed setting yields to each where a caller names it (`Recall.composed`), read on the
  attention chambers that set them (`benchmarks/attention`).
- **The cost** of this chamber's last section (recent moments held, the taught answer at gaps
  outside the protected half) with the read's credit as built and without it, and the time of a
  moment (0.67 against 0.72 ms here) and on torch at a size whose memory rests on the device.
- **The chambers that read the bank past one capacity of a life**, each on the seeds of its
  recorded readings and at lives longer than 128 moments of a stream (a shorter life is
  unchanged): `benchmarks/recall/vanished_cue.py`, `benchmarks/grammar` (`grammar.py`,
  `meaning.py`, `exposure.py`, `window.py`, `gradients.py`), `benchmarks/binding`
  (`sequence_binding.py`, `chain_binding.py`, `token_binding.py`, `index_read.py`,
  `learned_read.py`, `scaling.py`), `benchmarks/memory_scale` (`retrieval.py`, `used.py`,
  `library.py`, `cost.py`), `benchmarks/keydoor/key_door.py`, and every chamber that composes a
  default brain and lives past 128 moments without a reset.
- **The founders**: the composed founder with `arousal=True`; with `surprise=True`, where the
  brain's own surprise writes ordinary moments past the kept depth (2, 0 and 2 in a life of 24
  capacities here); with the associative store and without it; with
  `learning_compiled_moment=True`; on torch. The founder memory (`recall_founder=True`) is
  unchanged by the setting.
- **The saved files.** A new brain saves `cadence-brain/5` with the feature `recall_strength`,
  which 0.99.1 refuses by the format's name. Pinned files and descriptions of default brains
  change with it and are re-recorded once every other value matches: the description and
  checkpoint digests of `tests/test_senses_by_name.py` (their lives' acts match) and the format
  and feature pins of `tests/test_longterm_records.py`, `tests/test_memory_strength.py` and
  `tests/test_record_heads.py`. No pinned life of a default brain fills a bank: the recorded
  lives of `tests/test_reset_arousal.py`, `tests/test_arousal_need_scale.py`,
  `tests/test_learned_code.py`, `tests/test_observation_code.py`, `tests/test_regions.py`,
  `tests/test_recall_memory.py`, `tests/test_recall_when.py` and
  `tests/test_generic_settling.py`, and the composition tests of the defaults
  (`test_operating_defaults.py`, `test_recording.py`, `test_history_default.py`,
  `test_store_rate_default.py`, `test_context_defaults.py`), pass with the default changed.
