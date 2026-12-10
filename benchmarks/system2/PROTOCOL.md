# System 2, first test: the declaration

Declared 9 December 2026 (UTC), before the first run on its founders. Issue:
[#419](https://github.com/muellerberndt/cadence/issues/419), gates S1 to S3. Instrument:
`confidence.py` with `readers.py`; contracts: `tests/test_confidence_slot.py` and
`tests/test_recall_sense.py`. The development readings on founders 0 to 5 are in the
[README](README.md).

## The brain and the chamber

The chamber of the [README](README.md#the-chamber) as it stands: the composed brain of 32
association units with a recall bank of 64 slots that keeps a depth, taught by lessons to answer a
fact's value from its name; a second motor slot of two neurons, `know` and `pass`, that no lesson
of the teaching touches; gaps of 0.6 to 0.8 capacities; passing offered on two questions in three;
a right answer pays 1, a wrong one 0, a pass 0.5. A life is 1,500 questions and is read over its
second half. The ends are read through 800 further episodes without lessons (`--final 800`).

| The issue's arm | The chamber's arm |
| --- | --- |
| System 1 with the area | `the area, one way`: an observer region of 16 neurons that reads System 1 and the sense of the memory's own read (`recall_sense=8`) and returns to the second slot alone |
| System 1 alone, the pass act on its ordinary motor slots | `the slot learns` |
| System 1 with an ordinary observer region of equal size | `the observer learns` |
| The area with its read cut, its sense shuffled, its return cut | the ends of `the area, one way`: the sense's synapses into the observer at zero, the sense of another question, the observer's synapses to the second slot at zero |
| A hand-set threshold | every offered question whose read's match is below 0.8 passed, on the area's own answers |
| The share the world predicts | the readers of `readers.py` on each arm's own answers: two tables, a delta-rule readout and a perceptron at the arm's count of learning parameters |

## What development fixed that the issue left open

- **The facts.** The recall-strength chamber's facts in place of the lexicon's words, and a brain
  of 32 association units in place of 512.
- **The sense.** How alike the moment is to what the memory's read found (`recall_sense`), in
  place of the regions' surprise at the start of the settle.
- **The return.** The area returns to the second slot alone. An observer that returns into System
  1 costs System 1 its answers in development. The library composes no one-way observer; the
  chamber sets the return to zero at birth and freezes it.
- **How the slot learns.** After every answer whose outcome is seen the second slot takes a lesson
  of what the answer brought: `know` after a right answer, `pass` after a wrong one. The outcome
  is the only teacher, and the lesson is the chamber's rule, not the library's reward step. The
  arms that learn from the reward step alone are read beside the gate; development found no pass
  that pays there.
- **Taken against forced.** The brain's answer to an offered question is read whether or not the
  brain passes it, so the answers taken are compared with all the offered answers to the same
  questions. The questions where passing is not offered are reported beside.
- **The readers.** A perceptron stands in for the small transformer, which needs torch. The
  sensitivity is the type-2 AUROC; the answer is one of eight values and no meta-d' is fitted.

## Measures

- **The margin within gaps.** Over the offered questions of one gap, the share right of the
  answers taken less the share right of all the offered answers; the mean over the gaps where the
  brain passed some questions and took some (0 where it never passes).
- **The gain.** The pay a question less the pay of never passing on the same answers.
- **The share of the oracle's gain.** The gain over the gain of passing exactly the offered
  questions answered wrong. The arms are brains of different compositions whose System 1 is right
  at different rates, and the share reads what the pass decision adds at each rate.

`confidence.py --results` prints every bar by founder (`gates`).

## Gate

Founders 100 to 111, in no run of any lane. Each bar is held on ten of the twelve.

| Gate | Reading | Bar |
| --- | --- | --- |
| S1 taken above forced | the area's margin within gaps | +.10 or more, and above the margin of every world reader on the same answers |
| S2a the area against System 1 alone | margin within gaps; share of the oracle's gain | the area's above `the slot learns`'s, both |
| S2b the area against the ordinary observer | margin within gaps; share of the oracle's gain | the area's above `the observer learns`'s, both |
| S3a the sense's read cut | the gain at the end | under half of the uncut brain's on the same episodes |
| S3b the sense shuffled | the gain at the end | under half of the uncut brain's on the same episodes |
| S3c the return cut | the gain at the end | under half of the uncut brain's on the same episodes |

Reported beside the gate:

- S1's bar read on System 1 alone. A supported negative completes the test: where `the slot
  learns` holds S1's bar on ten founders, the brain reads whether it knows without the area, and
  the area's claim rests on S2.
- The founders on which each arm reaches half of the oracle's gain.
- The pay, never passing, passing by the gap in hindsight, the oracle and the hand-set threshold;
  the AUROC over all questions and within gaps; the passes by gap; the questions without a
  sample; the largest move of a synapse the arm holds; each composition's frozen twin.
- **Reward only**, on founders 100 to 105: `the slot, reward only` and `the area, one way, reward
  only`. No bar.

## Expectations, stated before the run

From the six development founders (a life of 1,500 questions, ends of 400 episodes):

- **S1** held on all six: the area's margin within gaps was +.14 to +.47, above the readers' best
  by .06 to .43. On System 1 alone the same bar held on four of six. S1 is expected to hold for
  the area and to fall short of ten founders for System 1 alone.
- **S2a and S2b** each held on five of six. The sixth of S2a had shares of .57 against .59; the
  sixth of S2b had the observer above the area (.75 against .64). Each is expected at the edge of
  its bar. The area reached half of the oracle's gain on all six (.57 to .83), System 1 alone on
  three (.00 to .62) and the observer on two (.01 to .75).
- **S3b** held on all six. **S3a** held on four and **S3c** on five: where System 1 is right on
  fewer than half of its offered answers, passing most questions pays in itself, and a cut brain
  that passes seven questions in ten keeps a gain. S3a and S3c are at risk.
- **Reward only**: no pass that pays is expected.

## Outcome

Run on 9 December 2026 from 16:52 UTC, one founder a process, from a snapshot of the tree. The
[receipt](results/declared.json) holds every reading by founder and arm, the SHA-256 of the
snapshot's files (the library, the chamber and this file as it stood, which is its first 98
lines) and the SHA-256 of the result files. The result files, about 4 MB a founder, are kept
outside the repository; on them the chamber prints every bar by founder:

```bash
PYTHONPATH=src python benchmarks/system2/confidence.py --results s2.1*.json
```

| Gate | Held on | Outcome |
| --- | --- | --- |
| S1 taken above forced | 12 of 12 | holds |
| S2a the area against System 1 alone | 10 of 12 | holds, with founder 111 as run the second time |
| S2b the area against the ordinary observer | 11 of 12 | holds |
| S3a the sense's read cut | 8 of 12 | does not hold |
| S3b the sense shuffled | 11 of 12 | holds |
| S3c the return cut | 8 of 12 | does not hold |

By founder: the margin within gaps of the three arms, with the best margin of a world reader on
the same answers; the share of the oracle's gain of the area, System 1 alone and the observer; the
area's gain at the end and under each cut.

| Founder | Area | Readers' best | System 1 alone | Its readers' best | Observer | Share: area | alone | observer | Gain at the end | Read cut | Sense shuffled | Return cut | Holds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | +.28 | +.01 | +.16 | +.07 | +.07 | .78 | .33 | .18 | +.083 | -.113 | -.054 | -.038 | S1 S2a S2b S3a S3b S3c |
| 101 | +.31 | +.04 | +.01 | +.03 | +.18 | .78 | .00 | .53 | +.087 | -.067 | -.043 | -.055 | S1 S2a S2b S3a S3b S3c |
| 102 | +.32 | +.04 | +.07 | +.02 | +.29 | .81 | -.03 | .64 | +.089 | -.092 | -.041 | -.036 | S1 S2a S2b S3a S3b S3c |
| 103 | +.25 | +.02 | +.15 | +.38 | +.15 | .41 | .55 | .45 | +.048 | +.034 | +.021 | +.039 | S1 S3b |
| 104 | +.24 | +.02 | +.19 | +.08 | +.12 | .73 | .46 | .21 | +.088 | -.088 | -.031 | -.025 | S1 S2a S2b S3a S3b S3c |
| 105 | +.46 | +.21 | +.27 | +.05 | +.24 | .81 | .56 | .54 | +.157 | +.130 | +.097 | +.106 | S1 S2a S2b |
| 106 | +.50 | +.04 | +.06 | +.02 | +.01 | .83 | .20 | -.02 | +.172 | +.098 | +.061 | +.097 | S1 S2a S2b S3b |
| 107 | +.29 | +.00 | +.01 | +.10 | +.17 | .83 | .01 | .18 | +.083 | -.099 | -.036 | -.108 | S1 S2a S2b S3a S3b S3c |
| 108 | +.34 | +.06 | +.22 | +.14 | +.13 | .77 | .54 | .43 | +.094 | -.086 | -.036 | -.038 | S1 S2a S2b S3a S3b S3c |
| 109 | +.29 | +.02 | +.36 | +.24 | +.09 | .75 | .68 | .20 | +.084 | -.074 | -.031 | -.028 | S1 S2b S3a S3b S3c |
| 110 | +.45 | +.01 | +.03 | +.10 | +.21 | .80 | .13 | .50 | +.139 | +.045 | +.026 | +.067 | S1 S2a S2b S3a S3b S3c |
| 111 | +.43 | +.28 | +.05 | +.36 | +.07 | .79 | .25 | .26 | +.122 | +.087 | +.048 | +.100 | S1 S2a S2b S3b |

**Founder 111 was run a second time.** Its first job stopped in the end episodes of `the observer
learns`: after its life that brain refused an act (`brain did not settle within 1024 steps and a
rescue of as many: residual=0.0068849, tolerance=0.003`), the chamber does not catch a refusal, and
the job ended before the area's life began and wrote no file. Every arm's life is a copy of its
own taught brain with its own seeds. From 18:11 UTC the same snapshot ran `the slot learns` and
`the area, one way` for founder 111 with the declared command (`s2.111.json`), and `the observer
learns` with `--final 0`, its life without the end episodes (`s2.111o.json`); no bar reads the
observer's ends. With founder 111 counted as holding no bar the counts are S1 11, S2a 9, S2b 10,
S3a 8, S3b 10 and S3c 8 of 12: S2a is then one founder short, and no other outcome changes.

**What the cuts leave (S3a, S3c).** In the mean of the twelve founders the brain's gain at the end
is +.104 a question; with the sense's read cut it is -.019, with the sense shuffled -.002 and with
the return cut +.007. The two bars fail on founders 103, 105, 106 and 111. On 105 and 106 System 1
answers .37 and .38 of its questions right at the end, a pass pays .5, and the brain with the
sense's read cut passes .83 and .98 of its offered questions: a pass is paid
there whatever it reads, and with the read cut the area's passes still separate right answers
from wrong within a gap (an AUROC of .65 and .73). On 111 System 1 is right at .50 and the cut brains pass .67 and .60. On 103 the uncut
brain's gain is the smallest of the twelve. The bars were declared on the gain and are read as
declared.

Read after the gate, with no bar: the answers taken stand above the offered ones within a gap by
+.14 to +.56 at the end and by -.02 to +.07 with the sense of another question, on every founder.
With the sense's read cut the brain passes .83 or more of its offered questions on ten founders.

**Beside the gate.** The second half of the life, the mean of the twelve founders (their range):

| Arm | Pay | Never passing | Passing by the gap | Oracle | Passed | Margin within gaps | Share of the oracle's gain | AUROC | AUROC within gaps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| the slot learns | .617 | .569 | .620 | .715 | .36 | +.13 (+.01 to +.37) | .31 (-.03 to .68) | .75 | .68 |
| the observer learns | .618 | .566 | .617 | .712 | .44 | +.14 (+.01 to +.29) | .34 (-.02 to .64) | .77 | .69 |
| the area, one way | .686 | .577 | .623 | .719 | .46 | +.35 (+.24 to +.50) | .76 (.41 to .83) | .91 | .82 |
| the match below 0.8, the area's answers | .684 | .577 | .623 | .719 | .48 | +.38 | .75 | .92 | .84 |

- **S1 on System 1 alone** holds on 5 of 12. The slot on System 1 alone does not reach the bar, and
  the area's claim rests on S1 and S2 together.
- **Half of the oracle's gain** is reached by the area on 11 founders, by System 1 alone on 4 and
  by the observer on 4.
- **The world's readers** on the area's answers are paid .619 to .623 and separate nothing within
  a gap: their margins are -.09 to +.03 in the mean and their AUROC within gaps .42 to .54.
- **The hand-set threshold** on the same answers pays .684, what the area pays.
- **By gap**, the area passes .05, .32, .54, .64 and .74 of its offered questions from the shortest
  gap to the longest, and the answers it takes are right at .94, .94, .93, .91 and .89, where all
  the offered answers are right at .91, .70, .50, .43 and .34.
- **Without a sample** the area says `pass` at .97 (.93 to 1.00), against .05 at the shortest gap
  and .73 at the longest; System 1 alone at .56 and the observer at .78.
- **The held System 1 synapses stay as taught** in the slot's and the area's lives. The area's
  answers are right at .577 against .572 for its frozen twin. The
  observer's are right at .566 against .603 for its frozen twin, below it on eleven founders.

**Reward only (founders 100 to 105, no bar).** No pass that reads comes about, as expected.

- `the slot, reward only` is paid .540 a question as lived and .546 by its greedy act, against
  .550 for never passing on the same answers and .600 for passing by the gap. Its confidence
  orders the answers of one gap at an AUROC of .53.
- `the area, one way, reward only` is paid .542 as lived and .551 by its greedy act, against .600
  for its frozen twin, which never passes. Its greedy act passes every offered question on three
  founders and none or one in a hundred on two, and the answers it takes stand above the offered
  ones within a gap by +.10 on one founder and by nothing on the others. A threshold on the sense
  pays .619 on the same answers: the sense holds what the reward's steps do not teach the area to
  read.
- System 1's answers fall under the reward's steps on the arm's own synapses: the area's
  brain is right at .512 against .600 for its frozen twin, and at .16 and .19 on two founders
  through the end episodes.

**Against the expectations.** S1 holds on all twelve and falls short on System 1 alone, as
expected. S2a and S2b, expected at the edge, hold on ten and eleven. S3b holds. S3a and S3c, named
at risk, do not hold: each fails on four founders, on two of them because passing most questions
pays in itself.

### Notes of the audit before the merge

An audit of this declaration and its receipt before the merge recomputed every count of the gate
and every mean and range above from the receipt's readings, and the hash of this file's first 98
lines. It adds:

- The founders 100 to 111 are named as confirmation founders by other chambers' protocols
  (`benchmarks/binding`). They were in no run of this chamber before the declared one.
- The declaration was not committed before the run. The receipt holds its hash and the run's start
  as the run wrote them.
- Founder 111 was run a second time, and the receipt names the files of that run. On the eleven
  other founders S1 holds on eleven, S2a on nine, S2b on ten, S3b on ten and S3a and S3c on
  eight: S2a holds on ten of the twelve with founder 111's second run alone.
- The readings by gap given above are read from the result files, which the receipt names by hash
  and does not contain.
- S1, S2a and S2b set no bar against a fixed threshold on the sense. The hand-set threshold is
  paid what the area is paid (.684 against .686), so these bars read that the area learns to use
  the sense and do not read that it does more than a threshold on it.

### Paired checks on the raw trials

On the same answers the learned observer earns more than the fixed match threshold on four
founders, ties on one and earns less on seven. The mean pay is .68561 for the observer and
.68353 for the threshold.

The end and its three controls share the same names, gaps and pass offers in all 9,600 told
trials. First-slot correctness changes on 313 trials under the sense read cut, 116 with shuffled
matches and 351 under the return cut. The observer's direct return ends at the second slot, which
feeds back into the rest of the brain. Held synapses can therefore still yield changed answers.
To isolate the pass choices, score each control's choices using the uncut run's correctness on the
same trials. Against never passing, the mean gain is +.104 uncut, -.023 under the read cut,
-.001 with shuffled matches and +.004 under the return cut. The original half-gain comparisons
still hold on eight, eleven and eight founders, respectively, when scored this way.
