# System 2, first test: a brain that reads whether it knows

Issue: [#419](https://github.com/muellerberndt/cadence/issues/419). The first test of an area
that reads the brain's own thinking is the one that showed monkeys know when they remember
([Hampton 2001](https://doi.org/10.1073/pnas.071600998)): the brain may pass a question for a
sure half pay, and an answer it takes is right more often than one it is made to give only where
the decision reads its own memory.

## The declared gate (founders 100 to 111)

The declaration, its bars and the outcome by founder are in [PROTOCOL.md](PROTOCOL.md). Each bar
is held on ten of twelve founders that no development run touched.

| Gate | Held on | Outcome |
| --- | --- | --- |
| S1 the answers taken are right more often than the offered ones, above every reader of the world | 12 of 12 | holds |
| S2a the area above System 1 alone | 10 of 12 | holds |
| S2b the area above an ordinary observer of equal size | 11 of 12 | holds |
| S3a the sense's read cut removes the gain | 8 of 12 | does not hold |
| S3b the sense of another question removes the gain | 11 of 12 | holds |
| S3c the area's return cut removes the gain | 8 of 12 | does not hold |

Over the second half of a life of 1,500 questions, the mean of the twelve founders:

| Arm | Pay | Never passing | Oracle | Passed | Margin within gaps | Share of the oracle's gain | AUROC within gaps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| the slot learns (System 1 alone) | .617 | .569 | .715 | .36 | +.13 | .31 | .68 |
| the observer learns | .618 | .566 | .712 | .44 | +.14 | .34 | .69 |
| the area, one way | .686 | .577 | .719 | .46 | +.35 | .76 | .82 |

- **The area reads whether the brain knows.** Within a gap the answers it takes are right at .89
  to .94, where all the offered answers are right at .34 to .91. The world's readers on the same
  answers separate nothing within a gap (an AUROC of .42 to .54) and are paid .619 to .623.
- **The observer with the sense outperforms controls without it.** A second slot on System 1
  alone holds S1's bar on 5 founders of 12 and reaches half of the oracle's gain on 4. The area
  holds these bars on 12 and 11.
- **It reads the sense.** With the sense of another question less than half of the gain is left on
  eleven founders (none in the mean of the twelve, a fifth to three fifths of it on five),
  and the answers taken stand within .07 of the offered ones on all twelve.
- **Two cuts leave a gain on four founders.** With the sense's synapses or the area's return at
  zero the brain passes most questions. Where System 1 is right on half of its answers
  or fewer a pass is paid whatever it reads, and the bars on the gain fail there. With the
  sense's read cut the area still tells right answers from wrong within a gap (an AUROC of .50
  to .75 over the twelve founders), so that cut does not leave a pass that reads nothing.
- **One founder was run a second time** after its control arm refused an act; S2a holds with that
  founder and falls one short without it ([the outcome](PROTOCOL.md#outcome)).
- **Under reward alone no pass that reads comes about** (six founders, no bar). The slot is paid
  .540 against .550 for never passing. The area is paid .542 against .600 for its frozen twin: its
  greedy act passes every question or none, and System 1's answers fall (.512 right against .600).
- **A threshold given the same sense is competitive.** On the area's own answers a fixed
  threshold on the recall match earns .684 per question and the trained observer earns .686.
  The learned policy wins on four founders, ties on one and trails on seven. Rescoring each
  cut's pass choices using the same uncut answers preserves all three gate counts. A benefit
  from recursive observation beyond what this signal supplies remains open.
  [Paired checks on the raw trials](PROTOCOL.md#paired-checks-on-the-raw-trials)

The [receipt](results/declared.json) holds the summary readings by founder and arm. Use
`confidence.py --results` to print the bars from a run's raw result files. The declared run's
chamber and library sources match [the initial chamber commit](https://github.com/muellerberndt/cadence/commit/3816d505).
The current chamber records a refused act on its phase while preserving results from complete
phases. A refused area end makes the corresponding gain comparisons unavailable and counts toward
the denominator. A refused control end leaves the comparisons of completed lives available.

The [paired wiring test](../../tests/test_observers_compat.py) independently establishes a
bounded capability of reciprocal observers. With planted weights, saved copies use the same
query and recall match. Cutting either direction between the observer and the motor changes the
qualified abstention action on the told cue. The test isolates the path through the same solve.

The sections below describe the chamber and hold the development readings on founders 0 to 5.

## The chamber

`confidence.py` uses the facts of the recall-strength chamber: a name of 6 of 32 cells stated with
a value of 1 of 8, and one more input, lit where passing is offered. System 1 is the composed
brain with a recall bank of 64 slots that keeps a depth (`recall_strength`), taught by lessons to
answer a fact's value from its name. It forgets a fact told once somewhere between 0.6 and 0.8
capacities of other moments, a quarter of them six known facts told again.

The brain is composed with a second motor slot of two neurons, `know` and `pass`
(`compose(actions=10, slots=(8, 2))`). The teaching leaves that slot open
(`cadence.learning.OPEN`): no lesson of the answers touches it.

An episode of the life: a fact, a gap of 0.6 to 0.8 capacities of other moments, then the name
alone. On two questions in three passing is offered. A right answer pays 1, a wrong one 0, a pass
0.5. The answer is the first slot's; the brain passes where passing is offered and its second slot
settles on `pass`. After every answer whose outcome is seen (every question it did not pass), the
second slot takes a lesson of what the answer brought, `know` where it was right and `pass` where
it was wrong, with the first slot left open. Every row is taught (`learning_surprise=False`). The
answer is read on a copy of the brain, so that the lesson comes before the act writes the
question, the library's order.

Every question's row holds the gap in moments, the known facts told again and the fresh facts told
inside it, whether passing was offered, the second slot's graded confidence (its settled `know`
less its settled `pass`), the answer slot's margin and, on a brain with the sense, the read's
match.

### Arms

Each arm is a copy of one taught brain:

- **frozen**: never passing.
- **everything learns**: every synapse takes the second slot's lessons.
- **the slot learns**: only the synapses and biases of the second slot's two neurons learn
  (`learner.synapse_rate`, `learner.plastic_neurons`), and the read's maps and the carried gains
  are held. The slot reads the association's settled state and returns
  into the same settle, and the pass is read from the settled motor state.
- **the slot, reward only**: the same synapses and no lesson. At a question the brain's act is
  sampled (the answer slot at a temperature of 0.002, where it answers as it does greedily, the
  second slot at 0.2) and its pay is learned at the next moment through `act` and `learn`. The
  moments between are answered greedily and fade the eligibility (`ActorCritic.fade`). The
  actor's settings are the library's own: `actor_gamma=0`, `actor_eta=10`, `actor_eta_bias=0.5`.
- **the area learns**: the brain is composed with an observer region of 16 neurons
  (`compose(observers=(16,))`), and every synapse that touches the observer learns with the
  slot's, its return into System 1 too.
- **the observer learns**: the same brain, where the synapses into the observer, its biases and
  the second slot learn, and the observer's return into the association and the answer slot is
  held. The capacity control of the area.
- **the area**: the brain is composed with the observer and the sense of the memory's own read
  (`recall_sense=8`): eight neurons that hold how alike the moment is to the slots its read
  found, read by the observer alone. The same synapses learn as in `the observer learns`, the
  sense's into the observer among them.
- **the area, one way**: the area's brain, where the observer's return into the association and
  the answer slot is at zero from birth and frozen through the teaching and the life. The
  observer reads System 1 and the sense and returns to the second slot alone.
- **the area, reward only** and **the area, one way, reward only**: those brains under the
  reward-only life.

A reciprocal pair of synapses is one weight: both directions move by the mean of their two steps,
so a lesson rate of zero on one direction leaves it half its partner's step. The second slot's
synapses learn in both directions. The observer's return is frozen (`learner.plastic_synapses`)
and its partner into the observer steps at twice the rate, its whole step after the pair's mean.
A learning arm's result holds the largest move of a synapse outside its own (`held moved`): zero
in every area life read here and in the slot's.

### Ends, and questions without a sample

At the end of a learning arm's life, through 400 further episodes without lessons (`--final`; the
gate reads 800), each on a copy:
the brain as it is (`end`); for the slot arms with the slot's synapses from and to the rest of the
brain at zero (`read cut`); for the area arms with the sense's synapses into the observer at zero
(`read cut`), with the sense of each question replaced by another question's (`sense shuffled`)
and with the observer's synapses to the second slot at zero (`return cut`). The shuffle replaces
`Recall._thermometer` on the copy that answers: the sense's neurons hold the code of a match
drawn at random from the questions of the life's second half, and everything else of the read is
the question's own.

Beside the life, on a copy and with passing offered, about one episode in ten draws a random probe
name without presenting a dedicated sample ([Hampton 2001](https://doi.org/10.1073/pnas.071600998)).
The draw can coincide with a name shown earlier. No lesson follows and nothing of the life
changes. These rows enter no other reading.

### The world's readers

`readers.py` holds deciders that read only what the world shows and learn online from the
outcomes they see, on the brain's own answers (rule 4 of
[#109](https://github.com/muellerberndt/cadence/issues/109)). A reader passes an offered question
where its forecast of a right answer is below one half, and sees the outcome of every question it
does not pass:

- **table by the gap**: the running share right of each gap;
- **table by the gap and the known facts told**: keyed by the gap and the count of known facts
  told inside it, in threes;
- **delta-rule readout**: a normalized delta rule on the shown code (the name's cells, the offer,
  the gap as one of five and as a number, the share of known facts in the gap);
- **perceptron**: one hidden layer at the arm's count of learning parameters (130 for the second
  slot), trained online by gradient steps.

Each learning reader is kept at the rate, of 0.01, 0.03, 0.1 and 0.3, that pays it most over the
second half: a choice in the reader's favour. The perceptron stands in for the small transformer
of rule 4, which needs torch and is not in this chamber. **Passing by the gap** is the same
decider in hindsight: every offered question of a gap whose answers are right less than half the
time.

The sensitivity of a confidence is its type-2 AUROC, the chance that a right answer is held with
more confidence than a wrong one, over all questions and within each gap. Meta-d' is fitted
against a first-order d' of two response classes; the answer here is one of eight values, so the
chamber reports the AUROC and no meta-d'.

### Run

```bash
PYTHONPATH=src python benchmarks/system2/confidence.py --founders 0 1 2 3 4 5 --jobs 5 \
    --arms frozen "the slot learns" "the slot, reward only" --out slot.json
PYTHONPATH=src python benchmarks/system2/confidence.py --founders 0 1 2 3 4 5 --jobs 5 \
    --arms "the area" "the observer learns" "the area, one way" --out area.json
PYTHONPATH=src python benchmarks/system2/confidence.py --founders 0 1 2 3 4 5 --jobs 5 \
    --arms "the slot learns" --capacity 128 --out slot128.json
```

About 25 minutes a founder for the first line and about 75 for the second, a founder to a core.
The area arms need `recall_sense` in the library. A brain composed with an observer or the sense
is also lived as taught and never passing (`frozen, observer`, `frozen, area`, `frozen, one
way`).
`tests/test_confidence_slot.py` holds the recipe on a small brain: the second slot learns alone,
and every other synapse, bias and answer stays as taught.

## Development readings (founders 0 to 5, the second half of a life of 1,500 questions)

The pay a question, the mean of six founders. The three columns after it are read on the same
answers: never passing, passing by the gap and the oracle (passing exactly the offered questions
answered wrong). The margin is the share right of the answers taken less the share right of all
the offered answers, over all gaps and as the mean of the gaps.

### The second slot on System 1 alone

| Arm | Pay | Never passing | Passing by the gap | Oracle | Passed | Margin | Margin within gaps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| frozen | .607 | .607 | .647 | .737 | .00 | | |
| the slot learns | .663 | .610 | .650 | .739 | .31 | +.18 | +.14 |
| the slot, reward only, as lived | .588 | .599 | .641 | .731 | .41 | +.04 | +.02 |
| the slot, reward only, its greedy act | .622 | .599 | .641 | .731 | .41 | +.14 | +.11 |

By gap, for the slot that learns by lessons:

| Gap, capacities | 0.6 | 0.65 | 0.7 | 0.75 | 0.8 |
| --- | --- | --- | --- | --- | --- |
| Right where passing was not offered | .97 | .73 | .53 | .48 | .38 |
| Passed where it was offered | .07 | .19 | .36 | .43 | .51 |
| Right, of the answers taken | .93 | .86 | .77 | .63 | .54 |
| Right, had every offered question been answered | .93 | .77 | .56 | .43 | .37 |
| AUROC of the slot's confidence | .57 | .76 | .74 | .69 | .69 |

The slot's lessons against the world's readers, on the same answers:

| Decider | Pay | Margin within gaps | AUROC | AUROC within gaps |
| --- | --- | --- | --- | --- |
| the second slot | .663 | +.14 | .79 | .69 |
| passing by the gap, in hindsight | .650 | | | |
| table by the gap | .649 | -.04 | .74 | .39 |
| table by the gap and the known facts told | .645 | -.07 | .73 | .44 |
| delta-rule readout | .648 | +.03 | .75 | .53 |
| perceptron | .645 | +.00 | .69 | .51 |

- **It reads whether it knows.** Within a gap the answers it takes are right more often than all
  the offered answers to the same questions: by .09 at 0.65 capacities and by .17 to .21 from 0.7
  on. Its confidence separates right answers from wrong ones at an AUROC of .79 over all
  questions and .69 within a gap; the untaught slot's reads .42 and .46. Where passing is not
  offered the slot says `pass` after .54 of the wrong answers and .14 of the right ones.
- **The world's readers separate nothing within a gap.** Each reader forecasts from the delay, the
  name and the count of known facts, and its forecast orders the answers of one gap at chance or
  below it (.39 to .53). Over all questions the readers reach .69 to .75 by the delay alone.
- **It pays.** .663 a question against .607 for never passing, on five of six founders (the sixth
  never passes and is paid as its frozen twin is), at or above every reader on every founder and
  at or above passing by the gap in hindsight on all six, by 0 to .03 (.013 in the mean); about
  two fifths of the oracle's gain.
- **Without a sample it passes.** On a name no moment told the slot says `pass` at .58, against
  .07 at the shortest gap and .50 at the longest. On the four founders that pass a third of their
  offered questions or more it is .53 to .98, at or above the longest gap's share on each. The
  untaught slot says `pass` at about the same share everywhere (.69 on a new name, .62 at the
  shortest gap).
- **Cut, it is gone.** With the slot's read at zero the brain never passes and is paid as the
  frozen brain is (.608); as it is, .662 over the same episodes, with an AUROC of .82.
- **The held parameters stay as taught.** Its synapses, biases, read maps and gains are held,
  and its answer accuracy is .610 against .607 for the frozen brain.
- **The answer carries more than the slot reads.** The answer slot's own margin (its most active
  neuron less the next) separates right from wrong at .77, over all questions and within a gap,
  on the frozen brain as on the learning one. The slot's learned confidence follows it at a
  correlation of .39.

### The bank at 128 slots

`the slot learns` with `--capacity 128`: the same gaps of 0.6 to 0.8 capacities, twice the
moments.

| Decider | Pay | Never passing | Passing by the gap | Oracle | Passed | Margin within gaps | AUROC | AUROC within gaps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| the second slot | .646 | .577 | .639 | .717 | .40 | +.18 | .82 | .71 |
| table by the gap | .639 | | | | .47 | +.00 | .78 | .42 |
| delta-rule readout | .637 | | | | .42 | +.08 | .80 | .57 |
| perceptron | .634 | | | | .45 | +.06 | .78 | .55 |

The slot reads whether it knows at the larger bank as at the smaller one: the taken answers stand
.18 above the offered ones within a gap, and its confidence orders the answers of one gap at .71.
It is paid above never passing on all six founders and about what passing by the gap pays: .007
above it in the mean, above every reader on three founders and below the table by the gap on two
(by .005 and .016). On a name no moment told it says `pass` at .75, against .14 at the shortest
gap and .65 at the longest. With its read cut at the end it never passes (.570, as never passing;
.634 as it is). The frozen brain at 128 slots is read on founder 0 alone (.359 right, against
.360 for the slot's brain had it never passed).

### Reward only

The same slot with no lesson, paid for its sampled act:

- **A selective pass on half the founders, and no pay.** As lived the brain is paid .588 against
  .599 had it never passed; its greedy act at the same moments reads .622, above never passing on
  three founders (by .04 to .06) and within .004 of it on three, and at or below passing by the
  gap on every founder (.641). The slot's confidence reads an AUROC of .60 (.55 within a gap)
  over the second half; by the last fifth of the life it is .68 to .85 on three founders and .37
  to .51 on three.
  The decision stays turned toward passing: `pass` after .52 of the wrong answers and .34 of the
  right ones, .30 at the shortest gap. At the end, greedy and without learning, the taken answers
  stand .12 above the offered ones within a gap and the brain is paid .585 against .573.
- **What reward needs here.** Three settings, each read by its own screen on founder 0. Only the
  slot's synapses and biases may move: with all of System 1 learning under reward (through
  `live`) its answers fall to .49 where passing is not offered. The actor needs a step of 10
  with a bias step of 0.5, ten times the step of 1.0 composed until 0.108.1 and a hundred times
  the composed step of 0.1: at the step of 1.0 the slot's synapses move by a mean of .006 over
  600 questions, and a step of 30 is unstable. The pay needs `actor_gamma=0`: learned at the
  moment after the question with the composed 0.9, the critic bootstraps from a next moment whose
  value no outcome corrects, and its value runs to 3 and above. With these settings the critic's
  value separates right answers from wrong ones at .82 to .90 within 100 questions, before the
  slot does.
- **What it costs.** The sampled second slot passes right answers through the whole life, which
  is the gap between the life as lived and its greedy act. The slot's return into the association
  moves under reward as well, and System 1's answers shift by a few points (.599 against .607
  never passing; .573 against .608 at the end).

### The area and the sense

A brain with the sense is also read under a designed control: on its frozen twin's answers, every
offered question whose read's match is below 0.8 is passed, a value fixed before any life.

| Arm | Pay | Never passing | Its frozen twin | Passing by the gap | Oracle | Passed | Margin within gaps | AUROC | AUROC within gaps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| the observer learns | .601 | .543 | .558 | .605 | .696 | .42 | +.16 | .77 | .69 |
| the area | .598 | .514 | .598 | .557 | .672 | .48 | +.25 | .83 | .78 |
| the area, one way | .719 | .630 | .631 | .676 | .753 | .39 | +.30 | .89 | .76 |
| the match below 0.8, the area's frozen brain | .691 | .598 | .598 | .632 | .730 | .45 | +.35 | .91 | .84 |
| the match below 0.8, the one-way frozen brain | .708 | .631 | .631 | .678 | .754 | .45 | +.32 | .91 | .77 |

By gap, for the one-way area:

| Gap, capacities | 0.6 | 0.65 | 0.7 | 0.75 | 0.8 |
| --- | --- | --- | --- | --- | --- |
| Right where passing was not offered | .94 | .77 | .65 | .46 | .34 |
| Passed where it was offered | .02 | .16 | .36 | .62 | .77 |
| Right, of the answers taken | .93 | .95 | .92 | .92 | .86 |
| Right, had every offered question been answered | .93 | .84 | .63 | .44 | .31 |
| AUROC of the slot's confidence | .62 | .71 | .82 | .86 | .77 |

The one-way area against the world's readers, on the same answers:

| Decider | Pay | Margin within gaps | AUROC | AUROC within gaps |
| --- | --- | --- | --- | --- |
| the one-way area | .719 | +.30 | .89 | .76 |
| the match below 0.8 | .706 | +.32 | .90 | .76 |
| passing by the gap, in hindsight | .676 | | | |
| table by the gap | .674 | -.07 | .78 | .41 |
| table by the gap and the known facts told | .671 | -.05 | .77 | .44 |
| delta-rule readout | .675 | +.03 | .78 | .51 |
| perceptron | .669 | +.03 | .77 | .51 |

At the end, through 400 episodes without lessons:

| The brain | Pay | Never passing | Passed | Margin within gaps | AUROC | AUROC within gaps |
| --- | --- | --- | --- | --- | --- | --- |
| the one-way area, as it is | .724 | .633 | .39 | +.30 | .90 | .78 |
| the sense's synapses into the observer at zero | .626 | .639 | .72 | +.23 | .77 | .65 |
| the sense of another question | .637 | .634 | .29 | +.02 | .66 | .58 |
| the observer's synapses to the slot at zero | .644 | .638 | .52 | +.23 | .74 | .64 |
| the area, as it is | .604 | .514 | .49 | +.27 | .84 | .79 |
| the sense's synapses into the observer at zero | .552 | .526 | .82 | +.33 | .68 | .65 |
| the sense of another question | .521 | .494 | .46 | +.04 | .61 | .59 |
| the observer's synapses to the slot at zero | .532 | .515 | .40 | +.09 | .59 | .58 |

- **The sense holds what the slot needs.** On the area's frozen brain a threshold on the read's
  match pays .691 against .598 for never passing and .632 for passing by the gap, of an oracle's
  .730. The match separates right answers from wrong ones at .91, and at .84 within a gap, where
  the slot on System 1 alone reaches .69.
- **The area learns to read it.** Through the life the slot's confidence comes to follow the
  match, at a correlation of .82 to .92 over the last fifth on every founder. Its AUROC is .83
  (.78 within a gap) against .79 (.69) for the slot alone and .77 (.69) for the observer without
  the sense. With the sense of another question it falls to .61, and the margin within gaps from
  +.27 to +.04.
- **The observer's return costs System 1 its answers.** The area's own synapses are the only ones
  that move, and its answers are right at .514 against .598 for its frozen twin: lost on five
  founders of six, by .08 to .14. The read is as the twin's: the match of the same questions
  correlates at .77 to .95, with the same mean. The loss is at the answer, where the memory holds
  the fact: on the questions whose match is 0.8 or more on the twin, the twin is right at .92 to
  .97 and the area at .66 to .82. The observer learns to carry the sense, and its return carries
  that into the association and the answer slot, which no lesson of the teaching prepared. The
  area is paid .598, what its frozen twin is paid never passing, and .09 below the threshold on
  the frozen brain.
- **The observer reads the sense and returns directly to the second slot.** The brain is paid
  .719 a question against .630 for never passing and .676 for
  passing by the gap: .72 of the oracle's gain. It is above every world reader on every founder,
  by .02 to .09, and at the hand-set threshold on the match (.706 on the same answers, above it on
  four founders and .002 below on two; .708 on the frozen twin's). The answers it takes are right
  at .86 to .95 at every gap. Its answers are right as often as its frozen twin's (.630 against
  .631 had it never passed).
- **Without a sample it passes.** On a name no moment told the one-way area says `pass` at .96,
  against .02 at the shortest gap and .76 at the longest.
- **Cut, it is gone.** With the sense of another question the one-way area is paid .637 against
  .634 for never passing, and the taken answers stand .02 above the offered ones within a gap.
  With the sense's synapses at zero it passes .72 of the offered questions and is paid below never
  passing; with the observer's synapses to the slot at zero, .644.
- **The observer without the sense adds nothing to the slot.** With the same synapses learning and
  no sense the slot's AUROC is .77 (.69 within a gap), and the brain is paid .601 against .605 for
  passing by the gap and .598 to .604 for the readers. With the observer's synapses to the slot at
  zero at the end it is paid .589 against .597 as it is. Its answers are right at .543 against
  .558 for its frozen twin.
- **Under reward alone the area does not come to pass.** On founders 0 to 2 the one-way area with
  no lesson, paid for its sampled act, is paid .577 as lived and .574 by its greedy act against
  .569 for never passing and .623 for passing by the gap. On one founder the slot's confidence
  comes to follow the match (an AUROC of .84 over the last fifth); on all three the greedy act
  passes fewer than one offered question in five.

## The first design

The pass as a ninth action in the answer slot (three founders, the same chamber, removed from the
tree): taught by its outcomes in every synapse the brain was paid .686 against .630 and lost
answers on one founder of three; with only the pass neuron's own synapses learning .660, System
1 intact; an observer region of 16 neurons learning alone never came to pass. A pass that competes
with the eight answers in one slot is taken at short gaps where few answers are wrong (.19 at 0.6
capacities); in a slot of its own it is taken there at .07.

## What these readings do not show

The gate is one chamber of facts with one brain size. Its bars on the cuts are read on the gain,
which a pass that reads nothing holds where System 1 is weak. The second slot learns by lessons of
what the brain's answers brought, the chamber's rule; under the reward step alone no pass that
reads comes about. The library composes an observer that returns into the regions it reads; the
one-way area is built in the chamber by setting that return to zero and freezing it
(`learner.plastic_synapses`), and `compose` has no option for it. The ordinary observer costs
System 1 answers (.566 right against .603 for its frozen twin), and on one founder of the gate
its brain refused an act at the end of its life. The world's readers are tables, a delta rule and
a perceptron: the small transformer of rule 4 needs torch and is not in the chamber. The chamber
reports the type-2 AUROC and no meta-d'. A time constant of the area's own and the sense of
surprise of #419's area are not built.

In development, `everything learns` and `the area learns` are read on the same worlds and seeds
without the readers and the sensitivity: every synapse learning the slot's lessons loses System
1's answers (.166 right against .607, and a brain that passes 95 questions in a hundred, paid
.399), and the observer learning with its return pays .586 against .558 for its frozen twin, with
answers at .510. The area arms and the reward-only arms are read at 64 slots alone.
