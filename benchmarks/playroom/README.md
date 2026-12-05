# The playroom: one room, one caregiver, one set of tests

The instrument of the [roadmap](https://github.com/muellerberndt/cadence/issues/109)
([#399](https://github.com/muellerberndt/cadence/issues/399)). Every step of the roadmap is taught
and read here, so that a later step's brain can be asked an earlier step's questions. The room,
the caregiver and the tests are the world's side: nothing here reads or writes a brain except
through its senses, its voice and `live`.

```sh
PYTHONPATH=src python benchmarks/playroom/playroom.py --founders 0 1 2 --moments 300 \
    --out free-play.json --logs logs/
python -m pytest -q benchmarks/playroom
```

| File | What it holds |
| --- | --- |
| `world.py` | the room: things on a table and a floor, what the eyes report of them and of the caregiver |
| `lexicon.py` | the words: each founder's sound forms, the voices, the written control, the trainer's ear |
| `caregiver.py` | the caregiver: its acts and behaviours, the free-play schedule, the yoked twins, the visitor |
| `door.py` | the door: the body, a brain as a player, the life, the log |
| `arms.py` | the lookup table and the delta-rule readout, living through the same door |
| `playroom.py` | a life of free play for a brain and both arms, and the brain's yoked twins |

## The room

A thing has a kind, a colour, a shape (round, long and flat readings), a size, a material and
whether it can be eaten. Twelve kinds in four categories (fruit, food, toy, home) each come in
their own colours, sizes and materials; a thing in the room is one instance at a place on the
table or the floor. A step adds things and takes none away: `Room` has `add` and `move` and no
way to remove a thing. In the order experiment of the earlier nursery the forgetting came from
worlds that vanished ([#39](https://github.com/muellerberndt/cadence/issues/39)).

Until the eye of [#415](https://github.com/muellerberndt/cadence/issues/415) learns from pixels,
the eyes report a thing as tuned cells (`cadence.senses.Things`): hue, shape, size, material
(hardness and sheen), and its direction, elevation and distance from the head. They report the
caregiver's face as where it turns and tilts in its own frame and whether it looks at the child,
and its hand as a place and a pose (rest, point, hold). Where the caregiver's look lands is not
reported: a brain learns it from what happens where the caregiver looks.

## The caregiver

A face with a gaze, a hand and a voice, as
[#32](https://github.com/muellerberndt/cadence/issues/32) designed it. Each moment it acts once:
where it looks, what its hand does, one utterance (a word, or a phrase in one breath) in a voice,
whether it is the child's turn, a reward for the child's last act, and the things it moves. Its
behaviours take declared parameters: `look_at`, `point_at`, `hold_up`, `name`, `ask`, `answer`,
`mirror`, `reward`, `do` (give, put) and `tell`. A step writes its schedule as a generator that
yields the caregiver's acts and is sent what the child said, as the trainer hears it.
`free_play` is the room's own schedule: four things on the table; the caregiver holds one up or
points at it and names its kind, and every third turn asks "what is this", pays a right answer
and otherwise answers itself.

**Yoked twins** replay a life's acts moment by moment, the room included, with one channel cut
from what it tells:

| Twin | What it keeps | What it cuts |
| --- | --- | --- |
| `looks` | every look, point and hold-up, at the same moments for as long | each at a thing drawn at random, so a look predicts neither the word nor what happens next |
| `words` | every utterance, its voice and its turn | each moved to a moment drawn at random, so a word comes with whatever is then in view |
| `rewards` | every reward, at the same moments | the tie to the answer: the twin is paid when the life was paid |

A visitor takes over any behaviour at any moment (`Visitor`, an act or a function of the
scheduled act); its acts are logged as the visitor's.

## The words

`WORDS` names each word's facet: twelve kinds, five colours, three shapes, two sizes, six
materials, three categories, "eat", five question words, fourteen function words and three words
of the caregiver's routine. A step adds words and takes none away. The glosses are English so the
logs can be read; a brain never receives a gloss.

Each founder hears its own lexicon. A word's form is a string of syllables drawn for that founder
from its own inventory of eight consonants and six vowels: one syllable for a question or
function word, one to three for the rest. A form is drawn from the founder and the word alone,
so adding words never changes an earlier word's form, and no two words of a lexicon share one.
Eight voices say the forms, each with its own vocal tract, pitch, rate, spectral tilt, breath and
loudness, and every take varies its timing and level, with the room's noise. Voices 6 and 7 are
held out of every lesson. A take is log-mel frames in 40 bands; the ear hears it as one code
(`cadence.senses.Ear`). The written form of each word, a sparse binary code drawn the same way,
is the control for the sound (`FixedHead(written=True)`).

The trainer's ear, which measures and is never part of a brain, hears a take as the word whose
nearest template (each word in each voice, held-out voices included) is nearest. On founders 0
to 5 it hears takes in all eight voices right .994 to .998 of the time; the test holds it at .97
a voice.

## The door

A brain is declared as the [assembly guide](../../docs/assembly.md) declares one: senses by name,
a voice in the sense it hears in, records of bound moments, arousal (`door.compose`). A body names
its senses and makes each moment's observation from the room, the caregiver's act and the sound
in the room; the bodies of [#414](https://github.com/muellerberndt/cadence/issues/414) plug in
here. `FixedHead` is the symbols chamber's body: a head that does not turn, looking ahead and down
at the table. Its eyes report the thing nearest their line of sight, and a thing held up is on
that line.

`door.run` lives a player through the caregiver's acts. Each moment the caregiver acts, a visitor
may take over, the things it moves move, its utterance is said as a take (noise drawn from the
life's seed and the moment), the body makes the observation, the player lives the moment, and what
the child said goes back to the caregiver. A brain (`BrainPlayer`) is given `live` every moment
with the caregiver's reward for its last act, and at its turn `say`, then `live` with what it said
under `voice`.

**The log** holds one record a moment: the room's true state where it changed, the caregiver's
act, and the child's side: the thing its eyes reported, its focus, the word it said as the trainer
hears it, its action, and SHA-256 digests of every array sent to it and of the sound it said.
Sentences are graded against it. `Log.digest` is one hash of the whole life.

## The arms

Each test of a step is run on the table and the readout first, and a test either passes is kept
as a reading and sets no bar (rule 4 of #109). Both live through the same door, on the same
caregiver, and are read by the trainer's ear as a brain's sound is.

- **The table** keys a thing by the cells its hue, shape, size and material light (its place left
  out). It counts the word heard with a thing, keeps a paid answer for the thing and the
  utterance, and says the paid answer, else the word counted most with the thing, else a word it
  has heard. It hears utterances with the trainer's ear: a perfect ear, a declared advantage.
- **The readout** is a delta rule from a brain's code (`Brain.observation_code`) to the words,
  taught the word heard with a thing in view (on the code without the sound) and taught by the
  reward on its chosen word, choosing by softmax at temperature 0.15.

## Readings of free play

300 moments of free play on founders 0, 1 and 2, a brain of `code=512, bound=512`
(`results/free-play.json`). These are readings of the instrument, with no bar.

| Founder | Right at its 30 turns: brain | Table | Readout | Told: life | Looks twin | Words twin | Twins carry the statistics |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | .27 | .73 | .53 | 1.00 | .28 | .51 | all three |
| 1 | .50 | .70 | .40 | 1.00 | .41 | .29 | all three |
| 2 | .20 | .50 | .23 | 1.00 | .13 | .23 | all three |

"Right" is the share of the child's answers at its turns that name the kind asked about. The
schedule answers what it hears, so each player lives its own exchanges and the shares are not a
comparison at matched exposure. "Told" is the share of the moments a kind's name is said while
the caregiver shows a thing where that thing is of that kind. A brain's life of 300 moments took
6.2 to 7.6 seconds on a shared Apple M4.

- **Each yoked twin carries its statistics exactly:** the same looks, points, holds, utterances
  per word, rewards and paid total as the life it is yoked to, on every founder.
- **The looks and words twins cut the tie:** told is 1.00 in every life and .13 to .51 in the
  twins, the level set by how many of the room's things share the named kind.
- **A seed reproduces a life's log to the bit:** the test lives a brain twice from one seed and
  compares every line of the log; a different seed gives a different log.

## What it does not do yet

The acceptance of #399 that is open:

- **The tests of steps 1 to 4** (the word list, the grammar battery, the cuts, the state probes)
  are written with each step's declared protocol, on this door; the table and the readout are read
  on each.
- **The matched networks** (an LSTM and a transformer, online and offline, at matched exposure)
  are not trained on the playroom's exchanges yet. The dialogue and grammar chambers' controls
  are their starting point.
- **A moment in a browser tab** under Pyodide, its milliseconds stated.
- **The cohort of the integrated gate:** twelve brains that live step after step.
- **Licensed synthetic voices** and the English lexicon for the demos: the voices here are
  synthetic speakers over each founder's forms. A recording or a visitor's microphone reaches the
  same ear through `Ear.hear`.
- **A head that turns:** `FixedHead` does not turn and its eyes report one thing; the head of
  #414 turns with the focus and tells the map of things what it sees.
