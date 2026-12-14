# The playroom: one room, one caregiver, one set of tests

The instrument of the [roadmap](https://github.com/muellerberndt/cadence/issues/109)
([#399](https://github.com/muellerberndt/cadence/issues/399)). Every step of the roadmap is taught
and read here, so that a later step's brain can be asked an earlier step's questions. The room,
the caregiver and the tests are the world's side: nothing here reads or writes a brain except
through its senses, its motor slots, its voice and `live`. Words are text (rule 7 of #109): the
caregiver says one word a moment and the brain says one word a moment; nothing is heard as sound.

```sh
PYTHONPATH=src python benchmarks/playroom/playroom.py --founders 0 1 2 --moments 300 \
    --out free-play.json --logs logs/
python -m pytest -q benchmarks/playroom
```

| File | What it holds |
| --- | --- |
| `world.py` | the room: things on a table and a floor, and its geometry |
| `lexicon.py` | the words: each founder's lexicon as text, and the trainer's reading of a said word |
| `caregiver.py` | the caregiver: its acts and behaviours, the free-play schedule, the yoked twins, the visitor |
| `head.py` | the body, the head of [#414](https://github.com/muellerberndt/cadence/issues/414): two eyes, a neck, and words in and out as text |
| `door.py` | the door: a brain as a player, the life, the log |
| `arms.py` | the lookup table and the delta-rule readout, living through the same door |
| `playroom.py` | a life of free play for a brain and both arms, and the brain's yoked twins |
| `browser.py` | a moment of the room with one brain, timed natively or in a browser tab |

## The room

A thing has a kind, a colour, a shape (round, long and flat readings), a size, a material and
whether it can be eaten. Twelve kinds in four categories (fruit, food, toy, home) each come in
their own colours, sizes and materials; a thing in the room is one instance at a place on the
table or the floor. A step adds things and takes none away: `Room` has `add` and `move` and no
way to remove a thing. In the order experiment of the earlier nursery the forgetting came from
worlds that vanished ([#39](https://github.com/muellerberndt/cadence/issues/39)). Angles are
degrees throughout.

## The caregiver

A face with a gaze, a hand and words, as
[#32](https://github.com/muellerberndt/cadence/issues/32) designed it. Each moment it acts once:
where it looks, what its hand does, the word it says, whether it is the child's turn, a reward for
the child's last act, and the things it moves. A question or a sentence is a word a moment; the
child's turn comes at a question's last word. Its behaviours take declared parameters: `look_at`,
`point_at`, `hold_up`, `name`, `ask`, `answer`, `mirror`, `reward`, `do` (give, put) and `tell`. A
step writes its schedule as a generator that yields the caregiver's acts and is sent the word the
child said. `free_play` is the room's own schedule: four things on the table; the caregiver holds
one up or points at it and names its kind, and every third turn asks "what is this", pays a right
answer and otherwise answers itself.

**Yoked twins** replay a life's acts moment by moment, the room included, with one channel cut
from what it tells:

| Twin | What it keeps | What it cuts |
| --- | --- | --- |
| `looks` | every look, point and hold-up, at the same moments for as long | each at a thing drawn at random, so a look predicts neither the word nor what happens next |
| `words` | every word and its turn | each moved to a moment drawn at random, so a word comes with whatever is then in view |
| `rewards` | every reward, at the same moments | the tie to the answer: the twin is paid when the life was paid |

A visitor takes over any behaviour at any moment (`Visitor`, an act or a function of the
scheduled act); its acts are logged as the visitor's.

## The words

`WORDS` names each word's facet: twelve kinds, five colours, three shapes, two sizes, six
materials, three categories, "eat", five question words, fourteen function words and three words
of the caregiver's routine. A step adds words and takes none away.

A word reaches a brain through the sense `text`: 128 cells, of which a word lights six, drawn for
the founder and the word alone (`Lexicon.code`). It is a token with no form of its own. The same
word lights other cells in another founder's lexicon, no cells are chosen by hand, two words
share at most two cells, and adding words never changes an earlier word's cells. A brain says a
word by lighting cells of the same sense (`compose(voice="text")`). The trainer reads what it
said as the word whose cells are nearest (`Lexicon.read`); a person reads and types the words
themselves.

## The head

The one body of the door ([#414](https://github.com/muellerberndt/cadence/issues/414),
`head.Head`). Its declaration is saved with it and a checkpoint of another declaration is
refused.

| Part | Declared |
| --- | --- |
| The neck | two motor slots of fixed levels: a yaw of 13 levels from -75 to 75 degrees, 12.5 apart, and a pitch of -20, 0 and 20 degrees; at most 360 and 240 degrees a second, 0.1 s a moment. At rest it looks ahead and 20 degrees down, at the table |
| The turn | `"still"`: the neck holds at rest, the symbols chamber's body, and a thing held up for the child is on its line of sight. `"born"`: the levels nearest the bearing of the brain's focus turn the head, the born turn of step 2 ([#401](https://github.com/muellerberndt/cadence/issues/401)), a controller outside the brain as the Doom player's eye is. `"slots"`: the brain's action names the levels. The turn is named in every result |
| The eyes | two, `axis` degrees either side of the face and `half` degrees around it across, `high` up and down. A person's by default (both forward, 60 degrees across); `PARROT` puts them 75 degrees out with 87.5 a side, 25 degrees ahead seen by both and 35 behind by neither |
| What they report | the thing nearest the face's forward among those both eyes see, else one eye sees, as tuned cells (`cadence.senses.Things`): hue, shape, size, material (hardness and sheen), direction and elevation from the face, distance, and whether both eyes see it; the caregiver's face (its turn and tilt in its own frame, and whether it looks at the child) and hand (a place and a pose) while the caregiver is in view; every thing an eye sees goes to the brain's map of things at its place on the floor plan, the eyes' fields as what the map's camera sees |
| Words | the sense `text`, in and out: the caregiver's word comes in, and the brain's `say` lights the same cells |
| The neck sense | the head's yaw and pitch |

Where the caregiver's look lands is not reported: a brain learns it from what happens where the
caregiver looks. The map's reports name a thing by its index in the room, as a tracker would, and
carry no kind. The eyes stay a report until the eye of
[#415](https://github.com/muellerberndt/cadence/issues/415) learns from images.

The tests hold the contract of a body's adapter
([#285](https://github.com/muellerberndt/cadence/issues/285)) on it:

- **A refused act changes nothing.** A level out of range, a float, a boolean, a string, `None`
  or the wrong count raises before the head moves, and its checkpoint is as it was.
- **An outcome is credited once.** The rewards a brain is given are the caregiver's, one for one.
- **A save resumes body and brain to the bit.** A brain with a map of things and the head live
  twelve moments of free play, are saved (the head's checkpoint through JSON, the brain by
  `save`), loaded and continued twelve more; every moment's record of the caregiver, the child and
  the body equals the life that went on. This needed a fix to the library's map (the changelog's
  Fixed).
- **The focus turns the head.** A thing that moves 45 degrees from where the head looks draws the
  focus, and the head is within one level of it within three moments.
- **The limits hold.** The yaw stays within 75 degrees and moves at most 36 degrees a moment.

## The door

A brain is declared as the [assembly guide](../../docs/assembly.md) declares one: senses by name,
motor slots, a voice in the text sense, records of bound moments, arousal (`door.compose`). The
body makes each moment's observation from the room, the caregiver's act and its word, reads the
word the child said, and moves after the moment; the later bodies of #414 plug in the same way.

`door.run` lives a player through the caregiver's acts. Each moment the caregiver acts, a visitor
may take over, the things it moves move, the body makes the observation, the player lives the
moment, what the child said goes back to the caregiver, and the body moves. A brain
(`BrainPlayer`) is given `live` every moment with the caregiver's reward for its last act, and at
its turn `say`, then `live` with what it said under its voice. Nothing in a life draws at random
but the caregiver's schedule and the brain.

**The log** holds one record a moment: the room's true state where it changed, the caregiver's
act, the child's side (the thing its eyes reported, its focus, the word it said as the trainer
reads it, its action, and SHA-256 digests of every array sent to it and of what it said) and the
head's yaw, pitch and levels. Sentences are graded against it. `Log.digest` is one hash of the
whole life. The log holds all a viewer needs to replay a life: the room, the caregiver's look,
hand and words, and the child's head, focus and words.

## The arms

Each test of a step is run on the table and the readout first, and a test either passes is kept
as a reading and sets no bar (rule 4 of #109). Both live through the same door, on the same
caregiver, say a word in the text sense and are read as a brain's word is.

- **The table** keys a thing by the cells its hue, shape, size and material light (its place left
  out). It counts the word that comes with a thing, keeps a paid answer for the thing and the
  word of the turn, and says the paid answer, else the word counted most with the thing, else a
  word it has had.
- **The readout** is a delta rule from a brain's code (`Brain.observation_code`) to the words,
  taught the word that comes with a thing in view (on the code without the word) and taught by
  the reward on its chosen word, choosing by softmax at temperature 0.15.

## Readings of free play

300 moments of free play on founders 0, 1 and 2, a brain of `code=512, bound=512` and the head
held still (`results/free-play.json`), on commit 3d016c41, the source of 0.109.0 before its
release (the composed actor at a step of 0.1, bias 0.01), on an AWS c8g (Graviton, Python 3.11,
NumPy path), one core a life. These are readings of the instrument, with no bar. Every share in
the table is the one the composed step of 1.0 gave on 0.106.0.

| Founder | Right at its 25 turns: brain | Table | Readout | Told: life | Looks twin | Words twin | Twins carry the statistics |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | .20 | .64 | .00 | 1.00 | .40 | .47 | all three |
| 1 | .40 | .64 | .00 | 1.00 | .23 | .31 | all three |
| 2 | .16 | .20 | .00 | 1.00 | .14 | .23 | all three |

"Right" is the share of the child's answers at its turns that name the kind asked about. The
schedule answers what the child says, so each player lives its own exchanges and the shares are
not a comparison at matched exposure. "Told" is the share of the moments a kind's name is said
while the caregiver shows a thing where that thing is of that kind. A brain's life of 300 moments
took 3.5 to 4.4 seconds on that core.

- **The readout answers "is" or "what".** Taught every word that comes with a thing, it learns
  the question's words beside each thing as well as its name: a question comes a word a moment,
  so "what", "is" and "this" come with the thing as often as the name does. The table keeps the
  names it was paid for.
- **Each yoked twin carries its statistics exactly:** the same looks, points, holds, words,
  turns, rewards and paid total as the life it is yoked to, on every founder.
- **The looks and words twins cut the tie:** told is 1.00 in every life and .14 to .47 in the
  twins, the level set by how many of the room's things share the named kind.
- **A seed reproduces a life's log to the bit:** the test lives a brain twice from one seed and
  compares every line of the log; a different seed gives a different log.

## A moment in a browser tab

`browser.py` times 40 moments of free play with one brain, natively or under Pyodide in headless
Chromium through the library's browser harness:

```sh
python kernels/wasm/build.py
python kernels/wasm/browser/run.py --with benchmarks/playroom playroom/browser.py 40 still wasm
```

Founder 0, Pyodide 314.0.7, Chromium 148, an Apple M4 shared with other runs (load 9 to 12),
milliseconds:

| Head and brain | Engine | The brain's moment, median (90th percentile) | The whole moment, mean |
| --- | --- | --- | --- |
| Held still, `code=512, bound=512` | the browser kernel (wasm) | 16.0 (20.3) | 19.4 |
| Held still | NumPy in the browser | 39.8 (44.0) | 43.7 |
| Turned by the focus, a map of things, `code=256, bound=128` | the browser kernel | 12.8 (27.6) | 28.0 |
| Held still | native, Numba | 24.2 (34.1) | 26.9 |

The whole moment holds the caregiver, the body and the brain, and with the turned head the map's
moment. Setting up the lexicon and the brain takes about a third of a second in the browser. The
browser's log is the same on the kernel and on NumPy, and differs in its bits from the native
log: a seed reproduces a life's log on one platform.

## What it does not do yet

The acceptance of #399 that is open:

- **The tests of steps 1 to 4** (the word list, the grammar battery, the cuts, the state probes)
  are written with each step's declared protocol, on this door; the table and the readout are read
  on each.
- **The matched networks** (an LSTM and a transformer, online and offline, at matched exposure)
  are not trained on the playroom's exchanges yet. The dialogue and grammar chambers' controls
  are their starting point; on text they take the same tokens as the brain.
- **The cohort of the integrated gate:** twelve brains that live step after step.
- **A viewer** that replays a log: the room from above, the caregiver's look and hand, the words
  said on both sides, and the head's turn and focus.
- **The head's further parts:** eyes that learn from images (#415) and a voice through the motor
  slots (step 1, #400).
