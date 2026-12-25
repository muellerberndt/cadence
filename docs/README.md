# Cadence documentation

Welcome. This page is the way in: what Cadence is, how to install it, the guides in the order
to read them, the words they use, and a map of every guide by task.

## Cadence in one minute

Cadence is a Python library for building brains that learn while they live. A brain senses an
observation, **settles** (its neurons drive each other until their activity comes to rest), reads
an action off the settled state, and learns from what that action brings.

Cadence takes inspiration from how animals learn from experience. Its connections change locally
while the brain keeps running. [How learning works](settling.md#learning-the-freenudged-rule)
explains what each connection measures.

There is no separate training phase and no inference mode: the brain you train is the brain that
acts, and it keeps its memories from one moment to the next. The default brain, **System 1**,
holds a processing region and four memories ([the default brain](modules.md#the-default-brain)).
Optional **System 2** observer regions, an experimental part, settle in the same brain and add
recursive feedback.

Cadence is research software. It is a good fit if you want to study or build agents that learn
continuously from experience; [Cadence for machine-learning readers](../README.md#for-machine-learning-readers)
compares it with networks trained by backpropagation.

## Install

```sh
python -m pip install cadence-net==1.0.0rc1
```

Cadence needs Python 3.11 or later and NumPy. Optional extras add speed and hardware:

| Extra | Adds | Use it for |
| --- | --- | --- |
| `[fast]` | Numba and SciPy | faster CPU work; recommended |
| `[accel]` | PyTorch | NVIDIA GPUs (CUDA) |
| `[apple]` | MLX | Apple silicon GPUs |

For example `python -m pip install "cadence-net[fast]==1.0.0rc1"`. From a checkout of the
repository, run `python -m pip install -e .` at its root. A new brain picks the fastest backend
the machine has for its size by itself ([backends](backends.md)). The
[v1.0.0rc1 documentation](https://github.com/muellerberndt/cadence/blob/v1.0.0rc1/docs/README.md)
is pinned to the release tag.

## The guides, in the order to read them

1. [Start here: your first brain](start.md): a first brain in ten lines, then observations and
   streams, settling, lessons and outcomes, the state a brain carries, reset and saving.
2. [A continuing life](life.md): `live` and when it learns, ending a life, refusal and retry,
   outcomes that arrive later, what each call changes.
3. [Train a brain](teach.md): lessons, distillation, rare classes, curricula, evaluation and what
   to do when training goes wrong.
4. [Learning from reward](reward.md): eligibility traces, the actor's rates, delayed credit,
   maturity.
5. [Memory](memory.md): which memory serves which task, with a minimal example of each.
6. [Assemble a brain](assembly.md) from senses by name, a map of things, memories, attention, an
   ear and a voice; [parts of a brain](modules.md) catalogues every part.
7. [Tune and read a living brain](tune.md): every setting, `describe`, `retune`, cost and larger
   brains.
8. [API reference](api.md): every public name, with its signature and refusals.

The [live demos](https://cadence.floatingpragma.ai/) run brains in the browser, and the
[tutorials](tutorials/README.md) follow one application from its first brain to a continuing
stream, with what failed on the way.

## Words used in these docs

| Word | Meaning |
| --- | --- |
| moment | one call that senses one observation per stream and usually answers with an action |
| stream | one continuing life, one row of every batch; it lasts until `reset()` |
| settle, sweep | relaxing the neurons to a resting state under the observation; one round of updates |
| residual, qualified | how far a state is from satisfying the equations; a state close enough to act from |
| lesson | teaching the right answer for an observation (`lesson`, `step(teacher=...)`) |
| outcome, reward | the world's score of an action, delivered on the next call |
| greedy, sampled | the most active action; an action drawn at random by preference, which can be credited |
| setting, gene | a named value of `compose` or `retune`, such as `actor_eta` |
| founder | a setting's original value; a new brain can hold another, as the guides say |
| System 1, System 2 | the default continuing brain; optional observer regions in the same settle, experimental |

<a id="by-situation"></a>

## Find the guide for your task

| You want | Use | Page |
| --- | --- | --- |
| To put a brain together from its parts: senses, a map, memories, attention, a voice | `senses=`, `trained=`, `code=`, `bound=`, `voice=`, `surprise=` | [Assemble a brain](assembly.md) |
| To choose the parts of a brain for a purpose: a transcriber, an agent that remembers facts, a body that reaches | the catalogue of parts, each with how it joins a brain | [Parts of a brain](modules.md) |
| To train on a dataset, a teacher, rewards or another brain | `lesson`, `step`, `targets=`, `weights=` | [Train a brain](teach.md) |
| The world to pay for good actions | `step(reward=...)`, `live`, `actor_eta` | [Learning from reward](reward.md) |
| A creature that goes on learning from reward and keeps what it can do | `apical=0.1`, `actor_gamma`, `actor_entropy`, `actor_keep` | [Learning during a continuing life](life.md#learning-during-a-continuing-life) |
| Several creatures, each a brain of its own, living together | `cd.Lives(inputs, actions, count, arousal=True)`, `live` | [Many lives at once](backends.md#many-lives-at-once) |
| To teach a creature a skill by lessons before its life begins | `lesson`, `act(greedy=True)` | [A nursery before life](teach.md#a-nursery-before-life) |
| A memory for a task | the comparison table | [Memory](memory.md) |
| To read several facts together and learn repeated answers from reward | `recall_heads`, `recall_strength`, `recall_importance`, `recall_consolidation` | [Multiple heads and consolidation](memory.md#multi-head-consolidation) |
| Senses: images, continuous readings, codes | image `inputs`, `cd.PopulationCode`, `code=units`, `learned_code=units` | [Senses](senses.md) |
| Several senses, each declared once and given by name; a brain that reads a map of things itself | `senses={name: width}`, `trained=["place"]` | [Senses by name](senses.md#senses-by-name), [a brain that knows where things are](modules.md#a-brain-that-knows-where-things-are) |
| A body that acts on where things are from it (a bearing, a distance), its memories keyed on a fixed code | `code=units, cortex_reads="both"` (opt-in) | [What the cortex reads](senses.md#what-the-cortex-reads), [a body that acts on what it senses](assembly.md#a-body-that-acts-on-what-it-senses) |
| A speech recogniser from recordings and transcripts, adapted to a speaker, on live audio | `cadence.speech` (opt-in) | [Speech](speech.md) |
| To track where things are, in view and out of it, by kind and by place, and where a hidden thing that moves has gone | `cadence.space` (opt-in): `Map`, `Map(physics=True)`, `forecast` | [Space: tracking what is where](space.md) |
| A signal for what a moment brought that the brain did not carry, and one focus drawn by it | `surprise=True` (opt-in): `brain.surprise`, `brain.focus`, `Map(surprise=True)` | [Surprise, and the focus it draws](life.md#surprise-and-the-focus-it-draws-opt-in) |
| A sound that stands for a thing: a sound heard alone brings the thing back, a voice says what a thing was named, a reward makes a said sound the answer, a heard name draws the focus | `bound=records`, `voice="ear"`, `complete`, `say`, `cadence.senses.Things`, `Ear` (opt-in) | [Records of bound moments](memory.md#records-of-bound-moments-opt-in), [a sense for things and an ear](senses.md#a-sense-for-things-and-an-ear) |
| To read or change a living brain | `describe`, `retune`, `last_settlement` | [Tune and read a living brain](tune.md) |
| A deep or wide brain | `modules=(64, 32, 32)`, `apical=0.25`, `teaching="deep"` | [Build and test a deep brain](deep-brains.md), [larger brains](tune.md#larger-brains) |
| A GPU, another device or precision | `backend`, `device`, `precision` | [Backends](backends.md) |
| A brain in a web page, on the compiled path | Pyodide with `cadence_kernel.wasm` named in `CADENCE_WASM` | [In a browser](backends.md#in-a-browser) |
| A brain that keeps learning after it has acquired a skill | `maturity=True` | [Maturity](reward.md#maturity-opt-in) |
| To give a trained brain a memory, more outputs or another brain's regions | `grow`, `graft` | [Grow and combine brains](grow.md) |
| A module that arrives as a file: the built-in map of things, or a trained brain's regions of your own | `trained=["place"]`, `cd.modules.load("place")`, `cd.load_module(path)`, `brain.space`, `save_module`, `trained=[module]`, `graft(module)` | [Modules](modules.md#modules-parts-that-arrive-as-files) |
| To know what a part costs before adding it | a moment's time, parameters and file size per part | [What each part costs](assembly.md#what-each-part-costs), [what a moment costs](tune.md#what-a-moment-costs) |
| To show a result | baselines, controls, receipts | [Evaluate a brain](evaluate.md) |
| To design a continuing application or a behavioural claim | observation and action boundaries, acquisition and recovery | [Evaluate a brain](evaluate.md), [the design direction](world-model.md) |
| Your own regions, a connectome, evolution | `Genome`, `develop`, `compose(connectome=)`, `evolve` | [Your own anatomy](anatomy.md) |
| How the graph settles and learns, in full | the neuron, the free/nudged rule, the certificate | [How the brain settles](settling.md) |
| An application of many motor slots and a continuing stream, followed from start to play | a copy path, lagged inputs, lessons by slot, reading free play | [Tutorial: a minimal techno stream generator](tutorials/minimal-techno.md) |
| A symptom remedied | symptom to remedy | [Troubleshooting](troubleshooting.md) |
| The guarantee of each model family | the numerical and learning contracts | [Contracts](contracts.md) |

## Evaluate and contribute

Design a claim with [evaluation](evaluate.md), test it with
[the protocol instrument](../benchmarks/instruments/README.md) and report it with
[receipts](evaluate.md#receipts). [CONTRIBUTING.md](../CONTRIBUTING.md) lists the checks,
[CHANGELOG.md](../CHANGELOG.md) the releases, the [manifesto](../MANIFESTO.md) the aims,
[AGENTS.md](../AGENTS.md) the construction rules, the [paper](https://philpapers.org/rec/MUECAP-2)
the hypothesis and [cadence-demos](https://github.com/muellerberndt/cadence-demos) the
application demos.
