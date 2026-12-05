"""The playroom (#399): a life of free play for a brain and its control arms, and the caregiver's
yoked twins of it.

For each founder: a brain lives ``--moments`` moments of the caregiver's free play
(``caregiver.free_play``) through the fixed head (``door.FixedHead``); the lookup table and the
delta-rule readout live the same play; then a fresh brain of the founder lives each yoked twin of
the brain's life. Reported for each: the log's digest, the answers right at the child's turns
(the kind of the thing asked about), how often a kind's name was said while the caregiver showed
a thing of that kind (``told``), and whether each twin carries the statistics of the life it was
yoked to.

    PYTHONPATH=src python benchmarks/playroom/playroom.py --founders 0 1 --moments 300 \\
        --out playroom.json --logs DIR
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import caregiver as cg  # noqa: E402
import door  # noqa: E402
from arms import ReadoutPlayer, TablePlayer  # noqa: E402
from lexicon import Lexicon  # noqa: E402
from world import KINDS, Room  # noqa: E402

from cadence.senses import Ear  # noqa: E402

CODE, BOUND = 512, 512


def answers(log: door.Log) -> dict[str, Any]:
    """The child's answers at its turns: right when the word said is the kind of the thing the
    caregiver asked about."""
    states, right = log.states(), []
    for m, state in zip(log.moments, states, strict=True):
        act = m["carer"]
        if act["turn"] and act["at"] is not None:
            right.append(m["child"]["said"] == state[act["at"]]["kind"])
    return {"turns": len(right), "right": round(float(np.mean(right)), 4) if right else None}


def told(log: door.Log) -> dict[str, Any]:
    """Of the moments a kind's name is said while the caregiver shows a thing (holds it, points
    at it or looks at it), the share where the thing is of that kind."""
    hits = []
    for m, state in zip(log.moments, log.states(), strict=True):
        act = m["carer"]
        if len(act["says"]) != 1 or act["says"][0] not in KINDS:
            continue
        shown = act["at"] if act["at"] is not None else (
            act["gaze"] if isinstance(act["gaze"], int) else None)
        if shown is not None:
            hits.append(state[shown]["kind"] == act["says"][0])
    return {"named": len(hits), "agree": round(float(np.mean(hits)), 4) if hits else None}


def life(founder: int, moments: int, logs: Path | None = None) -> dict[str, Any]:
    ear = Ear()
    lexicon = Lexicon(founder, ear)
    body = door.FixedHead(ear, lexicon)
    seed = founder
    out: dict[str, Any] = {"founder": founder, "moments": moments, "words": len(lexicon.words)}
    lives: dict[str, door.Log] = {}
    for name in ("brain", "table", "readout"):
        room = Room()
        schedule = cg.free_play(room, np.random.default_rng((seed, 1)), moments)
        if name == "brain":
            player: Any = door.BrainPlayer(door.compose(founder, body, code=CODE, bound=BOUND))
        elif name == "table":
            player = TablePlayer(body, np.random.default_rng((seed, 29)))
        else:
            player = ReadoutPlayer(door.compose(founder, body, code=CODE, bound=BOUND), body,
                                   np.random.default_rng((seed, 31)))
        began = time.time()
        lives[name] = door.run(player, body, room, schedule, moments, seed=seed)
        out[name] = {"digest": lives[name].digest(), **answers(lives[name]),
                     "told": told(lives[name]), "seconds": round(time.time() - began, 2)}
    master = lives["brain"]
    statistics = cg.statistics(master.acts())
    out["statistics"] = statistics
    for channel in cg.CHANNELS:
        acts = cg.yoked(master.acts(), master.room_ids(), channel,
                        np.random.default_rng((seed, 23)))
        player = door.BrainPlayer(door.compose(founder, body, code=CODE, bound=BOUND))
        twin = door.run(player, body, Room(), acts, moments, seed=seed, rooms=master.states())
        lives[f"yoked {channel}"] = twin
        out[f"yoked {channel}"] = {"digest": twin.digest(),
                                   "same statistics": cg.statistics(twin.acts()) == statistics,
                                   **answers(twin), "told": told(twin)}
    if logs is not None:
        logs.mkdir(parents=True, exist_ok=True)
        for name, log in lives.items():
            log.write(logs / f"founder{founder}-{name.replace(' ', '-')}.jsonl")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--founders", nargs="+", type=int, required=True)
    parser.add_argument("--moments", type=int, default=300)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--logs", type=Path, default=None, help="write each life's log here")
    args = parser.parse_args(argv)
    results = []
    for founder in args.founders:
        results.append(life(founder, args.moments, args.logs))
        print(json.dumps(results[-1]), flush=True)
        args.out.write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
