"""A moment of the playroom with one brain, timed: in a browser tab under Pyodide (#399), or here.

The free play of ``playroom.py`` for ``moments`` moments (40 by default) with the brain of its
readings (``code=512, bound=512``, the fixed head), or with ``head`` the head of #414 and a brain
with a map of things (``code=256, bound=128``). Printed: the median milliseconds of the brain's
moment (``live``, and ``say`` at its turns), of the whole moment (the caregiver, the take, the
body, the brain), and of the first moment, which compiles or warms what the later ones reuse.

    python kernels/wasm/browser/run.py --with benchmarks/playroom playroom/browser.py 40 fixed wasm
    PYTHONPATH=src python benchmarks/playroom/browser.py 40 head

In the browser the third argument names the engine: ``wasm`` (the browser kernel) or ``numpy``.
"""

from __future__ import annotations

import sys
import time

ENGINE = "native"
if sys.platform == "emscripten":  # under the browser harness: the bundle at /w, the wasm kernel
    sys.path.insert(0, "/w/playroom")
    import engine

    ENGINE = engine.choose(sys.argv[3] if len(sys.argv) > 3 else "wasm")
else:
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))

import caregiver as cg  # noqa: E402
import door  # noqa: E402
import numpy as np  # noqa: E402
from lexicon import Lexicon  # noqa: E402
from world import Room  # noqa: E402

from cadence.senses import Ear  # noqa: E402


class Timed(door.BrainPlayer):
    def __init__(self, brain) -> None:
        super().__init__(brain)
        self.seconds: list[float] = []

    def moment(self, observation, reward, turn):
        began = time.perf_counter()
        out = super().moment(observation, reward, turn)
        self.seconds.append(time.perf_counter() - began)
        return out


def main(argv: list[str]) -> None:
    moments = int(argv[0]) if argv else 40
    body_name = argv[1] if len(argv) > 1 else "fixed"
    began = time.perf_counter()
    ear = Ear()
    lexicon = Lexicon(0, ear)
    if body_name == "head":
        import head as hd

        from cadence.space.map import Map

        body = hd.Head(ear, lexicon)
        space = Map(hd.PLANE, (16, 16), units=8, surprise=True, seed=0,
                    values={"hue": 8, "shape": 24, "size": 8, "material": 16})
        brain = door.compose(0, body, code=256, bound=128, trained=[space], surprise=True)
        body.space = brain.space
    else:
        body = door.FixedHead(ear, lexicon)
        brain = door.compose(0, body, code=512, bound=512)
    built = time.perf_counter() - began
    player = Timed(brain)
    room = Room()
    began = time.perf_counter()
    log = door.run(player, body, room, cg.free_play(room, np.random.default_rng((0, 1)), moments),
                   moments, seed=0)
    whole = (time.perf_counter() - began) / len(log.moments)
    later = np.array(player.seconds[1:]) * 1000.0
    print(f"playroom {body_name} ({ENGINE}): {len(log.moments)} moments, "
          f"setting up {built * 1000:.0f} ms, first moment {player.seconds[0] * 1000:.0f} ms, "
          f"brain moment median {np.median(later):.1f} ms "
          f"(90th percentile {np.percentile(later, 90):.1f}), "
          f"whole moment mean {whole * 1000:.1f} ms; log {log.digest()[:16]}")


main(sys.argv[1:])
