"""A learned code's Gram matrix renewed by columns against the whole product, in every renewal of
real lives: under Pyodide, whose NumPy multiplies without BLAS, the library renews a kept Gram
matrix in the columns a lesson changed and their rows (``LearnedCode._renewed_gram``), and each
renewal is compared with the whole product to the bit. Natively NumPy's BLAS sums otherwise and
the library makes the whole product; the renewal is forced there and the gap reported.

    python kernels/wasm/browser/run.py gram.py [moments]
    python kernels/wasm/browser/gram.py fused [moments]            # native
"""
from __future__ import annotations

import sys
import time

import engine

ENGINE = engine.choose(
    "wasm" if engine.BROWSER else (sys.argv[1] if len(sys.argv) > 1 else "fused"))
MOMENTS = int(sys.argv[-1]) if len(sys.argv) > 1 and sys.argv[-1].isdigit() else 120

import numpy as np  # noqa: E402
from compositions import observation  # noqa: E402

import cadence as cd  # noqa: E402
from cadence import code as cadence_code  # noqa: E402
from cadence.code import LearnedCode  # noqa: E402

if engine.BROWSER:
    assert cadence_code._GRAM_BY_COLUMNS, "this NumPy says it multiplies with BLAS"
else:
    cadence_code._GRAM_BY_COLUMNS = True
renewals, by_columns, columns, apart, worst = 0, 0, 0, 0, 0.0
spent = {"renewed": 0.0, "whole": 0.0}
renew, take_columns = LearnedCode._renewed_gram, LearnedCode._gram_columns


def counted(self, changed):
    global by_columns, columns
    by_columns += 1
    columns += len(changed)
    return take_columns(self, changed)


def both(self, kept):
    global renewals, apart, worst
    t = time.perf_counter()
    renewed = renew(self, kept)
    spent["renewed"] += time.perf_counter() - t
    t = time.perf_counter()
    whole = self._gram_product()
    spent["whole"] += time.perf_counter() - t
    renewals += 1
    if not np.array_equal(renewed.view(np.uint64), whole.view(np.uint64)):
        apart += 1
        worst = max(worst, float(np.abs(renewed - whole).max()))
    return renewed


LearnedCode._renewed_gram, LearnedCode._gram_columns = both, counted
VOICED = dict(senses={"eyes": 48, "heard": 32, "body": 4}, actions=4, learned_code=96,
              bound=32, voice="heard", recall_capacity=8)
SMALL = dict(inputs=48, actions=6, modules=(24,), learned_code=24, recall=False)
for label, options in (("a code of 24", SMALL), ("a voice and records, a code of 96", VOICED)):
    brain = cd.Brain.compose(**options, backend="cpu", seed=5, arousal=True)
    rng = np.random.default_rng(9)
    for _ in range(MOMENTS):
        x = observation(options, rng)
        if brain.pending_feedback:
            brain.live(x, reward=[float(rng.random() < 0.4)])
        else:
            brain.live(x)
    print(f"{label:34s} renewals {renewals}, by columns {by_columns} ({columns} columns), "
          f"apart {apart}, largest gap {worst:.2e}; {1000 * spent['renewed']:.0f} ms renewed "
          f"against {1000 * spent['whole']:.0f} ms whole", flush=True)
LearnedCode._renewed_gram, LearnedCode._gram_columns = renew, take_columns
engine.finish(by_columns > 0 and (apart == 0 if engine.BROWSER else worst < 1e-9))
